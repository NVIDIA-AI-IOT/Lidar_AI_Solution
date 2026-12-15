"""Verify the CUDA-CenterPoint engine against nuScenes ground truth (no ZMQ, no GUI).

This is the "L1" check of the evaluation plan: build the exact multi-sweep input the model was
trained on from the nuScenes dataset, call the engine through the same ctypes API the streaming
viewer uses, and score the detections with the official nuScenes devkit. If the mAP matches the
published number for the released weights, the engine, the weights and the box decoding are
good, and any later gap on your own LiDAR data is a domain effect.

Input per keyframe (what CenterPoint was trained with):
  * the keyframe sweep plus the previous sweeps from the same scene (nsweeps total, 20 Hz sweeps),
  * every earlier sweep moved into the keyframe's LIDAR_TOP frame with the ego poses ("ego comp"),
  * 5 features per point: x, y, z, intensity, time_lag (seconds before the keyframe, 0 for it).

The things that cannot be known without running it are exposed as switches, and the default
run sweeps over the ones that matter so you can see which combination reproduces the README
number: --intensity {div255,raw}, --ego-comp {on,off}, --nsweeps N [N ...].

Usage (smoke test on nuScenes mini, 4 configurations):
    python verify_centerpoint_nuscenes.py --dataroot /data/nuscenes --version v1.0-mini \
        --split mini_val --lib /path/libcenterpoint_api.so --plan /path/rpn_centerhead_sim.plan

Full validation set, the configuration you settled on:
    python verify_centerpoint_nuscenes.py --dataroot /data/nuscenes --version v1.0-trainval \
        --split val --intensity div255 --ego-comp on --nsweeps 10 --lib ... --plan ...

Requires nuscenes-devkit (pip install nuscenes-devkit). Outputs go to
<out>/<split>_s<N>_<intensity>_ego<on|off>/ : results_nusc.json, metrics_summary.json,
bev_NNN.png (GT black, CenterPoint orange), and <out>/<split>/summary.json for the grid.

NDS is not reported: the NVIDIA engine outputs no velocity or attributes, so velocity is set to
zero and the attribute is empty. Compare mAP and the mATE / mASE / mAOE errors with the README.
"""
import argparse
import ctypes
import functools
import itertools
import json
import math
import os
import time

import numpy as np

# Class ids as the engine outputs them; these are also the nuScenes detection names.
CLASS_NAMES = ["car", "truck", "construction_vehicle", "bus", "trailer",
               "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]

DEFAULT_LIB = "/root/kevin_workspace/Lidar_AI_Solution/CUDA-CenterPoint/build/libcenterpoint_api.so"
DEFAULT_PLAN = ("/root/kevin_workspace/Lidar_AI_Solution/CUDA-CenterPoint/model/"
                "rpn_centerhead_sim.plan")

MAX_DET_NUM = 1000
BOX_STRIDE = 9                  # x, y, z, w, l, h, yaw, class_id, score
MAX_INFER_POINTS = 300000       # engine input capacity (MAX_POINTS_NUM in common.h)
PC_RANGE = (-54.0, -54.0, -5.0, 54.0, 54.0, 3.0)   # x_min, y_min, z_min, x_max, y_max, z_max
MAX_BOXES_PER_SAMPLE = 500      # nuScenes eval limit


# ================================================================ engine
class CenterPointEngine:
    """ctypes wrapper around libcenterpoint_api.so (same calls as plot_centerpoint.py)."""

    def __init__(self, lib_path, plan_path):
        self.lib = ctypes.CDLL(lib_path)
        self.lib.init_engine.argtypes = [ctypes.c_char_p]
        self.lib.init_engine.restype = None
        self.lib.run_inference.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                                           ctypes.POINTER(ctypes.c_float)]
        self.lib.run_inference.restype = ctypes.c_int
        print(f"Initializing CenterPoint engine from {plan_path} ...")
        self.lib.init_engine(plan_path.encode("utf-8"))
        self.out_boxes = np.zeros(MAX_DET_NUM * BOX_STRIDE, dtype=np.float32)
        self._out_ptr = self.out_boxes.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._closed = False

    def close(self):
        """Release the engine while the CUDA driver is still alive (avoids the 'driver shutting
        down' message when the process exits)."""
        if not self._closed and hasattr(self.lib, "destroy_engine"):
            self.lib.destroy_engine.argtypes = []
            self.lib.destroy_engine.restype = None
            self.lib.destroy_engine()
        self._closed = True

    def infer(self, points_5d):
        if points_5d.ndim != 2 or points_5d.shape[1] != 5 or points_5d.shape[0] == 0:
            return np.empty((0, BOX_STRIDE), dtype=np.float32)
        pts = np.ascontiguousarray(points_5d[:MAX_INFER_POINTS], dtype=np.float32)
        n = int(self.lib.run_inference(pts.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                       int(pts.shape[0]), self._out_ptr))
        n = max(0, min(n, MAX_DET_NUM))
        if n == 0:
            return np.empty((0, BOX_STRIDE), dtype=np.float32)
        return self.out_boxes[:n * BOX_STRIDE].reshape(-1, BOX_STRIDE).copy()


# ================================================================ geometry (numpy only)
def quat_to_rot(q):
    """Unit quaternion (w, x, y, z) -> 3x3 rotation matrix."""
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw])


def yaw_to_quat(yaw):
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def pose_matrix(translation, rotation):
    T = np.eye(4)
    T[:3, :3] = quat_to_rot(rotation)
    T[:3, 3] = translation
    return T


def wrap_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def fold_pi(a):
    """Angle error where a box rotated by 180 degrees counts as identical."""
    e = abs(wrap_pi(a))
    return min(e, math.pi - e)


def bev_corners(x, y, w, l, yaw):
    """(4, 2) footprint. nuScenes box: length l along the heading (x), width w along y."""
    local = np.array([[l / 2, w / 2], [l / 2, -w / 2], [-l / 2, -w / 2], [-l / 2, w / 2]])
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    return local @ R.T + np.array([x, y])


def lidar_to_global(nusc, sd):
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    pose = nusc.get("ego_pose", sd["ego_pose_token"])
    return (pose_matrix(pose["translation"], pose["rotation"]) @
            pose_matrix(cs["translation"], cs["rotation"]))


def lidar_to_global_quat(nusc, sd):
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    pose = nusc.get("ego_pose", sd["ego_pose_token"])
    return quat_mul(np.asarray(pose["rotation"], float), np.asarray(cs["rotation"], float))


# ================================================================ model input
@functools.lru_cache(maxsize=256)
def load_sweep(path):
    """nuScenes .pcd.bin: float32 (N, 5) x, y, z, intensity (0-255), ring. Returns (N, 4)."""
    return np.fromfile(path, dtype=np.float32).reshape(-1, 5)[:, :4]


def collect_sweeps(nusc, ref_sd, nsweeps):
    """The keyframe sample_data followed by up to nsweeps-1 previous sweeps of the same scene."""
    sds, cur = [ref_sd], ref_sd
    while len(sds) < nsweeps and cur["prev"] != "":
        cur = nusc.get("sample_data", cur["prev"])
        sds.append(cur)
    return sds


def build_input(nusc, dataroot, ref_sd, nsweeps, intensity="div255", ego_comp=True,
                remove_close=1.0, crop=True, lag_scale=1.0):
    """(M, 5) float32 [x, y, z, intensity, time_lag] in the keyframe LIDAR_TOP frame, plus the
    list of per-sweep lags (seconds) and the number of points before cropping."""
    sds = collect_sweeps(nusc, ref_sd, nsweeps)
    T_ref_inv = np.linalg.inv(lidar_to_global(nusc, ref_sd))
    t_ref = ref_sd["timestamp"]
    chunks, lags, n_raw = [], [], 0
    for sd in sds:
        pts = load_sweep(os.path.join(nusc.dataroot if dataroot is None else dataroot,
                                      sd["filename"]))
        n_raw += len(pts)
        if remove_close > 0:
            near = (np.abs(pts[:, 0]) < remove_close) & (np.abs(pts[:, 1]) < remove_close)
            pts = pts[~near]
        xyz = pts[:, :3].astype(np.float64)
        if ego_comp and sd["token"] != ref_sd["token"]:
            T = T_ref_inv @ lidar_to_global(nusc, sd)
            xyz = xyz @ T[:3, :3].T + T[:3, 3]
        inten = pts[:, 3] / 255.0 if intensity == "div255" else pts[:, 3]
        lag = max(0.0, (t_ref - sd["timestamp"]) * 1e-6) * lag_scale
        chunk = np.empty((len(pts), 5), dtype=np.float32)
        chunk[:, :3] = xyz
        chunk[:, 3] = inten
        chunk[:, 4] = lag
        chunks.append(chunk)
        lags.append(lag)
    merged = np.concatenate(chunks, axis=0) if chunks else np.empty((0, 5), np.float32)
    if crop:   # the model's voxel grid drops everything else anyway; this keeps us under the cap
        x0, y0, z0, x1, y1, z1 = PC_RANGE
        keep = ((merged[:, 0] >= x0) & (merged[:, 0] < x1) & (merged[:, 1] >= y0) &
                (merged[:, 1] < y1) & (merged[:, 2] >= z0) & (merged[:, 2] < z1))
        merged = merged[keep]
    return np.ascontiguousarray(merged, dtype=np.float32), lags, n_raw


# ================================================================ boxes
def convert_yaw(yaw, mode):
    """Engine yaw -> nuScenes yaw about +z in the lidar frame. 'det3d' is the convention of the
    original CenterPoint code (yaw_nusc = -yaw - pi/2); 'direct' uses the value as is."""
    return -yaw - math.pi / 2 if mode == "det3d" else yaw


def boxes_to_results(boxes, sample_token, T_l2g, q_l2g, yaw_mode, names=None):
    """Engine boxes (lidar frame) -> nuScenes result dicts (global frame)."""
    names = names or CLASS_NAMES
    out = []
    order = np.argsort(-boxes[:, 8])[:MAX_BOXES_PER_SAMPLE] if len(boxes) else []
    for i in order:
        x, y, z, w, l, h, yaw, cid, score = [float(v) for v in boxes[i][:9]]
        cid = int(cid)
        if not 0 <= cid < len(names) or names[cid] is None:
            continue
        center = T_l2g[:3, :3] @ np.array([x, y, z]) + T_l2g[:3, 3]
        q = quat_mul(q_l2g, yaw_to_quat(convert_yaw(yaw, yaw_mode)))
        out.append({
            "sample_token": sample_token,
            "translation": [float(v) for v in center],
            "size": [w, l, h],
            "rotation": [float(v) for v in q / np.linalg.norm(q)],
            "velocity": [0.0, 0.0],
            "detection_name": names[cid],
            "detection_score": score,
            "attribute_name": "",
        })
    return out


# nuScenes annotation category -> detection class (same table as the devkit)
CATEGORY_TO_DETECTION = {
    "vehicle.bicycle": "bicycle", "vehicle.bus.bendy": "bus", "vehicle.bus.rigid": "bus",
    "vehicle.car": "car", "vehicle.construction": "construction_vehicle",
    "vehicle.motorcycle": "motorcycle", "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian", "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian", "movable_object.barrier": "barrier",
    "movable_object.trafficcone": "traffic_cone", "vehicle.trailer": "trailer",
    "vehicle.truck": "truck"}


def gt_lidar(nusc, ref_sd):
    """Ground truth in the keyframe lidar frame, detection classes only, inside the model range:
    (arr (n, 7) x, y, z, w, l, h, yaw, names list)."""
    _, boxes, _ = nusc.get_sample_data(ref_sd["token"])
    rows, names = [], []
    for b in boxes:
        name = CATEGORY_TO_DETECTION.get(b.name)
        if name is None or not (abs(b.center[0]) <= PC_RANGE[3] and abs(b.center[1]) <= PC_RANGE[4]):
            continue
        rows.append([*b.center, *b.wlh, b.orientation.yaw_pitch_roll[0]])
        names.append(name)
    return np.array(rows, dtype=float).reshape(-1, 7), names


def diagnose_classes(preds, gts, score_min=0.3, max_dist=2.0):
    """Ground-truth counts per class, and for every predicted class id which ground-truth class
    its detections sit on. Returns the suggested id -> class-name list (None = no evidence)."""
    gt_count = {c: 0 for c in CLASS_NAMES}
    for arr, names in gts.values():
        for n in names:
            gt_count[n] += 1
    print("\nGround truth in this split (inside +-54 m), and detections with score >= "
          f"{score_min}:")
    ids = {}
    conf = {}
    all_ids = {}
    for tok, boxes in preds.items():
        arr, names = gts[tok]
        for b in boxes:
            all_ids[int(b[7])] = all_ids.get(int(b[7]), 0) + 1
            if b[8] < score_min:
                continue
            i = int(b[7])
            ids[i] = ids.get(i, 0) + 1
            if len(arr):
                d = np.hypot(arr[:, 0] - b[0], arr[:, 1] - b[1])
                j = int(np.argmin(d))
                lab = names[j] if d[j] <= max_dist else "(no GT near)"
            else:
                lab = "(no GT near)"
            conf.setdefault(i, {})
            conf[i][lab] = conf[i].get(lab, 0) + 1
    print(f"  {'class':<22}{'GT boxes':>9}{'engine id':>11}{'dets>=' + format(score_min, 'g'):>12}"
          f"{'all dets':>10}")
    for k, c in enumerate(CLASS_NAMES):
        note = "   <- no ground truth here: AP is 0 by definition" if gt_count[c] == 0 else ""
        print(f"  {c:<22}{gt_count[c]:>9}{k:>11}{ids.get(k, 0):>12}{all_ids.get(k, 0):>10}{note}")
    extra = {i: n for i, n in ids.items() if not 0 <= i < len(CLASS_NAMES)}
    if extra:
        print(f"  WARNING: engine ids outside 0..{len(CLASS_NAMES) - 1}: {extra}")
    print("\nWhat each engine class id actually sits on (nearest ground-truth box within "
          f"{max_dist:g} m):")
    suggestion = [None] * len(CLASS_NAMES)
    for i in sorted(conf):
        if not 0 <= i < len(CLASS_NAMES):
            continue
        tot = sum(conf[i].values())
        top = sorted(conf[i].items(), key=lambda t: -t[1])[:3]
        txt = ", ".join(f"{n} {100 * v / tot:.0f}%" for n, v in top)
        print(f"  id {i} ({CLASS_NAMES[i]:<20}) {tot:>5} dets: {txt}")
        matched = {n: v for n, v in conf[i].items() if n != "(no GT near)"}
        if tot >= 20 and matched:
            best = max(matched, key=matched.get)
            if matched[best] / sum(matched.values()) >= 0.5:
                suggestion[i] = best
    diffs = [(i, CLASS_NAMES[i], n) for i, n in enumerate(suggestion) if n and n != CLASS_NAMES[i]]
    if diffs:
        print("  NOTE: these ids sit mostly on a different class than their name: "
              + ", ".join(f"id {i} ({a}) -> {b}" for i, a, b in diffs)
              + "\n        (rerun with --id-map auto to relabel by this evidence)")
    return [suggestion[i] or CLASS_NAMES[i] for i in range(len(CLASS_NAMES))]


def diagnose_conventions(preds, gts, score_min=0.3, max_dist=2.0):
    """Compare the two yaw conventions (and the w/l order) on cars matched to ground truth.
    Returns the yaw mode with the smaller median error."""
    err = {"det3d": [], "direct": []}
    pw, pl, gw, gl, swapped_better = [], [], [], [], 0
    for tok, boxes in preds.items():
        garr, gnames = gts.get(tok, (np.zeros((0, 7)), []))
        gt = garr[[n == "car" for n in gnames]] if len(garr) else garr
        if len(gt) == 0:
            continue
        for b in boxes:
            if int(b[7]) != 0 or b[8] < score_min:
                continue
            d = np.hypot(gt[:, 0] - b[0], gt[:, 1] - b[1])
            j = int(np.argmin(d))
            if d[j] > max_dist:
                continue
            for mode in err:
                err[mode].append(fold_pi(convert_yaw(float(b[6]), mode) - gt[j, 6]))
            pw.append(b[3]); pl.append(b[4]); gw.append(gt[j, 3]); gl.append(gt[j, 4])
            direct = abs(b[3] - gt[j, 3]) + abs(b[4] - gt[j, 4])
            swap = abs(b[4] - gt[j, 3]) + abs(b[3] - gt[j, 4])
            swapped_better += int(swap < direct)
    n = len(err["det3d"])
    print(f"\nConvention check on {n} car detections matched to ground truth (score >= {score_min}):")
    if n < 5:
        print("  too few matches to decide; using 'det3d'. Check the BEV plots by eye.")
        return "det3d"
    med = {m: float(np.median(v)) for m, v in err.items()}
    for m in err:
        print(f"  yaw convention '{m}': median error {math.degrees(med[m]):6.1f} deg")
    print(f"  box size (median): pred w={np.median(pw):.2f} l={np.median(pl):.2f}   "
          f"GT w={np.median(gw):.2f} l={np.median(gl):.2f}   "
          f"(w/l swapped fits better for {swapped_better}/{n})")
    best = min(med, key=med.get)
    if med[best] > math.radians(30):
        print("  WARNING: both conventions leave a large yaw error; box decoding needs a look.")
    if swapped_better > n / 2:
        print("  WARNING: predicted w and l look swapped relative to nuScenes (w, l order).")
    print(f"  -> using yaw convention '{best}'")
    return best


# ================================================================ evaluation
def run_nusc_eval(nusc, result_path, eval_set, out_dir):
    from nuscenes.eval.detection.config import config_factory
    try:
        from nuscenes.eval.detection.evaluate import DetectionEval as Evaluator
    except ImportError:   # older devkit name
        from nuscenes.eval.detection.evaluate import NuScenesEval as Evaluator
    cfg = config_factory("detection_cvpr_2019")
    ev = Evaluator(nusc, config=cfg, result_path=result_path, eval_set=eval_set,
                   output_dir=out_dir, verbose=False)
    ev.main(plot_examples=0, render_curves=False)
    with open(os.path.join(out_dir, "metrics_summary.json")) as f:
        return json.load(f)


def summarize_metrics(m):
    """Pull mAP, mean TP errors and per-class AP out of metrics_summary.json."""
    per_class = {}
    for c, d in m["mean_dist_aps"].items():     # {class: float} in current devkits
        per_class[c] = float(np.mean(list(d.values()))) if isinstance(d, dict) else float(d)
    tp = m.get("tp_errors", {})
    return {"mAP": float(m["mean_ap"]), "mATE": tp.get("trans_err"), "mASE": tp.get("scale_err"),
            "mAOE": tp.get("orient_err"), "per_class_AP": per_class}


# ================================================================ plots
def save_bev(path, sample_token, gt_boxes, pred_boxes, yaw_mode):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    fig, ax = plt.subplots(figsize=(7, 7))
    for g in gt_boxes:   # (x, y, z, w, l, h, yaw, name)
        ax.add_patch(Polygon(bev_corners(g[0], g[1], g[3], g[4], g[6]), closed=True,
                             fill=False, ec="#191919", lw=1.0))
    for b in pred_boxes:
        if b[8] < 0.3:
            continue
        ax.add_patch(Polygon(bev_corners(b[0], b[1], b[3], b[4], convert_yaw(float(b[6]), yaw_mode)),
                             closed=True, fill=False, ec="#f47230", lw=1.4))
    ax.add_patch(Rectangle((PC_RANGE[0], PC_RANGE[1]), PC_RANGE[3] - PC_RANGE[0],
                           PC_RANGE[4] - PC_RANGE[1], fill=False, ec="#999999", ls=":"))
    ax.plot([0], [0], "^", color="#191919")
    ax.set_xlim(-60, 60); ax.set_ylim(-60, 60); ax.set_aspect("equal")
    ax.set_title(f"{sample_token[:8]}  black = ground truth, orange = CenterPoint (score > 0.3)")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ================================================================ main
def select_samples(nusc, split, max_samples):
    from nuscenes.utils.splits import create_splits_scenes
    names = set(create_splits_scenes()[split])
    samples = [s for s in nusc.sample
               if nusc.get("scene", s["scene_token"])["name"] in names]
    samples.sort(key=lambda s: (s["scene_token"], s["timestamp"]))
    if max_samples:
        samples = samples[:max_samples]
    return samples


def infer_all(engine, nusc, dataroot, samples, nsweeps, intensity, ego_comp, remove_close, crop,
              lag_scale=1.0):
    """Run the engine on every sample. Returns {sample_token: (D, 9) boxes in the lidar frame}."""
    preds, ms, over_cap, n_bad, bad_examples = {}, [], 0, 0, []
    t0 = time.time()
    for i, s in enumerate(samples):
        ref_sd = nusc.get("sample_data", s["data"]["LIDAR_TOP"])
        pts, lags, n_raw = build_input(nusc, dataroot, ref_sd, nsweeps, intensity, ego_comp,
                                       remove_close, crop, lag_scale)
        over_cap += int(len(pts) > MAX_INFER_POINTS)
        t = time.perf_counter()
        boxes = engine.infer(pts)
        ms.append((time.perf_counter() - t) * 1000.0)
        if len(boxes):   # the devkit asserts size > 0, so NaN / zero-size boxes would abort the eval
            ok = np.isfinite(boxes).all(axis=1) & (boxes[:, 3:6] > 0).all(axis=1)
            if not ok.all():
                if len(bad_examples) < 3:
                    bad_examples.extend(boxes[~ok][:3].tolist())
                n_bad += int((~ok).sum())
                boxes = boxes[ok]
        preds[s["token"]] = boxes
        if (i + 1) % 20 == 0 or i + 1 == len(samples):
            print(f"  {i + 1}/{len(samples)} samples, {len(pts)} pts "
                  f"({len(lags)} sweeps), {np.mean(ms):.1f} ms/sample, {time.time() - t0:.0f} s")
    if n_bad:
        print(f"  WARNING: dropped {n_bad} engine boxes with NaN/inf or non-positive size; examples "
              f"(x,y,z,w,l,h,yaw,id,score): {bad_examples[:3]}")
    if over_cap:
        print(f"  WARNING: {over_cap} samples exceeded {MAX_INFER_POINTS} points; the engine "
              f"kept the first {MAX_INFER_POINTS} (newest sweeps first)")
    return preds, float(np.mean(ms)) if ms else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--split", default="mini_val", help="mini_val, val, ... (also the eval set)")
    ap.add_argument("--lib", default=DEFAULT_LIB)
    ap.add_argument("--plan", default=DEFAULT_PLAN)
    ap.add_argument("--out", default="nusc_verify")
    ap.add_argument("--nsweeps", type=int, nargs="+", default=[10])
    ap.add_argument("--intensity", nargs="+", choices=["div255", "raw"], default=["raw"])
    ap.add_argument("--ego-comp", nargs="+", choices=["on", "off"], default=["on", "off"],
                    help="move earlier sweeps into the keyframe frame (training setup) or not "
                         "(what the live pipeline does)")
    ap.add_argument("--lag-scale", type=float, nargs="+", default=[1.0],
                    help="multiply the time-lag feature (1 = seconds as trained, 0 = all lags zero); "
                         "a probe for time-lag handling")
    ap.add_argument("--remove-close", type=float, default=1.0,
                    help="drop points within this many metres of the sensor in x and y (0 = off)")
    ap.add_argument("--no-crop", action="store_true",
                    help="do not crop points to the model range before inference")
    ap.add_argument("--id-map", choices=["identity", "auto"], default="identity",
                    help="auto: relabel engine class ids by the ground-truth class they sit on")
    ap.add_argument("--yaw-mode", choices=["auto", "det3d", "direct"], default="auto")
    ap.add_argument("--max-samples", type=int, default=0, help="smoke test: first N samples only")
    ap.add_argument("--dump-bev", type=int, default=3, help="BEV plots per configuration")
    ap.add_argument("--no-eval", action="store_true", help="write results JSON only")
    args = ap.parse_args()

    from nuscenes import NuScenes
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    samples = select_samples(nusc, args.split, args.max_samples)
    if not samples:
        raise SystemExit(f"No samples for split {args.split!r} in {args.version}")
    print(f"{len(samples)} samples in {args.split}")
    if args.max_samples:
        print("NOTE: --max-samples set, so the devkit eval will complain about missing samples; "
              "use --no-eval for smoke tests.")

    engine = CenterPointEngine(args.lib, args.plan)
    base = os.path.join(args.out, args.split)
    os.makedirs(base, exist_ok=True)

    gts = None
    summary = []
    import atexit
    atexit.register(lambda: engine.close() if hasattr(engine, "close") else None)
    for nsw, inten, ego, lagk in itertools.product(args.nsweeps, args.intensity, args.ego_comp,
                                                    args.lag_scale):
        tag = f"{args.split}_s{nsw}_{inten}_ego{ego}" + (f"_lag{lagk:g}" if lagk != 1.0 else "")
        run_dir = os.path.join(args.out, tag)
        os.makedirs(run_dir, exist_ok=True)
        print(f"\n=== {tag} ===")
        preds, ms = infer_all(engine, nusc, args.dataroot, samples, nsw, inten, ego == "on",
                              args.remove_close, not args.no_crop, lagk)

        if gts is None:
            gts = {s["token"]: gt_lidar(nusc, nusc.get("sample_data", s["data"]["LIDAR_TOP"]))
                   for s in samples}
        suggested = diagnose_classes(preds, gts)
        names = suggested if args.id_map == "auto" else CLASS_NAMES
        if args.id_map == "auto":
            print("  using relabelled ids: " + ", ".join(f"{i}->{n}" for i, n in enumerate(names)))
        yaw_mode = args.yaw_mode if args.yaw_mode != "auto" else diagnose_conventions(preds, gts)

        results = {}
        for s in samples:
            ref_sd = nusc.get("sample_data", s["data"]["LIDAR_TOP"])
            results[s["token"]] = boxes_to_results(preds[s["token"]], s["token"],
                                                   lidar_to_global(nusc, ref_sd),
                                                   lidar_to_global_quat(nusc, ref_sd), yaw_mode, names)
        result_path = os.path.join(run_dir, "results_nusc.json")
        with open(result_path, "w") as f:
            json.dump({"meta": {"use_camera": False, "use_lidar": True, "use_radar": False,
                                "use_map": False, "use_external": False},
                       "results": results}, f)
        n_det = sum(len(v) for v in results.values())
        print(f"  wrote {result_path} ({n_det} boxes, yaw convention '{yaw_mode}')")

        for i, s in enumerate(samples[:args.dump_bev]):
            ref_sd = nusc.get("sample_data", s["data"]["LIDAR_TOP"])
            _, gt_boxes, _ = nusc.get_sample_data(ref_sd["token"])
            gt = [[*b.center, *b.wlh, b.orientation.yaw_pitch_roll[0], b.name] for b in gt_boxes]
            save_bev(os.path.join(run_dir, f"bev_{i:03d}.png"), s["token"], gt,
                     preds[s["token"]], yaw_mode)

        row = {"tag": tag, "nsweeps": nsw, "intensity": inten, "ego_comp": ego,
               "yaw_mode": yaw_mode, "ms_per_sample": round(ms, 1), "n_boxes": n_det}
        if not args.no_eval:
            try:
                m = summarize_metrics(run_nusc_eval(nusc, result_path, args.split, run_dir))
            except Exception as e:   # keep the rest of the grid running
                print(f"  EVAL FAILED for {tag}: {type(e).__name__}: {e}")
                m = None
            if m:
                row.update(m)
                print(f"  mAP {m['mAP']:.4f}   mATE {m['mATE']:.3f}  mASE {m['mASE']:.3f}  "
                      f"mAOE {m['mAOE']:.3f}")
                print("  per-class AP: " + ", ".join(f"{c} {v:.3f}" for c, v in m["per_class_AP"].items()))
        summary.append(row)

    with open(os.path.join(base, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== summary (compare the best mAP with the README / paper number for these weights) ===")
    print(f"{'config':<34}{'mAP':>8}{'mATE':>8}{'mASE':>8}{'mAOE':>8}{'ms/sample':>11}")
    for r in summary:
        if "mAP" in r:
            print(f"{r['tag']:<34}{r['mAP']:>8.4f}{r['mATE']:>8.3f}{r['mASE']:>8.3f}"
                  f"{r['mAOE']:>8.3f}{r['ms_per_sample']:>11.1f}")
        else:
            print(f"{r['tag']:<34}{'(no eval)':>8}")
    print(f"\nSummary written to {os.path.join(base, 'summary.json')}")
    if hasattr(engine, "close"):
        engine.close()


if __name__ == "__main__":
    main()
