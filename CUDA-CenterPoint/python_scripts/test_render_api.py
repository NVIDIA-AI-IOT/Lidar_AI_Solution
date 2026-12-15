import ctypes
import glob
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication, QMainWindow
import pyqtgraph.opengl as gl

DEFAULT_LIB_PATH = (
    "/root/kevin_workspace/Lidar_AI_Solution/CUDA-CenterPoint/build/libcenterpoint_api.so"
)
DEFAULT_PLAN_PATH = (
    #"/root/kevin_workspace/Lidar_AI_Solution/CUDA-CenterPoint/model/rpn_centerhead_sim.plan"
    "/root/kevin_workspace/Lidar_AI_Solution/CUDA-CenterPoint/model/rpn_centerhead_sim_large.plan.8503"
)
DEFAULT_BIN_DIR = (
    "/root/kevin_workspace/Lidar_AI_Solution/CUDA-CenterPoint/data/test"
)
DEFAULT_SINGLE_BIN = (
    "/root/kevin_workspace/Lidar_AI_Solution/CUDA-CenterPoint/data/test/"
    "291e7331922541cea98122b607d24831.bin"
)

MAX_DET_NUM = 1000
BOX_STRIDE = 9          # [x, y, z, w, l, h, rt, id, score]
MAX_INFER_POINTS = 300000


class CenterPointEngine:
    """ctypes wrapper around libcenterpoint_api.so."""

    def __init__(self, lib_path: str, plan_path: str):
        self.lib = ctypes.CDLL(lib_path)

        self.lib.init_engine.argtypes = [ctypes.c_char_p]
        self.lib.init_engine.restype = None

        self.lib.run_inference.argtypes = [
            ctypes.POINTER(ctypes.c_float),  # (M, 5) float32 point cloud
            ctypes.c_int,                    # Num points
            ctypes.POINTER(ctypes.c_float),  # Output boxes array
        ]
        self.lib.run_inference.restype = ctypes.c_int

        self.has_destroy = hasattr(self.lib, "destroy_engine")
        if self.has_destroy:
            self.lib.destroy_engine.argtypes = []
            self.lib.destroy_engine.restype = None

        print(f"Initializing CenterPoint Engine from {plan_path}...")
        self.lib.init_engine(plan_path.encode("utf-8"))

        self.out_boxes = np.zeros(MAX_DET_NUM * BOX_STRIDE, dtype=np.float32)
        self._out_ptr = self.out_boxes.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._closed = False

    def infer(self, points_5d: np.ndarray) -> np.ndarray:
        """Run inference on a contiguous (M, 5) float32 array and return (D, 9) boxes."""
        if points_5d.ndim != 2 or points_5d.shape[1] != 5 or points_5d.shape[0] == 0:
            return np.empty((0, BOX_STRIDE), dtype=np.float32)

        pts_contig = np.ascontiguousarray(points_5d[:MAX_INFER_POINTS], dtype=np.float32)
        num_points = int(pts_contig.shape[0])

        in_ptr = pts_contig.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        num_detected = int(self.lib.run_inference(in_ptr, num_points, self._out_ptr))
        num_detected = max(0, min(num_detected, MAX_DET_NUM))

        if num_detected == 0:
            return np.empty((0, BOX_STRIDE), dtype=np.float32)

        return self.out_boxes[: num_detected * BOX_STRIDE].reshape(-1, BOX_STRIDE).copy()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self.has_destroy:
                self.lib.destroy_engine()


class LiveBinInferencePlotter(QMainWindow):
    def __init__(
        self,
        bin_files: list[str],
        lib_path: str = DEFAULT_LIB_PATH,
        plan_path: str = DEFAULT_PLAN_PATH,
        newest_n_points: int = 70000,
        max_sweeps: int = 4,
        sweep_dt_sec: float = 0.05,
        score_thresh: float = 0.6,
        interval_ms: int = 200,
        loop_playback: bool = True,
    ):
        super().__init__()

        self.engine = CenterPointEngine(lib_path=lib_path, plan_path=plan_path)

        self.bin_files = bin_files
        self.bin_idx = 0
        self.loop_playback = loop_playback
        self.max_sweeps = max_sweeps
        self.sweep_dt_sec = sweep_dt_sec
        self.score_thresh = score_thresh

        self.frame = 0
        self.total_latency = 0.0
        self.num_infs = 0

        # Multi-sweep history: list of (timestamp_sec, (K, 4) float32)
        self.sweep_history: list[tuple[float, np.ndarray]] = []
        self._sim_time = 0.0

        self.lut = plt.get_cmap("turbo")(np.linspace(0, 1, 256), bytes=False)
        self.lut[:, 3] = 0.9

        self.setWindowTitle("CenterPoint Live .bin Inference & Plotter")
        self.setGeometry(100, 100, 1280, 720)

        self.view = gl.GLViewWidget()
        self.view.setCameraPosition(distance=45, elevation=25, azimuth=-135)
        self.setCentralWidget(self.view)

        grid = gl.GLGridItem()
        grid.setSize(x=120, y=120, z=1)
        grid.setSpacing(x=10, y=10, z=10)
        grid.translate(0, 0, -2.0)
        self.view.addItem(grid)

        # Newest-N single-sweep visualization buffer
        self.newest_n_points = newest_n_points
        self.ptr = 0
        self.is_full = False
        self.pos_buffer = np.zeros((self.newest_n_points, 3), dtype=np.float32)
        self.color_buffer = np.zeros((self.newest_n_points, 4), dtype=np.float32)

        self.scatter = gl.GLScatterPlotItem(size=3, pxMode=True)
        self.scatter.setGLOptions("translucent")
        self.view.addItem(self.scatter)

        self.boxes_mesh = gl.GLMeshItem(
            vertexes=np.empty((0, 3)),
            faces=np.empty((0, 3)),
            drawEdges=True,
            edgeColor=(0, 1, 0, 1),
            drawFaces=False,
        )
        self.boxes_mesh.setGLOptions("translucent")
        self.view.addItem(self.boxes_mesh)

        self.score_labels: list[gl.GLTextItem] = []

        self.timer = QTimer()
        self.timer.timeout.connect(self.step_frame)
        self.timer.start(interval_ms)

        # Warm up once on the first sweep so steady-state timing is clean
        self.step_frame()

    def _load_next_sweep_5d_or_4d(self) -> tuple[str, np.ndarray, float | None] | None:
        if not self.bin_files:
            return None
        if self.bin_idx >= len(self.bin_files):
            if not self.loop_playback:
                return None
            self.bin_idx = 0

        path = self.bin_files[self.bin_idx]
        self.bin_idx += 1

        raw = np.fromfile(path, dtype=np.float32)
        if raw.size % 5 == 0:
            arr5 = raw.reshape(-1, 5)
            # If column 4 already has non-zero relative timestamps, preserve them
            has_lags = bool(np.any(arr5[:, 4] != 0.0))
            return path, np.ascontiguousarray(arr5, dtype=np.float32), (0.0 if has_lags else None)
        if raw.size % 4 == 0:
            arr4 = raw.reshape(-1, 4)
            return path, np.ascontiguousarray(arr4, dtype=np.float32), None

        print(f"Skipping unaligned .bin file: {path} ({raw.size} floats)")
        return path, np.empty((0, 5), dtype=np.float32), None

    def _push_sweep_and_build_infer_5d(self, data: np.ndarray, mode_flag: float | None) -> np.ndarray:
        if data.size == 0:
            return np.empty((0, 5), dtype=np.float32)

        if data.shape[1] == 5 and mode_flag == 0.0:
            # File already provides [x, y, z, intensity, time_lag]
            pts5 = np.ascontiguousarray(data, dtype=np.float32)
            if pts5.shape[0] > MAX_INFER_POINTS:
                pts5 = pts5[-MAX_INFER_POINTS:]
            return pts5

        pts4 = np.ascontiguousarray(data[:, :4], dtype=np.float32)
        self._sim_time += self.sweep_dt_sec
        t_now = self._sim_time
        self.sweep_history.append((t_now, pts4))
        if len(self.sweep_history) > self.max_sweeps:
            self.sweep_history.pop(0)

        t_ref = self.sweep_history[-1][0]
        chunks = []
        for t_sweep, s_pts4 in self.sweep_history:
            lag = float(max(0.0, t_ref - t_sweep))
            s_pts5 = np.empty((s_pts4.shape[0], 5), dtype=np.float32)
            s_pts5[:, :4] = s_pts4
            s_pts5[:, 4] = lag
            chunks.append(s_pts5)

        merged = np.vstack(chunks)
        if merged.shape[0] > MAX_INFER_POINTS:
            merged = merged[-MAX_INFER_POINTS:]
        return np.ascontiguousarray(merged, dtype=np.float32)

    def add_new_points(self, incoming_pts4: np.ndarray) -> None:
        """Keep only the newest N points in the single-sweep visualization buffer."""
        num_new = len(incoming_pts4)
        if num_new == 0:
            return

        if num_new > self.newest_n_points:
            incoming_pts4 = incoming_pts4[-self.newest_n_points :]
            num_new = self.newest_n_points

        new_positions = incoming_pts4[:, :3]
        new_intensities = incoming_pts4[:, 3]

        max_i = float(np.max(new_intensities)) if new_intensities.size > 0 else 1.0
        scaled_i = new_intensities / 255.0 if max_i > 1.5 else new_intensities
        lut_indices = np.clip(scaled_i * 255.0, 0, 255).astype(np.int32)
        new_colors = self.lut[lut_indices]

        end_idx = self.ptr + num_new
        if end_idx <= self.newest_n_points:
            self.pos_buffer[self.ptr : end_idx] = new_positions
            self.color_buffer[self.ptr : end_idx] = new_colors
            self.ptr = end_idx
        else:
            overflow = end_idx - self.newest_n_points
            self.pos_buffer[self.ptr :] = new_positions[:-overflow]
            self.color_buffer[self.ptr :] = new_colors[:-overflow]
            self.pos_buffer[:overflow] = new_positions[-overflow:]
            self.color_buffer[:overflow] = new_colors[-overflow:]
            self.ptr = overflow
            self.is_full = True

        if self.ptr == self.newest_n_points:
            self.ptr = 0
            self.is_full = True

    def _generate_box_mesh(self, boxes: np.ndarray):
        """Convert [N, 9] detections into vertices, faces, and colors for pyqtgraph."""
        if len(boxes) == 0:
            return (
                np.empty((0, 3)),
                np.empty((0, 3), dtype=np.uint),
                np.empty((0, 4), dtype=np.float32),
            )

        all_verts = []
        all_faces = []
        all_colors = []

        for i, box in enumerate(boxes):
            x, y, z, w, l, h, yaw = box[0:7]
            dx, dy, dz = l / 2.0, w / 2.0, h / 2.0

            local_corners = np.array(
                [
                    [dx, dy, -dz],
                    [dx, -dy, -dz],
                    [-dx, -dy, -dz],
                    [-dx, dy, -dz],
                    [dx, dy, dz],
                    [dx, -dy, dz],
                    [-dx, -dy, dz],
                    [-dx, dy, dz],
                ],
                dtype=np.float32,
            )

            cos_y, sin_y = np.cos(yaw), np.sin(yaw)
            rot_z = np.array(
                [
                    [cos_y, -sin_y, 0.0],
                    [sin_y, cos_y, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )

            world_corners = local_corners @ rot_z.T + np.array([x, y, z], dtype=np.float32)
            all_verts.append(world_corners)

            offset = i * 8
            faces = (
                np.array(
                    [
                        [0, 1, 2], [0, 2, 3],
                        [4, 5, 6], [4, 6, 7],
                        [0, 1, 5], [0, 5, 4],
                        [2, 3, 7], [2, 7, 6],
                        [1, 2, 6], [1, 6, 5],
                        [3, 0, 4], [3, 4, 7],
                    ],
                    dtype=np.uint,
                )
                + offset
            )
            all_faces.append(faces)

            obj_id = int(box[7])
            if obj_id == 1:
                all_colors.append((0.0, 1.0, 0.0, 1.0))
            elif obj_id == 0:
                all_colors.append((1.0, 0.0, 0.0, 1.0))
            else:
                all_colors.append((0.0, 0.0, 1.0, 1.0))

        return (
            np.vstack(all_verts),
            np.vstack(all_faces),
            np.array(all_colors, dtype=np.float32),
        )

    def step_frame(self) -> None:
        loaded = self._load_next_sweep_5d_or_4d()
        if loaded is None:
            self.timer.stop()
            return

        path, data, mode_flag = loaded
        if data.size == 0:
            return

        # 1. Update newest-N single-sweep plot buffer
        self.add_new_points(data[:, :4])
        active_count = self.newest_n_points if self.is_full else self.ptr
        if active_count > 0:
            self.scatter.setData(
                pos=self.pos_buffer[:active_count],
                color=self.color_buffer[:active_count],
            )

        # 2. Build (M, 5) multi-sweep input and run CenterPoint inference
        infer_pts5 = self._push_sweep_and_build_infer_5d(data, mode_flag)
        t0 = time.perf_counter()
        boxes = self.engine.infer(infer_pts5)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        self.num_infs += 1
        self.total_latency += latency_ms
        self.frame += 1

        valid_boxes = boxes[boxes[:, 8] > self.score_thresh] if len(boxes) > 0 else boxes
        print(
            f"Frame {self.frame} ({os.path.basename(path)}): infer_pts={len(infer_pts5)}, "
            f"total_dets={len(boxes)}, >{self.score_thresh}={len(valid_boxes)}, "
            f"latency={latency_ms:.2f} ms (avg={self.total_latency / self.num_infs:.2f} ms)"
        )

        # 3. Update 3D box mesh & floating confidence labels
        verts, faces, colors = self._generate_box_mesh(valid_boxes)
        self.boxes_mesh.setMeshData(vertexes=verts, faces=faces, colors=colors)

        num_valid = len(valid_boxes)
        for i in range(num_valid):
            box = valid_boxes[i]
            x, y, z, h, score = box[0], box[1], box[2], box[5], box[8]
            pos = (float(x), float(y), float(z + (h / 2.0) + 0.3))
            text_str = f"{score:.2f}"

            if i < len(self.score_labels):
                self.score_labels[i].setData(pos=pos, text=text_str)
                self.score_labels[i].setVisible(True)
            else:
                new_label = gl.GLTextItem(pos=pos, text=text_str)
                self.view.addItem(new_label)
                self.score_labels.append(new_label)

        for i in range(num_valid, len(self.score_labels)):
            self.score_labels[i].setVisible(False)

    def closeEvent(self, event) -> None:
        self.timer.stop()
        self.engine.close()
        event.accept()


def resolve_bin_files(target_path: str) -> list[str]:
    if os.path.isfile(target_path):
        return [target_path]
    if os.path.isdir(target_path):
        return sorted(glob.glob(os.path.join(target_path, "*.bin")))
    return []


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_BIN_DIR
    bins = resolve_bin_files(target)
    if not bins and os.path.exists(DEFAULT_SINGLE_BIN):
        bins = [DEFAULT_SINGLE_BIN]

    if not bins:
        print(f"No .bin files found at: {target}")
        sys.exit(1)

    app = QApplication(sys.argv)
    window = LiveBinInferencePlotter(bin_files=bins, newest_n_points=70000, interval_ms=250)
    window.show()
    sys.exit(app.exec())
