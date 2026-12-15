import argparse
import ctypes
import queue
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pyqtgraph.opengl as gl
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QApplication, QMainWindow, QToolBar

from stream_protocol import DetectionLogger, SweepReceiver

DEFAULT_LIB_PATH = (
    "/root/kevin_workspace/Lidar_AI_Solution/CUDA-CenterPoint/build/libcenterpoint_api.so"
)
DEFAULT_PLAN_PATH = (
    "/root/kevin_workspace/Lidar_AI_Solution/CUDA-CenterPoint/model/rpn_centerhead_sim.plan"
)

MAX_DET_NUM = 1000
BOX_STRIDE = 9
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

        # Format: [x, y, z, w, l, h, rt, id, score] (9 floats per box)
        self.out_boxes = np.zeros(MAX_DET_NUM * BOX_STRIDE, dtype=np.float32)
        self._out_ptr = self.out_boxes.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._closed = False

    def infer(self, points_5d: np.ndarray) -> np.ndarray:
        """Pass a contiguous (M, 5) float32 array to C++ and return (D, 9) boxes."""
        if points_5d.ndim != 2 or points_5d.shape[1] != 5 or points_5d.shape[0] == 0:
            return np.empty((0, BOX_STRIDE), dtype=np.float32)

        pts_contig = np.ascontiguousarray(points_5d[:MAX_INFER_POINTS], dtype=np.float32)
        num_points = int(pts_contig.shape[0])

        in_ptr = pts_contig.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        num_detected = int(self.lib.run_inference(in_ptr, num_points, self._out_ptr))
        num_detected = max(0, min(num_detected, MAX_DET_NUM))

        if num_detected == 0:
            return np.empty((0, BOX_STRIDE), dtype=np.float32)

        #return self.out_boxes[: num_detected * BOX_STRIDE].reshape(-1, BOX_STRIDE).copy()
        boxes = self.out_boxes[: num_detected * BOX_STRIDE].reshape(-1, BOX_STRIDE).copy()
        # The engine pads its output with all-zero rows (score 0, size 0): drop them.
        valid = np.isfinite(boxes).all(axis=1) & (boxes[:, 8] > 0) & (boxes[:, 3:6] > 0).all(axis=1)
        return boxes[valid]

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self.has_destroy:
                self.lib.destroy_engine()


class LivePointCloudPlotter(QMainWindow):
    def __init__(
        self,
        zmq_endpoint: str,
        log_path: str,
        lib_path: str = DEFAULT_LIB_PATH,
        plan_path: str = DEFAULT_PLAN_PATH,
        newest_n_points: int = 70000,
        max_sweeps: int = 4,
        score_thresh: float = 0.3,
        start_paused: bool = False,
        max_frames_per_tick: int = 8,
    ):
        super().__init__()

        # Engine is created and used on the GUI thread only (CUDA context stays on one thread).
        self.engine = CenterPointEngine(lib_path=lib_path, plan_path=plan_path)

        self.total_latency = 0.0
        self.num_infs = 0
        self.score_thresh = score_thresh          # display only; the log keeps all boxes
        self.max_frames_per_tick = max_frames_per_tick
        self.paused = bool(start_paused)
        self._step_once = False
        self._printed_lags = False

        self.lut = plt.get_cmap("turbo")(np.linspace(0, 1, 256), bytes=False)
        self.lut[:, 3] = 0.9

        self.setWindowTitle("CenterPoint Real-Time Inference")
        self.setGeometry(100, 100, 1280, 720)

        self._build_toolbar()

        self.view = gl.GLViewWidget()
        self.setCentralWidget(self.view)

        # Display ring buffer: newest N points
        self.newest_n_points = newest_n_points
        self.ptr = 0
        self.is_full = False
        self.pos_buffer = np.zeros((self.newest_n_points, 3), dtype=np.float32)
        self.color_buffer = np.zeros((self.newest_n_points, 4), dtype=np.float32)

        # Multi-sweep model input: the last `max_sweeps` sweeps, each point carrying
        # its time lag (seconds, from the sensor/pcap stamps) relative to the newest sweep.
        self.max_sweeps = max_sweeps
        self.sweep_history = []  # list[Sweep], oldest first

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

        self.score_labels = []

        self.logger = DetectionLogger(log_path, meta={
            "model": "centerpoint",
            "endpoint": zmq_endpoint,
            "max_sweeps": max_sweeps,
            "max_infer_points": MAX_INFER_POINTS,
            "lib": lib_path,
            "plan": plan_path,
        })
        print(f"Logging detections to {log_path}")

        # Bounded queue + blocking receiver => lossless (backpressure to the sender)
        self.sweep_queue = queue.Queue(maxsize=64)
        self.rx_thread = SweepReceiver(zmq_endpoint, self.sweep_queue)
        self.rx_thread.start()

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_plot)
        self.timer.start(16)

    # ---------- toolbar / pause ----------
    def _build_toolbar(self) -> None:
        toolbar = QToolBar("Playback Controls", self)
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        self.pause_action = QAction("Resume" if self.paused else "Pause", self)
        self.pause_action.setToolTip("Pause or resume processing (Space). Queued sweeps are kept, not dropped.")
        self.pause_action.triggered.connect(self.toggle_pause)
        toolbar.addAction(self.pause_action)

        self.step_action = QAction("Next Frame", self)
        self.step_action.setToolTip("Process exactly one queued sweep while paused (N)")
        self.step_action.triggered.connect(self.step_one_frame)
        toolbar.addAction(self.step_action)

    def toggle_pause(self) -> None:
        self.paused = not self.paused
        self.pause_action.setText("Resume" if self.paused else "Pause")
        print(f"Processing {'PAUSED' if self.paused else 'RUNNING'}")

    def step_one_frame(self) -> None:
        if not self.paused:
            self.paused = True
            self.pause_action.setText("Resume")
        self._step_once = True
        self.update_plot()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Space:
            self.toggle_pause()
        elif event.key() == Qt.Key.Key_N:
            self.step_one_frame()
        else:
            super().keyPressEvent(event)

    # ---------- multi-sweep model input ----------
    def _build_multi_sweep_5d(self):
        """Stack the sweep history into (M, 5) [x, y, z, intensity, time_lag] float32.

        time_lag = newest_sweep_stamp - this_sweep_stamp (>= 0, seconds), using the stamps
        carried in the stream. These are independent of arrival time / processing speed,
        so lags stay correct even when inference runs slower than real time.
        """
        if not self.sweep_history:
            return np.empty((0, 5), dtype=np.float32), []

        t_ref = self.sweep_history[-1].stamp
        chunks, lags = [], []
        for sw in self.sweep_history:
            lag = float(max(0.0, t_ref - sw.stamp))
            lags.append(lag)
            pts5 = np.empty((sw.points.shape[0], 5), dtype=np.float32)
            pts5[:, :4] = sw.points
            pts5[:, 3] *= 255
            pts5[:, 4] = lag
            chunks.append(pts5)

        merged = np.vstack(chunks)
        if merged.shape[0] > MAX_INFER_POINTS:
            merged = merged[-MAX_INFER_POINTS:]
        return np.ascontiguousarray(merged, dtype=np.float32), lags

    # ---------- display ring buffer ----------
    def add_new_points(self, incoming_data: np.ndarray) -> None:
        """Keep only the newest N points in the display buffer."""
        num_new = len(incoming_data)
        if num_new == 0:
            return

        if num_new > self.newest_n_points:
            incoming_data = incoming_data[-self.newest_n_points :]
            num_new = self.newest_n_points

        new_positions = incoming_data[:, :3]
        new_intensities = incoming_data[:, 3]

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
        """Convert [N, 9] boxes into vertices, faces, and colors for pyqtgraph."""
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
            yaw = -1*(yaw + np.pi/2)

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

    # ---------- per-frame processing ----------
    def _process_sweep(self, sweep):
        """Add sweep to history, infer on the multi-sweep input, log. Called for EVERY sweep."""
        self.sweep_history.append(sweep)
        if len(self.sweep_history) > self.max_sweeps:
            self.sweep_history.pop(0)
        self.add_new_points(sweep.points)

        infer_input, lags = self._build_multi_sweep_5d()

        if len(infer_input) == 0:
            boxes = np.empty((0, BOX_STRIDE), dtype=np.float32)
            latency = 0.0
        else:
            start = time.perf_counter()
            boxes = self.engine.infer(infer_input)
            latency = (time.perf_counter() - start) * 1000.0
            self.num_infs += 1
            self.total_latency += latency

        if len(lags) > 1 and not self._printed_lags:
            self._printed_lags = True
            print("Sanity check, time lags in seconds (oldest -> newest): "
                  + ", ".join(f"{l:.3f}" for l in lags))

        self.logger.log_frame(
            sweep.frame_id, sweep.stamp, sweep.t_recv, latency,
            n_points=len(infer_input), boxes=boxes,
            sweep_points=len(sweep.points),
            n_sweeps=len(self.sweep_history),
            sweep_frame_ids=[s.frame_id for s in self.sweep_history],
            time_lags=[round(l, 4) for l in lags],
        )
        avg = self.total_latency / self.num_infs if self.num_infs else 0.0
        print(
            f"Frame {sweep.frame_id} ({len(infer_input)} pts, {len(self.sweep_history)} sweeps): "
            f"{len(boxes)} raw dets, {latency:.2f} ms (avg {avg:.2f} ms, "
            f"queue {self.sweep_queue.qsize()})"
        )
        return boxes

    def _render(self, boxes: np.ndarray) -> None:
        active_count = self.newest_n_points if self.is_full else self.ptr
        if active_count > 0:
            self.scatter.setData(
                pos=self.pos_buffer[:active_count],
                color=self.color_buffer[:active_count],
            )

        valid_boxes = boxes[boxes[:, 8] > self.score_thresh] if len(boxes) > 0 else boxes
        verts, faces, colors = self._generate_box_mesh(valid_boxes)
        self.boxes_mesh.setMeshData(vertexes=verts, faces=faces, colors=colors)

        num_valid = len(valid_boxes)
        for i in range(num_valid):
            box = valid_boxes[i]
            x, y, z = box[0], box[1], box[2]
            h = box[5]
            pos = (float(x), float(y), float(z + (h / 2.0) + 0.3))
            text_str = f"{box[8]:.2f}"

            if i < len(self.score_labels):
                self.score_labels[i].setData(pos=pos, text=text_str)
                self.score_labels[i].setVisible(True)
            else:
                new_label = gl.GLTextItem(pos=pos, text=text_str)
                self.view.addItem(new_label)
                self.score_labels.append(new_label)

        for i in range(num_valid, len(self.score_labels)):
            self.score_labels[i].setVisible(False)

    def update_plot(self) -> None:
        if self.paused and not self._step_once:
            return
        budget = 1 if self._step_once else self.max_frames_per_tick
        self._step_once = False

        # Inference runs on every queued sweep, in order; display shows the last one.
        last_boxes = None
        for _ in range(budget):
            try:
                sweep = self.sweep_queue.get_nowait()
            except queue.Empty:
                break
            if sweep is None:
                self._on_stream_end()
                continue
            last_boxes = self._process_sweep(sweep)

        if last_boxes is not None:
            self._render(last_boxes)

    def _on_stream_end(self) -> None:
        avg = self.total_latency / self.num_infs if self.num_infs else 0.0
        print(f"End of stream: {self.logger.frames} frames logged, {self.logger.gaps} gaps, "
              f"avg latency {avg:.2f} ms. Log: {self.logger.path}")
        self.logger.close()

    def closeEvent(self, event) -> None:
        self.timer.stop()
        self.rx_thread.stop()
        self.logger.close()  # no-op if already closed
        self.engine.close()
        event.accept()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="tcp://192.168.1.133:5556")
    ap.add_argument("--lib", default=DEFAULT_LIB_PATH)
    ap.add_argument("--plan", default=DEFAULT_PLAN_PATH)
    ap.add_argument("--log", default=f'logs/centerpoint_{time.strftime("%Y%m%d_%H%M%S")}.jsonl')
    ap.add_argument("--max-sweeps", type=int, default=4)
    ap.add_argument("--score-thresh", type=float, default=0.3, help="display threshold only")
    ap.add_argument("--start-paused", action="store_true")
    args = ap.parse_args()

    app = QApplication(sys.argv)
    window = LivePointCloudPlotter(
        zmq_endpoint=args.endpoint,
        log_path=args.log,
        lib_path=args.lib,
        plan_path=args.plan,
        max_sweeps=args.max_sweeps,
        score_thresh=args.score_thresh,
        start_paused=args.start_paused,
    )
    window.show()
    sys.exit(app.exec())
