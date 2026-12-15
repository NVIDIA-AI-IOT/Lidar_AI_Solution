import time
import ctypes
import numpy as np

LIB_PATH = "/root/kevin_workspace/Lidar_AI_Solution/CUDA-CenterPoint/build/libcenterpoint_api.so"
PLAN_PATH = "/root/kevin_workspace/Lidar_AI_Solution/CUDA-CenterPoint/model/rpn_centerhead_sim.plan"
BIN_PATH = "/root/kevin_workspace/Lidar_AI_Solution/CUDA-CenterPoint/data/test/291e7331922541cea98122b607d24831.bin"

MAX_DET_NUM = 1000  # Matches MAX_DET_NUM in common.h[cite: 9]

lib = ctypes.CDLL(LIB_PATH)
lib.init_engine.argtypes = [ctypes.c_char_p]
lib.init_engine.restype = None

lib.run_inference.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_float),
]
lib.run_inference.restype = ctypes.c_int

lib.init_engine(PLAN_PATH.encode("utf-8"))

# nuScenes .bin files have 5 float32 values per point[cite: 3, 9]
pts = np.ascontiguousarray(np.fromfile(BIN_PATH, dtype=np.float32).reshape(-1, 5))
out_boxes = np.zeros(MAX_DET_NUM * 9, dtype=np.float32)

in_ptr = pts.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
out_ptr = out_boxes.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

# Run once as a warm-up, then measure a few calls
_ = lib.run_inference(in_ptr, pts.shape[0], out_ptr)

for i in range(5):
    t0 = time.perf_counter()
    n_det = lib.run_inference(in_ptr, pts.shape[0], out_ptr)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    boxes = out_boxes[: n_det * 9].reshape(-1, 9)
    above_thresh = boxes[boxes[:, 8] > 0.3] if n_det > 0 else np.empty((0, 9), dtype=np.float32)
    print(f"Iter {i + 1}: total={n_det} boxes, >0.3={len(above_thresh)} boxes, time={dt_ms:.2f} ms")

if n_det > 0:
    print("First 5 boxes [x, y, z, w, l, h, rt, id, score]:")
    print(boxes[:5])
