"""Shared wire protocol + per-frame logging for the LiDAR streaming/benchmark scripts.

No Qt / CUDA / velodyne dependencies, so this one file can be copied to every machine
(sender, local GTX-1080 box, remote A100 box).

Wire format: one ZMQ multipart message per full LiDAR sweep
    part 0: struct "<Qd"  -> (frame_id: uint64, stamp: float64 seconds)
    part 1: float32 (N, 4) bytes [x, y, z, intensity]
An end-of-stream message uses frame_id == EOS_FRAME_ID and an empty payload.
"""
import json
import os
import queue
import struct
import threading
import time
from collections import namedtuple

import numpy as np
import zmq

HEADER = struct.Struct("<Qd")
EOS_FRAME_ID = 0xFFFFFFFFFFFFFFFF

# t_recv: wall-clock time (time.time()) when this process received the sweep.
Sweep = namedtuple("Sweep", ["frame_id", "stamp", "t_recv", "points"])


class SweepReceiver(threading.Thread):
    """Pulls sweeps from a ZMQ PUSH socket and puts them on `out_queue` (in order).

    `out_queue` should be bounded. When it is full this thread blocks, the ZMQ receive
    buffer fills, TCP backpressure reaches the sender and the sender blocks. So no
    sweep is ever dropped, no matter how slow inference is. Puts `None` on the queue
    when the sender signals end-of-stream.
    """

    def __init__(self, endpoint, out_queue, rcvhwm=50):
        super().__init__(daemon=True)
        self.endpoint = endpoint
        self.out_queue = out_queue
        self.rcvhwm = rcvhwm
        self.running = True

    def _put(self, item):
        while self.running:
            try:
                self.out_queue.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def run(self):
        ctx = zmq.Context()
        sock = ctx.socket(zmq.PULL)
        sock.setsockopt(zmq.RCVHWM, self.rcvhwm)
        sock.connect(self.endpoint)
        try:
            while self.running:
                if not sock.poll(timeout=50):
                    continue
                parts = sock.recv_multipart()
                if len(parts) != 2 or len(parts[0]) != HEADER.size:
                    print(f"[rx] malformed message ({len(parts)} parts), skipped")
                    continue
                frame_id, stamp = HEADER.unpack(parts[0])
                if frame_id == EOS_FRAME_ID:
                    self._put(None)
                    continue
                raw = np.frombuffer(parts[1], dtype=np.float32)
                if raw.size % 4 != 0:
                    print(f"[rx] frame {frame_id}: payload not a multiple of 4 floats, skipped")
                    continue
                self._put(Sweep(frame_id, stamp, time.time(), raw.reshape(-1, 4)))
        finally:
            sock.close(linger=0)
            ctx.term()

    def stop(self):
        self.running = False
        self.join()


class DetectionLogger:
    """JSON-lines log: one 'meta' line, one 'frame' line per sweep, one 'end' line.

    Boxes are the raw model output rows [x, y, z, w, l, h, yaw, class_id, score],
    *before* any display score threshold, so thresholds can be swept offline.
    Also warns if frame_ids are not strictly consecutive (lost / out-of-order sweeps).
    """

    def __init__(self, path, meta):
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        self.path = path
        self.f = open(path, "w", buffering=1)
        self.frames = 0
        self.gaps = 0
        self._expected = 0
        self._write({"type": "meta", "created": time.time(), **meta})

    def _write(self, obj):
        self.f.write(json.dumps(obj, separators=(",", ":")) + "\n")

    def log_frame(self, frame_id, stamp, t_recv, latency_ms, n_points, boxes, **extra):
        if frame_id != self._expected:
            self.gaps += 1
            print(f"[log] WARNING: expected frame {self._expected}, got {frame_id}")
        self._expected = frame_id + 1
        self.frames += 1
        self._write({
            "type": "frame",
            "frame_id": int(frame_id),
            "stamp": float(stamp),
            "t_recv": float(t_recv),
            "t_done": time.time(),
            "latency_ms": round(float(latency_ms), 3),
            "n_points": int(n_points),
            "boxes": np.round(np.asarray(boxes, dtype=np.float64), 4).tolist(),
            **extra,
        })

    def close(self):
        if not self.f.closed:
            self._write({"type": "end", "frames": self.frames, "gaps": self.gaps})
            self.f.close()
