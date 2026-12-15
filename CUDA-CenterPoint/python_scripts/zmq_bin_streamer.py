import argparse
import glob
import os
import signal
import sys
import time

import numpy as np
import zmq

DEFAULT_SINGLE_BIN = (
    "/root/kevin_workspace/Lidar_AI_Solution/CUDA-CenterPoint/data/test/"
    "291e7331922541cea98122b607d24831.bin"
)
DEFAULT_BIN_DIR = (
    "/root/kevin_workspace/Lidar_AI_Solution/CUDA-CenterPoint/data/test"
)


def resolve_bin_files(path: str) -> list[str]:
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        return sorted(glob.glob(os.path.join(path, "*.bin")))
    return []


def load_pts4_from_bin(bin_path: str) -> np.ndarray:
    """Load a .bin file (4 or 5 float32 columns) as a contiguous (N, 4) float32 array."""
    raw = np.fromfile(bin_path, dtype=np.float32)
    if raw.size % 5 == 0 and raw.size % 4 != 0:
        pts4 = raw.reshape(-1, 5)[:, :4]
    elif raw.size % 4 == 0:
        pts4 = raw.reshape(-1, 4)
    else:
        raise ValueError(f"Unaligned float32 data in {bin_path}: {raw.size} floats")
    return np.ascontiguousarray(pts4, dtype=np.float32)


def interruptible_sleep(seconds: float, is_running) -> None:
    """Sleep in small slices so Ctrl+C / SIGTERM is handled promptly."""
    if seconds <= 0:
        return
    deadline = time.monotonic() + seconds
    while is_running():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(0.02, remaining))


def send_with_stop(sock: zmq.Socket, payload: bytes, is_running) -> bool:
    """Send payload without blocking indefinitely if ZMQ HWM is reached."""
    while is_running():
        try:
            sock.send(payload, flags=zmq.NOBLOCK)
            return True
        except zmq.Again:
            time.sleep(0.005)
    return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream .bin point clouds as raw float32 bytes over ZMQ to plot_centerpoint.py"
    )
    parser.add_argument(
        "bin_path",
        nargs="?",
        default=DEFAULT_SINGLE_BIN,
        help="Path to a single .bin file or a directory of .bin files",
    )
    parser.add_argument(
        "--endpoint",
        default="tcp://127.0.0.1:5555",
        help="ZMQ endpoint (default: tcp://127.0.0.1:5555)",
    )
    parser.add_argument(
        "--connect",
        action="store_true",
        help="Connect ZMQ PUSH socket instead of binding",
    )
    parser.add_argument(
        "--points-per-packet",
        type=int,
        default=32 * 12,
        help="Points per raw float32 ZMQ packet (default: 384 -> 6144 bytes)",
    )
    parser.add_argument(
        "--packet-delay-ms",
        type=float,
        default=0.5,
        help="Sleep between packets in ms to pace streaming (default: 0.5)",
    )
    parser.add_argument(
        "--sweep-delay-ms",
        type=float,
        default=50.0,
        help="Pause between files/sweeps in ms (default: 50.0)",
    )
    parser.add_argument(
        "--no-loop",
        action="store_true",
        help="Send once through the file list and exit instead of looping",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    bin_files = resolve_bin_files(args.bin_path)
    if not bin_files and os.path.isdir(DEFAULT_BIN_DIR):
        bin_files = resolve_bin_files(DEFAULT_BIN_DIR)

    if not bin_files:
        print(f"No .bin files found at: {args.bin_path}")
        return 1

    stop_requested = False

    def _handle_sig(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    def is_running() -> bool:
        return not stop_requested

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    ctx = zmq.Context()
    sock = ctx.socket(zmq.PUSH)
    sock.setsockopt(zmq.SNDHWM, 100)
    sock.setsockopt(zmq.LINGER, 0)

    if args.connect:
        sock.connect(args.endpoint)
        mode_str = "connect"
    else:
        sock.bind(args.endpoint)
        mode_str = "bind"

    print(
        f"ZMQ PUSH ({mode_str}) on {args.endpoint} | files={len(bin_files)} | "
        f"pts/pkt={args.points_per_packet} (Ctrl+C to stop)"
    )

    try:
        while is_running():
            for bin_path in bin_files:
                if not is_running():
                    break

                pts4 = load_pts4_from_bin(bin_path)
                n_pts = pts4.shape[0]
                if n_pts == 0:
                    continue

                n_packets = 0
                for start in range(0, n_pts, args.points_per_packet):
                    if not is_running():
                        break
                    chunk = np.ascontiguousarray(
                        pts4[start : start + args.points_per_packet], dtype=np.float32
                    )
                    if not send_with_stop(sock, chunk.tobytes(), is_running):
                        break
                    n_packets += 1
                    if args.packet_delay_ms > 0:
                        interruptible_sleep(args.packet_delay_ms / 1000.0, is_running)

                if is_running():
                    print(
                        f"Streamed {os.path.basename(bin_path)}: "
                        f"{n_pts} pts in {n_packets} packets"
                    )
                if args.sweep_delay_ms > 0 and is_running():
                    interruptible_sleep(args.sweep_delay_ms / 1000.0, is_running)

            if args.no_loop:
                break
    except KeyboardInterrupt:
        pass
    finally:
        try:
            sock.close(linger=0)
        except Exception:
            pass
        try:
            ctx.term()
        except Exception:
            pass

    return 0


if __name__ == "__main__":
    sys.exit(main())
