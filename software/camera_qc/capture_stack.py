"""Capture N frames at a fixed exposure and save them as a uint16 multipage TIFF stack.

Uses the active Squid config + camera factory (camera-agnostic). Runs CONTINUOUS mode.
Prints per-frame mean so dark-current / drift is visible. Output opens directly as a
stack in Napari (one layer, frame slider).

Usage: python tools/capture_stack.py [n_frames] [exposure_ms] [binning]
  n_frames   default 20
  exposure   default 1000 (ms)
  binning    default 2
"""
import os
import sys
import time

import numpy as np
import tifffile

import squid.config
import squid.camera.utils
from squid.abc import CameraAcquisitionMode

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
EXPOSURE_MS = float(sys.argv[2]) if len(sys.argv) > 2 else 1000.0
BINNING = int(sys.argv[3]) if len(sys.argv) > 3 else 2

OUT_DIR = os.path.join("tools", "offset_results")


def main():
    cfg = squid.config.get_camera_config().model_copy(update={"default_binning": (BINNING, BINNING)})
    cam = squid.camera.utils.get_camera(cfg, False)
    model = getattr(cfg.camera_model, "value", cfg.camera_model)

    try:
        cam.set_exposure_time(EXPOSURE_MS)
        cam.set_acquisition_mode(CameraAcquisitionMode.CONTINUOUS)
        cam.start_streaming()
        try:
            temp = cam.get_temperature()
        except Exception:
            temp = float("nan")

        print(f"camera={model}  binning={cam.get_binning()}  resolution={cam.get_resolution()}")
        print(f"exposure={EXPOSURE_MS:.1f} ms  temp={temp:.1f} C  capturing {N} frames...")

        frames = []
        cam.read_camera_frame()  # discard one settling frame
        while len(frames) < N:
            f = cam.read_camera_frame()
            if f is None:
                print("  frame timeout, retrying...")
                continue
            frames.append(f.frame)
            print(f"  frame {len(frames):2d}/{N}  mean={f.frame.mean():.2f} DN  max={f.frame.max()} DN")

        stack = np.stack(frames, axis=0).astype(np.uint16)  # (N, H, W)

        os.makedirs(OUT_DIR, exist_ok=True)
        tag = f"{str(model).replace('/','_')}_bin{BINNING}_{EXPOSURE_MS:.0f}ms_{N}f"
        outp = os.path.join(OUT_DIR, f"stack_{tag}.tif")
        tifffile.imwrite(outp, stack)  # multipage uint16
        print(f"\nsaved stack {stack.shape} dtype={stack.dtype} -> {outp}")
        print(f"stack mean={stack.mean():.2f} DN  per-frame-mean range="
              f"{stack.mean(axis=(1,2)).min():.2f}..{stack.mean(axis=(1,2)).max():.2f} DN")
        # print absolute path for the napari launch
        print("ABS_PATH=" + os.path.abspath(outp))
    finally:
        cam.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
