"""Measure the sensor offset (bias pedestal) of whichever camera the active config selects.

The offset is the DN a pixel reads with zero light at the shortest exposure (so
dark-current integration is negligible and only the readout-chain pedestal remains).
Cover the sensor / cap the port before running — this must be a DARK frame.

Captures N frames in CONTINUOUS mode, builds a per-pixel temporal-mean master dark,
and reports the pedestal (spatial median) plus spread. Saves the master dark as a TIFF.

Usage: python tools/measure_offset.py [n_frames] [binning] [exposure_ms]
  n_frames   default 100
  binning    default 2   (Libra SENSITIVE); 1 = RESOLUTION
  exposure   default = camera minimum
"""
import os
import sys
import time

import numpy as np
import tifffile

import squid.config
import squid.camera.utils
from squid.abc import CameraAcquisitionMode

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
BINNING = int(sys.argv[2]) if len(sys.argv) > 2 else 2
EXPOSURE_MS = float(sys.argv[3]) if len(sys.argv) > 3 else None

OUT_DIR = os.path.join("tools", "offset_results")


def main():
    cfg = squid.config.get_camera_config().model_copy(update={"default_binning": (BINNING, BINNING)})
    cam = squid.camera.utils.get_camera(cfg, False)
    model = getattr(cfg.camera_model, "value", cfg.camera_model)

    try:
        emin, emax = cam.get_exposure_limits()
        exposure = EXPOSURE_MS if EXPOSURE_MS is not None else emin
        cam.set_exposure_time(exposure)
        cam.set_acquisition_mode(CameraAcquisitionMode.CONTINUOUS)
        cam.start_streaming()

        try:
            temp = cam.get_temperature()
        except Exception:
            temp = float("nan")

        print(f"camera={model}  binning={cam.get_binning()}  resolution={cam.get_resolution()}")
        print(f"exposure={exposure:.4f} ms (limits {emin:.4f}..{emax:.1f})  sensor temp={temp:.1f} C")
        print(f"Capturing {N} dark frames...  (make sure the sensor is covered!)")

        frames = []
        t0 = time.time()
        # discard the first couple frames (settling), then collect N distinct frames
        cam.read_camera_frame()
        cam.read_camera_frame()
        while len(frames) < N:
            f = cam.read_camera_frame()
            if f is None:
                print("  frame timeout, retrying...")
                continue
            frames.append(f.frame.astype(np.float64))
            if len(frames) % 20 == 0:
                print(f"  {len(frames)}/{N}")
        dt = time.time() - t0

        stack = np.stack(frames, axis=0)              # (N, H, W)
        master = stack.mean(axis=0)                    # per-pixel temporal mean = master dark

        offset_med = float(np.median(master))
        full_scale = float(stack.max())
        print("\n===== OFFSET (bias pedestal) =====")
        print(f"  frames used         : {len(frames)}  ({len(frames)/dt:.1f} fps)")
        print(f"  MASTER DARK (temporal mean per pixel):")
        print(f"    spatial median    : {offset_med:.2f} DN   <-- OFFSET")
        print(f"    spatial mean      : {master.mean():.2f} DN")
        print(f"    spatial std (DSNU): {master.std():.2f} DN")
        print(f"    p1 / p99          : {np.percentile(master,1):.1f} / {np.percentile(master,99):.1f} DN")
        print(f"    min / max         : {master.min():.1f} / {master.max():.1f} DN")
        print(f"  per-frame temporal std (read+shot, median px): {np.median(stack.std(axis=0)):.2f} DN")
        print(f"  frame-mean drift    : {stack.mean(axis=(1,2)).min():.2f} .. {stack.mean(axis=(1,2)).max():.2f} DN")
        print(f"  observed max DN in any frame (approx full scale): {full_scale:.0f}")
        print(f"  offset as fraction of 16-bit full scale (65535): {100*offset_med/65535:.2f} %")

        os.makedirs(OUT_DIR, exist_ok=True)
        tag = f"{str(model).replace('/','_')}_bin{BINNING}_{exposure:.3f}ms"
        outp = os.path.join(OUT_DIR, f"master_dark_{tag}.tif")
        tifffile.imwrite(outp, master.astype(np.float32))
        print(f"\n  saved master dark: {outp}")
    finally:
        cam.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
