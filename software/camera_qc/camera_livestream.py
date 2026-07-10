"""Live view from whichever camera the active Squid config selects, using pyqtgraph.

Camera-agnostic: reads the active machine config, builds the matching camera via the
factory, and self-labels the window with the resolved camera model. Runs in CONTINUOUS
(free-run) mode. Close the window (or press q) to stop.

Contrast: auto (per-frame 1-99 percentile) by default. Pass level_min and level_max to
lock fixed display levels instead, so on-screen brightness reflects true DN (e.g. a
covered lens renders dark). Full scale for the Libra 25 MONO16 output is ~16380.

Usage: python tools/camera_livestream.py [exposure_ms] [binning] [level_min level_max]
"""
import sys
import time

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

import squid.config
import squid.camera.utils
from squid.abc import CameraAcquisitionMode

pg.setConfigOptions(imageAxisOrder="row-major")

EXPOSURE_MS = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
BINNING = int(sys.argv[2]) if len(sys.argv) > 2 else 2
# Fixed display levels if both given; otherwise None => per-frame auto-contrast.
FIXED_LEVELS = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else None


def main():
    cfg = squid.config.get_camera_config().model_copy(update={"default_binning": (BINNING, BINNING)})
    cam = squid.camera.utils.get_camera(cfg, False)

    # Self-label from the resolved config so the title matches the connected camera.
    model = getattr(cfg.camera_model, "value", cfg.camera_model)
    name = f"{model}" if model else str(getattr(cfg.camera_type, "value", cfg.camera_type))

    state = {"frame": None, "count": 0, "t0": time.time()}

    def on_frame(f):
        state["frame"] = f.frame
        state["count"] += 1

    cam.add_frame_callback(on_frame)
    cam.set_exposure_time(EXPOSURE_MS)
    cam.set_acquisition_mode(CameraAcquisitionMode.CONTINUOUS)
    cam.start_streaming()

    try:
        run_gui(cam, name, state)
    finally:
        # close() (not just stop_streaming) uninits the SDK and joins the camera's
        # temperature thread. Skipping it leaves those alive at interpreter/Qt teardown
        # and segfaults on exit (exit 139). Run it no matter how the GUI loop ends.
        cam.close()

    print(f"Stopped after {state['count']} frames.")
    return 0


def run_gui(cam, name, state):
    mode = f"fixed {FIXED_LEVELS[0]:.0f}-{FIXED_LEVELS[1]:.0f}" if FIXED_LEVELS else "auto-contrast"
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    win = pg.ImageView()
    win.setWindowTitle(f"{name} - LIVE [{mode}] (close window to stop)")
    win.resize(900, 900)
    win.show()

    def update():
        img = state["frame"]
        if img is not None:
            win.setImage(img, autoRange=False, autoLevels=False, autoHistogramRange=False)
            if FIXED_LEVELS is not None:
                win.setLevels(*FIXED_LEVELS)  # true brightness: dark stays dark
            else:
                lo, hi = np.percentile(img, (1, 99))  # per-frame auto-stretch
                if hi > lo:
                    win.setLevels(lo, hi)
            elapsed = time.time() - state["t0"]
            fps = state["count"] / elapsed if elapsed > 0 else 0
            win.setWindowTitle(f"{name} - LIVE [{mode}]  |  {fps:4.1f} fps  |  frame {state['count']}")

    timer = QtCore.QTimer()
    timer.timeout.connect(update)
    timer.start(33)  # ~30 Hz display refresh

    # quit on 'q'
    def key(ev):
        if ev.key() == QtCore.Qt.Key_Q:
            app.quit()
    win.keyPressEvent = key

    app.exec_() if hasattr(app, "exec_") else app.exec()


if __name__ == "__main__":
    sys.exit(main())
