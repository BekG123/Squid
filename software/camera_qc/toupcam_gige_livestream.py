"""Live view for a ToupTek GigE/Ethernet camera via the toupcam SDK directly.

The Squid config/driver won't find GigE cameras (it never calls GigeEnable), so this
opens the camera straight through the SDK, sets RAW mono, streams in pull mode, and
shows a pyqtgraph window with per-frame auto-contrast.

Usage: python tools/toupcam_gige_livestream.py [esize_index] [bits 8|16] [exposure_ms|auto]
  esize_index : resolution index (0=full, 1/2=binned). default 1 (responsive over 1GbE)
  bits        : 8 or 16 RAW. default 8 (smaller frames -> higher fps on a 1 Gbps link)
  exposure    : milliseconds, or 'auto' (default) for auto-exposure
"""
import ctypes, sys, threading, time
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

import control.toupcam as tc

pg.setConfigOptions(imageAxisOrder="row-major")
Toupcam = tc.Toupcam

ESIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 1
BITS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
EXPO = sys.argv[3] if len(sys.argv) > 3 else "auto"


def main():
    try:
        Toupcam.GigeEnable(None, None)
    except Exception as e:
        print("GigeEnable:", repr(e))
    devs = []
    for _ in range(6):
        devs = Toupcam.EnumV2()
        if devs:
            break
        time.sleep(1.0)
    if not devs:
        print("No ToupTek camera found."); return 1
    d = devs[0]
    print(f"Opening {d.model.name} ({d.displayname})  id={d.id}")
    h = Toupcam.Open(d.id)
    if h is None:
        print("Open failed."); return 1

    px = 1 if BITS == 8 else 2
    state = {"img": None, "n": 0, "t0": time.time()}
    lock = threading.Lock()

    try:
        h.put_Option(tc.TOUPCAM_OPTION_RAW, 1)                     # raw mono, no debayer/ISP
        h.put_Option(tc.TOUPCAM_OPTION_BITDEPTH, 0 if BITS == 8 else 1)
        h.put_eSize(ESIZE)
        w, ht = h.get_Size()
        buf = ctypes.create_string_buffer(w * ht * px)   # c_char array: accepted as the c_char_p pImageData arg
        if EXPO == "auto":
            h.put_AutoExpoEnable(1)
        else:
            h.put_AutoExpoEnable(0)
            h.put_ExpoTime(int(float(EXPO) * 1000))                # SDK wants microseconds
        mb = w * ht * px / 1e6
        print(f"resolution {w}x{ht}  RAW{BITS}  exposure={EXPO}  frame={mb:.1f} MB "
              f"(~{112/mb:.1f} fps ceiling on a 1 Gbps link)")

        dt = np.uint8 if px == 1 else np.uint16

        def cb(nEvent, ctx):
            if nEvent == tc.TOUPCAM_EVENT_IMAGE:
                try:
                    h.PullImageV2(buf, BITS, None)
                except tc.HRESULTException as ex:
                    print("pull err 0x%x" % ex.hr); return
                arr = np.frombuffer(buf, dtype=dt).reshape(ht, w)
                with lock:
                    state["img"] = arr; state["n"] += 1
            elif nEvent in (tc.TOUPCAM_EVENT_ERROR, tc.TOUPCAM_EVENT_DISCONNECTED):
                print(f"camera event 0x{nEvent:x} (error/disconnect)")

        h.StartPullModeWithCallback(cb, None)
        run_gui(d.model.name, state, lock, BITS)
    finally:
        try:
            h.Stop()
        except Exception:
            pass
        h.Close()
    print(f"Stopped after {state['n']} frames.")
    return 0


def run_gui(name, state, lock, bits):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    win = pg.ImageView()
    win.setWindowTitle(f"{name} [GigE] - LIVE (close window to stop)")
    win.resize(1000, 750)
    win.show()

    def update():
        with lock:
            img = state["img"]; n = state["n"]
        if img is not None:
            win.setImage(img, autoRange=False, autoLevels=False, autoHistogramRange=False)
            lo, hi = np.percentile(img[::4, ::4], (1, 99))         # subsample for speed
            if hi > lo:
                win.setLevels(lo, hi)
            el = time.time() - state["t0"]
            win.setWindowTitle(f"{name} [GigE] - LIVE  |  {n/el if el else 0:4.1f} fps  |  frame {n}  RAW{bits}")

    timer = QtCore.QTimer(); timer.timeout.connect(update); timer.start(50)

    def key(ev):
        if ev.key() == QtCore.Qt.Key_Q:
            app.quit()
    win.keyPressEvent = key
    app.exec_() if hasattr(app, "exec_") else app.exec()


if __name__ == "__main__":
    sys.exit(main())
