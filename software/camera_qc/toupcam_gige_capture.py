"""Dark-QC capture for a ToupTek GigE camera (e.g. IUC26000KMA-10G), producing the
SAME output format as the Libra25 QC so `qc_libra_plots.py` runs on it unchanged.

Self-contained: talks to the ToupTek SDK directly (GigeEnable + pull-mode RAW MONO16),
so it does NOT need the Squid config/factory or any Tucsen code. The camera is
uncooled, so this is a single-temperature exposure sweep (tag it with the nominal
ambient via --temp-c).

Dependencies: control/toupcam.py + toupcam.dll (both ship with the Squid repo), numpy,
tifffile. Run from .../Squid/software with PYTHONPATH=. so the DLL loads.

Output: <out-root>/<run>/  mean_T{t}_E{e}ms.tif + std_T{t}_E{e}ms.tif + README.txt
Then:  python camera_qc/qc_libra_plots.py --dir <that run> --temp all --rate-thr 8

Usage:
  python camera_qc/toupcam_gige_capture.py [--exposures ...] [--nframes 20]
         [--esize 0] [--bits 16] [--dpc-off] [--temp-c 25] [--out-root DIR]
"""
import argparse, ctypes, os, sys, threading, time
import numpy as np
import tifffile

import control.toupcam as tc

Toupcam = tc.Toupcam
OPT_DEFECT = 0x40          # TOUPCAM_OPTION_DEFECT_PIXEL: 0=off 1=on (default 1)
OPT_DYNDEFECT = 0x56       # TOUPCAM_OPTION_DYNAMIC_DEFECT


def tlabel(t):
    return f"{int(round(t)):+d}".replace("+", "p").replace("-", "m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exposures", default="500,1000,1500,2000,2500,3000")
    ap.add_argument("--nframes", type=int, default=20)
    ap.add_argument("--esize", type=int, default=0, help="resolution index (0=full 6208x4168, 1, 2=binned)")
    ap.add_argument("--bits", type=int, default=16, choices=[8, 16])
    ap.add_argument("--dpc-off", action="store_true", help="disable ToupTek Defect Pixel Correction (raw hot pixels)")
    ap.add_argument("--temp-c", type=float, default=25.0, help="nominal ambient temp for the file tag/label (no TEC)")
    ap.add_argument("--out-root", default=os.path.join("camera_qc", "toupcam_gige_results"))
    args = ap.parse_args()
    exposures = [float(x) for x in args.exposures.split(",")]
    px = 1 if args.bits == 8 else 2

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
    d = devs[0]; h = Toupcam.Open(d.id)
    if h is None:
        print("Open failed."); return 1

    stamp = time.strftime("%Y%m%d-%H%M%S")
    dpc_txt = "DPC-off" if args.dpc_off else "DPC-on"
    out = os.path.join(args.out_root, f"{dpc_txt}_esize{args.esize}_{stamp}")
    os.makedirs(out, exist_ok=True)
    tl = tlabel(args.temp_c)

    state = {"acc": None, "sq": None, "n": 0, "mode": "idle"}
    done = threading.Event()
    lock = threading.Lock()

    try:
        h.put_Option(tc.TOUPCAM_OPTION_RAW, 1)
        h.put_Option(tc.TOUPCAM_OPTION_BITDEPTH, 0 if args.bits == 8 else 1)
        # defect-pixel correction: the ToupTek equivalent of the Libra DPCLEVEL toggle
        h.put_Option(OPT_DEFECT, 0 if args.dpc_off else 1)
        if args.dpc_off:
            try:
                h.put_Option(OPT_DYNDEFECT, 0)
            except Exception:
                pass
        h.put_eSize(args.esize)
        w, ht = h.get_Size()
        h.put_AutoExpoEnable(0)
        buf = ctypes.create_string_buffer(w * ht * px)
        dt = np.uint8 if px == 1 else np.uint16
        print(f"{d.model.name}  {w}x{ht}  RAW{args.bits}  {dpc_txt}  {w*ht*px/1e6:.1f} MB/frame")

        with open(os.path.join(out, "README.txt"), "w") as fh:
            fh.write(f"camera: ToupTek {d.model.name}\n"
                     f"binning: {w}x{ht} (esize {args.esize})\n"
                     f"pixel format: MONO{args.bits} (RAW)\n"
                     f"DPC (Defect Pixel Correction): {'DISABLED' if args.dpc_off else 'ON (default)'}\n"
                     f"nominal temperature: {args.temp_c} C (uncooled, no TEC sensor)\n"
                     f"exposures_ms: {exposures}\nn_frames: {args.nframes}\nstamp: {stamp}\n")

        def cb(nEvent, ctx):
            if nEvent != tc.TOUPCAM_EVENT_IMAGE:
                return
            try:
                h.PullImageV2(buf, args.bits, None)
            except tc.HRESULTException:
                return
            with lock:
                if state["mode"] != "collect":
                    return
                x = np.frombuffer(buf, dtype=dt).reshape(ht, w).astype(np.float64)
                if state["acc"] is None:
                    state["acc"] = np.zeros_like(x); state["sq"] = np.zeros_like(x)
                state["acc"] += x; state["sq"] += x * x; state["n"] += 1
                if state["n"] >= args.nframes:
                    state["mode"] = "idle"; done.set()

        h.StartPullModeWithCallback(cb, None)

        for e in exposures:
            h.put_ExpoTime(int(e * 1000))                 # SDK wants microseconds
            with lock:
                state["acc"] = state["sq"] = None; state["n"] = 0; state["mode"] = "idle"
            time.sleep(max(0.3, 3 * e / 1000.0))          # flush in-flight frames at the old exposure
            done.clear()
            with lock:
                state["mode"] = "collect"
            if not done.wait(timeout=args.nframes * (e / 1000.0 + 0.5) + 30):
                print(f"  E={e:.0f}ms TIMEOUT (got {state['n']}/{args.nframes})")
            with lock:
                n = state["n"]; acc = state["acc"]; sq = state["sq"]
            if not n:
                print(f"  E={e:.0f}ms no frames, skipping"); continue
            mean = acc / n
            std = np.sqrt(np.maximum(sq / n - mean * mean, 0.0))
            tifffile.imwrite(os.path.join(out, f"mean_T{tl}_E{int(e)}ms.tif"), mean.astype(np.float32))
            tifffile.imwrite(os.path.join(out, f"std_T{tl}_E{int(e)}ms.tif"), std.astype(np.float32))
            med = float(np.median(mean))
            print(f"  E={e:6.0f}ms  {n} frames  floor={med:.1f} DN  max={mean.max():.0f}  n(>med+10)={int((mean-med>10).sum())}")
    finally:
        try:
            h.Stop()
        except Exception:
            pass
        h.Close()
    print("\nDONE:", out)
    print(f"Now analyze:  python camera_qc/qc_libra_plots.py --dir \"{out}\" --temp all --rate-thr 8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
