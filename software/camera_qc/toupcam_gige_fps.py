"""Headless throughput benchmark for the ToupTek GigE camera: pulls frames for N
seconds and reports the ACTUAL achieved fps per second (flushed), plus any
disconnect/error events. No GUI, so nothing but network + pull limits the rate.

Usage: python tools/toupcam_gige_fps.py [esize_index] [bits 8|16] [seconds]
"""
import ctypes, sys, time, threading
import control.toupcam as tc

Toupcam = tc.Toupcam
ESIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 1
BITS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
SECS = float(sys.argv[3]) if len(sys.argv) > 3 else 15.0
EXPO = sys.argv[4] if len(sys.argv) > 4 else "auto"   # ms, or 'auto'


def log(*a): print(*a, flush=True)


def main():
    try:
        Toupcam.GigeEnable(None, None)
    except Exception as e:
        log("GigeEnable:", repr(e))
    devs = []
    for _ in range(6):
        devs = Toupcam.EnumV2()
        if devs:
            break
        time.sleep(1.0)
    if not devs:
        log("no camera"); return 1
    d = devs[0]; h = Toupcam.Open(d.id)
    if h is None:
        log("open failed"); return 1

    px = 1 if BITS == 8 else 2
    st = {"n": 0, "bytes": 0, "disc": 0, "err": 0}
    lock = threading.Lock()
    try:
        h.put_Option(tc.TOUPCAM_OPTION_RAW, 1)
        h.put_Option(tc.TOUPCAM_OPTION_BITDEPTH, 0 if BITS == 8 else 1)
        h.put_eSize(ESIZE)
        w, ht = h.get_Size()
        buf = ctypes.create_string_buffer(w * ht * px)
        fsz = w * ht * px
        if EXPO == "auto":
            h.put_AutoExpoEnable(1); exp_txt = "auto"
        else:
            h.put_AutoExpoEnable(0); h.put_ExpoTime(int(float(EXPO) * 1000)); exp_txt = f"{EXPO} ms"
        log(f"{d.model.name}  {w}x{ht}  RAW{BITS}  exposure={exp_txt}  {fsz/1e6:.1f} MB/frame  "
            f"(bandwidth ceiling ~{112/(fsz/1e6):.1f} fps @1Gbps; 1/exposure ceiling if exposure-limited)")

        def cb(nEvent, ctx):
            if nEvent == tc.TOUPCAM_EVENT_IMAGE:
                try:
                    h.PullImageV2(buf, BITS, None)
                except tc.HRESULTException:
                    return
                with lock:
                    st["n"] += 1; st["bytes"] += fsz
            elif nEvent == tc.TOUPCAM_EVENT_DISCONNECTED:
                st["disc"] += 1; log("  !! DISCONNECT event")
            elif nEvent == tc.TOUPCAM_EVENT_ERROR:
                st["err"] += 1; log("  !! ERROR event")

        h.StartPullModeWithCallback(cb, None)
        t0 = time.time(); last = t0; lastn = 0
        while time.time() - t0 < SECS:
            time.sleep(1.0)
            now = time.time()
            with lock:
                n = st["n"]
            log(f"  t={now-t0:4.1f}s   +{n-lastn:3d} frames   inst={float(n-lastn)/(now-last):5.1f} fps")
            last = now; lastn = n
        with lock:
            n, by = st["n"], st["bytes"]
        el = time.time() - t0
        log(f"\nTOTAL: {n} frames in {el:.1f}s = {n/el:.1f} fps   "
            f"throughput {by/el/1e6:.0f} MB/s ({by/el*8/1e6:.0f} Mbit/s)   "
            f"disconnects={st['disc']} errors={st['err']}")
    finally:
        try:
            h.Stop()
        except Exception:
            pass
        h.Close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
