"""Discover and describe connected ToupTek cameras, including GigE/Ethernet units.

GigE cameras are NOT USB-hotplug, so Toupcam.GigeEnable() must be called before
EnumV2() will find them. Prints model, decoded capability flags, resolutions,
pixel size, and (by opening each) serial / firmware / production date / temperature.
"""
import sys, time

import control.toupcam as tc

Toupcam = tc.Toupcam

FLAGS = {n: getattr(tc, n) for n in dir(tc) if n.startswith("TOUPCAM_FLAG_")}


def decode_flags(flag):
    return [n.replace("TOUPCAM_FLAG_", "") for n, v in FLAGS.items() if flag & v]


def main():
    # enable GigE discovery (None callback = no online/offline notifications)
    try:
        Toupcam.GigeEnable(None, None)
        print("GigeEnable OK (GigE discovery enabled)")
    except Exception as e:
        print(f"GigeEnable failed (continuing, USB still works): {e!r}")

    devs = []
    for attempt in range(6):
        devs = Toupcam.EnumV2()
        if devs:
            break
        time.sleep(1.0)  # give GigE discovery time to respond on the network
    print(f"\n=== {len(devs)} ToupTek camera(s) found ===\n")

    for i, d in enumerate(devs):
        m = d.model
        flags = decode_flags(m.flag)
        gige = [f for f in flags if "GIGE" in f]
        print(f"[{i}] displayname : {d.displayname}")
        print(f"    id          : {d.id}")
        print(f"    model       : {m.name}")
        print(f"    interface   : {', '.join(gige) if gige else 'USB / non-GigE'}")
        print(f"    pixel size  : {m.xpixsz} x {m.ypixsz} um")
        print(f"    max speed lv: {m.maxspeed}   preview res: {m.preview}   still res: {m.still}   max fan: {m.maxfanspeed}")
        try:
            res = [f"{r.width}x{r.height}" for r in m.res]
            print(f"    resolutions : {', '.join(res)}")
        except Exception as e:
            print(f"    resolutions : (unreadable: {e!r})")
        print(f"    flags       : {', '.join(flags)}")

        # open the camera to read identity / status
        try:
            h = Toupcam.Open(d.id)
        except Exception as e:
            print(f"    (open failed: {e!r})\n"); continue
        if h is None:
            print("    (open returned None)\n"); continue
        try:
            def rd(fn, label):
                try:
                    print(f"    {label:11s} : {fn()}")
                except Exception as e:
                    print(f"    {label:11s} : (err {e!r})")
            rd(h.SerialNumber, "serial")
            rd(h.FwVersion, "firmware")
            rd(h.HwVersion, "hardware")
            rd(h.Revision, "revision")
            rd(h.ProductionDate, "prod date")
            try:
                w, ht = h.get_Size()
                print(f"    cur size    : {w}x{ht}")
            except Exception as e:
                print(f"    cur size    : (err {e!r})")
            try:
                print(f"    temperature : {h.get_Temperature()/10.0:.1f} C")
            except Exception as e:
                print(f"    temperature : (err {e!r})")
        finally:
            h.Close()
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
