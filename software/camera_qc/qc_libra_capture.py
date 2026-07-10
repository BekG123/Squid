"""Libra25 dark QC capture: exposure x temperature 2-D sweep (ALL pixels).

Self-contained (main Squid worktree, where the Libra driver works). Mirrors the
prior Toupcam/Fusion campaign (temp_exposure_2d.py): for each temperature, sweep
exposure, capture an N-frame dark stack, and save the per-pixel temporal MEAN and
STD frames plus a stats CSV. Feeds all three QC plots:
  1) per-pixel DN vs exposure (regular vs hot)   2) mean vs std per temperature
  3) per-pixel temporal std vs exposure

Capture uses CONTINUOUS (free-run) mode — verified reliable on the Libra — rather
than software trigger; the resulting per-pixel mean/std are equivalent for a dark
characterization. Lens must be CAPPED (dark) for the whole run.

Resumable: skips a condition whose mean TIFF already exists. Incremental CSV.

Modes:
  --mode single   one temperature only (no cooling; tag by actual temp). Fast, for
                  tests 1 & 3 and validating the capture path.
  --mode 2d       probe -15C then sweep [-15..20] (or fallback [-10..25]). Long.

Usage:
  python tools/qc_libra_capture.py --mode single [--exposures 500,1000,1500,2000,2500,3000] [--nframes 20]
  python tools/qc_libra_capture.py --mode 2d
"""
import argparse, csv, os, sys, time
from ctypes import c_double, pointer
from datetime import datetime

import numpy as np
import tifffile

import squid.config
import squid.camera.utils
from squid.abc import CameraAcquisitionMode
from control.TUCam import TUCAM_Prop_SetValue, TUCAM_Prop_GetValue

RESULTS_ROOT = r"C:\Users\bekhr\CephlaIntern\cameras\Squid-hotpixel\software\hot_pixel_results\Libra25"

N_FRAMES = 20
DEFAULT_BINNING = 2               # SENSITIVE; 1 = RESOLUTION (unbinned, per-pixel)
TUIDP_DPCLEVEL = 0x10             # Defect Pixel Correction level (0 = off; default reads 1)
SETTLE_TOL = 0.4
POLL = 12
RESTORE_C = 20
COLD_PROBE_TIMEOUT = 600          # generous for initial cooldown to -15
WARM_TIMEOUT = 300


def log(*a):
    print(*a, flush=True)


def tlabel(t):
    return f"{int(round(t)):+d}".replace("+", "p").replace("-", "m")


def set_dpc(cam, level):
    """Set Defect Pixel Correction level on the raw handle; return the read-back value."""
    TUCAM_Prop_SetValue(cam._camera, TUIDP_DPCLEVEL, c_double(level), 0)
    v = c_double(-1)
    TUCAM_Prop_GetValue(cam._camera, TUIDP_DPCLEVEL, pointer(v), 0)
    return v.value


def build_camera(binning, dpc_off):
    cfg = squid.config.get_camera_config().model_copy(update={"default_binning": (binning, binning)})
    cam = squid.camera.utils.get_camera(cfg, False)
    v = c_double(-1); TUCAM_Prop_GetValue(cam._camera, TUIDP_DPCLEVEL, pointer(v), 0)
    # Always set DPC explicitly (0=off, 1=on) so a prior --dpc-off run can't leave it off.
    target = 0 if dpc_off else 1
    got = set_dpc(cam, target)
    log(f"DPCLEVEL: open={v.value} -> set {target}, read-back {got}  "
        f"{'(OFF)' if got == 0 else '(ON)'}")
    cam.set_acquisition_mode(CameraAcquisitionMode.CONTINUOUS)
    cam.start_streaming()
    return cam


def settle(cam, target, timeout):
    try:
        cam.set_temperature(target)
    except NotImplementedError:
        cur = cam.get_temperature()
        log(f"    set_temperature unsupported; current={cur:+.2f}C")
        return cur, "fixed-tec"
    t0 = time.time(); recent = []; at = 0
    while time.time() - t0 < timeout:
        cur = cam.get_temperature(); recent.append(cur); recent = recent[-5:]
        log(f"    set {target:+.0f}C  cur={cur:+.2f}C  ({time.time()-t0:.0f}s)")
        if abs(cur - target) <= SETTLE_TOL:
            at += 1
            if at >= 3:
                return cur, "settled"
        else:
            at = 0
        if (time.time() - t0) > 120 and len(recent) == 5 and (max(recent) - min(recent)) < 0.3 \
                and abs(cur - target) > SETTLE_TOL:
            return cur, "plateau"
        time.sleep(POLL)
    return cam.get_temperature(), "timeout"


def capture_mean_std(cam, exposure_ms, n_frames):
    """CONTINUOUS-mode dark stack -> (mean, std) float32 per pixel."""
    cam.set_exposure_time(exposure_ms)
    # flush frames still in flight at the previous exposure
    for _ in range(3):
        cam.read_camera_frame()
    acc = sq = None; got = 0; last_id = None; fails = 0
    while got < n_frames:
        f = cam.read_camera_frame()
        if f is None:
            fails += 1
            if fails >= 15:
                raise RuntimeError(f"too many timeouts at {exposure_ms} ms")
            continue
        if last_id is not None and f.frame_id == last_id:
            continue
        last_id = f.frame_id; fails = 0
        x = f.frame.astype(np.float64)
        if acc is None:
            acc = np.zeros(x.shape); sq = np.zeros(x.shape)
        acc += x; sq += x * x; got += 1
    mean = acc / got
    std = np.sqrt(np.maximum(sq / got - mean * mean, 0.0))
    return mean.astype(np.float32), std.astype(np.float32)


def stats_from_mean(m):
    fl = m.ravel(); med = float(np.median(fl)); sig = fl - med
    return {"mean": float(fl.mean()), "median": med,
            "p99": float(np.percentile(fl, 99)), "p99.9": float(np.percentile(fl, 99.9)),
            "p99.99": float(np.percentile(fl, 99.99)), "max": float(fl.max()),
            "n5": int((sig >= 5).sum()), "n10": int((sig >= 10).sum()), "n30": int((sig >= 30).sum())}


def write_csv(path, rows):
    rows = sorted(rows, key=lambda r: (r["actual_C"], r["exposure_ms"]))
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["target_C", "actual_C", "status", "exposure_ms", "mean", "median",
                    "p99", "p99.9", "p99.99", "max", "n5", "n10", "n30"])
        for r in rows:
            w.writerow([r["target_C"], round(r["actual_C"], 2), r["status"], r["exposure_ms"],
                        f"{r['mean']:.4f}", f"{r['median']:.3f}", f"{r['p99']:.2f}",
                        f"{r['p99.9']:.2f}", f"{r['p99.99']:.2f}", f"{r['max']:.0f}",
                        r["n5"], r["n10"], r["n30"]])


def do_temperature(cam, out, target, actual, status, exposures, nframes, rows, csv_path):
    tl = tlabel(actual)
    for e in exposures:
        fp = os.path.join(out, f"mean_T{tl}_E{int(e)}ms.tif")
        if os.path.exists(fp):
            log(f"    skip E={e:.0f}ms (exists)"); m = tifffile.imread(fp).astype(np.float64)
        else:
            m = None
            for attempt in (1, 2):
                try:
                    mean, std = capture_mean_std(cam, e, nframes)
                    tifffile.imwrite(fp, mean)
                    tifffile.imwrite(os.path.join(out, f"std_T{tl}_E{int(e)}ms.tif"), std)
                    m = mean.astype(np.float64); break
                except Exception as ex:
                    log(f"    E={e:.0f}ms attempt {attempt} failed: {ex!r}")
                    time.sleep(2)
            if m is None:
                log(f"    GIVING UP E={e:.0f}ms"); continue
        s = stats_from_mean(m)
        s.update({"target_C": target, "actual_C": round(actual, 2), "status": status, "exposure_ms": e})
        rows.append(s); write_csv(csv_path, rows)
        log(f"    T={actual:+.1f}C E={e:6.0f}ms: floor={s['median']:.2f} mean={s['mean']:.2f} "
            f"p99.99={s['p99.99']:.1f} max={s['max']:.0f} n>=10={s['n10']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["single", "2d"], default="single")
    ap.add_argument("--exposures", default="500,1000,1500,2000,2500,3000")
    ap.add_argument("--nframes", type=int, default=N_FRAMES)
    ap.add_argument("--binning", type=int, default=DEFAULT_BINNING, help="1=RESOLUTION(unbinned), 2=SENSITIVE")
    ap.add_argument("--dpc-off", action="store_true", help="disable Defect Pixel Correction (DPCLEVEL=0)")
    ap.add_argument("--out-root", default=RESULTS_ROOT, help="results root folder")
    ap.add_argument("--settle-temp", type=float, default=None, help="single mode: cool to this C and settle before capturing")
    args = ap.parse_args()
    exposures = [float(x) for x in args.exposures.split(",")]
    mode_name = "SENSITIVE" if args.binning == 2 else "RESOLUTION"

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = os.path.join(args.out_root, f"TempExposure2D_{stamp}")
    os.makedirs(out, exist_ok=True)
    csv_path = os.path.join(out, "temp_exposure_stats.csv")
    log("Output:", out)
    log(f"mode={args.mode} exposures={exposures} nframes={args.nframes} "
        f"binning={args.binning}x{args.binning} ({mode_name}) dpc_off={args.dpc_off}")

    # Drop a README noting the acquisition config (esp. the DPC change).
    with open(os.path.join(out, "README.txt"), "w") as fh:
        fh.write(
            f"Libra25 dark QC capture\n"
            f"stamp: {stamp}\n"
            f"binning: {args.binning}x{args.binning} ({mode_name})\n"
            f"DPC (Defect Pixel Correction): {'DISABLED (DPCLEVEL=0)' if args.dpc_off else 'default (ON, DPCLEVEL=1)'}\n"
            f"exposures_ms: {exposures}\n"
            f"n_frames: {args.nframes}\n"
            f"mode: {args.mode}\n\n"
            f"NOTE: DPC-off + RESOLUTION(1x1) gives the RAW per-pixel hot-pixel tail, comparable\n"
            f"to the Toupcam campaign (which also ran defect-correction OFF, unbinned). The default\n"
            f"Libra runs (Libra25/) had DPC ON and 2x2 binning, which suppress/dilute hot pixels.\n")

    cam = build_camera(args.binning, args.dpc_off)
    rows = []
    try:
        if args.mode == "single":
            if args.settle_temp is not None:
                log(f"\n=== settling to {args.settle_temp:+.1f}C before capture ===")
                actual, status = settle(cam, args.settle_temp, WARM_TIMEOUT)
                log(f"  {status}: actual={actual:+.2f}C")
            else:
                actual, status = cam.get_temperature(), "as-is"
                log(f"\n=== single temperature (no cooling): actual={actual:+.2f}C ===")
            do_temperature(cam, out, round(actual), actual, status, exposures, args.nframes, rows, csv_path)
        else:
            log("\n=== probe target -15 C ===")
            actual, status = settle(cam, -15, COLD_PROBE_TIMEOUT)
            log(f"  -15C probe -> {actual:+.2f}C ({status})")
            if actual <= -14.5:
                remaining = [-15, -10, -5, 0, 5, 10, 15, 20]
            else:
                remaining = [-10, -5, 0, 5, 10, 15, 20]
                log(f"  -15C NOT reached (plateau {actual:+.1f}C); temps = {remaining}")
            for T in remaining:
                log(f"\n=== target {T:+d} C ===")
                actual, status = settle(cam, T, WARM_TIMEOUT)
                log(f"  {status}: actual={actual:+.2f}C")
                do_temperature(cam, out, T, actual, status, exposures, args.nframes, rows, csv_path)
    finally:
        try:
            cam.set_temperature(RESTORE_C)
        except Exception:
            pass
        try:
            cam.close()
        except Exception:
            pass
    log("\nDONE:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
