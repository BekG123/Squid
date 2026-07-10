"""Libra25 dark-QC plots from a TempExposure2D_* directory (mean_T*_E*ms.tif +
std_T*_E*ms.tif). Reproduces the prior Toupcam/Fusion campaign's three plots:

  1) per-pixel DN vs exposure, regular vs potential-hot, fitted line   [per temp]
  2) mean vs std, one panel per temperature (1000 ms frames)          [all temps]
  3) per-pixel temporal std vs exposure, regular vs hot               [per temp]

Tests 1 & 3 are drawn at the COLDEST available temperature by default (--temp to
pick another, or "all"). Libra: 14-bit MONO16, saturation ~16380. Conversion gain
is not yet measured, so noise is reported in DN only (no electron axis).

Usage: python tools/qc_libra_plots.py --dir <TempExposure2D_dir> [--temp all|<C>]
       [--rate-thr 1.0] [--ymax N] [--ymin N]
"""
import argparse, glob, os, re, sys
import numpy as np
import tifffile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

SATURATION = 65535   # MONO16 full scale (ToupTek MONO16 = 12-bit data left-justified, DN = MONO12*16)
CAM_LABEL = "ToupTek IUC26000KMA-10G (MONO16)"


def run_label(d):
    """Build the plot label from the run's README (camera name + mode + DPC state).
    Camera-agnostic: reads a `camera:` line if present, else falls back to CAM_LABEL."""
    cam = None; binstr = None; dpc = ""
    p = os.path.join(d, "README.txt")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            if line.lower().startswith("camera:"):
                cam = line.split(":", 1)[1].strip()
            elif line.lower().startswith("binning:"):
                binstr = line.split(":", 1)[1].strip()               # e.g. "1x1 (RESOLUTION)"
            elif line.upper().startswith("DPC"):
                dpc = ", DPC OFF" if "DISABL" in line.upper() else ", DPC ON"
    head = cam or CAM_LABEL
    return f"{head}" + (f"  [{binstr}{dpc}]" if binstr else dpc)
BULK_N = 20000
SEED = 7
DARK = {"axes.facecolor": "black", "figure.facecolor": "#111111", "savefig.facecolor": "#111111",
        "text.color": "white", "axes.labelcolor": "white", "axes.edgecolor": "white",
        "xtick.color": "white", "ytick.color": "white", "axes.titlecolor": "white"}


def temp_from_label(tl):
    return float(tl.replace("p", "+").replace("m", "-"))


def scan(d):
    """Return {temp_C: {exposure_ms: (mean_path, std_path)}}."""
    out = {}
    for f in glob.glob(os.path.join(d, "mean_T*_E*ms.tif")):
        m = re.search(r"mean_T([mp]\d+)_E(\d+)ms\.tif$", os.path.basename(f))
        if not m:
            continue
        t = temp_from_label(m.group(1)); e = float(m.group(2))
        sp = os.path.join(d, f"std_T{m.group(1)}_E{m.group(2)}ms.tif")
        out.setdefault(t, {})[e] = (f, sp if os.path.exists(sp) else None)
    return out


def per_pixel_rate(means, t):
    """Least-squares DN/s slope per pixel. means: (n_exp, n_pix), t: seconds."""
    tc = t - t.mean()
    return (tc[:, None] * (means - means.mean(0, keepdims=True))).sum(0) / (tc ** 2).sum()


def plot_dn_vs_exposure(d, temp, cond, rate_thr, ymin, ymax):
    es = np.array(sorted(cond)); t = es / 1000.0
    means = np.stack([tifffile.imread(cond[e][0]).astype(np.float64).ravel() for e in es])
    rate = per_pixel_rate(means, t)
    hot = np.where(rate > rate_thr)[0]; reg_pool = np.where(rate <= rate_thr)[0]
    rng = np.random.default_rng(SEED)
    reg = rng.choice(reg_pool, size=min(BULK_N, reg_pool.size), replace=False)

    def fit(idx):
        gm = means[:, idx].mean(1); b, a = np.polyfit(t, gm, 1); return a, b
    a_reg, b_reg = fit(reg_pool); a_hot, b_hot = fit(hot) if hot.size else (np.nan, np.nan)

    def segs(idx):
        y = means[:, idx].T; return np.stack([np.broadcast_to(es, y.shape), y], axis=-1)

    if ymin is None:
        ymin = float(np.median(means[0])) - 5
    if ymax is None:
        ymax = float(np.percentile(means[-1], 99.99)) + 8

    plt.rcParams.update(DARK)
    fig, ax = plt.subplots(figsize=(11, 7.5))
    ax.add_collection(LineCollection(segs(reg), colors="#33ccff", linewidths=0.4, alpha=0.12))
    if hot.size:
        ax.add_collection(LineCollection(segs(hot), colors="#ff8c1a", linewidths=0.5, alpha=0.18))
    tt = np.array([es.min(), es.max()])
    ax.plot(tt, a_reg + b_reg * (tt / 1000.0), color="#00bfff", lw=5)
    if hot.size:
        ax.plot(tt, a_hot + b_hot * (tt / 1000.0), color="#ffd11a", lw=5)
    ax.set_ylim(ymin, ymax); ax.set_xlim(es.min() - 50, es.max() + 50)
    ax.set_xlabel("exposure time (ms)"); ax.set_ylabel("mean pixel value (DN)")
    n_off = int((means[-1, hot] > ymax).sum()) if hot.size else 0
    ax.set_title(f"{CAM_LABEL} @ {temp:+.1f} C — per-pixel DN vs exposure\n"
                 f"(split {rate_thr} DN/s; {hot.size:,} hot, {reg_pool.size:,} regular; {n_off:,} hot lines above axis)")
    handles = [Line2D([0], [0], color="#33ccff", lw=2, label="regular dark pixels"),
               Line2D([0], [0], color="#ff8c1a", lw=2, label="potential hot pixels"),
               Line2D([0], [0], color="#00bfff", lw=5, label=f"regular fit: {b_reg:.3f} DN/s (intercept {a_reg:.2f})"),
               Line2D([0], [0], color="#ffd11a", lw=5, label=f"hot fit (mean): {b_hot:.2f} DN/s")]
    ax.legend(handles=handles, fontsize=9, loc="upper left", facecolor="#222222", edgecolor="white")
    ax.grid(True, alpha=0.3, color="0.4"); fig.tight_layout()
    outp = os.path.join(d, f"perpixel_dn_vs_exposure_T{temp:+.0f}C.png")
    fig.savefig(outp, dpi=150); plt.close(fig)
    print(f"  regular fit {b_reg:.4f} DN/s, hot fit {b_hot:.3f} DN/s, hot={hot.size}")
    print("saved:", outp)


def plot_std_vs_exposure(d, temp, cond, rate_thr, ymax):
    es = np.array(sorted(cond)); t = es / 1000.0
    if any(cond[e][1] is None for e in es):
        print("  (skipping temporal-std plot: std frames missing)"); return
    means = np.stack([tifffile.imread(cond[e][0]).astype(np.float64).ravel() for e in es])
    stds = np.stack([tifffile.imread(cond[e][1]).astype(np.float64).ravel() for e in es])
    rate = per_pixel_rate(means, t)
    hot = np.where(rate > rate_thr)[0]; reg_pool = np.where(rate <= rate_thr)[0]
    rng = np.random.default_rng(SEED)
    reg = rng.choice(reg_pool, size=min(40000, reg_pool.size), replace=False)
    reg_floor = np.median(stds[:, reg_pool], axis=1)
    hot_med = np.median(stds[:, hot], axis=1) if hot.size else np.zeros_like(es)
    hot_slope = float(np.polyfit(t, hot_med, 1)[0]) if hot.size else 0.0
    if ymax is None:
        ymax = float(max(np.percentile(stds, 99.99), reg_floor.max() * 1.5))

    def segs(idx):
        y = stds[:, idx].T; return np.stack([np.broadcast_to(es, y.shape), y], axis=-1)

    plt.rcParams.update(DARK)
    fig, ax = plt.subplots(figsize=(11.5, 7.5))
    ax.add_collection(LineCollection(segs(reg), colors="#33ccff", linewidths=0.5, alpha=0.05))
    if hot.size:
        ax.add_collection(LineCollection(segs(hot), colors="#ff8c1a", linewidths=0.4, alpha=0.06))
    ax.plot(es, reg_floor, color="#00bfff", lw=3)
    if hot.size:
        ax.plot(es, hot_med, color="#ffd11a", lw=3)
    ax.set_ylim(0, ymax); ax.set_xlim(es.min() - 50, es.max() + 50)
    ax.set_xlabel("exposure time (ms)"); ax.set_ylabel("temporal std across 20 frames (DN)")
    ax.set_title(f"{CAM_LABEL} @ {temp:+.1f} C — per-pixel TEMPORAL STD vs exposure\n"
                 f"(split {rate_thr} DN/s; {hot.size:,} hot drawn, {reg_pool.size:,} regular sampled)")
    handles = [Line2D([0], [0], color="#33ccff", lw=2, label="regular dark pixels (read-limited floor)"),
               Line2D([0], [0], color="#ff8c1a", lw=2, label="potential hot pixels (rising = dark shot noise)"),
               Line2D([0], [0], color="#00bfff", lw=3, label=f"regular floor: {reg_floor.mean():.2f} DN"),
               Line2D([0], [0], color="#ffd11a", lw=3, label=f"hot median (slope {hot_slope:.2f} DN/s)")]
    ax.legend(handles=handles, fontsize=9, loc="upper left", facecolor="#222222", edgecolor="white")
    ax.grid(True, alpha=0.2, color="0.4"); fig.tight_layout()
    outp = os.path.join(d, f"perpixel_temporal_std_vs_exposure_T{temp:+.0f}C.png")
    fig.savefig(outp, dpi=150); plt.close(fig)
    print(f"  regular floor {reg_floor.mean():.2f} DN, hot std slope {hot_slope:.3f} DN/s")
    print("saved:", outp)


def plot_mean_vs_std_per_temp(d, data, ms_full=False, ms_xmax=None, ms_ymax=None, ms_xmin=None, ms_out=None):
    SIG = 5  # DN above median to be shown
    conds = []
    for temp in sorted(data):
        c = data[temp]
        if 1000.0 in c and c[1000.0][1] is not None:
            conds.append((temp, c[1000.0][0], c[1000.0][1]))
    if not conds:
        print("  (mean-vs-std: need 1000 ms mean+std at >=1 temperature)"); return
    # ms_full: use EVERY pixel (millions). else: only the warm cluster (>= SIG above median).
    panels = []
    for temp, mp, sp in conds:
        m = tifffile.imread(mp).astype(np.float64).ravel()
        s = tifffile.imread(sp).astype(np.float64).ravel()
        med = np.median(m)
        if ms_full:
            mm, ss = m, s
        else:
            sel = (m - med) >= SIG; mm, ss = m[sel], s[sel]
        panels.append((temp, med, mm, ss))
    allm = np.concatenate([p[2] for p in panels if p[2].size]) if any(p[2].size for p in panels) else np.array([SIG + 1.0])
    alls = np.concatenate([p[3] for p in panels if p[3].size]) if any(p[3].size for p in panels) else np.array([1.0])
    if ms_full:
        # ALL pixels. x_lo=ms_xmin isolates a high-mean population (e.g. >=500 DN).
        x_lo = ms_xmin if ms_xmin is not None else (min(p[1] for p in panels) - 3)
        x_hi = ms_xmax if ms_xmax else float(allm.max()) * 1.02
        if ms_ymax:
            y_hi = ms_ymax
        elif ms_xmin is not None:
            # isolating a high-mean cut: scale std to THOSE pixels (they run to high std)
            inwin = (allm >= x_lo) & (allm <= x_hi)
            y_hi = float(alls[inwin].max()) * 1.05 if inwin.any() else 100.0
        else:
            y_hi = max(np.percentile(alls, 99.0) * 1.5, 15.0)   # modest std for the all-pixels view
    else:
        # cluster zoom: robust percentiles so a few extreme hot pixels don't flatten the cluster
        x_lo = np.percentile(allm, 0.5) - 1
        x_hi = ms_xmax if ms_xmax else max(np.percentile(allm, 99.0), x_lo + 5)
        y_hi = ms_ymax if ms_ymax else max(np.percentile(alls, 99.5) * 1.3, 10.0)
    xedges = np.linspace(x_lo, x_hi, 260)                # LINEAR bin edges (both axes linearized)
    yedges = np.linspace(0.0, y_hi, 200)

    n = len(conds); ncol = min(3, n); nrow = int(np.ceil(n / ncol))
    plt.rcParams.update(DARK)
    fig, axs = plt.subplots(nrow, ncol, figsize=(5 * ncol, 4.2 * nrow), squeeze=False)
    for i, (temp, med, mm, ss) in enumerate(panels):
        ax = axs[i // ncol][i % ncol]
        if mm.size:
            if ms_full:
                # per-pixel scatter so EACH pixel is an individual dot (clip to the view for speed)
                vis = (mm >= x_lo) & (mm <= x_hi) & (ss <= y_hi)
                ax.scatter(mm[vis], ss[vis], s=2, c="#ff8c1a", alpha=0.35, edgecolors="none", rasterized=True)
            else:
                ax.hist2d(mm, ss, bins=[xedges, yedges], cmap="inferno", norm=matplotlib.colors.LogNorm())
        ax.set_xlim(x_lo, x_hi); ax.set_ylim(0.0, y_hi)   # linear axes (no log scaling)
        ax.set_title(f"{temp:+.1f} C  (n={int(mm.size):,})", fontsize=10)
        ax.set_xlabel("mean (DN)"); ax.set_ylabel("std (DN)"); ax.grid(True, alpha=0.2)
    for k in range(n, nrow * ncol):
        axs[k // ncol][k % ncol].axis("off")
    if ms_full:
        desc = f"mean ≥ {x_lo:.0f} DN" if ms_xmin is not None else "all pixels"
    else:
        desc = f"pixels ≥{SIG} DN above median"
    # two short lines + width-scaled font so the title fits on narrow single-panel figures
    fig.suptitle(f"{run_label(d)}\nmean vs std · {desc} · 1000 ms · linear", fontsize=11 if ncol >= 2 else 10)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    outp = os.path.join(d, ms_out or "mean_vs_std_per_temperature.png")
    fig.savefig(outp, dpi=140); plt.close(fig)
    print("saved:", outp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--temp", default="cold", help="'cold' (default), 'all', or a temperature in C")
    ap.add_argument("--rate-thr", type=float, default=1.0)
    ap.add_argument("--ymin", type=float, default=None)
    ap.add_argument("--ymax", type=float, default=None)
    ap.add_argument("--std-ymax", type=float, default=None)
    ap.add_argument("--only-meanstd", action="store_true", help="only (re)generate the mean-vs-std plot")
    ap.add_argument("--ms-full", action="store_true", help="mean-vs-std: full range, per-pixel scatter (show hot tail)")
    ap.add_argument("--ms-xmax", type=float, default=None, help="mean-vs-std x-axis max override (DN)")
    ap.add_argument("--ms-ymax", type=float, default=None, help="mean-vs-std y-axis max override (DN)")
    ap.add_argument("--ms-xmin", type=float, default=None, help="mean-vs-std x-axis min / lower cutoff (DN) to isolate high-mean pixels")
    ap.add_argument("--ms-out", type=str, default=None, help="mean-vs-std output filename (default mean_vs_std_per_temperature.png)")
    args = ap.parse_args()

    data = scan(args.dir)
    if not data:
        sys.exit("no mean_T*_E*ms.tif found in " + args.dir)
    temps = sorted(data)
    print("temperatures found:", [f"{x:+.1f}" for x in temps])

    if args.temp == "all":
        sel_temps = temps
    elif args.temp == "cold":
        sel_temps = [temps[0]]
    else:
        target = float(args.temp); sel_temps = [min(temps, key=lambda x: abs(x - target))]

    if not args.only_meanstd:
        for temp in sel_temps:
            print(f"\n[T={temp:+.1f} C] tests 1 & 3")
            plot_dn_vs_exposure(args.dir, temp, data[temp], args.rate_thr, args.ymin, args.ymax)
            plot_std_vs_exposure(args.dir, temp, data[temp], args.rate_thr, args.std_ymax)

    print("\n[test 2] mean vs std per temperature")
    plot_mean_vs_std_per_temp(args.dir, data, ms_full=args.ms_full, ms_xmax=args.ms_xmax, ms_ymax=args.ms_ymax,
                              ms_xmin=args.ms_xmin, ms_out=args.ms_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
