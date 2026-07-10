"""Side-by-side comparison: per-pixel MEAN pixel value vs exposure, all cameras.

One panel per camera, consistent methodology (per-pixel least-squares dark-current
rate, regular/hot split, bold fits). Each panel is in that camera's own DN (pedestals
and bit depths differ), zoomed around its floor. Dark-current slope is annotated in
DN/s AND in e-/s where the conversion gain is known — the fair cross-camera metric.

Target temperature is +20 C. The Hamamatsu Fusion's TEC is FIXED at -8 C
(set_temperature raises), so it cannot be measured at 20 C and is shown at -8 C,
labelled as such.
"""
import glob, os, re
import numpy as np
import tifffile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

RH = r"C:\Users\bekhr\CephlaIntern\cameras\Squid-hotpixel\software\hot_pixel_results"

# per-camera: dir, filename glob, temp label, conversion gain (e-/DN or None),
# saturation DN, dark/hot rate split (DN/s, in that camera's DN units)
CAMS = [
    {"name": "Tucsen Libra25 (MONO16, SENSITIVE 2x2)", "temp": "+20 C",
     "dir": os.path.join(RH, "Libra25", "2x2_DPC-on_sweep"),
     "glob": "mean_Tp20_E*ms.tif", "gain": None, "sat": 16380, "rate_thr": 2.0},
    {"name": "ToupTek ITR3CMOS26000KMA unit 1 (MONO16)", "temp": "+20 C",
     "dir": os.path.join(RH, "Toupcam", "temp-dep", "TempExposure2D_MONO16_20260629-113117"),
     "glob": "mean_Tp20_E*ms.tif", "gain": 3.85/16.0, "sat": 65535, "rate_thr": 8.0},
    {"name": "ToupTek ITR3CMOS26000KMA twin / unit 2 (MONO16)", "temp": "+19.9 C",
     "dir": os.path.join(RH, "ToupCamTwin", "meanstd-vs-exp_20C"),
     "glob": "mean_*ms.tif", "gain": 3.85/16.0, "sat": 65535, "rate_thr": 8.0},
    {"name": "Hamamatsu ORCA-Fusion BT (MONO16)", "temp": "-8 C  [TEC FIXED — 20 C not achievable]",
     "dir": os.path.join(RH, "Fusion", "meanstd-vs-exp"),
     "glob": "mean_*ms.tif", "gain": 0.39, "sat": 65535, "rate_thr": 20.0},
]

BULK_N = 15000
SEED = 7
DARK = {"axes.facecolor": "black", "figure.facecolor": "#111111", "savefig.facecolor": "#111111",
        "text.color": "white", "axes.labelcolor": "white", "axes.edgecolor": "white",
        "xtick.color": "white", "ytick.color": "white", "axes.titlecolor": "white"}


def load(cam):
    files = {}
    for f in glob.glob(os.path.join(cam["dir"], cam["glob"])):
        m = re.search(r"E(\d+)ms\.tif$", f) or re.search(r"mean_(\d+)ms\.tif$", f)
        if m:
            files[float(m.group(1))] = f
    es = np.array(sorted(files))
    # float64: group means are sums over millions of pixels; float32 overflows the
    # 24-bit mantissa (sum >> 16.7M) and corrupts the slope badly.
    flat = np.stack([tifffile.imread(files[e]).astype(np.float64).ravel() for e in es])  # (n_exp, n_pix)
    return es, flat


def panel(ax, cam, rng):
    es, flat = load(cam)
    t = es / 1000.0
    tc = t - t.mean()
    rate = (tc[:, None] * (flat - flat.mean(0, keepdims=True))).sum(0) / (tc ** 2).sum()
    hot = np.where(rate > cam["rate_thr"])[0]
    reg_pool = np.where(rate <= cam["rate_thr"])[0]
    reg = rng.choice(reg_pool, size=min(BULK_N, reg_pool.size), replace=False)
    hot_draw = rng.choice(hot, size=min(BULK_N, hot.size), replace=False) if hot.size else hot

    def fit(idx):
        gm = flat[:, idx].mean(1); b, a = np.polyfit(t, gm, 1); return a, b
    a_reg, b_reg = fit(reg_pool)
    a_hot, b_hot = fit(hot) if hot.size else (np.nan, np.nan)

    def segs(idx):
        y = flat[:, idx].T; return np.stack([np.broadcast_to(es, y.shape), y], axis=-1)

    ax.add_collection(LineCollection(segs(reg), colors="#33ccff", linewidths=0.4, alpha=0.10))
    if hot.size:
        ax.add_collection(LineCollection(segs(hot_draw), colors="#ff8c1a", linewidths=0.5, alpha=0.15))
    tt = np.array([es.min(), es.max()])
    ax.plot(tt, a_reg + b_reg * (tt / 1000.0), color="#00bfff", lw=4)
    if hot.size:
        ax.plot(tt, a_hot + b_hot * (tt / 1000.0), color="#ffd11a", lw=4)

    lo = float(np.median(flat[0])) - 5
    hi = float(np.percentile(flat[-1], 99.99)) + 8
    ax.set_ylim(lo, hi); ax.set_xlim(es.min() - 50, es.max() + 50)
    ax.set_xlabel("exposure time (ms)"); ax.set_ylabel("mean pixel value (DN)")
    g = cam["gain"]
    reg_e = f" = {b_reg*g:.3f} e-/s" if g else " (e-/s: gain TBD)"
    hot_e = f" = {b_hot*g:.2f} e-/s" if g and hot.size else ""
    ax.set_title(f"{cam['name']}\n@ {cam['temp']}   |   {hot.size:,} hot ({100*hot.size/rate.size:.3f}%),  pedestal {np.median(flat[0]):.0f} DN",
                 fontsize=10)
    handles = [
        Line2D([0], [0], color="#00bfff", lw=4, label=f"regular (bulk) dark: {b_reg:.3f} DN/s{reg_e}"),
        Line2D([0], [0], color="#ffd11a", lw=4, label=f"hot fit (mean): {b_hot:.2f} DN/s{hot_e}" if hot.size else "no hot pixels"),
    ]
    ax.legend(handles=handles, fontsize=8.5, loc="upper left", facecolor="#222222", edgecolor="white")
    ax.grid(True, alpha=0.3, color="0.4")
    return {"name": cam["name"], "temp": cam["temp"], "b_reg": b_reg, "b_hot": b_hot,
            "gain": g, "hot": int(hot.size), "npix": int(rate.size), "ped": float(np.median(flat[0]))}


def main():
    rng = np.random.default_rng(SEED)
    plt.rcParams.update(DARK)
    fig, axs = plt.subplots(2, 2, figsize=(16, 11))
    summ = []
    for ax, cam in zip(axs.ravel(), CAMS):
        print("panel:", cam["name"])
        summ.append(panel(ax, cam, rng))
    fig.suptitle("Dark mean pixel value vs exposure — camera comparison at +20 C\n"
                 "(regular/hot split per camera; Fusion shown at its fixed -8 C floor — cannot reach 20 C)",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    outp = os.path.join(RH, "_comparisons", "cam_mean-vs-exp_20C.png")
    fig.savefig(outp, dpi=150); plt.close(fig)
    print("\nsaved:", outp)
    print(f"\n{'camera':48s} {'temp':10s} {'bulk DN/s':>10s} {'bulk e-/s':>10s} {'hot#':>8s}")
    for s in summ:
        e = f"{s['b_reg']*s['gain']:.3f}" if s['gain'] else "TBD"
        print(f"{s['name']:48s} {s['temp'][:10]:10s} {s['b_reg']:10.3f} {e:>10s} {s['hot']:8,d}")


if __name__ == "__main__":
    main()
