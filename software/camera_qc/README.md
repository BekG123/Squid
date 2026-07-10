# Dark-QC scripts — portable bundle

Run the **Libra25 dark-QC workflow on any camera**, including the 10GigE ToupTek
`IUC26000KMA-10G`, on another computer. The analysis is identical to Libra25; only
the capture front-end differs per camera.

## The two-step workflow (GigE ToupTek)
```
cd .../Squid/software                      # must run from here (DLL loads relative to cwd)
set/export PYTHONPATH=.

# 1) CAPTURE dark frames (DPC ON, then DPC OFF for the comparison)
python camera_qc/toupcam_gige_capture.py --temp-c 25
python camera_qc/toupcam_gige_capture.py --temp-c 25 --dpc-off

# 2) ANALYZE (same script as Libra25) — MONO16 so use rate-thr ~8
python camera_qc/qc_libra_plots.py --dir camera_qc/toupcam_gige_results/DPC-on_esize0_<stamp>  --temp all --rate-thr 8
python camera_qc/qc_libra_plots.py --dir camera_qc/toupcam_gige_results/DPC-off_esize0_<stamp> --temp all --rate-thr 8
```
Capture prints the exact analyze command (with the real folder name) when it finishes.

## Which script for what
| Script | Role | Portable? |
|---|---|---|
| `toupcam_gige_capture.py` | **Capture** dark exposure-sweep for a GigE ToupTek → `mean_T*_E*ms.tif`/`std_*` + README | needs `control/toupcam.py` + `toupcam.dll` (ship with Squid), numpy, tifffile |
| `qc_libra_plots.py` | **Analysis** — the 3 plots (DN-vs-exp, mean-vs-std, temporal-std-vs-exp) | **fully portable**: only numpy, tifffile, matplotlib |
| `qc_compare_mean_vs_exposure.py` | cross-camera comparison (edit its `CAMS` list) | numpy, tifffile, matplotlib |
| `toupcam_gige_info.py` / `_livestream.py` / `_fps.py` | enumerate / live view / fps benchmark for GigE | need `control/toupcam.py` + DLL |
| `qc_libra_capture.py`, `measure_offset.py`, `capture_stack.py`, `camera_livestream.py` | **Libra-only** — open via the Squid config **factory** (Tucsen). **Do NOT use for the GigE ToupTek.** | — |

## Why the split (short version)
- **Analysis** never opens a camera; it reads TIFFs, so it's camera-agnostic and portable.
- **Capture** must open the camera. GigE ToupTek cameras are invisible to `EnumV2()` until `Toupcam.GigeEnable()` is called — `toupcam_gige_capture.py` does this; the Squid factory/driver does not. So the Libra factory scripts can't drive the GigE camera, and `toupcam_gige_capture.py` replaces them.

## MONO16 notes (ToupTek)
- ToupTek MONO16 = 12-bit data **left-justified** (DN = MONO12 × 16), full scale **65535**. Everything is ×16 vs native 12-bit.
- Use **`--rate-thr 8`** for the regular/hot split (the Libra's `2` would flag noise as hot). It's a CLI arg — no code edit.
- Conversion gain (for `qc_compare` electrons) ≈ **0.241 e⁻/DN** (3.85 ÷ 16).
- `qc_libra_plots.py` `SATURATION` is set to 65535; the plot title is read from each run's README `camera:` line.

## Portability checklist for the other computer
1. Python 3.10 env with **numpy, tifffile, matplotlib** (for analysis) and the same for capture.
2. The **Squid repo** present (for `control/toupcam.py` + `toupcam.dll`), and run capture from `Squid/software` with `PYTHONPATH=.`.
3. The ToupTek **GigE driver/SDK** installed and the camera on the network (a link-local IP is fine).
4. For full frame rate, a 2.5/5/10 GbE NIC — on 1 GbE it works but is bandwidth-limited (~2–3 fps full-res).
