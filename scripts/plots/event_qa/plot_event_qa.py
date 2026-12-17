#!/usr/bin/env python3
"""Run-by-run Event QA plots from the EventQA merged output (one <run>.root per run).

Sections (each in its own subdirectory of the output directory):

1. MBD t0 (mbd_t0/): the MB MBD t0 of each run (hT0Corrected: MBD t0 minus the MinimumBiasClassifier main-bunch
   offset, MB events passing the z-vertex and centrality cuts of the production). Per run, Gaussian fits of the
   main-bunch peak and of the early and late satellite peaks; a run is good when its main peak is within
   +-T0_MAIN_CUT of zero, else an outlier. Same method as the MBD t0 checks of plot_jet_iternf_timing.py, without the
   jet parts. Plots M1-M5, per_run_mbd_t0.csv and the good and outlier run lists.
2. z vertex (zvtx/): the MBD z vertex of the MB events that fired Trig 12 or Trig 14 (hZVertex_Trig12_or_Trig14_MB),
   summed over all runs, with the fractions of the events inside and outside |z| < ZVTX_CUT cm. Plot Z1.
"""

import argparse
import concurrent.futures
import hashlib
import os
from pathlib import Path
import pickle
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import uproot

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "jets"))
from plot_jet_bkgsub_compare import save_fig                                      # noqa: E402
from plot_jet_noflow_compare import parse_list_file                               # noqa: E402
from plot_jet_iternf_timing import (StageTimer, T0_MAIN_CUT, T0_PEAK_HALF,       # noqa: E402
                                    T0_PEAK_MIN_FRAC, T0_WINDOWS, fit_t0_peaks, plot_run_rows, plot_t0_dists,
                                    plot_t0_main, plot_t0_outliers, run_ranges, sci, write_csv)

# The hT0Corrected selection of the production: EventQA with set_zvtx_max(10), set_cent_max(100)
T0_INFO = r"MB, $|z| < 10$ cm, 0–100%"
ZVTX_HIST = "hZVertex_Trig12_or_Trig14_MB"
ZVTX_CUT = 10.0     # |z| cut of the analysis [cm]
ZVTX_XMAX = 80.0    # x range of Z1 [cm]; the fractions use the full histogram
CACHE_VERSION = 2   # bump when the cached inputs change, so old caches are not reused


# ---------------------------------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------------------------------

def load_run(task):
    """The per-run inputs: (run, dict) with t0 (values, edges) of hT0Corrected, zvtx (values with under- and overflow,
    edges) of ZVTX_HIST (None if absent) and lumi [ub^-1] (None if absent), or (run, None) if hT0Corrected is
    missing."""
    run, path = task
    try:
        with uproot.open(path) as rf:
            h = rf["hT0Corrected"]
            # hLuminosity is in nb^-1 in its first bin (|z| < 10 cm & MBD trigger)
            lumi = float(rf["hLuminosity"].values()[0]) * 1000.0 if "hLuminosity" in rf else None
            hz = rf[ZVTX_HIST] if ZVTX_HIST in rf else None
            zvtx = (hz.values(flow=True).astype(np.float64), hz.axis().edges()) if hz is not None else None
            return run, {"t0": (h.values().astype(np.float64), h.axis().edges()), "zvtx": zvtx, "lumi": lumi}
    except (KeyError, OSError) as e:
        print(f"Warning: run {run}: {e}, skipping")
        return run, None


def cache_key(tasks):
    """Hash of the run files (path, size, mtime)."""
    h = hashlib.sha1(f"v{CACHE_VERSION}".encode())
    for run, path in tasks:
        st = path.stat()
        h.update(f"{run}|{path}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    return h.hexdigest()[:16]


def load_inputs(tasks, args):
    """{run: per-run dict}, read in parallel or from the cache."""
    cache_path = None
    if not args.no_cache:
        cache_dir = args.cache_dir if args.cache_dir is not None else args.output_dir / "cache"
        cache_path = cache_dir / f"inputs_{cache_key(tasks)}.pkl"
    if cache_path is not None and cache_path.exists() and not args.refresh_cache:
        print(f"Reading the inputs from the cache {cache_path}")
        with cache_path.open("rb") as f:
            return pickle.load(f)

    n_jobs = max(1, min(args.jobs, len(tasks)))
    print(f"Reading {len(tasks)} runs with {n_jobs} worker(s)")
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_jobs) as ex:
        loaded = {r: d for r, d in ex.map(load_run, tasks, chunksize=16) if d is not None}
    if cache_path is not None and loaded:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            pickle.dump(loaded, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(cache_path)                       # atomic: an interrupted write never leaves a broken cache
        print(f"Saved the input cache: {cache_path}")
    return loaded


# ---------------------------------------------------------------------------------------------------------------------
# MBD t0
# ---------------------------------------------------------------------------------------------------------------------

def mbd_t0_checks(t0_qa, runs, lumi, mdir, args):
    """Is the main MBD t0 peak at zero, are the satellite peaks stable, and which runs have the main peak off zero?

    t0_qa: {run: (values, edges)} of hT0Corrected. A run is good when its fitted main peak is within +-args.main_cut
    of zero; a run whose main peak is not fitted (fewer than T0_PEAK_MIN entries) is an outlier. Satellite positions
    count in the stability numbers only when the satellite holds more than args.sat_min_frac of the run's events.
    """
    cut, min_frac, info = args.main_cut, args.sat_min_frac, args.t0_info
    fits = {r: fit_t0_peaks(*t0_qa[r]) for r in runs}
    arr = lambda k: np.array([fits[r][k] for r in runs], float)
    robust = lambda v: 1.4826 * np.nanmedian(np.abs(v - np.nanmedian(v)))
    pct = lambda v, q: np.nanpercentile(v, q)
    med = lambda v: float(np.median(v)) if len(v) else np.nan
    events = np.array([t0_qa[r][0].sum() for r in runs])

    # ---- the peaks
    m, sm = arr("main_mu"), arr("main_sigma")
    no_fit = ~np.isfinite(m)
    print(f"MBD t0 (hT0Corrected, {info}), {len(runs)} runs, {events.sum():.3e} "
          f"events: main peak mu median {np.nanmedian(m):+.3f} ns, robust RMS over runs {robust(m):.3f}, 1-99% "
          f"[{pct(m, 1):+.3f}, {pct(m, 99):+.3f}], median fit error {np.nanmedian(arr('main_mu_err')):.4f}; sigma median "
          f"{np.nanmedian(sm):.3f} ns, 1-99% [{pct(sm, 1):.3f}, {pct(sm, 99):.3f}]")
    if no_fit.any():
        print(f"    main peak not fitted (< 1000 entries or no fit): {no_fit.sum()} runs: "
              + ", ".join(f"{runs[i]} ({events[i]:.0f} events)" for i in np.flatnonzero(no_fit)))
    spacing, meas = {}, {}
    for k in ("early", "late"):
        dv, fr = arr(f"{k}_mu") - m, arr(f"{k}_frac")
        meas[k] = np.isfinite(dv) & (fr > min_frac)
        spacing[k] = med(dv[meas[k]])
        small = np.isfinite(dv) & ~meas[k]
        print(f"    {k} - main, {meas[k].sum()} runs with fraction > {min_frac}: median {spacing[k]:+.3f} ns, "
              f"robust RMS {robust(dv[meas[k]]):.3f}, 5-95% [{pct(dv[meas[k]], 5):+.3f}, {pct(dv[meas[k]], 95):+.3f}]; "
              f"fraction median {np.nanmedian(fr):.3f} [1-99%: {pct(fr, 1):.3f}, {pct(fr, 99):.3f}]; {small.sum()} runs "
              f"at <= {min_frac} (position not trusted, median {k} - main there {med(dv[small]):+.3f} ns)")

    # ---- good MBD t0: the main-bunch peak within +-cut of zero; everything else is only shown
    good = np.isfinite(m) & (np.abs(m) <= cut)
    out = ~good
    print(f"MBD t0 main peak within +-{cut} ns of zero: {good.sum()}/{len(runs)} runs; good runs span "
          f"[{np.min(m[good]):+.3f}, {np.max(m[good]):+.3f}] ns"
          + (f", nearest outlier {m[out & ~no_fit][np.argmin(np.abs(m[out & ~no_fit]))]:+.3f} ns"
             if (out & ~no_fit).any() else ""))
    # The gap the cut has to fall in: the fitted main peaks sorted by |mu|, around the cut
    s = np.sort(np.abs(m[np.isfinite(m)]))
    i = np.searchsorted(s, cut)
    print(f"    |mu| around the cut: last 5 inside {np.round(s[max(0, i - 5):i], 3).tolist()}, "
          f"first 5 outside {np.round(s[i:i + 5], 3).tolist()} ns")
    print(f"    outliers: {out.sum()} runs: {run_ranges(runs, out)}")
    print(f"    good: {events[good].sum() / events.sum():.4f} of the MB events")
    if out.any():
        print("    outliers (main mu [ns], events): "
              + ", ".join(f"{runs[i]} {m[i]:+.2f} ({events[i]:.0f})" for i in np.flatnonzero(out)))

    # ---- outputs
    rows_csv = [{"run": r, "events": float(events[i]),
                 **{f"{k}_{q}": fits[r][f"{k}_{q}"] for k, *_ in T0_WINDOWS for q in ("frac", "mu", "mu_err", "sigma")},
                 "early_spacing": float(arr("early_mu")[i] - m[i]), "late_spacing": float(arr("late_mu")[i] - m[i]),
                 "early_trusted": int(meas["early"][i]), "late_trusted": int(meas["late"][i]),
                 "good": int(good[i])} for i, r in enumerate(runs)]
    write_csv(rows_csv, list(rows_csv[0].keys()), mdir / "per_run_mbd_t0.csv")
    for name, sel in (("mbd_t0_good_runs.txt", good), ("mbd_t0_outlier_runs.txt", out)):
        (mdir / name).write_text("".join(f"{r}\n" for r, keep in zip(runs, sel) if keep))
        print(f"Saved: {mdir / name} ({sel.sum()} runs)")

    # M1 (all rows) and M2 (the peak positions only), per run
    note = rf"{info}; Gaussian fits within $\pm${T0_PEAK_HALF:g} ns of each peak"

    def position_rows(sel, good_only):
        """The peak-position rows (main, early - main, late - main) for the runs in sel."""
        mm = m[sel]
        main = [(np.where(good[sel], mm, np.nan), arr("main_mu_err")[sel], "black", None)]
        if not good_only:
            main.append((np.where(good[sel], np.nan, mm), None, "#e41a1c", rf"outlier, $|\mu| > {cut:g}$ ns"))
        what = "good runs only" if good_only else "all runs"
        rows = [{"ylabel": r"Main peak $\mu$ [ns]", "series": main,
                 "ylim": ((-0.3, 0.4) if good_only else (min(-0.5, np.nanmin(mm) - 0.15), max(0.6, np.nanmax(mm) + 0.35))),
                 "text": note + "\n" + rf"{what}: median {np.nanmedian(mm):+.3f}, robust RMS {robust(mm):.3f} ns"}]
        for k, color in (("early", T0_WINDOWS[0][4]), ("late", T0_WINDOWS[2][4])):
            dv, ms_ = (arr(f"{k}_mu") - m)[sel], meas[k][sel]
            row = {"ylabel": rf"{k.capitalize()} $-$ main $\mu$ [ns]", "zero": False,
                   "series": [(np.where(ms_, dv, np.nan), None, color, rf"fraction $>$ {min_frac:g}"),
                              (np.where(ms_, np.nan, dv), None, "gray", rf"fraction $\leq$ {min_frac:g}")],
                   "text": rf"fraction $>$ {min_frac:g}: median {med(dv[ms_]):+.3f}, robust RMS "
                           rf"{robust(dv[ms_]):.3f} ns; gray: small satellite, fit pulled by the main peak"}
            if np.isfinite(spacing[k]):
                row["ylim"] = (spacing[k] - 0.3, spacing[k] + 0.3) if good_only else (spacing[k] - 0.6, spacing[k] + 0.6)
            rows.append(row)
        return rows

    every = np.ones(len(runs), bool)
    rows = position_rows(every, False)
    top = dict(rows[0], hlines=[-cut, cut],
               text=note + "\n" + rf"red dashed: outlier cut $\pm${cut:g} ns; {out.sum()} of {len(runs)} runs outside")
    plot_run_rows(runs, [top], None, lumi, mdir / "M2_t0_main_peak_runs.png", None, args.save_pdf)
    plot_run_rows(runs, rows, None, lumi, mdir / "M2_t0_peak_positions_runs.png", None, args.save_pdf)
    if good.sum() > 1:
        plot_run_rows([r for r, g in zip(runs, good) if g], position_rows(good, True), None, lumi,
                      mdir / "M2_t0_peak_positions_runs_good.png", None, args.save_pdf)
    rows.append({"ylabel": "Satellite fraction", "zero": False,
                 "series": [(arr(f"{k}_frac"), None, w[4], w[1]) for k, w in zip(("early", "late"), T0_WINDOWS[::2])]})
    rows.append({"ylabel": r"Peak $\sigma$ [ns]", "zero": False,
                 "series": [(arr(f"{w[0]}_sigma"), None, w[4], w[0]) for w in T0_WINDOWS]})
    plot_run_rows(runs, rows, None, lumi, mdir / "M1_t0_peaks_runs.png", None, args.save_pdf)

    # M3: pooled, all runs and the good runs
    e = t0_qa[runs[0]][1]
    h_all = sum(t0_qa[r][0] for r in runs)
    h_gd = sum(t0_qa[r][0] for r, g in zip(runs, good) if g)
    for fname, lab, hh, col in (("all", f"All {len(runs)} runs", h_all, "black"),
                                ("good", f"{good.sum()} good runs", h_gd, "#2166ac")):
        plot_t0_dists([(lab, hh, e, col)], runs, info, mdir / f"M3_t0_dist_{fname}.png", args.save_pdf)

    # M4: the three fitted outlier runs with the largest main-peak shift
    fitted_out = out & ~no_fit
    if fitted_out.any():
        order = np.flatnonzero(fitted_out)[np.argsort(-np.abs(m[fitted_out]))][:3]
        panels = []
        for i in order:
            fit = fits[runs[i]]
            sp = lambda k: (rf"{fit[f'{k}_mu'] - fit['main_mu']:+.2f} ns" if np.isfinite(fit[f"{k}_mu"]) else "not fitted")
            text = (rf"Run {runs[i]}, ${sci(events[i])}$ events" "\n"
                    rf"main: $\mu$ = {fit['main_mu']:+.3f} ns, $\sigma$ = {fit['main_sigma']:.2f} ns" "\n"
                    rf"early: $\Delta\mu$ = {sp('early')} ({100 * fit['early_frac']:.0f}% of events)" "\n"
                    rf"late: $\Delta\mu$ = {sp('late')} ({100 * fit['late_frac']:.0f}% of events)")
            panels.append((runs[i], t0_qa[runs[i]][0], t0_qa[runs[i]][1], fit, text))
        print("MBD t0: M4 shows the worst outliers " + ", ".join(f"{runs[i]} ({m[i]:+.3f} ns)" for i in order))
        plot_t0_outliers(rf"Outliers ($|\mu| > {cut:g}$ ns): {out.sum()} of {len(runs)} runs", panels,
                         mdir / "M4_t0_outliers.png", args.save_pdf, info=info)

    # M5: the main-peak position per run, with the cut and the outliers it flags
    plot_t0_main(m[np.isfinite(m)], cut, [textwrap.fill(f"outliers: {run_ranges(runs, out)}", 44)] if out.any() else [],
                 runs, lumi, mdir / "M5_t0_main_peak.png", args.save_pdf, info=info)


# ---------------------------------------------------------------------------------------------------------------------
# z vertex
# ---------------------------------------------------------------------------------------------------------------------

def zvtx_check(zvtx, runs, lumi, zdir, args):
    """Z1: the summed z vertex of the MB events with Trig 12 or Trig 14, and the fractions of the events inside and
    outside |z| < ZVTX_CUT. zvtx: {run: (values with under- and overflow, edges)}. The under- and overflow count as
    outside."""
    have = [r for r in runs if zvtx[r] is not None]
    if not have:
        print(f"Warning: {ZVTX_HIST} missing in every run, no z-vertex plot")
        return
    if len(have) < len(runs):
        print(f"Warning: {ZVTX_HIST} missing in {len(runs) - len(have)} runs: {run_ranges(runs, [zvtx[r] is None for r in runs])}")
    e = zvtx[have[0]][1]
    hf = sum(zvtx[r][0] for r in have)
    h = hf[1:-1]
    c = 0.5 * (e[:-1] + e[1:])
    if not np.any(np.isclose(e, -ZVTX_CUT)) or not np.any(np.isclose(e, ZVTX_CUT)):
        print(f"Warning: |z| = {ZVTX_CUT:g} cm is not a bin edge; the inside fraction uses the bin centers")
    total = hf.sum()
    inside = h[np.abs(c) < ZVTX_CUT].sum()
    outside = total - inside
    f_in, f_out = inside / total, outside / total
    print(f"z vertex ({ZVTX_HIST}), {len(have)} runs, {total:.4e} events: |z| < {ZVTX_CUT:g} cm {inside:.4e} "
          f"({100 * f_in:.2f}%), outside {outside:.4e} ({100 * f_out:.2f}%; under/overflow {hf[0] + hf[-1]:.0f})")

    hep.style.use("ATLAS")
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.axvspan(-ZVTX_CUT, ZVTX_CUT, color="#2166ac", alpha=0.15, linewidth=0)
    scale = 10.0 ** np.floor(np.log10(h.max()))                    # y in units of 10^n, so no offset text above the axes
    ax.stairs(h / scale, e, color="black", linewidth=1.8)
    for x in (-ZVTX_CUT, ZVTX_CUT):
        ax.axvline(x, color="#2166ac", linestyle="--", linewidth=1.3)
    ax.set_xlim(max(e[0], -ZVTX_XMAX), min(e[-1], ZVTX_XMAX))
    ax.set_ylim(0, h.max() / scale * 1.45)
    ax.set_xlabel(r"MBD $z_{\mathrm{vtx}}$ [cm]")
    ax.set_ylabel(rf"Events / {np.diff(e)[0]:g} cm [$10^{{{np.log10(scale):.0f}}}$]")
    ax.text(0.03, 0.96, "MB, Trig 12 | Trig 14\n" + rf"{total / 1e9:.1f} $\times$ 10$^{{9}}$ events", transform=ax.transAxes,
            ha="left", va="top", fontsize=18)
    ax.text(0.97, 0.96, rf"$|z|$ < {ZVTX_CUT:g} cm: {100 * f_in:.1f}%" "\n" rf"$|z|$ $\geq$ {ZVTX_CUT:g} cm: "
            rf"{100 * f_out:.1f}%", transform=ax.transAxes, ha="right", va="top", fontsize=18)
    ax.text(0.0, 1.01, rf"{len(have)} runs ({min(have)}–{max(have)})"
            + (rf", {lumi / 1e3:.3g} nb$^{{-1}}$ ($|z|$ < 10 cm)" if lumi is not None else ""),
            transform=ax.transAxes, ha="left", va="bottom", fontsize=15)
    plt.subplots_adjust(left=0.13, right=0.97, bottom=0.12, top=0.94)
    save_fig(fig, zdir / "Z1_zvtx_trig12_or_trig14_mb.png", args.save_pdf)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run-by-run Event QA plots: MBD t0 peaks and outlier runs, z vertex.")
    parser.add_argument("-f", "--file", type=Path,
                        default=Path("/sphenix/user/anarde/sEPD-Study/event_qa/12-10-26/test.list"),
                        help="List of Event QA merged ROOT files named <run>.root (default: %(default)s)")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("/sphenix/user/anarde/sEPD-Study/plots/event_qa"),
                        help="Output directory; each check writes to its own subdirectory (default: %(default)s)")
    parser.add_argument("--runs", nargs="*", type=int, help="Specific run number(s) (default: all runs in the list)")
    parser.add_argument("--main-cut", type=float, default=T0_MAIN_CUT,
                        help="Good run: fitted main t0 peak within +- this of zero [ns] (default: %(default)s)")
    parser.add_argument("--sat-min-frac", type=float, default=T0_PEAK_MIN_FRAC,
                        help="Min fraction of the events in a satellite for its fitted position to be trusted "
                             "(default: %(default)s)")
    parser.add_argument("--t0-info", default=T0_INFO, help="Selection text of hT0Corrected (default: %(default)s)")
    parser.add_argument("-j", "--jobs", type=int, default=min(8, os.cpu_count() or 1),
                        help="Parallel workers for reading the runs (default: %(default)s)")
    parser.add_argument("--save-pdf", action="store_true", help="Save PDF versions in addition to PNG")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="Where the input cache is kept (default: <output-dir>/cache); reused only if every input "
                             "file is unchanged (path, size, mtime)")
    parser.add_argument("--no-cache", action="store_true", help="Neither read nor write the input cache")
    parser.add_argument("--refresh-cache", action="store_true", help="Reread the ROOT files and overwrite the cache")
    args = parser.parse_args()
    tick = StageTimer()

    run_files = parse_list_file(args.file)
    if not run_files:
        sys.exit(f"Error: No ROOT files found in {args.file}")
    tasks = []
    for run in (sorted(args.runs) if args.runs else sorted(run_files)):
        path = run_files.get(run)
        if path is None or not path.exists():
            print(f"Warning: No file for run {run}, skipping")
            continue
        tasks.append((run, path))

    loaded = load_inputs(tasks, args)
    if not loaded:
        sys.exit("Error: no runs loaded")
    runs = sorted(loaded)
    tick(f"inputs ({len(runs)} runs)")

    # Luminosity: only label it if every run has one, so the sum is not silently partial
    lumis = [loaded[r]["lumi"] for r in runs]
    lumi = None if any(l is None for l in lumis) else float(sum(lumis))
    if lumi is None:
        print("Warning: hLuminosity missing in some runs, omitting the luminosity label")

    mbd_t0_checks({r: loaded[r]["t0"] for r in runs}, runs, lumi, args.output_dir / "mbd_t0", args)
    tick("MBD t0")
    zvtx_check({r: loaded[r]["zvtx"] for r in runs}, runs, lumi, args.output_dir / "zvtx", args)
    tick("z vertex")


if __name__ == "__main__":
    main()
