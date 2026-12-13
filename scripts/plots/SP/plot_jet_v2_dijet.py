#!/usr/bin/env python3
"""Dijet cross-check of the jet v2 (tasks/jet-v2-bias.md, Step 5), from the partner-tag hists of the Jet-V2 data
production and of the Jet-V2Overlay production (tag definitions in macros/analysis/JetPartner.h).

A jet is tagged in a dphi window if another jet (same type and radius, passing the jet cuts) with |deta| > 0.6 and
calibrated pT above a threshold (10, 15, 20 GeV) lies in it:
  b2b   |dphi| > 7pi/8            true dijets plus random pairs
  near  |dphi| < pi/8             random pairs only (control)
  perp  ||dphi| - pi/2| < pi/16   random pairs with the opposite plane preference
For n = 2 the UE modulation is the same at dphi = 0 and pi, so random pairs (and their in-plane preference) are the same
in b2b and near: the back-to-back requirement alone raises the v2. The true-dijet signal is b2b - near:
  excess rate     r_b2b - r_near (tagged jets / jets)
  excess v2       (N_b2b v2_b2b - N_near v2_near) / (N_b2b - N_near): the v2 of the jets with a true back-to-back
                  partner (statistically subtracted; shown where the excess is above EXCESS_SIG sigma
                  and at least the near-side rate)
Caveat: odd harmonics (v3, v1) make random pairs differ between 0 and pi (v3 favours the near side), so b2b - near is a
slight underestimate of the true dijets in central events.

Data: iter jets of the selected events; in-time jets ("tw": jet and partner in time) are the nominal, all jets as a
check. Overlay: iter jets with the data sEPD Q, no timing, matched to a truth jet (real jets, unquenched PYTHIA) or not
(mostly the data event's own jets); the samples weighted as in plot_jet_v2_overlay.py. The scalar product per 1%
centrality bin and the class averages are those of plot_jet_v2.py; tags use the opposite-side arm only.

Real-jet fraction: the data's excess rate over the overlay's matched-jet excess rate. For real jets in data the ratio is
below 1 (quenching of the partner, data/MC differences); 40-60% is the reference, so the ratio is also shown relative
to 40-60%.

Errors: jackknife over --groups groups (data: consecutive runs of about equal selected events; overlay: job k in group k
mod G). Data / overlay ratios: the two jackknifes in quadrature.

Outputs, under --output-dir (p: partner threshold 10, 15, 20 GeV):
  rates/P1_rates_<r>_ptmin<p>.png      tag rates (data, in time) and b2b - near: data vs overlay matched / unmatched
  v2/P2_v2_<r>_ptmin<p>.png            v2 of the tagged jets (data, in time) and the excess v2 vs the inclusive v2 and the
                                       overlay's bias of real jets
  fraction/P3_fraction_<r>_ptmin<p>.png data / overlay-matched excess rate, and relative to 40-60%
  pairs/P4_pair_dphi_<r>_ptmin<p>.png  pairs per jet vs |dphi| per pT window and class: data, overlay matched / unmatched
  csv/dijet_tags.csv                   every rate and v2 (sample, jets, radius, threshold, tag, class, window)
"""

import argparse
import concurrent.futures
import csv
import hashlib
import logging
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import uproot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mplhep as hep

logging.getLogger('matplotlib.mathtext').setLevel(logging.ERROR)

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "jets"))
from plot_jet_bkgsub_compare import save_fig                      # noqa: E402
from plot_jet_noflow_compare import parse_list_file                # noqa: E402
from plot_jet_jes_overlay import load_weights, XSEC_WIKI_OVERLAY   # noqa: E402
from plot_jet_dijet_control import RADII                           # noqa: E402
from plot_jet_v2 import prof_sums, title_bold, win_x, assign_groups, read_windows, DEFAULT_WINDOW_FILE   # noqa: E402
from plot_jet_v2_overlay import (GEN_LIST, RUN as OVL_RUN, SAMPLES, DATA_V2_CSV, job_index, strip, jk, cdiv,   # noqa: E402
                                 read_data_v2)

CACHE_VERSION = 1
DATA_LIST = Path("/sphenix/user/anarde/sEPD-Study/jetV2/12-12-26/test.list")
OVL_DIR = Path("/sphenix/user/anarde/sEPD-Study/jetV2Overlay/12-12-26-v2/output")
OVL_V2_CSV = Path("/sphenix/user/anarde/sEPD-Study/plots/Jet-Ana/jet_v2_overlay/csv/v2_overlay.csv")
OUTPUT_DIR = Path("/sphenix/user/anarde/sEPD-Study/plots/Jet-Ana/jet_v2_dijet")

JET = "iter"
TAGS = ("b2b", "near", "perp")
PTMIN = (10, 15, 20)
DATA_SELS = ("all", "tw")
SFX = {"all": "", "tw": "_tw"}
OVL_SELS = ("matched", "unmatched")
HEMIS = ("etapos", "etaneg")
OPP = {"etapos": "S", "etaneg": "N"}
N_CENT = 60
PT_LO = 10                                                 # calibrated pT axis: 1 GeV bins from 10 GeV
CENT20 = ((0, 20), (20, 40), (40, 60))
WINDOWS = ((15, 20), (20, 25), (25, 30), (30, 35), (35, 40), (40, 50), (50, 60))   # below 15 GeV: Jet10 incomplete
PAIR_WINDOWS = ((15, 20), (20, 25), (25, 30), (30, 40))
N_DPHI = 32
V2_MAX_ERR = 0.25                                          # v2 points of tagged jets with larger errors are not drawn
P2_YLIM = ((-0.3, 0.9), (-0.3, 0.6))
EXCESS_SIG = 3.0                                           # excess v2 shown where the excess rate is above this many sigma
DPHI_WIN = {"b2b": (7 * np.pi / 8, np.pi), "near": (0, np.pi / 8), "perp": (7 * np.pi / 16, 9 * np.pi / 16)}

TAG_LABEL = {"b2b": r"Back to back, $|\Delta\phi| > 7\pi/8$", "near": r"Near side, $|\Delta\phi| < \pi/8$",
             "perp": r"Perpendicular, $||\Delta\phi| - \pi/2| < \pi/16$"}
TAG_STYLE = {"b2b": dict(color="#e41a1c", fmt="o"), "near": dict(color="#377eb8", fmt="s"),
             "perp": dict(color="#4daf4a", fmt="^")}
S_DATA_TW = dict(color="black", fmt="o")
S_DATA_ALL = dict(color="0.5", fmt="o", mfc="none")
S_OVL_M = dict(color="#ff7f00", fmt="D")
S_OVL_U = dict(color="#984ea3", fmt="v", mfc="none")
FS = 20


# Input
# ---------------------------------------------------------------------------------------------------------------------

def prof_cp(h):
    """(Sum w y, Sum w) of a TProfile2D (centrality, pT) without the flow bins: (2, 60, 90)."""
    sy, _, n = prof_sums(h)
    return np.stack([strip(sy), strip(n)])


def to_win(a):
    """(..., 90 pT bins) -> (..., n_windows) summed per window of WINDOWS."""
    return np.stack([a[..., lo - PT_LO:hi - PT_LO].sum(-1) for lo, hi in WINDOWS], axis=-1)


def pair_win(h):
    """h2PairDphi (jet pT, |dphi|) -> (n_pair_windows, 32)."""
    v = h.values().astype(np.float64)
    return np.stack([v[lo - PT_LO:hi - PT_LO].sum(0) for lo, hi in PAIR_WINDOWS])


def ref_sums(h):
    sy, _, n = prof_sums(h)
    return np.stack([sy[1:-1], n[1:-1]])


def read_events(task):
    run, path = task
    try:
        with uproot.open(path) as f:
            return run, float(f["hEvent"].values()[-1])
    except (KeyError, OSError, ValueError) as e:
        print(f"Warning: run {run}: {e}, skipping")
        return run, None


def load_run(task):
    """One data run: {key: array} with keys ("ref",), ("base", r, sel), ("tag", r, sel, tag, p), ("pair", r, sel, p, ci)."""
    run, path = task
    out = {}
    with uproot.open(path) as f:
        out[("ref",)] = ref_sums(f["pQSQN_re"])
        for r in RADII:
            for s in DATA_SELS:
                x = SFX[s]
                out[("base", r, s)] = sum(to_win(prof_cp(f[f"p2uQ{OPP[h]}_re_{JET}_{r}_{h}{x}"])) for h in HEMIS)
                for t in TAGS:
                    for p in PTMIN:
                        out[("tag", r, s, t, p)] = sum(to_win(prof_cp(f[f"p2uQopp_re_{JET}_{r}_{h}_{t}_ptmin{p}{x}"])) for h in HEMIS)
                for p in PTMIN:
                    for ci, cl in enumerate(CENT20):
                        out[("pair", r, s, p, ci)] = pair_win(f[f"h2PairDphi_{JET}_{r}_ptmin{p}_cent_{cl[0]}_{cl[1]}{x}"])
    return run, out


def load_job(task):
    """One overlay job, weighted: the keys of load_run with sel = matched / unmatched."""
    path, w = task
    out = {}
    with uproot.open(path) as f:
        out[("ref",)] = w * ref_sums(f["pQSQN_re_qdata"])
        for r in RADII:
            for m in OVL_SELS:
                out[("base", r, m)] = w * sum(to_win(prof_cp(f[f"p2uQ{OPP[h]}_re_{JET}_qdata_{r}_{h}_{m}"])) for h in HEMIS)
                for t in TAGS:
                    for p in PTMIN:
                        out[("tag", r, m, t, p)] = w * to_win(prof_cp(f[f"p2uQopp_re_{JET}_qdata_{r}_{t}_ptmin{p}_{m}"]))
                for p in PTMIN:
                    for ci, cl in enumerate(CENT20):
                        out[("pair", r, m, p, ci)] = w * pair_win(f[f"h2PairDphi_{JET}_qdata_{r}_ptmin{p}_{m}_cent_{cl[0]}_{cl[1]}"])
    return out


def file_key(paths, extra):
    h = hashlib.sha1(f"v{CACHE_VERSION}|{extra}".encode())
    for p in paths:
        st = p.stat()
        h.update(f"{p}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    return h.hexdigest()[:16]


def cached(path, refresh, fn):
    if path.exists() and not refresh:
        print(f"Reading the inputs from the cache {path}")
        with path.open("rb") as fh:
            return pickle.load(fh)
    d = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump(d, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved the input cache {path}")
    return d


def load_data(files, n_groups, n_jobs, loader=load_run):
    """The data runs summed into n_groups groups of consecutive runs with about equal selected events; loader(task) ->
    (run, {key: array}) reads one run (default: the partner tags)."""
    tasks = [(run, files[run]) for run in sorted(files)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_jobs) as ex:
        ev = dict(ex.map(read_events, tasks, chunksize=8))
        runs = [run for run, _ in tasks if ev[run] is not None]
        groups = assign_groups(np.array([ev[run] for run in runs]), n_groups)
        gmap = dict(zip(runs, groups))
        grp = {}
        for i, (run, d) in enumerate(ex.map(loader, [(run, files[run]) for run in runs], chunksize=4)):
            if (i + 1) % 500 == 0:
                print(f"  read {i + 1}/{len(runs)} runs")
            for k, v in d.items():
                if k not in grp:
                    grp[k] = np.zeros((n_groups,) + v.shape)
                grp[k][gmap[run]] += v
    return {"runs": runs, "events": float(sum(ev[run] for run in runs)), "grp": grp}


def load_overlay(tasks, n_groups, n_jobs, loader=load_job):
    grp = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_jobs) as ex:
        for d, (_, g) in zip(ex.map(loader, [t for t, _ in tasks], chunksize=4), tasks):
            for k, v in d.items():
                if k not in grp:
                    grp[k] = np.zeros((n_groups,) + v.shape)
                grp[k][g] += v
    return grp


# Analysis
# ---------------------------------------------------------------------------------------------------------------------

def win_idx(lo, hi, wins=WINDOWS):
    return [i for i, w in enumerate(wins) if w[0] >= lo and w[1] <= hi]


class Tags:
    """Tag rates and v2 with the jackknife rows: every result has a leading axis of G + 1 (full, then leave-one-out).
    combine: the sels summed into "all" (overlay: matched + unmatched)."""

    def __init__(self, grp, combine=None):
        self.T = {k: np.concatenate([v.sum(0, keepdims=True), v.sum(0, keepdims=True) - v]) for k, v in grp.items()}
        self.G = next(iter(grp.values())).shape[0]
        if combine:
            for k in [k for k in self.T if len(k) > 2 and k[2] == combine[0]]:
                self.T[(k[0], k[1], "all", *k[3:])] = sum(self.T[(k[0], k[1], s, *k[3:])] for s in combine)
        ref = self.T[("ref",)]
        res = cdiv(ref[:, 0], ref[:, 1])
        self.sq = np.sqrt(np.where(res > 0, res, np.nan))                     # (G+1, 60)

    def count(self, key, cl, iw):
        return self.T[key][:, 1, cl[0]:cl[1], iw].sum(-1)

    def v2_key(self, key, cl, iw):
        """Per 1% bin: numerator / sqrt(reference flow), jet-weighted over the class."""
        t = self.T[key][:, :, cl[0]:cl[1], iw]
        with np.errstate(invalid="ignore", divide="ignore"):
            num = np.nansum(np.where(t[:, 1] > 0, t[:, 0] / self.sq[:, cl[0]:cl[1]], 0.0), axis=-1)
        return cdiv(num, t[:, 1].sum(-1))

    def key(self, r, s, t=None, p=None):
        return ("base", r, s) if t is None else ("tag", r, s, t, p)

    def v2(self, r, s, cl, iw, t=None, p=None):
        return self.v2_key(self.key(r, s, t, p), cl, iw)

    def rate(self, r, s, t, p, cl, iw):
        return cdiv(self.count(self.key(r, s, t, p), cl, iw), self.count(self.key(r, s), cl, iw))

    def excess_rate(self, r, s, p, cl, iw):
        return self.rate(r, s, "b2b", p, cl, iw) - self.rate(r, s, "near", p, cl, iw)

    def excess_v2(self, r, s, p, cl, iw):
        nb, nn = self.count(self.key(r, s, "b2b", p), cl, iw), self.count(self.key(r, s, "near", p), cl, iw)
        vb, vn = self.v2(r, s, cl, iw, "b2b", p), self.v2(r, s, cl, iw, "near", p)
        return cdiv(nb * vb - nn * vn, nb - nn)

    def pairs(self, r, s, p, ci, ipw):
        """Pairs per jet per radian vs |dphi| in a pair window: (G+1, 32)."""
        cl = CENT20[ci]
        jets = sum(self.count(self.key(r, s), cl, iw) for iw in win_idx(*PAIR_WINDOWS[ipw]))
        return cdiv(self.T[("pair", r, s, p, ci)][:, ipw], jets[:, None]) / (np.pi / N_DPHI)

    def series(self, fn, *a):
        """fn(..., iw) over WINDOWS -> (value, error, rows (G+1, n_win))."""
        rows = np.stack([fn(*a, iw) for iw in range(len(WINDOWS))], axis=-1)
        return (*jk(rows), rows)


def ratio_err(num_rows, den_rows):
    """num / den of two independent jackknifes: value and the two jackknife errors in quadrature."""
    v = cdiv(num_rows[0], den_rows[0])
    _, e1 = jk(cdiv(num_rows, den_rows[0][None]))
    _, e2 = jk(cdiv(num_rows[0][None], den_rows))
    return v, np.hypot(e1, e2)


# Plots
# ---------------------------------------------------------------------------------------------------------------------

def grid(n_rows, figsize=None):
    hep.style.use("ATLAS")
    fig, axs = plt.subplots(n_rows, 3, figsize=figsize or (28, 10 if n_rows == 1 else 15), sharex=True, sharey="row",
                            squeeze=False, gridspec_kw={"wspace": 0.05, "hspace": 0.08})
    return fig, axs


def draw(ax, x, v, e, off=0.0, xerr=None, range_err=None, max_err=None, **kw):
    """Error bars; the points with an error below range_err (all if None) set the y range (fit_rows); points with an
    error above max_err are not drawn."""
    ok = np.isfinite(v) & ((np.nan_to_num(e, nan=np.inf) <= max_err) if max_err is not None else True)
    kw.setdefault("markersize", 10)
    h = ax.errorbar(x[ok] + off, v[ok], yerr=e[ok], xerr=None if xerr is None else xerr[ok], elinewidth=1.8, capsize=0, **kw)
    sel = ok & np.isfinite(e) & ((e < range_err) if range_err is not None else True)
    ax._yv = getattr(ax, "_yv", []) + list(v[sel] - e[sel]) + list(v[sel] + e[sel])
    return h


def fit_rows(axs, zero=True, pad=0.08, ylims=None):
    for i, row in enumerate(axs):
        if ylims is not None and ylims[i] is not None:
            row[0].set_ylim(*ylims[i])
            continue
        vals = np.concatenate([np.asarray(getattr(a, "_yv", []), dtype=float) for a in row])
        vals = vals[np.isfinite(vals)]
        if not len(vals):
            continue
        lo, hi = vals.min(), vals.max()
        if zero:
            lo, hi = min(lo, 0.0), max(hi, 0.0)
        span = hi - lo or 1.0
        row[0].set_ylim(lo - pad * span, hi + pad * span)


def info_lines(fig, lines, x, y, fs):
    lines = [l for l in lines if l is not None]
    lines[0] = rf"$\bf{{{title_bold(lines[0])}}}$"
    fig.text(x, y, "\n".join(lines), transform=fig.transFigure, ha="left", va="top", fontsize=fs, linespacing=1.35)


def finish(fig, axs, c, r, ylabels, lines, handles, labels, xlabel=r"Jet $p_{T}^{\mathrm{calib}}$ [GeV]",
           xlim=(WINDOWS[0][0], WINDOWS[-1][1]), xticks=(20, 30, 40, 50), zero_line=True, fs=FS):
    for i, row in enumerate(axs):
        for ax, cl in zip(row, CENT20):
            if zero_line:
                ax.axhline(0, color="gray", linestyle=":")
            ax.set_xlim(*xlim)
            ax.set_xticks(xticks)
            ax.tick_params(labelsize=20)
            if i == 0:
                ax.set_title(f"{cl[0]}-{cl[1]}%", fontsize=28, weight="bold", pad=10)
            if i == len(axs) - 1:
                ax.set_xlabel(xlabel, fontsize=26)
        row[0].set_ylabel(ylabels[i], fontsize=26)
    fig.subplots_adjust(left=0.06, right=0.74, bottom=0.08 if len(axs) > 1 else 0.1, top=0.93)
    leg = fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.755, 0.93), fontsize=fs, frameon=False,
                     handletextpad=0.3, borderaxespad=0)
    fig.canvas.draw()
    top = leg.get_window_extent().transformed(fig.transFigure.inverted()).y0 - 0.02
    info_lines(fig, lines, 0.76, top, fs)
    fig.text(0.755, 0.965, rf"{len(c.runs)} runs ({min(c.runs)}–{max(c.runs)}), $R = {RADII[r]['r']:g}$", ha="left", va="bottom",
             fontsize=18)


def partner_line(p):
    return rf"Partner: $p_{{T}}^{{\mathrm{{calib}}}} \geq {p}$ GeV, $|\Delta\eta| > 0.6$"


def common_lines(c, r):
    w = c.windows.get(r)
    tl = rf"$t - t_{{0}} - f(x) \in [{w[0]:.2f}, {w[1]:.2f}]$ ns" if w else "the dijet window"
    return ["Data: iter jets, in time", f"({tl}), partner in time", "",
            "Overlay: PYTHIA8 Jet10 + Jet20", f"in data (run {OVL_RUN}), no timing;", "matched = real jets"]


def plot_p1(c, r, p):
    x, xw = win_x(WINDOWS)
    fig, axs = grid(2)
    handles, labels = [], []
    for j, cl in enumerate(CENT20):
        for i, t in enumerate(TAGS):
            v, e, _ = c.d.series(c.d.rate, r, "tw", t, p, cl)
            h = draw(axs[0, j], x, v, e, off=(i - 1) * 0.4, xerr=xw if i == 0 else None, range_err=0.05, **TAG_STYLE[t])
            if j == 0:
                handles.append(h)
                labels.append(f"Data: {TAG_LABEL[t]}")
        for i, (tg, s, sty, lab) in enumerate(((c.d, "tw", S_DATA_TW, "Data b2b $-$ near, in time"),
                                               (c.d, "all", S_DATA_ALL, "Data b2b $-$ near, all jets"),
                                               (c.o, "matched", S_OVL_M, "Overlay b2b $-$ near, matched"),
                                               (c.o, "unmatched", S_OVL_U, "Overlay b2b $-$ near, unmatched"))):
            v, e, _ = tg.series(tg.excess_rate, r, s, p, cl)
            h = draw(axs[1, j], x, v, e, off=(i - 1.5) * 0.4, range_err=0.08, **sty)
            if j == 0:
                handles.append(h)
                labels.append(lab)
    fit_rows(axs)
    lines = ["Partner tag rates", partner_line(p), "Top: data, in-time jets", "Bottom: b2b $-$ near (true dijets)", "",
             *common_lines(c, r), "", "Jackknife errors"]
    finish(fig, axs, c, r, ["Tagged jets / jets", "b2b $-$ near"], lines, handles, labels, fs=19)
    save_fig(fig, c.out / f"rates/P1_rates_{r}_ptmin{p}.png", c.save_pdf)
    plt.close(fig)


def excess_ok(tg, r, s, p, cl):
    """Windows where the excess v2 is meaningful: excess above EXCESS_SIG sigma and at least the random pairs (b2b >=
    2 near), because a small excess over a large random-pair rate is dominated by the near/away difference of the random
    pairs (odd harmonics)."""
    v, e, _ = tg.series(tg.excess_rate, r, s, p, cl)
    near = tg.series(tg.rate, r, s, "near", p, cl)[0]
    return (v > EXCESS_SIG * e) & (v >= near)


def plot_p2(c, r, p):
    x, xw = win_x(WINDOWS)
    fig, axs = grid(2)
    handles, labels = [], []
    for j, cl in enumerate(CENT20):
        v, e, _ = c.d.series(c.d.v2, r, "tw", cl)
        h = draw(axs[0, j], x, v, e, off=-0.6, xerr=xw, **S_DATA_TW)
        draw(axs[1, j], x, v, e, off=-0.6, xerr=xw, **S_DATA_TW)
        if j == 0:
            handles.append(h)
            labels.append("Data: all in-time jets")
        for i, t in enumerate(TAGS):
            v, e, _ = c.d.series(lambda r_, s_, cl_, iw, t=t: c.d.v2(r_, s_, cl_, iw, t, p), r, "tw", cl)
            h = draw(axs[0, j], x, v, e, off=(i - 0.5) * 0.4, max_err=V2_MAX_ERR, **TAG_STYLE[t])
            if j == 0:
                handles.append(h)
                labels.append(f"Data: {TAG_LABEL[t]}")
        # Excess v2: data and the overlay's real jets, against the inclusive v2
        ok = excess_ok(c.d, r, "tw", p, cl)
        v, e, _ = c.d.series(c.d.excess_v2, r, "tw", p, cl)
        h1 = draw(axs[1, j], x[ok], v[ok], e[ok], off=-0.2, max_err=V2_MAX_ERR, fmt="*", color="#e41a1c", markersize=18)
        ok = excess_ok(c.o, r, "matched", p, cl)
        v, e, _ = c.o.series(c.o.excess_v2, r, "matched", p, cl)
        h3 = draw(axs[1, j], x[ok], v[ok], e[ok], off=0.3, max_err=V2_MAX_ERR, **S_OVL_M)
        v, e, _ = c.o.series(c.o.v2, r, "matched", cl)
        h4 = draw(axs[1, j], x, v, e, off=0.6, max_err=V2_MAX_ERR, **{**S_OVL_M, "mfc": "none"})
        if j == 0:
            handles += [h1, h3, h4]
            labels += ["Data: b2b $-$ near (true dijets)", "Overlay matched: b2b $-$ near (bias)", "Overlay matched: all jets (bias)"]
    fit_rows(axs, ylims=P2_YLIM)
    lines = ["Jet v2 of the tagged jets", partner_line(p), "",
             r"b2b $-$ near: $(N_{b} v_{2}^{b} - N_{n} v_{2}^{n}) / (N_{b} - N_{n})$,",
             rf"shown where the excess is $> {EXCESS_SIG:g}\sigma$", "and at least the near-side rate", f"Errors above {V2_MAX_ERR:g}: not shown", "",
             "Black: all in-time jets (both rows)", "", *common_lines(c, r), "",
             r"SP: opposite-side $Q$, sEPD", "Jackknife errors"]
    finish(fig, axs, c, r, [r"Jet $v_{2}\{\mathrm{SP}\}$", r"Jet $v_{2}\{\mathrm{SP}\}$"], lines, handles, labels, fs=18)
    save_fig(fig, c.out / f"v2/P2_v2_{r}_ptmin{p}.png", c.save_pdf)
    plt.close(fig)


def fraction_rows(c, r, s, p, cl):
    _, _, dr = c.d.series(c.d.excess_rate, r, s, p, cl)
    _, _, orr = c.o.series(c.o.excess_rate, r, "matched", p, cl)
    return dr, orr


def plot_p3(c, r, p):
    x, xw = win_x(WINDOWS)
    fig, axs = grid(2)
    handles, labels = [], []
    ref = {s: fraction_rows(c, r, s, p, CENT20[-1]) for s in DATA_SELS}
    for j, cl in enumerate(CENT20):
        for i, (s, sty, lab) in enumerate((("tw", S_DATA_TW, "Data in time / overlay matched"),
                                           ("all", S_DATA_ALL, "Data all jets / overlay matched"))):
            dr, orr = fraction_rows(c, r, s, p, cl)
            v, e = ratio_err(dr, orr)
            h = draw(axs[0, j], x, v, e, off=(i - 0.5) * 0.4, xerr=xw if i == 0 else None, range_err=0.4, **sty)
            # relative to 40-60%: (d / o) / (d_ref / o_ref), data and overlay jackknifes in quadrature
            dref, oref = ref[s]
            num, den = cdiv(dr, dref), cdiv(orr, oref)
            v, e = ratio_err(num, den)
            draw(axs[1, j], x, v, e, off=(i - 0.5) * 0.4, range_err=0.5, **sty)
            if j == 0:
                handles.append(h)
                labels.append(lab)
    for ax in axs.flat:
        ax.axhline(1, color="gray", linestyle="--")
    fit_rows(axs)
    lines = ["Dijet excess, data over real jets", partner_line(p), "Excess = b2b $-$ near tag rate", "",
             "Bottom: relative to 40-60%", "(the reference for real jets)", "", *common_lines(c, r), "",
             "Jackknife errors (data and", "overlay in quadrature)"]
    finish(fig, axs, c, r, ["Data / overlay", "Relative to 40-60%"], lines, handles, labels, fs=19)
    save_fig(fig, c.out / f"fraction/P3_fraction_{r}_ptmin{p}.png", c.save_pdf)
    plt.close(fig)


def plot_p4(c, r, p):
    edges = np.linspace(0, np.pi, N_DPHI + 1)
    xc = 0.5 * (edges[1:] + edges[:-1])
    fig, axs = grid(len(PAIR_WINDOWS), figsize=(28, 22))
    handles, labels = [], []
    for k in range(len(PAIR_WINDOWS)):
        for j, ci in enumerate(range(len(CENT20))):
            ax = axs[k, j]
            for t, (a, b) in DPHI_WIN.items():
                ax.axvspan(a, b, color=TAG_STYLE[t]["color"], alpha=0.08, linewidth=0)
            v, e = jk(c.d.pairs(r, "tw", p, ci, k))
            h1 = draw(ax, xc, v, e, markersize=7, **S_DATA_TW)
            hs = []
            for s, sty, ls in (("matched", S_OVL_M, "-"), ("unmatched", S_OVL_U, "--")):
                v, e = jk(c.o.pairs(r, s, p, ci, k))
                hs.append(ax.stairs(v, edges, color=sty["color"], linewidth=2.5, linestyle=ls))
                ax._yv = getattr(ax, "_yv", []) + list(v[np.isfinite(v)])
            lo, hi = PAIR_WINDOWS[k]
            ax.text(0.04, 0.93, rf"${lo} \leq p_{{T}} < {hi}$ GeV", transform=ax.transAxes, ha="left", va="top", fontsize=19)
            if k == 0 and j == 0:
                handles += [h1, *hs]
                labels += ["Data, in time (jet and partner)", "Overlay: matched (real) jets", "Overlay: unmatched jets"]
    fit_rows(axs, pad=0.1)
    for row in axs:
        lo, hi = row[0].get_ylim()
        row[0].set_ylim(0, hi + 0.25 * (hi - lo))
    lines = ["Pair azimuthal distance", partner_line(p), "Pairs per jet and radian,",
             "all partners above the threshold", "", "Shaded: b2b, near, perpendicular", "", *common_lines(c, r), "",
             "Jackknife errors"]
    finish(fig, axs, c, r, ["Pairs / jet / rad"] * len(PAIR_WINDOWS), lines, handles, labels, xlabel=r"$|\Delta\phi|$",
           xlim=(0, np.pi), xticks=(0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi), zero_line=False, fs=19)
    for ax in axs[-1]:
        ax.set_xticklabels(["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
    save_fig(fig, c.out / f"pairs/P4_pair_dphi_{r}_ptmin{p}.png", c.save_pdf)
    plt.close(fig)


# CSV and summary
# ---------------------------------------------------------------------------------------------------------------------

def write_csv(c):
    out = c.out / "csv"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for sample, tg, sels in (("data", c.d, DATA_SELS), ("overlay", c.o, ("matched", "unmatched", "all"))):
        for s in sels:
            for r in RADII:
                for cl in CENT20:
                    for iw, w in enumerate(WINDOWS):
                        base = {"sample": sample, "jets": s, "radius": r, "cent_lo": cl[0], "cent_hi": cl[1], "pt_lo": w[0], "pt_hi": w[1]}
                        n = tg.count(tg.key(r, s), cl, iw)[0]
                        v, e = jk(tg.v2(r, s, cl, iw))
                        rows.append({**base, "ptmin": "", "tag": "none", "jets_count": n, "rate": 1.0, "rate_err": 0.0, "v2": v, "v2_err": e})
                        for p in PTMIN:
                            for t in TAGS:
                                rv, re_ = jk(tg.rate(r, s, t, p, cl, iw))
                                v, e = jk(tg.v2(r, s, cl, iw, t, p))
                                rows.append({**base, "ptmin": p, "tag": t, "jets_count": tg.count(tg.key(r, s, t, p), cl, iw)[0],
                                             "rate": rv, "rate_err": re_, "v2": v, "v2_err": e})
                            rv, re_ = jk(tg.excess_rate(r, s, p, cl, iw))
                            v, e = jk(tg.excess_v2(r, s, p, cl, iw))
                            rows.append({**base, "ptmin": p, "tag": "b2b-near", "jets_count": np.nan, "rate": rv, "rate_err": re_,
                                         "v2": v, "v2_err": e})
    with (out / "dijet_tags.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"Saved: {out / 'dijet_tags.csv'}")


def read_ovl_v2(path):
    out = {}
    if not path.exists():
        return out
    with path.open() as fh:
        for row in csv.DictReader(fh):
            if (row["kind"], row["jet"], row["q"], row["match"], row["pairing"]) == ("reco", JET, "qdata", "matched", "opp"):
                out[(row["radius"], int(row["cent_lo"]), int(float(row["pt_lo"])))] = float(row["v2"])
    return out


def summary(c):
    dv2, ov2 = read_data_v2(DATA_V2_CSV), read_ovl_v2(OVL_V2_CSV)
    print("Cross-check, inclusive v2 against the earlier productions (data in time: jetV2/12-07-26 csv; overlay matched):")
    for r in RADII:
        for cl in CENT20:
            dd = [c.d.v2(r, "tw", cl, iw)[0] - dv2.get((JET, r, cl[0], w[0]), (np.nan,))[0] for iw, w in enumerate(WINDOWS)]
            oo = [c.o.v2(r, "matched", cl, iw)[0] - ov2.get((r, cl[0], w[0]), np.nan) for iw, w in enumerate(WINDOWS)]
            print(f"  {r} {cl[0]:>2}-{cl[1]:<2}: data {' '.join(f'{x:+.1e}' for x in dd)} | overlay {' '.join(f'{x:+.1e}' for x in oo)}")
    for p in PTMIN:
        print(f"Partner >= {p} GeV. Rates (data in time) b2b / near / perp; excess data tw / all / overlay matched; ratio tw;"
              " v2 data tw all / b2b / near / excess; overlay matched all / excess:")
        for r in RADII:
            for cl in CENT20:
                for iw, w in enumerate(WINDOWS[:5]):
                    rt = [jk(c.d.rate(r, "tw", t, p, cl, iw))[0] for t in TAGS]
                    ex = {k: jk(tg.excess_rate(r, s, p, cl, iw)) for k, tg, s in (("tw", c.d, "tw"), ("all", c.d, "all"), ("ovl", c.o, "matched"))}
                    ratio, rerr = ratio_err(c.d.excess_rate(r, "tw", p, cl, iw)[:, None], c.o.excess_rate(r, "matched", p, cl, iw)[:, None])
                    v = [jk(c.d.v2(r, "tw", cl, iw, t, p))[0] for t in (None, "b2b", "near")]
                    xv, xe = jk(c.d.excess_v2(r, "tw", p, cl, iw))
                    ovv = jk(c.o.v2(r, "matched", cl, iw))[0]
                    oxv, oxe = jk(c.o.excess_v2(r, "matched", p, cl, iw))
                    print(f"  {r} {cl[0]:>2}-{cl[1]:<2} {w[0]:>2}-{w[1]:<2}: " + "/".join(f"{x:.3f}" for x in rt) +
                          " | " + " ".join(f"{k} {a:+.3f}({b:.3f})" for k, (a, b) in ex.items()) +
                          f" | ratio {ratio[0]:+.2f}({rerr[0]:.2f}) | v2 " + "/".join(f"{x:+.3f}" for x in v) +
                          f" exc {xv:+.3f}({xe:.3f}) | ovl {ovv:+.3f} exc {oxv:+.3f}({oxe:.3f})")


class Ctx:
    def __init__(self, d, o, runs, out, save_pdf, windows):
        self.d, self.o, self.runs, self.out, self.save_pdf, self.windows = d, o, runs, out, save_pdf, windows


def main():
    parser = argparse.ArgumentParser(description="Dijet cross-check of the jet v2 (tasks/jet-v2-bias.md, Step 5)")
    parser.add_argument("-f", "--file", type=Path, default=DATA_LIST, help="List of Jet-V2 outputs <run>.root (default: %(default)s)")
    parser.add_argument("-i", "--overlay-dir", type=Path, default=OVL_DIR, help="Jet-V2Overlay job outputs <sample>/*.root (default: %(default)s)")
    parser.add_argument("-g", "--gen-list", type=Path, default=GEN_LIST, help="Merged f4a hist files with h_gen_integral (default: %(default)s)")
    parser.add_argument("-o", "--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory (default: %(default)s)")
    parser.add_argument("-w", "--timing-window-file", type=Path, default=DEFAULT_WINDOW_FILE, help="Timing window CSV, labels only (default: %(default)s)")
    parser.add_argument("--groups", type=int, default=20, help="Jackknife groups (default: %(default)s)")
    parser.add_argument("-j", "--jobs", type=int, default=min(8, os.cpu_count() or 1), help="Parallel workers (default: %(default)s)")
    parser.add_argument("--save-pdf", action="store_true", help="Save PDF versions in addition to PNG")
    parser.add_argument("--refresh-cache", action="store_true", help="Reread the ROOT files and overwrite the caches")
    args = parser.parse_args()

    files = parse_list_file(args.file)
    if not files:
        sys.exit(f"No runs in {args.file}")
    key = file_key([files[r] for r in sorted(files)], f"data|G{args.groups}")
    data = cached(args.output_dir / "cache" / f"data_{key}.pkl", args.refresh_cache, lambda: load_data(files, args.groups, args.jobs))
    print(f"Data: {len(data['runs'])} runs, {data['events']:.4g} selected events")

    gen = {}
    for line in args.gen_list.read_text().split():
        m = re.findall(r"[Jj]et(\d+)", line)
        if m:
            gen[f"Jet{m[-1]}"] = Path(line)
    weights = load_weights(gen, SAMPLES, "wiki", XSEC_WIKI_OVERLAY, {})
    tasks = []
    for s in SAMPLES:
        jobs = sorted((args.overlay_dir / s).glob("*.root"), key=job_index)
        if not jobs:
            sys.exit(f"No job outputs in {args.overlay_dir / s}")
        print(f"{s}: {len(jobs)} jobs, weight {weights[s]:.4e} pb")
        tasks += [((pth, weights[s]), job_index(pth) % args.groups) for pth in jobs]
    key = file_key([t[0][0] for t in tasks], f"overlay|G{args.groups}|" + "|".join(f"{weights[s]:.6e}" for s in SAMPLES))
    ovl = cached(args.output_dir / "cache" / f"overlay_{key}.pkl", args.refresh_cache, lambda: load_overlay(tasks, args.groups, args.jobs))

    c = Ctx(Tags(data["grp"]), Tags(ovl, combine=OVL_SELS), data["runs"], args.output_dir, args.save_pdf,
            read_windows(args.timing_window_file))
    summary(c)
    for r in RADII:
        for p in PTMIN:
            plot_p1(c, r, p)
            plot_p2(c, r, p)
            plot_p3(c, r, p)
            plot_p4(c, r, p)
    write_csv(c)


if __name__ == "__main__":
    main()
