#!/usr/bin/env python3
"""Hard-core check of the jet v2 (tasks/jet-v2-bias.md, Step 3), from the leading-tower hists of the Jet-V2 data
production and of the Jet-V2Overlay production (thresholds in macros/analysis/JetCore.h).

A jet passes a threshold t (3, 4, 5, 6 GeV) if its leading constituent tower (the highest-pT tower after the UE
subtraction, in one calorimeter layer) has pT >= t. Real jets carry a hard core, UE fluctuations do not, so the cut
raises the real-jet share of a window. The checks:
  v2 vs threshold       data (in time) and the overlay's matched (real) jets, whose v2 is the bias (truth v2 = 0): a
                        cut that removes fakes lowers the data v2; the overlay shows whether the cut itself biases real jets
  pass fractions        data vs real jets (overlay matched) and the overlay's unmatched jets. The ratio data / real jets
                        is an upper bound on the real-jet fraction f of the data window: data = f e_real + (1 - f) e_fake
                        with e_fake >= 0, and it falls toward f as the threshold rises (e_fake / e_real falls)
  flow - no flow        the energy-scale bias measured in data (iter - iternf v2), vs the threshold
  efficiency vs truth   pass fraction of the matched jets vs truth pT at fixed reco pT (removes the low-truth jets?)
  leading-tower pT      distributions per jet: data, matched, unmatched
The real-jet efficiency is that of the PYTHIA spectrum: the data's steeper spectrum puts lower-truth jets into a reco
window, whose efficiency is lower, so the bound is conservative (too high) where the data are steep.

Data: iter jets (and iternf for flow - no flow) of the selected events, in time (nominal) and all jets. Overlay: iter and
iternf jets with the data sEPD Q, no timing, samples weighted as in plot_jet_v2_overlay.py. SP as plot_jet_v2.py (per 1%
bin over sqrt(reference flow), opposite-side arm). Errors: jackknife over --groups groups (data: run groups; overlay: job
groups), the two in quadrature for data / overlay ratios.

Outputs, under --output-dir:
  v2/C1_v2_vs_threshold_<r>.png        v2 vs threshold per pT window: data in time, overlay matched
  fraction/C2_pass_<r>.png             pass fractions vs pT and the upper bound on the real-jet fraction
  noflow/C3_gap_vs_threshold_<r>.png   flow - no flow vs threshold: data in time, overlay matched
  truth/C4_eff_truth_<r>.png           matched-jet pass fraction vs truth pT, per reco window
  qa/C5_lead_pt_<r>.png                leading-tower pT per jet: data, overlay matched / unmatched
  fraction/C6_tail_ratio_<r>.png       data / real-jet share of jets with a leading tower above t, for t up to 12 GeV (from
                                       the QA hists): fakes do not reach the tail, so the ratio falls to the real-jet fraction
  csv/tail_ratio.csv                   the C6 values
  csv/core.csv                         every count, pass fraction and v2 (sample, jets, type, radius, class, window, threshold)
"""

import argparse
import csv
import os
import re
import sys
from pathlib import Path

import numpy as np
import uproot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "jets"))
from plot_jet_bkgsub_compare import save_fig                      # noqa: E402
from plot_jet_noflow_compare import parse_list_file                # noqa: E402
from plot_jet_jes_overlay import load_weights, XSEC_WIKI_OVERLAY   # noqa: E402
from plot_jet_dijet_control import RADII                           # noqa: E402
from plot_jet_v2 import win_x, read_windows, DEFAULT_WINDOW_FILE   # noqa: E402
from plot_jet_v2_overlay import GEN_LIST, RUN as OVL_RUN, SAMPLES, job_index, jk, cdiv   # noqa: E402
from plot_jet_v2_dijet import (prof_cp, to_win, ref_sums, file_key, cached, load_data, load_overlay, win_idx,   # noqa: E402
                               ratio_err, grid, draw, fit_rows, finish, WINDOWS, CENT20, HEMIS, OPP, PT_LO, DATA_SELS,
                               SFX, OVL_SELS, S_DATA_TW, S_DATA_ALL, S_OVL_M, S_OVL_U)

CACHE_VERSION = 1
DATA_LIST = Path("/sphenix/user/anarde/sEPD-Study/jetV2/12-12-26-v2/test.list")
OVL_DIR = Path("/sphenix/user/anarde/sEPD-Study/jetV2Overlay/12-12-26-v3/output")
OUTPUT_DIR = Path("/sphenix/user/anarde/sEPD-Study/plots/Jet-Ana/jet_v2_core")

JETS = ("iter", "iternf")
CORE_T = (3, 4, 5, 6)                                     # JetCore::lead_pt_min
TX = np.array((0,) + CORE_T, dtype=float)                 # x of the v2-vs-threshold plots: 0 = no cut
CALOS = ("emcal", "ihcal", "ohcal")
LEAD_BIN = 0.25                                            # GeV, leading-tower pT axis of the QA hists (0-50 GeV + flow)
PLOT_WINDOWS = ((15, 20), (20, 25), (25, 30), (30, 40))
WIN_COLOR = {(15, 20): "#e41a1c", (20, 25): "#377eb8", (25, 30): "#4daf4a", (30, 40): "#984ea3"}
WIN_FMT = {(15, 20): "o", (20, 25): "s", (25, 30): "^", (30, 40): "D"}
THR_COLOR = {3: "#1b9e77", 4: "#d95f02", 5: "#7570b3", 6: "#e7298a"}
THR_FMT = {3: "o", 4: "s", 5: "^", 6: "D"}
TRUTH_EDGES = np.array([0, 5, 7, 9, 11, 13, 15, 17, 20, 25, 30, 40], dtype=float)
RECO_TRUTH_WINDOWS = ((15, 20), (20, 25), (25, 30))
TRUTH_LOW = 10                                             # GeV: low-truth share of the passing matched jets
TAIL_T = (3, 4, 5, 6, 7, 8, 10, 12)                       # leading-tower thresholds of the tail ratio (QA hists)
FS = 19


# Input
# ---------------------------------------------------------------------------------------------------------------------

def lead_win(h):
    """h2LeadPt (jet pT, leading-tower pT): (n_windows, 202), the leading-tower axis with its flow bins."""
    v = h.values(flow=True)[1:-1].astype(np.float64)
    return np.stack([v[lo - PT_LO:hi - PT_LO].sum(0) for lo, hi in WINDOWS])


def rt_win(h):
    """h2RecoTruthPt (reco pT, truth pT): (n_windows, 100 truth bins)."""
    v = h.values().astype(np.float64)
    return np.stack([v[lo - PT_LO:hi - PT_LO].sum(0) for lo, hi in WINDOWS])


def load_run(task):
    """One data run: ("ref",), ("base", jet, r, sel), ("core", jet, r, sel, t), ("lead", r, sel, class, calo)."""
    run, path = task
    out = {}
    with uproot.open(path) as f:
        out[("ref",)] = ref_sums(f["pQSQN_re"])
        for j in JETS:
            for r in RADII:
                for s in DATA_SELS:
                    x = SFX[s]
                    out[("base", j, r, s)] = sum(to_win(prof_cp(f[f"p2uQ{OPP[h]}_re_{j}_{r}_{h}{x}"])) for h in HEMIS)
                    for t in CORE_T:
                        out[("core", j, r, s, t)] = sum(to_win(prof_cp(f[f"p2uQopp_re_{j}_{r}_{h}_leadpt{t}{x}"])) for h in HEMIS)
                    if j == "iter":
                        for ci, cl in enumerate(CENT20):
                            for k in CALOS:
                                out[("lead", r, s, ci, k)] = lead_win(f[f"h2LeadPt_{j}_{r}_{k}_cent_{cl[0]}_{cl[1]}{x}"])
    return run, out


def load_job(task):
    """One overlay job, weighted: the keys of load_run with sel = matched / unmatched, and ("rt", jet, r, t, class) the
    matched jets vs (reco window, truth pT) (t = 0: all)."""
    path, w = task
    out = {}
    with uproot.open(path) as f:
        out[("ref",)] = w * ref_sums(f["pQSQN_re_qdata"])
        for j in JETS:
            for r in RADII:
                for m in OVL_SELS:
                    out[("base", j, r, m)] = w * sum(to_win(prof_cp(f[f"p2uQ{OPP[h]}_re_{j}_qdata_{r}_{h}_{m}"])) for h in HEMIS)
                    for t in CORE_T:
                        out[("core", j, r, m, t)] = w * to_win(prof_cp(f[f"p2uQopp_re_{j}_qdata_{r}_leadpt{t}_{m}"]))
                for ci, cl in enumerate(CENT20):
                    c = f"cent_{cl[0]}_{cl[1]}"
                    out[("rt", j, r, 0, ci)] = w * rt_win(f[f"h2RecoTruthPt_{j}_{r}_{c}"])
                    for t in CORE_T:
                        out[("rt", j, r, t, ci)] = w * rt_win(f[f"h2RecoTruthPt_{j}_{r}_leadpt{t}_{c}"])
                    if j == "iter":
                        for m in OVL_SELS:
                            for k in CALOS:
                                out[("lead", r, m, ci, k)] = w * lead_win(f[f"h2LeadPt_{j}_{r}_{m}_{k}_{c}"])
    return out


# Analysis
# ---------------------------------------------------------------------------------------------------------------------

class Core:
    """Counts, pass fractions and v2 with the jackknife rows (G + 1, ...). combine: the sels summed into "all"."""

    def __init__(self, grp, combine=None):
        self.T = {k: np.concatenate([v.sum(0, keepdims=True), v.sum(0, keepdims=True) - v]) for k, v in grp.items()}
        if combine:
            for k in [k for k in self.T if combine[0] in k]:
                self.T[tuple("all" if e == combine[0] else e for e in k)] = sum(
                    self.T[tuple(s if e == combine[0] else e for e in k)] for s in combine)
        ref = self.T[("ref",)]
        res = cdiv(ref[:, 0], ref[:, 1])
        self.sq = np.sqrt(np.where(res > 0, res, np.nan))                     # (G+1, 60)

    @staticmethod
    def key(j, r, s, t=0):
        return ("base", j, r, s) if not t else ("core", j, r, s, t)

    def _sum(self, j, r, s, t, cl, win):
        return self.T[self.key(j, r, s, t)][:, :, cl[0]:cl[1]][..., win_idx(*win)].sum(-1)      # (G+1, 2, bins)

    def count(self, j, r, s, t, cl, win):
        return self._sum(j, r, s, t, cl, win)[:, 1].sum(-1)

    def v2(self, j, r, s, t, cl, win):
        a = self._sum(j, r, s, t, cl, win)
        with np.errstate(invalid="ignore", divide="ignore"):
            num = np.nansum(np.where(a[:, 1] > 0, a[:, 0] / self.sq[:, cl[0]:cl[1]], 0.0), axis=-1)
        return cdiv(num, a[:, 1].sum(-1))

    def passed(self, j, r, s, t, cl, win):
        return cdiv(self.count(j, r, s, t, cl, win), self.count(j, r, s, 0, cl, win))

    def gap(self, r, s, t, cl, win):
        return self.v2("iter", r, s, t, cl, win) - self.v2("iternf", r, s, t, cl, win)

    def lead(self, r, s, ci, win):
        """Leading-tower pT per jet and GeV (0-50 GeV, without the flow bins): (G+1, 200); the overflow share."""
        a = sum(self.T[("lead", r, s, ci, k)][:, win_idx(*win)].sum(1) for k in CALOS)       # (G+1, 202)
        n = a.sum(-1, keepdims=True)
        return cdiv(a[:, 1:-1], n) / LEAD_BIN, cdiv(a[:, -1], n[:, 0])

    def tail(self, r, s, ci, win, t):
        """Share of the jets with a leading tower >= t (QA hists, the overflow included): (G+1,)."""
        a = sum(self.T[("lead", r, s, ci, k)][:, win_idx(*win)].sum(1) for k in CALOS)       # (G+1, 202)
        i0 = 1 + int(round(t / LEAD_BIN))
        return cdiv(a[:, i0:].sum(-1), a.sum(-1))

    def calo_share(self, r, s, ci, win):
        a = np.array([self.T[("lead", r, s, ci, k)][0, win_idx(*win)].sum() for k in CALOS])
        return a / a.sum()

    def eff_truth(self, j, r, t, ci, win):
        """Pass fraction of the matched jets of a reco window vs truth pT (TRUTH_EDGES): (G+1, n_truth_bins)."""
        iw = win_idx(*win)
        def reb(a):
            c = np.cumsum(np.concatenate([np.zeros((a.shape[0], 1)), a], axis=1), axis=1)
            e = TRUTH_EDGES.astype(int)
            return c[:, e[1:]] - c[:, e[:-1]]
        return cdiv(reb(self.T[("rt", j, r, t, ci)][:, iw].sum(1)), reb(self.T[("rt", j, r, 0, ci)][:, iw].sum(1)))

    def low_share(self, j, r, t, ci, win):
        a = self.T[("rt", j, r, t, ci)][0, win_idx(*win)].sum(0)
        return float(a[:TRUTH_LOW].sum() / a.sum())


def series(fn, *a, wins=WINDOWS):
    rows = np.stack([fn(*a, w) for w in wins], axis=-1)
    return (*jk(rows), rows)


# Plots
# ---------------------------------------------------------------------------------------------------------------------

def common_lines(c, r):
    w = c.windows.get(r)
    tl = rf"$t - t_{{0}} - f(x) \in [{w[0]:.2f}, {w[1]:.2f}]$ ns" if w else "the dijet window"
    return ["Data: iter jets, in time", f"({tl})", "",
            "Overlay: PYTHIA8 Jet10 + Jet20", f"in data (run {OVL_RUN}), data sEPD", "Q, no timing; matched = real jets", "",
            "Leading tower: highest-pT", "constituent tower after the UE", "subtraction, one calo layer"]


def thr_axis(axs):
    for ax in axs.flat:
        ax.set_xlim(-0.6, CORE_T[-1] + 0.6)
        ax.set_xticks(TX)
        ax.set_xticklabels(["none"] + [f"{t:g}" for t in CORE_T])


def plot_threshold(c, r, fn_data, fn_ovl, ylabels, title, extra, rel, ylims=None):
    """Two rows vs threshold, one series per pT window: data (top) and overlay matched (bottom)."""
    fig, axs = grid(2)
    handles, labels = [], []
    for j, cl in enumerate(CENT20):
        for i, w in enumerate(PLOT_WINDOWS):
            sty = dict(color=WIN_COLOR[w], fmt=WIN_FMT[w], linestyle="-", linewidth=1.5)
            off = (i - 1.5) * 0.12
            v, e = jk(np.stack([fn_data(t, cl, w) for t in TX.astype(int)], axis=-1))
            h = draw(axs[0, j], TX, v, e, off=off, range_err=0.08, **sty)
            v, e = jk(np.stack([fn_ovl(t, cl, w) for t in TX.astype(int)], axis=-1))
            draw(axs[1, j], TX, v, e, off=off, range_err=0.08, **{**sty, "mfc": "none", "linestyle": "--"})
            if j == 0:
                handles.append(h)
                labels.append(rf"${w[0]} \leq p_{{T}}^{{\mathrm{{calib}}}} < {w[1]}$ GeV")
    fit_rows(axs, ylims=ylims)
    lines = [title, *extra, "Top: data, in-time jets", "Bottom: overlay, matched jets", "(truth v2 = 0: bias only)", "",
             *common_lines(c, r), "", "Jackknife errors"]
    finish(fig, axs, c, r, ylabels, lines, handles, labels, xlabel=r"Leading tower $p_{T}$ threshold [GeV]", xlim=(-0.6, 6.6),
           xticks=TX, fs=FS)
    thr_axis(axs)
    save_fig(fig, c.out / rel, c.save_pdf)
    plt.close(fig)


def plot_c1(c, r):
    plot_threshold(c, r, lambda t, cl, w: c.d.v2("iter", r, "tw", t, cl, w), lambda t, cl, w: c.o.v2("iter", r, "matched", t, cl, w),
                   [r"Data jet $v_{2}\{\mathrm{SP}\}$", r"Real-jet bias $v_{2}$"], "Jet v2 vs the hard-core cut", [],
                   f"v2/C1_v2_vs_threshold_{r}.png")


def plot_c3(c, r):
    plot_threshold(c, r, lambda t, cl, w: c.d.gap(r, "tw", t, cl, w), lambda t, cl, w: c.o.gap(r, "matched", t, cl, w),
                   [r"Data: flow $-$ no flow", r"Overlay: flow $-$ no flow"], "Flow minus no-flow v2",
                   ["vs the hard-core cut", "(the energy-scale bias)", ""], f"noflow/C3_gap_vs_threshold_{r}.png")


def plot_c2(c, r):
    x, xw = win_x(WINDOWS)
    fig, axs = grid(2)
    handles, labels = [], []
    for j, cl in enumerate(CENT20):
        for i, t in enumerate(CORE_T):
            off = (i - 1.5) * 0.35
            sty = dict(color=THR_COLOR[t], fmt=THR_FMT[t])
            _, _, dr = series(lambda w, t=t: c.d.passed("iter", r, "tw", t, cl, w))
            _, _, orr = series(lambda w, t=t: c.o.passed("iter", r, "matched", t, cl, w))
            _, _, ur = series(lambda w, t=t: c.o.passed("iter", r, "unmatched", t, cl, w))
            v, e = jk(dr)
            h1 = draw(axs[0, j], x, v, e, off=off, xerr=xw if i == 0 else None, **sty)
            v, e = jk(orr)
            h2 = draw(axs[0, j], x, v, e, off=off, **{**sty, "mfc": "none"})
            v, e = ratio_err(dr, orr)
            draw(axs[1, j], x, v, e, off=off, range_err=0.3, **sty)
            if j == 0:
                handles += [h1, h2]
                labels += [rf"$\geq {t}$ GeV: data, in time", rf"$\geq {t}$ GeV: overlay, real jets"]
    for ax in axs[1]:
        ax.axhline(1, color="gray", linestyle="--")
    fit_rows(axs, ylims=[(0, 1.05), None])
    lines = ["Hard-core pass fractions", "Top: jets passing / all jets", "Bottom: data / real jets: upper",
             "bound on the real-jet fraction", "(fakes pass at a rate >= 0)", "", *common_lines(c, r), "", "Jackknife errors"]
    finish(fig, axs, c, r, ["Pass fraction", "Data / real jets"], lines, handles, labels, fs=17)
    save_fig(fig, c.out / f"fraction/C2_pass_{r}.png", c.save_pdf)
    plt.close(fig)


def plot_c4(c, r):
    xc = 0.5 * (TRUTH_EDGES[1:] + TRUTH_EDGES[:-1])
    xe = 0.5 * (TRUTH_EDGES[1:] - TRUTH_EDGES[:-1])
    fig, axs = grid(len(RECO_TRUTH_WINDOWS), figsize=(28, 18))
    handles, labels = [], []
    for k, w in enumerate(RECO_TRUTH_WINDOWS):
        for ci in range(len(CENT20)):
            ax = axs[k, ci]
            for i, t in enumerate(CORE_T):
                v, e = jk(c.o.eff_truth("iter", r, t, ci, w))
                h = draw(ax, xc, v, e, off=(i - 1.5) * 0.25, xerr=xe if i == 0 else None, **dict(color=THR_COLOR[t], fmt=THR_FMT[t]))
                if k == 0 and ci == 0:
                    handles.append(h)
                    labels.append(rf"Leading tower $\geq {t}$ GeV")
            ax.text(0.04, 0.93, rf"Reco ${w[0]} \leq p_{{T}}^{{\mathrm{{calib}}}} < {w[1]}$ GeV", transform=ax.transAxes, ha="left",
                    va="top", fontsize=19)
    fit_rows(axs, ylims=[(0, 1.15)] * len(RECO_TRUTH_WINDOWS))
    lines = ["Real-jet efficiency vs truth pT", "Overlay matched jets of a reco", "window: passing / all", "",
             "Overlay: PYTHIA8 Jet10 + Jet20", f"in data (run {OVL_RUN})", "", "Jackknife errors"]
    finish(fig, axs, c, r, ["Pass fraction"] * len(RECO_TRUTH_WINDOWS), lines, handles, labels, xlabel=r"Truth jet $p_{T}$ [GeV]",
           xlim=(0, 40), xticks=(0, 10, 20, 30, 40), fs=FS)
    save_fig(fig, c.out / f"truth/C4_eff_truth_{r}.png", c.save_pdf)
    plt.close(fig)


def plot_c5(c, r):
    edges = np.arange(0, 50 + LEAD_BIN / 2, LEAD_BIN)
    reb = 4                                                                  # 1 GeV bins
    e1 = edges[::reb]
    fig, axs = grid(len(PLOT_WINDOWS), figsize=(28, 22))
    handles, labels = [], []
    for k, w in enumerate(PLOT_WINDOWS):
        for ci in range(len(CENT20)):
            ax = axs[k, ci]
            for t in CORE_T:
                ax.axvline(t, color="0.85", linewidth=1, zorder=0)
            d, _ = c.d.lead(r, "tw", ci, w)
            d = d.reshape(d.shape[0], -1, reb).mean(-1)
            v, e = jk(d)
            h1 = draw(ax, 0.5 * (e1[1:] + e1[:-1]), v, e, markersize=6, **S_DATA_TW)
            hs = []
            for s, sty, ls in (("matched", S_OVL_M, "-"), ("unmatched", S_OVL_U, "--")):
                o, _ = c.o.lead(r, s, ci, w)
                o = o.reshape(o.shape[0], -1, reb).mean(-1)
                hs.append(ax.stairs(o[0], e1, color=sty["color"], linewidth=2.2, linestyle=ls))
            ax.set_yscale("log")
            ax.set_ylim(1e-4, 3)
            ax.text(0.96, 0.93, rf"${w[0]} \leq p_{{T}}^{{\mathrm{{calib}}}} < {w[1]}$ GeV", transform=ax.transAxes, ha="right", va="top",
                    fontsize=19)
            if k == 0 and ci == 0:
                handles += [h1, *hs]
                labels += ["Data, in time", "Overlay: matched (real) jets", "Overlay: unmatched jets"]
    lines = ["Leading-tower pT per jet", "1 GeV bins, normalized to the", "jets of the window", "",
             "Grey lines: the thresholds", "", *common_lines(c, r), "", "Jackknife errors (data)"]
    finish(fig, axs, c, r, ["Jets / GeV (norm.)"] * len(PLOT_WINDOWS), lines, handles, labels, xlabel=r"Leading tower $p_{T}$ [GeV]",
           xlim=(0, 25), xticks=(0, 5, 10, 15, 20, 25), zero_line=False, fs=FS)
    save_fig(fig, c.out / f"qa/C5_lead_pt_{r}.png", c.save_pdf)
    plt.close(fig)


def tail_ratio(c, r, ci, w, t):
    return ratio_err(c.d.tail(r, "tw", ci, w, t), c.o.tail(r, "matched", ci, w, t))


def plot_c6(c, r):
    x = np.array(TAIL_T, dtype=float)
    fig, axs = grid(1)
    handles, labels = [], []
    for ci in range(len(CENT20)):
        for i, w in enumerate(PLOT_WINDOWS):
            v, e = np.array([tail_ratio(c, r, ci, w, t) for t in TAIL_T]).T
            h = draw(axs[0, ci], x, v, e, off=(i - 1.5) * 0.1, range_err=0.3,
                     **dict(color=WIN_COLOR[w], fmt=WIN_FMT[w], linestyle="-", linewidth=1.5))
            if ci == 0:
                handles.append(h)
                labels.append(rf"${w[0]} \leq p_{{T}}^{{\mathrm{{calib}}}} < {w[1]}$ GeV")
    for ax in axs.flat:
        ax.axhline(1, color="gray", linestyle="--")
    fit_rows(axs, ylims=[(0, 1.5)])
    lines = ["Data / real jets in the tail", "Share of jets with a leading tower", r"$\geq$ threshold: data (in time) over", "overlay matched jets", "",
             "Fakes do not reach the tail: the", "ratio falls to the real-jet fraction", "(an upper bound at every threshold)", "",
             *common_lines(c, r), "", "Jackknife errors (data and", "overlay in quadrature)"]
    finish(fig, axs, c, r, ["Data / real jets"], lines, handles, labels, xlabel=r"Leading tower $p_{T}$ threshold [GeV]", xlim=(2.5, 12.5),
           xticks=TAIL_T, fs=FS)
    save_fig(fig, c.out / f"fraction/C6_tail_ratio_{r}.png", c.save_pdf)
    plt.close(fig)


def write_tail_csv(c):
    out = c.out / "csv"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in RADII:
        for ci, cl in enumerate(CENT20):
            for w in WINDOWS:
                for t in TAIL_T:
                    dv, de = jk(c.d.tail(r, "tw", ci, w, t))
                    ov, oe = jk(c.o.tail(r, "matched", ci, w, t))
                    rv, re_ = tail_ratio(c, r, ci, w, t)
                    rows.append({"radius": r, "cent_lo": cl[0], "cent_hi": cl[1], "pt_lo": w[0], "pt_hi": w[1], "lead_pt_min": t,
                                 "data": dv, "data_err": de, "real": ov, "real_err": oe, "ratio": rv, "ratio_err": re_})
    with (out / "tail_ratio.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"Saved: {out / 'tail_ratio.csv'}")


# CSV and summary
# ---------------------------------------------------------------------------------------------------------------------

def write_csv(c):
    out = c.out / "csv"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for sample, tg, sels in (("data", c.d, DATA_SELS), ("overlay", c.o, ("matched", "unmatched", "all"))):
        for s in sels:
            for j in JETS:
                for r in RADII:
                    for cl in CENT20:
                        for w in WINDOWS:
                            for t in TX.astype(int):
                                pv, pe = jk(tg.passed(j, r, s, t, cl, w)) if t else (1.0, 0.0)
                                v, e = jk(tg.v2(j, r, s, t, cl, w))
                                rows.append({"sample": sample, "jets": s, "jet": j, "radius": r, "cent_lo": cl[0], "cent_hi": cl[1],
                                             "pt_lo": w[0], "pt_hi": w[1], "lead_pt_min": t, "count": tg.count(j, r, s, t, cl, w)[0],
                                             "pass": pv, "pass_err": pe, "v2": v, "v2_err": e})
    with (out / "core.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"Saved: {out / 'core.csv'}")


def summary(c):
    for r in RADII:
        print(f"== {r}: per class and window, thresholds none/3/4/5/6")
        for ci, cl in enumerate(CENT20):
            for w in PLOT_WINDOWS:
                f = lambda a: "/".join(f"{x:+.3f}" if abs(x) < 10 else " nan " for x in a)   # noqa: E731
                dv = [jk(c.d.v2("iter", r, "tw", t, cl, w)) for t in TX.astype(int)]
                ov = [jk(c.o.v2("iter", r, "matched", t, cl, w)) for t in TX.astype(int)]
                dg = [jk(c.d.gap(r, "tw", t, cl, w))[0] for t in TX.astype(int)]
                og = [jk(c.o.gap(r, "matched", t, cl, w))[0] for t in TX.astype(int)]
                dp = [jk(c.d.passed("iter", r, "tw", t, cl, w))[0] for t in CORE_T]
                op = [jk(c.o.passed("iter", r, "matched", t, cl, w))[0] for t in CORE_T]
                up = [jk(c.o.passed("iter", r, "unmatched", t, cl, w))[0] for t in CORE_T]
                print(f"  {cl[0]:>2}-{cl[1]:<2} {w[0]:>2}-{w[1]:<2}: data v2 {f([a for a, _ in dv])} (err {dv[0][1]:.3f}..{dv[-1][1]:.3f})"
                      f" | ovl bias {f([a for a, _ in ov])} (err {ov[0][1]:.3f}..{ov[-1][1]:.3f})")
                print(f"         gap data {f(dg)} ovl {f(og)} | pass data {'/'.join(f'{x:.3f}' for x in dp)} real {'/'.join(f'{x:.3f}' for x in op)}"
                      f" unm {'/'.join(f'{x:.3f}' for x in up)} | data/real {'/'.join(f'{a / b:.2f}' for a, b in zip(dp, op))}")
            for w in PLOT_WINDOWS:
                rr = [tail_ratio(c, r, ci, w, t) for t in TAIL_T]
                print(f"  {cl[0]:>2}-{cl[1]:<2} {w[0]:>2}-{w[1]:<2}: tail data/real for t = {'/'.join(f'{t:g}' for t in TAIL_T)}: "
                      + " ".join(f"{a:.2f}({b:.2f})" for a, b in rr))
            for w in RECO_TRUTH_WINDOWS[:2]:
                print(f"  {cl[0]:>2}-{cl[1]:<2} reco {w[0]}-{w[1]}: matched truth < {TRUTH_LOW} GeV share, none/3/4/5/6: "
                      + "/".join(f"{c.o.low_share('iter', r, t, ci, w):.2f}" for t in TX.astype(int))
                      + f" | leading tower in EMCal/IHCal/OHCal, data: {'/'.join(f'{x:.2f}' for x in c.d.calo_share(r, 'tw', ci, w))}"
                      + f", real: {'/'.join(f'{x:.2f}' for x in c.o.calo_share(r, 'matched', ci, w))}")


class Ctx:
    def __init__(self, d, o, runs, out, save_pdf, windows):
        self.d, self.o, self.runs, self.out, self.save_pdf, self.windows = d, o, runs, out, save_pdf, windows


def main():
    parser = argparse.ArgumentParser(description="Hard-core check of the jet v2 (tasks/jet-v2-bias.md, Step 3)")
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
    key = file_key([files[r] for r in sorted(files)], f"core-data|v{CACHE_VERSION}|G{args.groups}")
    data = cached(args.output_dir / "cache" / f"data_{key}.pkl", args.refresh_cache,
                  lambda: load_data(files, args.groups, args.jobs, loader=load_run))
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
    key = file_key([t[0][0] for t in tasks], f"core-overlay|v{CACHE_VERSION}|G{args.groups}|" + "|".join(f"{weights[s]:.6e}" for s in SAMPLES))
    ovl = cached(args.output_dir / "cache" / f"overlay_{key}.pkl", args.refresh_cache,
                 lambda: load_overlay(tasks, args.groups, args.jobs, loader=load_job))

    c = Ctx(Core(data["grp"]), Core(ovl, combine=OVL_SELS), data["runs"], args.output_dir, args.save_pdf,
            read_windows(args.timing_window_file))
    summary(c)
    for r in RADII:
        plot_c1(c, r)
        plot_c2(c, r)
        plot_c3(c, r)
        plot_c4(c, r)
        plot_c5(c, r)
        plot_c6(c, r)
    write_csv(c)
    write_tail_csv(c)


if __name__ == "__main__":
    main()
