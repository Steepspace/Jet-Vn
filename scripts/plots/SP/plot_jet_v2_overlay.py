#!/usr/bin/env python3
"""Jet v2 bias in the data+MC overlay (tasks/jet-v2-bias.md, Step 2), from the jetV2Overlay production
(macros/analysis/Jet-V2Overlay.C, one output per job and pT-hat sample).

The PYTHIA jets are embedded at random angles to the data event plane, so their true v2 is 0: the v2 of the reco jets is
the bias of the measurement. The scalar product is that of plot_jet_v2.py: per 1% centrality bin, the numerator <u Q_opp*>
(eta > 0 jets with Q_S, eta < 0 jets with Q_N) over the square root of the reference flow <Q_S Q_N*> of the same Q,
summed over the bins of a class with the jets as weights.

Samples: Jet10 and Jet20 of overlay run 72955, each in its leading truth R = 0.4 jet pT window (Jet10 [10, 25), Jet20
[25, inf) GeV, applied in the macro), weighted per event with the wiki cross section / NEvents_job of the f4a hist files
(load_weights of plot_jet_jes_overlay.py, as the JES overlay). Every sum (numerator, jets, reference flow) is weighted.
The windows start at 15 GeV: below, the reco jets come partly from truth jets below the Jet10 generator threshold.

Jet type x Q pairs (Jet-V2Overlay.C):
  iter    x data Q        flow subtraction with the data sEPD plane: the bias without non-flow (the main bias)
  iteremb x data+MC Q     flow subtraction and Q of the data+MC sEPD: as in data (bias + non-flow of the embedded event)
  iter    x data+MC Q     with the previous one: the subtraction plane vs the Q
  iternf  x data Q        no flow subtraction
Jets: matched (to a truth jet of pT >= 5 GeV, Delta R < 0.75 R), unmatched (fakes and the data event's own jets), all.
The unmatched jets at low pT are mostly the data event's own jets (47% of the R = 0.2 jets at 15-20 GeV, 0-20%; pure UE
fakes are <~1% there, Step 1), which carry the data's v2: the matched jets are the clean bias of real jets, and O2 / O3
use them.
Truth jets: with the data Q a closure test (0), with the data+MC Q the non-flow of the embedded event alone.

Errors: jackknife over --groups groups of jobs (job k of each sample in group k mod G), so the correlation between the jets
of one event (one Q) and the reference flow are included.

Comparisons: the data in-time iter v2 (csv/v2.csv of plot_jet_v2.py) and the Step 1 random-cone prediction
(csv/v2_bias_prediction.csv of plot_jet_rcone.py).

Outputs, under --output-dir:
  bias/O1_bias_<r>.png           v2 of the reco jets (all, matched, unmatched) vs pT window per 20% class, with the data
                                 v2 and the Step 1 prediction
  nonflow/O2_nonflow_<r>.png     the jet type x Q pairs (matched jets), and their differences to iter x data Q (jackknife of the difference)
  noflow/O3_noflow_<r>.png       the no-flow bias (matched jets) and the flow - no flow difference: overlay, data and Step 1 prediction
  truth/O4_truth_closure.png     truth-jet v2 with both Q, both radii
  qa/Q1_reference_flow.png       sqrt of the reference flow per 1% bin, data and data+MC sEPD
  qa/Q2_unmatched_fraction.png   share of unmatched reco jets vs pT window
  csv/v2_overlay.csv             every v2 (kind, jet, Q, radius, match, pairing, class, window)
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
from plot_jet_noflow_compare import add_header                     # noqa: E402
from plot_jet_jes_overlay import load_weights, XSEC_WIKI_OVERLAY   # noqa: E402
from plot_jet_dijet_control import RADII                           # noqa: E402
from plot_jet_v2 import PT_WINDOWS, prof_sums, title_bold, win_x   # noqa: E402

CACHE_VERSION = 1
PROD = Path("/sphenix/user/anarde/sEPD-Study/jetV2Overlay/12-12-26")
GEN_LIST = Path("/sphenix/user/anarde/sEPD-Study/f4a_bkgsub/12-02-26-overlay-72955-flow/test.list")
DATA_V2_CSV = Path("/sphenix/user/anarde/sEPD-Study/plots/Jet-Ana/jet_v2/csv/v2.csv")
STEP1_CSV = Path("/sphenix/user/anarde/sEPD-Study/plots/Jet-Ana/jet_rcone/csv/v2_bias_prediction.csv")
OUTPUT_DIR = Path("/sphenix/user/anarde/sEPD-Study/plots/Jet-Ana/jet_v2_overlay")
RUN = 72955

SAMPLES = ("Jet10", "Jet20")
JETS = ("iter", "iteremb", "iternf")
QS = ("qdata", "qemb")
COMBOS = (("iter", "qdata"), ("iteremb", "qemb"), ("iter", "qemb"), ("iternf", "qdata"))
MATCHES = ("matched", "unmatched")
MATCH_SETS = {"all": MATCHES, "matched": ("matched",), "unmatched": ("unmatched",)}
HEMIS = ("etapos", "etaneg")
OPP = {"etapos": "S", "etaneg": "N"}
SAME = {"etapos": "N", "etaneg": "S"}
ARMS = ("S", "N")

N_CENT = 60
RECO_PT_LO = 10                                            # reco calibrated pT axis: 1 GeV bins from 10 GeV
TRUTH_PT_LO = 0                                            # truth pT axis: 1 GeV bins from 0 GeV
CENT20 = ((0, 20), (20, 40), (40, 60))
WINDOWS = tuple(w for w in PT_WINDOWS if w[0] >= 15)       # 15-20 ... 50-60 GeV

COMBO_LABEL = {("iter", "qdata"): "Data sEPD plane and Q (bias only)",
               ("iteremb", "qemb"): "Data+MC sEPD plane and Q (as in data)",
               ("iter", "qemb"): r"Data sEPD plane, data+MC sEPD Q",
               ("iternf", "qdata"): "No flow subtraction, data sEPD Q"}
COMBO_STYLE = {("iter", "qdata"): dict(color="black", fmt="o"), ("iteremb", "qemb"): dict(color="#e41a1c", fmt="s"),
               ("iter", "qemb"): dict(color="#377eb8", fmt="D"), ("iternf", "qdata"): dict(color="#4daf4a", fmt="^")}
MATCH_STYLE = {"all": dict(color="black", fmt="o", label="All reco jets"),
               "matched": dict(color="#e41a1c", fmt="s", mfc="none", label="Matched to a truth jet"),
               "unmatched": dict(color="#377eb8", fmt="^", mfc="none", label="Unmatched (mostly the data event's own jets)")}
YLIM = (-0.2, 0.5)
O3_YLIM = {"r02": ((-0.12, 0.38), (-0.35, 0.1)), "r03": ((-0.12, 0.45), (-0.45, 0.1))}   # (top, bottom) of O3
OVERLAY_LINES = ["PYTHIA8 Jet10 + Jet20 in data", rf"(run {RUN}), embedded at random", r"angles: true $v_{2} = 0$"]
EVENT_LINES = [r"$|z| < 10$ cm & MB, Good Calo-Cent", r"Calibrated sEPD $Q$, no flow failure", r"$|v_{2}^{\mathrm{calo}}| < 0.48$"]
SP_LINES = [r"SP: $\eta_{\mathrm{jet}} > 0$ with $Q_{S}$,", r"$\eta_{\mathrm{jet}} < 0$ with $Q_{N}$"]


# Input
# ---------------------------------------------------------------------------------------------------------------------

def job_index(path):
    m = re.search(r"_part_(\d+)\.root$", path.name)
    return int(m.group(1)) if m else 0


def strip(a):
    """Drop the flow bins of every axis."""
    return a[tuple(slice(1, -1) for _ in range(a.ndim))]


def load_job(task):
    """The weighted sums of one job: {key: (2, ...) = (Sum w y, Sum w)} of the profiles used, and the events."""
    path, w = task
    out = {}
    with uproot.open(path) as f:
        out[("cent",)] = w * strip(f["hCentrality"].values(flow=True).astype(np.float64))
        for q in QS:
            sy, _, n = prof_sums(f[f"pQSQN_re_{q}"])
            out[("ref", q)] = w * np.stack([strip(sy), strip(n)])
        for jet, q in COMBOS:
            for r in RADII:
                for h in HEMIS:
                    for a in ARMS:
                        for m in MATCHES:
                            sy, _, n = prof_sums(f[f"p2uQ{a}_re_{jet}_{q}_{r}_{h}_{m}"])
                            out[("reco", jet, q, r, h, a, m)] = w * np.stack([strip(sy), strip(n)])
        for q in QS:
            for r in RADII:
                for h in HEMIS:
                    for a in ARMS:
                        sy, _, n = prof_sums(f[f"p2uQ{a}_re_truth_{q}_{r}_{h}"])
                        out[("truth", q, r, h, a)] = w * np.stack([strip(sy), strip(n)])
    return out


def cache_key(tasks, n_groups):
    h = hashlib.sha1(f"v{CACHE_VERSION}:{n_groups}".encode())
    for (path, w), g in tasks:
        st = path.stat()
        h.update(f"{path}:{st.st_size}:{st.st_mtime_ns}:{w}:{g}".encode())
    return h.hexdigest()[:16]


def load_inputs(tasks, n_groups, n_jobs):
    """Sum the jobs into n_groups groups: {key: (n_groups, 2, ...)}."""
    grp = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_jobs) as ex:
        for i, (d, (_, g)) in enumerate(zip(ex.map(load_job, [t for t, _ in tasks], chunksize=4), tasks)):
            if (i + 1) % 50 == 0:
                print(f"  read {i + 1}/{len(tasks)} jobs")
            for k, v in d.items():
                if k not in grp:
                    grp[k] = np.zeros((n_groups,) + v.shape)
                grp[k][g] += v
    return grp


# Analysis
# ---------------------------------------------------------------------------------------------------------------------

def cdiv(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b != 0, a / np.where(b != 0, b, 1), np.nan)


def jk(rows):
    """(value, error) from the jackknife rows (G + 1, ...): the full sample first, then leave-one-out."""
    full, loo = rows[0], rows[1:]
    g = len(loo)
    with np.errstate(invalid="ignore"):
        err = np.sqrt((g - 1) / g * np.nansum((loo - np.nanmean(loo, axis=0)) ** 2, axis=0))
    return full, np.where(np.isfinite(full), err, np.nan)


class SPO:
    """The SP terms with the jackknife rows: every array has a leading axis of G + 1 (full, then leave-one-out)."""

    def __init__(self, grp):
        self.G = next(iter(grp.values())).shape[0]
        self.T = {k: np.concatenate([v.sum(0, keepdims=True), v.sum(0, keepdims=True) - v]) for k, v in grp.items()}

    def sqref(self, q):
        """sqrt of the reference flow per 1% bin: (G+1, 60)."""
        a = self.T[("ref", q)]
        res = cdiv(a[:, 0], a[:, 1])
        return np.sqrt(np.where(res > 0, res, np.nan))

    def v2(self, kind, key, cls, win, pairing="opp", matches=MATCHES):
        """v2 of one class and pT window: (G+1,). kind "reco": key = (jet, q, r); kind "truth": key = (q, r)."""
        q = key[1] if kind == "reco" else key[0]
        sq = self.sqref(q)[:, cls[0]:cls[1]]
        lo = RECO_PT_LO if kind == "reco" else TRUTH_PT_LO
        sl = slice(win[0] - lo, win[1] - lo)
        num, den = 0.0, 0.0
        for h in HEMIS:
            a = OPP[h] if pairing == "opp" else SAME[h]
            for m in (matches if kind == "reco" else (None,)):
                k = ("reco", *key, h, a, m) if kind == "reco" else ("truth", *key, h, a)
                t = self.T[k][:, :, cls[0]:cls[1], sl].sum(-1)                # (G+1, 2, bins)
                with np.errstate(invalid="ignore", divide="ignore"):
                    num = num + np.nansum(np.where(t[:, 1] > 0, t[:, 0] / sq, 0.0), axis=-1)
                den = den + t[:, 1].sum(-1)
        return cdiv(num, den)

    def jets(self, key, cls, win, matches):
        """Weighted reco jets (full sample)."""
        sl = slice(win[0] - RECO_PT_LO, win[1] - RECO_PT_LO)
        return sum(self.T[("reco", *key, h, OPP[h], m)][0, 1, cls[0]:cls[1], sl].sum() for h in HEMIS for m in matches)

    def series(self, kind, key, cls, pairing="opp", matches=MATCHES, wins=WINDOWS):
        """(value, error) vs window, and the jackknife rows (G+1, n_win)."""
        rows = np.stack([self.v2(kind, key, cls, w, pairing, matches) for w in wins], axis=-1)
        return (*jk(rows), rows)


def read_data_v2(path):
    """In-time data v2 (flattened Q, opposite side, global reference flow, 20% classes) of plot_jet_v2.py:
    {(jet, radius, cent_lo, pt_lo): (v2, err)}."""
    out = {}
    if not path.exists():
        print(f"Warning: no data v2 CSV {path}")
        return out
    with path.open() as fh:
        for row in csv.DictReader(fh):
            if (row["jets"], row["level"], row["pairing"], row["with_ffail"], row["with_v2cut"], row["ref_norm"],
                    row["class_width"]) == ("tw", "flat", "opp", "0", "0", "global", "20"):
                out[(row["jet"], row["radius"], int(row["cent_lo"]), int(float(row["pt_lo"])))] = (float(row["v2"]), float(row["v2_err"]))
    return out


def read_step1(path):
    """Step 1 prediction (plot_jet_rcone.py): {(radius, cent_lo, pt_lo): row}."""
    out = {}
    if not path.exists():
        print(f"Warning: no Step 1 CSV {path}")
        return out
    with path.open() as fh:
        for row in csv.DictReader(fh):
            out[(row["radius"], int(row["cent_lo"]), int(float(row["pt_lo"])))] = {k: float(v) for k, v in row.items() if k != "radius"}
    return out


# Plots
# ---------------------------------------------------------------------------------------------------------------------

def info_lines(ax_or_fig, lines, x, y, fs):
    lines = [l for l in lines if l is not None]
    lines[0] = rf"$\bf{{{title_bold(lines[0])}}}$"
    tr = ax_or_fig.transFigure if isinstance(ax_or_fig, matplotlib.figure.Figure) else ax_or_fig.transAxes
    ax_or_fig.text(x, y, "\n".join(lines), transform=tr, ha="left", va="top", fontsize=fs, linespacing=1.35)


def row_fig(n_rows=1):
    hep.style.use("ATLAS")
    fig, axs = plt.subplots(n_rows, 3, figsize=(28, 10 if n_rows == 1 else 15), sharex=True, sharey="row", squeeze=False,
                            gridspec_kw={"wspace": 0.05, "hspace": 0.08})
    return fig, axs


def finish_row(fig, axs, ylabel, ylims, title_lines, handles, labels, r=None, fs=21):
    for i, row in enumerate(axs):
        for ax, cl in zip(row, CENT20):
            ax.axhline(0, color="gray", linestyle=":")
            ax.set_xlim(WINDOWS[0][0], WINDOWS[-1][1])
            ax.set_xticks([20, 30, 40, 50])
            ax.tick_params(labelsize=20)
            if i == 0:
                ax.set_title(f"{cl[0]}-{cl[1]}%", fontsize=28, weight="bold", pad=10)
            if i == len(axs) - 1:
                ax.set_xlabel(r"Jet $p_{T}^{\mathrm{calib}}$ [GeV]", fontsize=26)
        row[0].set_ylabel(ylabel[i], fontsize=26)
        row[0].set_ylim(*ylims[i])
    fig.subplots_adjust(left=0.06, right=0.74, bottom=0.09, top=0.92)
    leg = fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.755, 0.92), fontsize=fs, frameon=False,
                     handletextpad=0.3, borderaxespad=0)
    fig.canvas.draw()
    top = leg.get_window_extent().transformed(fig.transFigure.inverted()).y0 - 0.02
    info_lines(fig, title_lines, 0.76, top, fs)
    add_header(axs[0, -1], RUN, RADII[r]["r"] if r else None, None)


def draw(ax, x, v, e, off=0.0, xerr=None, clip=YLIM, **kw):
    ok = np.isfinite(v) & (v > clip[0]) & (v < clip[1])
    kw.setdefault("markersize", 10)
    return ax.errorbar(x[ok] + off, v[ok], yerr=e[ok], xerr=None if xerr is None else xerr[ok], elinewidth=1.8, capsize=0, **kw)


def plot_o1(c, r):
    """Reco-jet v2 (iter x data Q) by match state, the data in-time v2 and the Step 1 prediction, per 20% class."""
    x, xw = win_x(WINDOWS)
    fig, axs = row_fig()
    handles, labels = [], []
    for ax, cl in zip(axs[0], CENT20):
        for i, (ms, st) in enumerate(MATCH_STYLE.items()):
            v, e, _ = c.sp.series("reco", ("iter", "qdata", r), cl, matches=MATCH_SETS[ms])
            st = dict(st)
            lab = st.pop("label")
            h = draw(ax, x, v, e, off=(i - 1) * 0.6, xerr=xw if ms == "all" else None, **st)
            if ax is axs[0, 0]:
                handles.append(h)
                labels.append(f"Overlay: {lab.lower() if ms != 'all' else lab}")
        d = np.array([c.data.get(("iter", r, cl[0], w[0]), (np.nan, np.nan)) for w in WINDOWS])
        h = draw(ax, x, d[:, 0], d[:, 1], off=0.9, fmt="*", color="0.45", markersize=15)
        p = np.array([c.step1.get((r, cl[0], w[0]), {}).get("v2_pred", np.nan) for w in WINDOWS])
        ok = np.isfinite(p)
        hp, = ax.plot(x[ok], p[ok], "-", color="#984ea3", linewidth=2.5)
        if ax is axs[0, 0]:
            handles += [h, hp]
            labels += ["Data, in-time jets", "Step 1: random-cone prediction"]
    lines = [f"Bias of the jet v2, R = {RADII[r]['r']:g}", *OVERLAY_LINES, "",
             COMBO_LABEL[("iter", "qdata")], rf"Jets: $|\eta| < {RADII[r]['eta_max']:g}$, $E > 0$", *EVENT_LINES, *SP_LINES, "",
             f"Jackknife errors ({c.sp.G} groups)", "Points outside the axes not drawn"]
    finish_row(fig, axs, [r"Jet $v_{2}\{\mathrm{SP}\}$"], [YLIM], lines, handles, labels, r)
    save_fig(fig, c.out / f"bias/O1_bias_{r}.png", c.save_pdf)
    plt.close(fig)


def plot_o2(c, r):
    """The jet type x Q pairs (all reco jets), and their differences to iter x data Q."""
    x, xw = win_x(WINDOWS)
    fig, axs = row_fig(2)
    base = {cl: c.sp.series("reco", ("iter", "qdata", r), cl, matches=("matched",))[2] for cl in CENT20}
    handles, labels = [], []
    pairs = (("iter", "qdata"), ("iteremb", "qemb"), ("iter", "qemb"))
    for j, cl in enumerate(CENT20):
        for i, jq in enumerate(pairs):
            v, e, rows = c.sp.series("reco", (*jq, r), cl, matches=("matched",))
            h = draw(axs[0, j], x, v, e, off=(i - 1) * 0.6, xerr=xw if i == 0 else None, **COMBO_STYLE[jq])
            if j == 0:
                handles.append(h)
                labels.append(COMBO_LABEL[jq])
            if jq != ("iter", "qdata"):
                dv, de = jk(rows - base[cl])
                draw(axs[1, j], x, dv, de, off=(i - 1) * 0.6, clip=(-0.06, 0.06), **COMBO_STYLE[jq])
        # same-side pairing of the data-like pair: non-flow shows as same != opposite
        v, e, rows = c.sp.series("reco", ("iteremb", "qemb", r), cl, pairing="same", matches=("matched",))
        h = draw(axs[0, j], x, v, e, off=1.2, fmt="s", color="#e41a1c", mfc="none")
        if j == 0:
            handles.append(h)
            labels.append("As in data, same-side Q")
    lines = [f"Non-flow and the event plane, R = {RADII[r]['r']:g}", *OVERLAY_LINES, "", "Reco jets matched to a truth jet",
             rf"$|\eta| < {RADII[r]['eta_max']:g}$, $E > 0$", *EVENT_LINES, "", "Bottom: minus the data sEPD", "plane and Q (same events)",
             "", "Jackknife errors", f"({c.sp.G} groups of jobs)"]
    finish_row(fig, axs, [r"Jet $v_{2}\{\mathrm{SP}\}$", r"Difference"], [YLIM, (-0.06, 0.06)], lines, handles, labels, r, fs=20)
    save_fig(fig, c.out / f"nonflow/O2_nonflow_{r}.png", c.save_pdf)
    plt.close(fig)


def plot_o3(c, r):
    """No flow subtraction: its bias, and flow - no flow in the overlay, the data and the Step 1 prediction."""
    x, xw = win_x(WINDOWS)
    fig, axs = row_fig(2)
    handles, labels = [], []
    for j, cl in enumerate(CENT20):
        vf, ef, rf_ = c.sp.series("reco", ("iter", "qdata", r), cl, matches=("matched",))
        vn, en, rn = c.sp.series("reco", ("iternf", "qdata", r), cl, matches=("matched",))
        h1 = draw(axs[0, j], x, vf, ef, off=-0.3, xerr=xw, **COMBO_STYLE[("iter", "qdata")])
        h2 = draw(axs[0, j], x, vn, en, off=0.3, **COMBO_STYLE[("iternf", "qdata")])
        dv, de = jk(rf_ - rn)
        h3 = draw(axs[1, j], x, dv, de, off=-0.3, clip=O3_YLIM[r][1], color="#ff7f00", fmt="D")
        dd = np.array([[np.nan, np.nan] if ("iter", r, cl[0], w[0]) not in c.data or ("iternf", r, cl[0], w[0]) not in c.data else
                       [c.data[("iter", r, cl[0], w[0])][0] - c.data[("iternf", r, cl[0], w[0])][0],
                        np.hypot(c.data[("iter", r, cl[0], w[0])][1], c.data[("iternf", r, cl[0], w[0])][1])] for w in WINDOWS])
        h4 = draw(axs[1, j], x, dd[:, 0], dd[:, 1], off=0.3, clip=O3_YLIM[r][1], fmt="*", color="0.45", markersize=15)
        p = np.array([c.step1.get((r, cl[0], w[0]), {}).get("gap_pred", np.nan) for w in WINDOWS])
        ok = np.isfinite(p)
        h5, = axs[1, j].plot(x[ok], p[ok], "-", color="#984ea3", linewidth=2.5)
        if j == 0:
            handles += [h1, h2, h3, h4, h5]
            labels += ["Overlay: flow subtraction", "Overlay: no flow subtraction", "Overlay: flow - no flow",
                       "Data (in time): flow - no flow", "Step 1 prediction: flow - no flow"]
    lines = [f"No flow subtraction, R = {RADII[r]['r']:g}", *OVERLAY_LINES, "", "Reco jets matched to a truth", "jet, data sEPD Q",
             rf"$|\eta| < {RADII[r]['eta_max']:g}$, $E > 0$", *EVENT_LINES, "", "Jackknife errors", f"({c.sp.G} groups of jobs)"]
    finish_row(fig, axs, [r"Jet $v_{2}\{\mathrm{SP}\}$", r"Flow $-$ no flow"], O3_YLIM[r], lines, handles, labels, r, fs=20)
    save_fig(fig, c.out / f"noflow/O3_noflow_{r}.png", c.save_pdf)
    plt.close(fig)


def plot_o4(c):
    """Truth-jet v2 vs truth pT window: with the data Q (closure, 0), with the data+MC Q (non-flow alone)."""
    x, xw = win_x(WINDOWS)
    fig, axs = row_fig()
    handles, labels = [], []
    sty = {("r02", "qdata"): dict(color="#e41a1c", fmt="o"), ("r02", "qemb"): dict(color="#e41a1c", fmt="o", mfc="none"),
           ("r03", "qdata"): dict(color="#377eb8", fmt="s"), ("r03", "qemb"): dict(color="#377eb8", fmt="s", mfc="none")}
    chi = {}
    for j, cl in enumerate(CENT20):
        for i, (r, q) in enumerate(sty):
            v, e, _ = c.sp.series("truth", (q, r), cl)
            h = draw(axs[0, j], x, v, e, off=(i - 1.5) * 0.45, xerr=xw if i == 0 else None, clip=(-0.25, 0.25), **sty[(r, q)])
            if q == "qdata":
                ok = np.isfinite(v) & (e > 0)
                chi[(r, cl)] = (float(np.sum((v[ok] / e[ok]) ** 2)), int(ok.sum()))
            if j == 0:
                handles.append(h)
                labels.append(rf"$R = {RADII[r]['r']:g}$, {'data' if q == 'qdata' else 'data+MC'} sEPD Q")
    lines = ["Truth jets", *OVERLAY_LINES, "", r"Truth $|\eta| < 0.9$ ($R = 0.2$),", r"$0.8$ ($R = 0.3$); pT: truth",
             "Data Q: must be 0", "Data+MC Q: non-flow of the", "embedded event", "R = 0.2 and 0.3: mostly", "the same jets", "", r"$\chi^{2}$ / points of the data Q vs 0:"]
    lines += [rf"$R = {RADII[r]['r']:g}$: " + ", ".join(f"{chi[(r, cl)][0]:.1f}/{chi[(r, cl)][1]}" for cl in CENT20) for r in RADII]
    lines += ["", "Jackknife errors", f"({c.sp.G} groups of jobs)"]
    finish_row(fig, axs, [r"Truth jet $v_{2}\{\mathrm{SP}\}$"], [(-0.25, 0.25)], lines, handles, labels, fs=20)
    for ax in axs[0]:
        ax.set_xlabel(r"Truth jet $p_{T}$ [GeV]", fontsize=26)
    save_fig(fig, c.out / "truth/O4_truth_closure.png", c.save_pdf)
    plt.close(fig)
    return chi


def plot_q1(c):
    hep.style.use("ATLAS")
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(16, 12), sharex=True, gridspec_kw={"height_ratios": (3, 1.3), "hspace": 0.05})
    x = np.arange(N_CENT)
    sq = {}
    for q, col, lab in (("qdata", "black", "Data sEPD"), ("qemb", "#e41a1c", "Data+MC sEPD")):
        v, e = jk(c.sp.sqref(q))
        sq[q] = c.sp.sqref(q)
        ax.errorbar(x, v, yerr=e, fmt="o", color=col, markersize=6, label=lab)
    rv, re_ = jk(sq["qemb"] / sq["qdata"])
    axr.errorbar(x, rv, yerr=re_, fmt="o", color="#e41a1c", markersize=6)
    axr.axhline(1, color="gray", linestyle=":")
    axr.set_ylim(0.97, 1.03)
    axr.set_ylabel("Data+MC / data", fontsize=20)
    axr.set_xlabel("Centrality [%]", fontsize=22)
    ax.set_ylabel(r"$\sqrt{\langle Q_{S} Q_{N}^{*} \rangle}$", fontsize=24)
    ax.set_xlim(0, N_CENT)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
    info_lines(ax, ["Reference flow, selected events", *OVERLAY_LINES[:2], "Weighted Jet10 + Jet20"], 0.03, 0.96, 19)
    ax.legend(loc="upper right", fontsize=19, frameon=False)
    add_header(ax, RUN, None, None)
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.08, top=0.95)
    save_fig(fig, c.out / "qa/Q1_reference_flow.png", c.save_pdf)
    plt.close(fig)


def plot_q2(c):
    x, xw = win_x(WINDOWS)
    fig, axs = row_fig()
    handles, labels = [], []
    for j, cl in enumerate(CENT20):
        for i, r in enumerate(RADII):
            fr = np.array([cdiv(c.sp.jets(("iter", "qdata", r), cl, w, ("unmatched",)), c.sp.jets(("iter", "qdata", r), cl, w, MATCHES))
                           for w in WINDOWS])
            h = axs[0, j].errorbar(x + (i - 0.5) * 0.6, fr, xerr=xw if i == 0 else None, fmt="o" if r == "r02" else "s", markersize=10,
                                   color="#e41a1c" if r == "r02" else "#377eb8")
            if j == 0:
                handles.append(h)
                labels.append(rf"$R = {RADII[r]['r']:g}$")
    lines = ["Unmatched reco jets", *OVERLAY_LINES, "", COMBO_LABEL[("iter", "qdata")], "No truth jet (pT > 5 GeV)",
             r"within $\Delta R < 0.75 R$", "Weighted Jet10 + Jet20"]
    finish_row(fig, axs, ["Unmatched share of the jets"], [(0, 1)], lines, handles, labels, fs=20)
    save_fig(fig, c.out / "qa/Q2_unmatched_fraction.png", c.save_pdf)
    plt.close(fig)


def write_csv(c):
    out = c.out / "csv"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in RADII:
        for cl in CENT20:
            for jq in COMBOS:
                for ms, matches in MATCH_SETS.items():
                    for pairing in ("opp", "same"):
                        v, e, _ = c.sp.series("reco", (*jq, r), cl, pairing, matches)
                        for k, w in enumerate(WINDOWS):
                            rows.append({"kind": "reco", "jet": jq[0], "q": jq[1], "radius": r, "match": ms, "pairing": pairing,
                                         "cent_lo": cl[0], "cent_hi": cl[1], "pt_lo": w[0], "pt_hi": w[1], "v2": v[k], "v2_err": e[k],
                                         "jets_weighted": c.sp.jets((*jq, r), cl, w, matches)})
            for q in QS:
                for pairing in ("opp", "same"):
                    v, e, _ = c.sp.series("truth", (q, r), cl, pairing)
                    for k, w in enumerate(WINDOWS):
                        rows.append({"kind": "truth", "jet": "truth", "q": q, "radius": r, "match": "", "pairing": pairing,
                                     "cent_lo": cl[0], "cent_hi": cl[1], "pt_lo": w[0], "pt_hi": w[1], "v2": v[k], "v2_err": e[k],
                                     "jets_weighted": np.nan})
    with (out / "v2_overlay.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"Saved: {out / 'v2_overlay.csv'}")


def summary(c, chi):
    print("Bias (iter x data Q) vs data in-time v2 and the Step 1 prediction, per class and window:")
    for r in RADII:
        for cl in CENT20:
            va, ea, _ = c.sp.series("reco", ("iter", "qdata", r), cl)
            vm, em, _ = c.sp.series("reco", ("iter", "qdata", r), cl, matches=("matched",))
            ve, ee, _ = c.sp.series("reco", ("iteremb", "qemb", r), cl, matches=("matched",))
            for k, w in enumerate(WINDOWS):
                d = c.data.get(("iter", r, cl[0], w[0]), (np.nan, np.nan))
                p = c.step1.get((r, cl[0], w[0]), {}).get("v2_pred", np.nan)
                print(f"  {r} {cl[0]:>2}-{cl[1]:<2} {w[0]:>2}-{w[1]:<2}: all {va[k]:+.3f}+-{ea[k]:.3f} matched {vm[k]:+.3f}+-{em[k]:.3f} "
                      f"matched as-data {ve[k]:+.3f}+-{ee[k]:.3f} | data {d[0]:+.3f}+-{d[1]:.3f} | step1 {p:+.3f}")
    print("Truth closure (data Q) chi2 / points:", {f"{r} {cl[0]}-{cl[1]}": f"{v[0]:.1f}/{v[1]}" for (r, cl), v in chi.items()})


class Ctx:
    def __init__(self, sp, out, save_pdf, data, step1):
        self.sp, self.out, self.save_pdf, self.data, self.step1 = sp, out, save_pdf, data, step1


def main():
    parser = argparse.ArgumentParser(description="Jet v2 bias in the data+MC overlay (tasks/jet-v2-bias.md, Step 2)")
    parser.add_argument("-i", "--input-dir", type=Path, default=PROD / "output", help="Job outputs <sample>/*.root (default: %(default)s)")
    parser.add_argument("-g", "--gen-list", type=Path, default=GEN_LIST, help="Merged f4a hist files with h_gen_integral (default: %(default)s)")
    parser.add_argument("-o", "--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory (default: %(default)s)")
    parser.add_argument("--data-v2", type=Path, default=DATA_V2_CSV, help="Data v2 CSV of plot_jet_v2.py (default: %(default)s)")
    parser.add_argument("--step1", type=Path, default=STEP1_CSV, help="Step 1 prediction CSV of plot_jet_rcone.py (default: %(default)s)")
    parser.add_argument("--groups", type=int, default=20, help="Jackknife groups of jobs (default: %(default)s)")
    parser.add_argument("-j", "--jobs", type=int, default=min(8, os.cpu_count() or 1), help="Parallel workers (default: %(default)s)")
    parser.add_argument("--save-pdf", action="store_true", help="Save PDF versions in addition to PNG")
    parser.add_argument("--refresh-cache", action="store_true", help="Reread the ROOT files and overwrite the cache")
    args = parser.parse_args()

    gen = {}
    for line in args.gen_list.read_text().split():
        m = re.findall(r"[Jj]et(\d+)", line)
        if m:
            gen[f"Jet{m[-1]}"] = Path(line)
    weights = load_weights(gen, SAMPLES, "wiki", XSEC_WIKI_OVERLAY, {})

    tasks = []
    for s in SAMPLES:
        files = sorted((args.input_dir / s).glob("*.root"), key=job_index)
        if not files:
            sys.exit(f"No job outputs in {args.input_dir / s}")
        print(f"{s}: {len(files)} jobs, weight {weights[s]:.4e} pb")
        tasks += [((p, weights[s]), job_index(p) % args.groups) for p in files]

    cache = args.output_dir / "cache" / f"inputs_{cache_key(tasks, args.groups)}.pkl"
    if cache.exists() and not args.refresh_cache:
        print(f"Reading the inputs from the cache {cache}")
        with cache.open("rb") as fh:
            grp = pickle.load(fh)
    else:
        grp = load_inputs(tasks, args.groups, args.jobs)
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("wb") as fh:
            pickle.dump(grp, fh, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Saved the input cache {cache}")

    c = Ctx(SPO(grp), args.output_dir, args.save_pdf, read_data_v2(args.data_v2), read_step1(args.step1))
    chi = plot_o4(c)
    summary(c, chi)
    plot_q1(c)
    plot_q2(c)
    for r in RADII:
        plot_o1(c, r)
        plot_o2(c, r)
        plot_o3(c, r)
    write_csv(c)


if __name__ == "__main__":
    main()
