#!/usr/bin/env python3
"""Leading-tower cut against fake jets in MC (tasks/jet-leading-tower.md, Steps A5 and A6), from the leading-tower hists of
the Jet-JES productions of PYTHIA8 embedded in HIJING, minimum-bias HIJING and p+p, and of the Jet-V2 data production.

Real jets: matched jets of the embedded samples (the p+p ones for reference). Fakes: every jet of minimum-bias HIJING, which
include HIJING's own minijets, so the fake efficiency is too high where real jets are frequent (peripheral, high pT).
Two leading towers: summed over EMCal + IHCal + OHCal at the same 0.1 x 0.1 position, and single layer. The data trees only
hold the single-layer one, so data appear for that one only (in-time iter jets, every --data-stride-th run).
An efficiency e(t) is the share of the jets of a calibrated reco pT window with a leading tower at or above t. The purity
after the cut uses the real-jet fraction f before it, the upper bounds from the data's leading-tower tail
(tasks/jet-v2-bias.md, Step 3), so the purity is an upper bound too:
  MC    f e_real / (f e_real + (1 - f) e_fake)
  data  f e_real / e_data          (no fake sample needed)
The data version is not independent of f at hard cuts: f is the minimum of e_data / e_real over the threshold, so f e_real /
e_data reaches 1 there by construction. It is only meaningful for soft cuts.
A fake curve is drawn for at least MIN_FAKES jets. The samples are weighted as in plot_jet_jes_overlay.py. Errors are
statistical; those of the purity do not include the uncertainty of f.

Outputs, under --output-dir (<c> = centrality class, one panel per reco pT window):
  spectra/D1_lead_pt_<r>_<c>.png         leading-tower pT per jet (summed, single layer): real, fake, p+p and data
  spectra/D7_lead_sum_<r>_<c>_pt_<lo>_<hi>.png   leading summed tower pT per jet in one pT window: p+p, PYTHIA8 in HIJING, MB HIJING
  spectra/D7_lead_sum_<r>_pt_ge<lo>.png  the same for all jets with pT >= lo, one panel per centrality class
  spectra/D8_lead_sum_grid_<r>.png       the same per pT slice (rows) and centrality class (columns), for the slices with at
                                         least MIN_MB_GRID MB HIJING jets in some class
  efficiency/D2_eff_<r>_<c>.png          efficiency vs threshold: real and fake, summed and single layer; data single layer
  efficiency/D3_roc_<r>_<c>.png          fake vs real efficiency, with the fake efficiency allowed for the target purity
  efficiency/D9_remaining_<r>_pt_ge<lo>.png  share of the jets left vs the cut on the summed tower, for all jets with pT >= lo:
                                         p+p, PYTHIA8 in HIJING, MB HIJING; one panel per centrality class
  efficiency/D10_remaining_grid_<r>.png  the same per pT slice (rows) and centrality class (columns), slices as in D8
  purity/D4_purity_<r>_<c>.png           purity vs threshold, with the threshold that keeps 95 % of the real jets
  truth/D5_eff_truth_<r>_<c>.png         real-jet efficiency vs truth pT for a few thresholds (summed tower)
  layers/D6_share_<r>_<c>.png            EMCal and OHCal energy share of the leading summed tower: real and fake
  csv/efficiency.csv                     every efficiency and purity vs threshold
  csv/working_points.csv                 threshold, fake efficiency and purity at 95, 90 and 80 % real-jet efficiency
"""

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import uproot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mplhep as hep

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_jet_bkgsub_compare import save_fig                                                              # noqa: E402
from plot_jet_noflow_compare import parse_list_file                                                       # noqa: E402
from plot_jet_jes_overlay import load_weights, parse_sample_list, MODES, XSEC_WIKI_RUN28, XSEC_WIKI_RUN31  # noqa: E402

BASE = Path("/sphenix/user/anarde/sEPD-Study")
EMB_LIST = BASE / "jetAna_JES/12-21-26-Run-31-HIJING/test.list"
EMB_GEN_LIST = BASE / "f4a_bkgsub_mc/12-21-26-hijing/test.list"
MB_LIST = BASE / "jetAna_JES/12-21-26-Run-31-HIJING-MB/test.list"
PP_LIST = BASE / "jetAna_JES/12-21-26-Run-28-MC/test.list"
PP_GEN_LIST = BASE / "f4a_bkgsub_mc/12-21-26-pythia/test.list"
DATA_LIST = BASE / "jetV2/12-12-26-v2/test.list"
OUTPUT_DIR = BASE / "plots/Jet-Ana/jet_lead_tower"

RADII = {"r02": (0.2, 0.9), "r03": (0.3, 0.8)}              # R, |eta| max
CENT20 = ((0, 20), (20, 40), (40, 60))
WINDOWS = ((15, 20), (20, 25), (25, 30), (30, 40))           # calibrated reco pT [GeV]
INTEGRATED = ((10, 100), (15, 100))                          # pT-integrated spectra: from the tree cut (10 GeV) and from 15 GeV
GRID_WINDOWS = ((10, 15),) + WINDOWS                         # pT slices of the D8 and D10 grids
MIN_MB_GRID = 100                                           # MB HIJING jets in some class for a pT slice to get a row in D8 and D10
TOWERS = {"sum": ("h2LeadSumPt", "Summed tower", "-"), "single": ("h2LeadPt", "Single layer", "--")}
CALOS = ("emcal", "ihcal", "ohcal")
PT_LO = 10                                                  # GeV, start of the jet pT axis, 1 GeV bins
T_BIN = 0.1                                                 # GeV, leading-tower axis of Jet-JES
DATA_T_BIN = 0.25                                           # GeV, leading-tower axis of Jet-V2
T_MAX = 8.0                                                 # GeV, end of the threshold scan
DATA_T = np.arange(0.5, T_MAX + 0.01, 0.5)                  # thresholds that are bin edges of both axes
TARGET_PURITY, TARGET_EFF = 0.80, 0.95                      # go / no-go of the task doc
WORKING_EFFS = (0.95, 0.90, 0.80)
MIN_FAKES = 40
TRUTH_T = (2.0, 3.0, 4.0)
TRUTH_BIN = 2                                               # GeV

# Upper bound on the real-jet fraction of the in-time data jets (tasks/jet-v2-bias.md, Step 3 results); windows not
# listed are about 1
F_REAL = {
    ("r02", (0, 20)): {(15, 20): 0.05, (20, 25): 0.20, (25, 30): 0.59},
    ("r02", (20, 40)): {(15, 20): 0.20, (20, 25): 0.73},
    ("r02", (40, 60)): {(15, 20): 0.65},
    ("r03", (0, 20)): {(15, 20): 0.02, (20, 25): 0.04, (25, 30): 0.08, (30, 40): 0.18},
    ("r03", (20, 40)): {(15, 20): 0.08, (20, 25): 0.18, (25, 30): 0.43, (30, 40): 0.83},
    ("r03", (40, 60)): {(15, 20): 0.38, (20, 25): 0.86},
}

COLOR = {"real": "#2166ac", "fake": "#d6604d", "pp": "#4d9221", "data": "black"}
LABEL = {"real": "Real: PYTHIA8 in HIJING, matched", "fake": "Fake: min. bias HIJING", "pp": "PYTHIA8 p+p, matched", "data": "Data, in time"}
MC_LABEL = {"pp": "PYTHIA8 p+p (matched jets)", "real": "PYTHIA8 + HIJING (matched jets)", "fake": "Min. bias HIJING (all jets)"}
MC_MARKER = {"pp": "s", "real": "o", "fake": "^"}
FAKE_TEXT = "#7f1d1d"                                       # MB HIJING text in D8 and D10, darker than its points
# Applied in Fun4All_HIJING_JES.C, Fun4All_PP_JES.C (EventQA) and Jet-JES.C; no trigger, Calo-MBD or flow cut in these samples
EVENT_CUTS = (r"$\bf{Event\ cuts}$", r"All: $|z_{\mathrm{vtx}}| < 10$ cm", "HIJING: minimum bias,", "    centrality 0–60%",
              r"PYTHIA8: truth-jet $p_{T}$", "    window per sample")
UE_LABEL = "Iterative UE (no flow)"                          # the iternf jets of Jet-JES, in every MC sample
FS_GRID = 27                                                # info text of D8 and D10
FS_ROW = 21                                                 # info text of D7 and D9
REMAIN_STEP = 0.5                                           # GeV, spacing of the cuts drawn in D9 and D10
THR_COLOR = {2.0: "#1b9e77", 3.0: "#d95f02", 4.0: "#7570b3"}
FS = 19


# Input: every spectrum is (values, variances) along the leading-tower axis, with its flow bins
# ---------------------------------------------------------------------------------------------------------------------

def window_sum(h, lo, hi):
    """Sum of a (jet pT, y) TH2 over the 1 GeV jet pT bins of [lo, hi), y with flow."""
    sel = slice(1 + lo - PT_LO, 1 + hi - PT_LO)
    return np.stack([h.values(flow=True)[sel].sum(0), h.variances(flow=True)[sel].sum(0)])


def load_jes(files, weights, ue_match, cents):
    """Weighted sum over the samples. cents: {class: [Jet-JES class tags]}. Returns {(key, r, class, window): (values, variances)},
    keys "sum", "single" (leading tower), the calos (energy share) and "truth" (matched only: (2, truth bins, tower bins))."""
    out = {}

    def add(key, arr, w):
        out[key] = out.get(key, 0) + arr * np.array([w, w * w]).reshape((2,) + (1,) * (arr.ndim - 1))

    for sample, path in files.items():
        w = weights[sample]
        with uproot.open(path) as f:
            for r in RADII:
                for c, tags in cents.items():
                    for tag in tags:
                        hists = {k: f[f"{TOWERS[k][0]}_{r}_{ue_match}_{tag}"] for k in TOWERS}
                        hists |= {k: f[f"h2LeadSumFrac_{k}_{r}_{ue_match}_{tag}"] for k in CALOS}
                        for win in GRID_WINDOWS + INTEGRATED:
                            for k, h in hists.items():
                                add((k, r, c, win), window_sum(h, *win), w)
                            if ue_match.endswith("_matched") and win in WINDOWS:
                                h = f[f"h2LeadSumPtTruth_{r}_{ue_match.split('_')[0]}_pt_{win[0]}_{win[1]}_{tag}"]
                                add(("truth", r, c, win), np.stack([h.values(flow=True), h.variances(flow=True)]), w)
    return out


def load_data_run(path):
    out = {}
    with uproot.open(path) as f:
        for r in RADII:
            for c in CENT20:
                hs = [f[f"h2LeadPt_iter_{r}_{k}_cent_{c[0]}_{c[1]}_tw"] for k in CALOS]
                for win in WINDOWS:
                    out[r, c, win] = sum(window_sum(h, *win) for h in hs)
    return out


def load_data(list_file, stride, jobs):
    files = [path for _, path in sorted(parse_list_file(list_file).items())][::stride]
    print(f"Data: {len(files)} runs")
    total = {}
    with ProcessPoolExecutor(jobs) as pool:
        for run in pool.map(load_data_run, files, chunksize=4):
            for k, v in run.items():
                total[k] = total.get(k, 0) + v
    return total


# Efficiencies
# ---------------------------------------------------------------------------------------------------------------------

def efficiency(spec):
    """Share at or above each bin edge (0, 1 bin, ...), over all jets (under- and overflow included), and its weighted
    binomial error."""
    v, var = np.asarray(spec, dtype=float)
    above = np.cumsum(v[::-1])[::-1][1:]
    var_above = np.cumsum(var[::-1])[::-1][1:]
    n = v.sum()
    if n <= 0:
        return np.full(above.shape, np.nan), np.full(above.shape, np.nan)
    e = above / n
    return e, np.sqrt(np.clip((1 - e) ** 2 * var_above + e ** 2 * (var.sum() - var_above), 0, None)) / n


def purity(f, e_real, d_real, e_fake, d_fake):
    s, b = f * e_real, (1 - f) * e_fake
    with np.errstate(divide="ignore", invalid="ignore"):
        p = s / (s + b)
        err = p * (1 - p) * np.hypot(d_real / e_real, d_fake / e_fake)
    return p, err


def purity_data(f, e_real, d_real, e_data, d_data):
    with np.errstate(divide="ignore", invalid="ignore"):
        p = f * e_real / e_data
        return p, p * np.hypot(d_real / e_real, d_data / e_data)


def allowed_fake_eff(f, e_real, target=TARGET_PURITY):
    """Largest fake efficiency that still gives the target purity."""
    return f * e_real * (1 / target - 1) / (1 - f)


class Scan:
    """Every efficiency and purity vs threshold."""

    def __init__(self, emb, mb, pp, data):
        self.t = np.arange(0, round(T_MAX / T_BIN) + 1) * T_BIN
        self.eff, self.pur, self.n_fake = {}, {}, {}
        n = len(self.t)
        i_mc = np.rint(DATA_T / T_BIN).astype(int)
        i_data = np.rint(DATA_T / DATA_T_BIN).astype(int)
        for r in RADII:
            for c in CENT20:
                for win in WINDOWS:
                    k = (r, c, win)
                    self.n_fake[k] = int(round(mb[("sum",) + k][0].sum()))
                    e, d = efficiency(data[k])
                    self.eff[("data", "single") + k] = e[i_data], d[i_data]
                    f = F_REAL[r, c].get(win)
                    for tw in TOWERS:
                        self.eff[("real", tw) + k] = tuple(x[:n] for x in efficiency(emb[(tw,) + k]))
                        self.eff[("fake", tw) + k] = tuple(x[:n] for x in efficiency(mb[(tw,) + k]))
                        self.eff[("pp", tw) + k] = tuple(x[:n] for x in efficiency(pp[(tw, r, "pp", win)]))
                        if f is not None and self.n_fake[k] >= MIN_FAKES:
                            self.pur[("mc", tw) + k] = purity(f, *self.eff[("real", tw) + k], *self.eff[("fake", tw) + k])
                    if f is not None:
                        real = [x[i_mc] for x in self.eff[("real", "single") + k]]
                        self.pur[("data", "single") + k] = purity_data(f, *real, *self.eff[("data", "single") + k])

    def has_fakes(self, k):
        return self.n_fake[k] >= MIN_FAKES

    def working_point(self, tw, k, target):
        """(threshold, fake efficiency, its error) where the real efficiency is target, linear between the thresholds, so the
        two towers are compared at the same efficiency."""
        e_real = -self.eff[("real", tw) + k][0]                # np.interp needs an increasing x
        return tuple(float(np.interp(-target, e_real, y)) for y in (self.t, *self.eff[("fake", tw) + k]))


# Plots
# ---------------------------------------------------------------------------------------------------------------------

def make_grid(n_rows, r, c, ylabels, xlabel, sharey=True):
    """n_rows x windows panels with a column on the right for the text and the legend."""
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(n_rows, len(WINDOWS), figsize=(25, 1.2 + 5.6 * n_rows), sharex=True, sharey="row" if sharey else False, squeeze=False)
    fig.subplots_adjust(left=0.055, right=0.80, top=0.94 if n_rows > 1 else 0.91, bottom=0.09 if n_rows > 1 else 0.14, wspace=0.09, hspace=0.07)
    for i, row in enumerate(axes):
        row[0].set_ylabel(ylabels[i], fontsize=FS + 3)
        for ax, (lo, hi) in zip(row, WINDOWS):
            ax.tick_params(labelsize=FS - 1)
            if i == n_rows - 1:
                ax.set_xlabel(xlabel, fontsize=FS + 1)
            if i == 0:
                ax.set_title(rf"$p_{{T}}^{{\mathrm{{reco}}}}$: {lo}–{hi} GeV", fontsize=FS + 1, pad=8)
    return fig, axes


def side_column(fig, handles, r, c, extra=()):
    radius, eta = RADII[r]
    lines = [rf"$R = {radius:g}$, {c[0]}–{c[1]}%", rf"$|\eta| < {eta:g}$, Energy > 0", r"Calib. $p_{T}$, $|z| < 10$ cm", *extra]
    fig.text(0.812, 0.92, "\n".join(lines), fontsize=FS, va="top", ha="left", linespacing=1.45)
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.805, 0.08), fontsize=FS - 2, frameon=False, handlelength=1.9, labelspacing=0.6, borderpad=0)


def line(color, ls="-", label="", **kw):
    return plt.Line2D([], [], color=color, ls=ls, lw=2.5, label=label, **kw)


def band(ax, x, y, dy, color, ls="-"):
    ax.plot(x, y, color=color, ls=ls, lw=2.3)
    ax.fill_between(x, y - dy, y + dy, color=color, alpha=0.18, lw=0)


def few_fakes(ax, scan, k, y=0.05):
    if not scan.has_fakes(k):
        ax.text(0.96, y, f"{scan.n_fake[k]} fake jets:\nnot shown", transform=ax.transAxes, ha="right", va="bottom", fontsize=FS - 3, color=COLOR["fake"])


def density(spec, width, group):
    """Per jet and GeV, grouped bins, without the flow bins (which count in the normalization)."""
    v, var = spec
    n = v.sum()
    v, var = (x[1:-1].reshape(-1, group).sum(1) for x in (v, var))
    edges = np.arange(len(v) + 1) * width * group
    return edges, v / n / (width * group), np.sqrt(var) / n / (width * group)


def plot_spectra(scan, emb, mb, pp, data, r, c, out, pdf):
    fig, axes = make_grid(2, r, c, [f"Jets / GeV, {TOWERS[t][1].lower()}" for t in TOWERS], r"Leading tower $p_{T}$ [GeV]")
    for row, tw in zip(axes, TOWERS):
        for ax, win in zip(row, WINDOWS):
            k = (r, c, win)
            specs = {"pp": (pp[(tw, r, "pp", win)], T_BIN, 5), "real": (emb[(tw,) + k], T_BIN, 5)}
            if scan.has_fakes(k):
                specs["fake"] = (mb[(tw,) + k], T_BIN, 5)
            if tw == "single":
                specs["data"] = (data[k], DATA_T_BIN, 2)
            for s, (spec, width, group) in specs.items():
                edges, y, dy = density(np.asarray(spec, dtype=float), width, group)
                x = 0.5 * (edges[1:] + edges[:-1])
                sel = (y > 0) & (x < 16)
                ax.errorbar(x[sel], y[sel], dy[sel], color=COLOR[s], marker="o" if s == "data" else None, ms=5, lw=2.3 if s != "data" else 0, elinewidth=1.4,
                            ls="none" if s == "data" else "-")
            ax.set_yscale("log")
            ax.set_ylim(1e-4, 1)
            ax.set_xlim(0, 16)
            few_fakes(ax, scan, k, 0.86)
    side_column(fig, [line(COLOR[s], label=LABEL[s].replace(": ", ":\n")) for s in ("real", "fake", "pp")]
                + [line(COLOR["data"], "none", LABEL["data"] + "\n(single layer only)", marker="o")], r, c)
    save_fig(fig, out / f"spectra/D1_lead_pt_{r}_{c[0]}_{c[1]}.png", pdf, dpi=150)
    plt.close(fig)


def draw_spectra(ax, specs):
    """Summed-tower spectra per jet as steps with errors. Returns the highest value, errors included."""
    top = 0
    for s, spec in specs.items():
        edges, y, dy = density(np.asarray(spec, dtype=float), T_BIN, 5)
        ax.stairs(y, edges, color=COLOR[s], lw=2.5, label=MC_LABEL[s])
        ax.errorbar(0.5 * (edges[1:] + edges[:-1]), y, dy, color=COLOR[s], fmt="none", elinewidth=1.5)
        top = max(top, (y + dy).max())
    return top


def info_column(fig, ax, x, r, pt_text, fs):
    """Jet info, legend (entries of ax) and event cuts of the MC summed-tower figures, stacked from the top of ax at figure x."""
    radius, eta = RADII[r]
    height = fig.get_size_inches()[1] * fig.dpi

    def below(artist, gap):
        return artist.get_window_extent(fig.canvas.get_renderer()).y0 / height - gap * fs * fig.dpi / 72 / height

    text = fig.text(x, ax.get_position().y1, "\n".join([rf"$R = {radius:g}$, $|\eta| < {eta:g}$", pt_text, UE_LABEL]), ha="left", va="top", fontsize=fs,
                    linespacing=1.4)
    handles, labels = ax.get_legend_handles_labels()
    legend = fig.legend(handles, [label.replace(" (", "\n(") for label in labels], loc="upper left", bbox_to_anchor=(x, below(text, 0.8)), fontsize=fs - 1,
                        frameon=False, handlelength=1.2, labelspacing=0.5, borderpad=0, borderaxespad=0)
    fig.text(x, below(legend, 1.2), "\n".join(EVENT_CUTS), ha="left", va="top", fontsize=fs - 1, linespacing=1.4)


def plot_spectra_integrated(emb, mb, pp, r, win, out, pdf):
    """All jets above win[0], summed tower, MC only: one panel per centrality class (p+p is the same in each)."""
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(1, len(CENT20), figsize=(29, 8.6), sharey=True)
    fig.subplots_adjust(left=0.05, right=0.79, top=0.97, bottom=0.12, wspace=0.05)
    top = 0
    for ax, c in zip(axes, CENT20):
        k = (r, c, win)
        top = max(top, draw_spectra(ax, {"pp": pp[("sum", r, "pp", win)], "real": emb[("sum",) + k], "fake": mb[("sum",) + k]}))
        ax.text(0.96, 0.95, f"HIJING: {c[0]}–{c[1]}%", transform=ax.transAxes, ha="right", va="top", fontsize=FS + 2)
        ax.set_xlim(0, 12)
        ax.set_xlabel(r"Leading tower $p_{T}$ (EMCal + IHCal + OHCal) [GeV]", fontsize=FS + 1)
        ax.tick_params(labelsize=FS)
    axes[0].set_ylim(0, 1.08 * top)
    axes[0].set_ylabel(r"(1/$N_{\mathrm{jet}}$) $dN/dp_{T}$ [GeV$^{-1}$]", fontsize=FS + 3)
    info_column(fig, axes[0], 0.803, r, rf"Calib. jet $p_{{T}} \geq {win[0]}$ GeV", FS_ROW)
    save_fig(fig, out / f"spectra/D7_lead_sum_{r}_pt_ge{win[0]}.png", pdf, dpi=150)
    plt.close(fig)


def grid_rows(mb, r):
    """MB HIJING jets per (class, pT slice), and the slices with at least MIN_MB_GRID of them in some class."""
    n_mb = {(c, win): int(round(mb[("sum", r, c, win)][0].sum())) for c in CENT20 for win in GRID_WINDOWS}
    return n_mb, [win for win in GRID_WINDOWS if any(n_mb[c, win] >= MIN_MB_GRID for c in CENT20)]


def plot_grid(emb, mb, pp, r, draw, headroom, ylabel, xlabel, sharey, path, pdf):
    """Summed tower, MC only: pT slices (rows, from grid_rows) x centrality classes (columns), with draw(ax, specs) returning the
    highest value of a panel. The panel text sits in the headroom above the data, the rest in a column on the right."""
    n_mb, rows = grid_rows(mb, r)
    hep.style.use("ATLAS")
    height = 6.4 * len(rows) + 2.2
    fig, axes = plt.subplots(len(rows), len(CENT20), figsize=(30, height), sharex=True, sharey=sharey, squeeze=False)
    fig.subplots_adjust(left=0.06, right=0.795, top=1 - 0.9 / height, bottom=1.2 / height, wspace=0.05, hspace=0.05)
    for row, win in zip(axes, rows):
        top = 0
        for ax, c in zip(row, CENT20):
            k, n = (r, c, win), n_mb[c, win]
            specs = {"pp": pp[("sum", r, "pp", win)], "real": emb[("sum",) + k]}
            if n > 0:
                specs["fake"] = mb[("sum",) + k]
            top = max(top, draw(ax, specs))
            ax.text(0.96, 0.96, rf"Jet $p_{{T}}$: {win[0]}–{win[1]} GeV", transform=ax.transAxes, ha="right", va="top", fontsize=FS_GRID)
            ax.text(0.96, 0.86, f"MB HIJING: {n:,} jets", transform=ax.transAxes, ha="right", va="top", fontsize=FS_GRID - 2, color=FAKE_TEXT)
            ax.tick_params(labelsize=FS_GRID - 4)
        row[0].set_ylim(0, headroom * top)
        row[0].set_ylabel(ylabel, fontsize=FS_GRID - 1)
    for ax, c in zip(axes[0], CENT20):
        ax.set_title(f"HIJING: {c[0]}–{c[1]}%", fontsize=FS_GRID + 2, pad=12)
    for ax in axes[-1]:
        ax.set_xlabel(xlabel, fontsize=FS_GRID - 1)
    info_column(fig, axes[0][0], 0.807, r, r"Calibrated jet $p_{T}$", FS_GRID)
    save_fig(fig, path, pdf, dpi=130)
    plt.close(fig)


def plot_spectra_grid(emb, mb, pp, r, out, pdf):
    def draw(ax, specs):
        ax.set_xlim(0, 14)
        ax.set_xticks(range(0, 13, 2))
        return draw_spectra(ax, specs)
    plot_grid(emb, mb, pp, r, draw, 1.4, r"(1/$N_{\mathrm{jet}}$) $dN/dp_{T}$ [GeV$^{-1}$]", r"Leading summed tower $p_{T}$ [GeV]", "row",
              out / f"spectra/D8_lead_sum_grid_{r}.png", pdf)


def draw_remaining(ax, specs):
    """Share of the jets left at each cut (every REMAIN_STEP), as points with errors, not joined."""
    bins = np.arange(0, round(T_MAX / T_BIN) + 1, round(REMAIN_STEP / T_BIN))
    for s, spec in specs.items():
        e, d = efficiency(spec)
        ax.errorbar(bins * T_BIN, e[bins], d[bins], color=COLOR[s], fmt=MC_MARKER[s], ms=9, elinewidth=1.5, label=MC_LABEL[s])
    ax.axhline(TARGET_EFF, color="gray", lw=1.3, ls=":", label=f"{100 * TARGET_EFF:.0f}%")
    ax.set_xlim(-0.2, T_MAX + 0.2)
    ax.set_ylim(0, 1.05)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.tick_params(labelsize=FS)


def plot_remaining(emb, mb, pp, r, win, out, pdf):
    """Share of the jets above win[0] left vs the cut on the summed tower, MC only: one panel per centrality class (p+p is the
    same in each)."""
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(1, len(CENT20), figsize=(29, 8.6), sharey=True)
    fig.subplots_adjust(left=0.045, right=0.79, top=0.92, bottom=0.13, wspace=0.05)
    for ax, c in zip(axes, CENT20):
        draw_remaining(ax, {"pp": pp[("sum", r, "pp", win)], "real": emb[("sum", r, c, win)], "fake": mb[("sum", r, c, win)]})
        ax.set_title(f"HIJING: {c[0]}–{c[1]}%", fontsize=FS + 3, pad=10)
        ax.set_xlabel(r"Leading tower $p_{T}$ cut (EMCal + IHCal + OHCal) [GeV]", fontsize=FS + 1)
    axes[0].set_ylabel("Fraction of jets remaining", fontsize=FS + 3)
    info_column(fig, axes[0], 0.803, r, rf"Calib. jet $p_{{T}} \geq {win[0]}$ GeV", FS_ROW)
    save_fig(fig, out / f"efficiency/D9_remaining_{r}_pt_ge{win[0]}.png", pdf, dpi=150)
    plt.close(fig)


def plot_remaining_grid(emb, mb, pp, r, out, pdf):
    def draw(ax, specs):
        draw_remaining(ax, specs)
        return 1.0
    plot_grid(emb, mb, pp, r, draw, 1.36, "Fraction of jets remaining", r"Leading summed tower $p_{T}$ cut [GeV]", True,
              out / f"efficiency/D10_remaining_grid_{r}.png", pdf)


def plot_spectra_single(scan, emb, mb, pp, r, c, out, pdf):
    """One pT window per figure, summed tower, MC only."""
    for win in WINDOWS:
        k = (r, c, win)
        specs = {"pp": pp[("sum", r, "pp", win)], "real": emb[("sum",) + k]}
        if scan.has_fakes(k):
            specs["fake"] = mb[("sum",) + k]
        hep.style.use("ATLAS")
        fig, ax = plt.subplots(figsize=(15.5, 8.6))
        fig.subplots_adjust(left=0.085, right=0.62, top=0.97, bottom=0.12)
        top = draw_spectra(ax, specs)
        ax.set_xlim(0, 16)
        ax.set_ylim(0, 1.25 * top)
        ax.set_xlabel(r"Leading tower $p_{T}$ (EMCal + IHCal + OHCal) [GeV]", fontsize=FS + 1)
        ax.set_ylabel(r"(1/$N_{\mathrm{jet}}$) $dN/dp_{T}$ [GeV$^{-1}$]", fontsize=FS + 1)
        ax.tick_params(labelsize=FS - 1)
        text = f"HIJING: {c[0]}–{c[1]}%" + ("" if scan.has_fakes(k) else f"\nMB HIJING: {scan.n_fake[k]} jets, not shown")
        ax.text(0.96, 0.96, text, transform=ax.transAxes, ha="right", va="top", fontsize=FS + 2, linespacing=1.4)
        info_column(fig, ax, 0.64, r, rf"Calib. jet $p_{{T}}$: {win[0]}–{win[1]} GeV", FS_ROW)
        save_fig(fig, out / f"spectra/D7_lead_sum_{r}_{c[0]}_{c[1]}_pt_{win[0]}_{win[1]}.png", pdf, dpi=150)
        plt.close(fig)


def plot_efficiency(scan, r, c, out, pdf):
    fig, axes = make_grid(1, r, c, ["Share of jets above threshold"], r"Leading tower $p_{T}$ cut [GeV]")
    for ax, win in zip(axes[0], WINDOWS):
        k = (r, c, win)
        for tw, (_, _, ls) in TOWERS.items():
            band(ax, scan.t, *scan.eff[("real", tw) + k], COLOR["real"], ls)
            if scan.has_fakes(k):
                band(ax, scan.t, *scan.eff[("fake", tw) + k], COLOR["fake"], ls)
        ax.errorbar(DATA_T, *scan.eff[("data", "single") + k], color=COLOR["data"], fmt="o", ms=6)
        ax.axhline(TARGET_EFF, color="gray", lw=1.2, ls=":")
        ax.set_xlim(0, T_MAX)
        ax.set_ylim(0, 1.08)
        few_fakes(ax, scan, k)
    handles = [line(COLOR[s], label=LABEL[s].replace(": ", ":\n")) for s in ("real", "fake")]
    handles += [line("dimgray", TOWERS[t][2], TOWERS[t][1]) for t in TOWERS]
    handles += [line(COLOR["data"], "none", LABEL["data"] + ",\nsingle layer", marker="o"), line("gray", ":", f"{100 * TARGET_EFF:.0f}%")]
    side_column(fig, handles, r, c)
    save_fig(fig, out / f"efficiency/D2_eff_{r}_{c[0]}_{c[1]}.png", pdf, dpi=150)
    plt.close(fig)


def plot_roc(scan, r, c, out, pdf):
    fig, axes = make_grid(1, r, c, ["Fake jets kept"], "Real jets kept")
    for ax, win in zip(axes[0], WINDOWS):
        k = (r, c, win)
        ax.plot([0, 1], [0, 1], color="gray", lw=1.2, ls=":")
        if scan.has_fakes(k):
            for tw, color in (("sum", "#b2182b"), ("single", "#2166ac")):
                (x, _), (y, dy) = scan.eff[("real", tw) + k], scan.eff[("fake", tw) + k]
                band(ax, x, y, dy, color, TOWERS[tw][2])
        f = F_REAL[r, c].get(win)
        if f is not None:
            x = np.linspace(0, 1, 50)
            ax.fill_between(x, 0, np.minimum(allowed_fake_eff(f, x), 1), color="#5aae61", alpha=0.35, lw=0)
            ax.text(0.04, 0.95, rf"$f \leq {f:g}$", transform=ax.transAxes, va="top", fontsize=FS)
        else:
            ax.text(0.04, 0.95, r"$f \approx 1$", transform=ax.transAxes, va="top", fontsize=FS)
        ax.axvline(TARGET_EFF, color="gray", lw=1.2, ls="--")
        ax.set_xlim(0.3, 1.0)
        ax.set_ylim(0, 1.05)
        few_fakes(ax, scan, k, 0.45)
    handles = [line("#b2182b", TOWERS["sum"][2], "Summed tower"), line("#2166ac", TOWERS["single"][2], "Single layer"),
               line("gray", ":", "No separation"), line("gray", "--", f"{100 * TARGET_EFF:.0f}% real jets kept"),
               plt.Rectangle((0, 0), 1, 1, color="#5aae61", alpha=0.35, label=rf"Needed for {100 * TARGET_PURITY:.0f}% purity")]
    side_column(fig, handles, r, c, ("Real: PYTHIA8 in HIJING", "Fake: min. bias HIJING", r"$f$: real share in data", "before the cut"))
    save_fig(fig, out / f"efficiency/D3_roc_{r}_{c[0]}_{c[1]}.png", pdf, dpi=150)
    plt.close(fig)


def plot_purity(scan, r, c, out, pdf):
    fig, axes = make_grid(1, r, c, ["Purity after the cut (upper bound)"], r"Leading tower $p_{T}$ cut [GeV]")
    colors = {"sum": "#b2182b", "single": "#2166ac"}
    for ax, win in zip(axes[0], WINDOWS):
        k = (r, c, win)
        f = F_REAL[r, c].get(win)
        ax.axhline(TARGET_PURITY, color="gray", lw=1.2, ls=":")
        if f is None:
            ax.text(0.5, 0.5, r"$f \approx 1$: already clean", transform=ax.transAxes, ha="center", fontsize=FS)
        else:
            ax.axhline(f, color="gray", lw=1.2, ls="-.")
            for tw in TOWERS:
                if ("mc", tw) + k in scan.pur:
                    band(ax, scan.t, *scan.pur[("mc", tw) + k], colors[tw], TOWERS[tw][2])
                ax.axvline(scan.working_point(tw, k, TARGET_EFF)[0], color=colors[tw], lw=1.3, ls=TOWERS[tw][2], alpha=0.6)
            ax.errorbar(DATA_T, *scan.pur[("data", "single") + k], color="black", fmt="o", ms=6)
            few_fakes(ax, scan, k)
        ax.set_xlim(0, T_MAX)
        ax.set_ylim(0, 1.08)
    handles = [line(colors[t], TOWERS[t][2], TOWERS[t][1] + ",\nfakes from HIJING") for t in TOWERS]
    handles += [line("black", "none", "Single layer,\nfrom the data jets", marker="o"), line("gray", "-.", "Before the cut"), line("gray", ":", f"Target {100 * TARGET_PURITY:.0f}%")]
    side_column(fig, handles, r, c, ("Vertical lines: 95%", "of the real jets kept"))
    save_fig(fig, out / f"purity/D4_purity_{r}_{c[0]}_{c[1]}.png", pdf, dpi=150)
    plt.close(fig)


def plot_truth(emb, r, c, out, pdf):
    fig, axes = make_grid(1, r, c, ["Share of real jets kept"], r"$p_{T}^{\mathrm{truth}}$ [GeV]")
    for ax, win in zip(axes[0], WINDOWS):
        v, var = emb[("truth", r, c, win)]
        x = (np.arange(v.shape[0] - 2) + 0.5) * TRUTH_BIN
        n_eff = np.divide(v.sum(1) ** 2, var.sum(1), out=np.zeros(v.shape[0]), where=var.sum(1) > 0)[1:-1]
        for t, color in THR_COLOR.items():
            pts = [efficiency((v[i], var[i])) for i in range(1, v.shape[0] - 1)]
            e, d = (np.array([p[j][int(round(t / T_BIN))] for p in pts]) for j in (0, 1))
            sel = n_eff >= 20
            ax.errorbar(x[sel], e[sel], d[sel], color=color, marker="o", ms=6, lw=2)
        share = v.sum(1)[1:-1] / v.sum()
        ax.stairs(share / share.max() * 0.3, np.arange(v.shape[0] - 1) * TRUTH_BIN, color="lightgray", fill=True)
        ax.axhline(TARGET_EFF, color="gray", lw=1.2, ls=":")
        ax.set_xlim(4, 48)
        ax.set_ylim(0, 1.08)
    handles = [line(color, label=f"Threshold {t:g} GeV", marker="o") for t, color in THR_COLOR.items()]
    handles += [plt.Rectangle((0, 0), 1, 1, color="lightgray", label="Truth spectrum\n(arb. scale)"), line("gray", ":", f"{100 * TARGET_EFF:.0f}%")]
    side_column(fig, handles, r, c, ("PYTHIA8 in HIJING,", "matched jets", "Summed tower"))
    save_fig(fig, out / f"truth/D5_eff_truth_{r}_{c[0]}_{c[1]}.png", pdf, dpi=150)
    plt.close(fig)


def plot_shares(scan, emb, mb, r, c, out, pdf):
    names = {"emcal": "EMCal", "ohcal": "OHCal"}
    fig, axes = make_grid(2, r, c, [f"Jets, {n} (norm.)" for n in names.values()], "Layer energy share")
    edges = np.linspace(-0.5, 1.5, 41)
    for row, calo in zip(axes, names):
        for ax, win in zip(row, WINDOWS):
            k = (r, c, win)
            for i, (s, src) in enumerate((("real", emb), ("fake", mb))):
                if s == "fake" and not scan.has_fakes(k):
                    continue
                v, var = np.asarray(src[(calo,) + k], dtype=float)
                y, dy = v[1:-1].reshape(-1, 2).sum(1) / v.sum(), np.sqrt(var[1:-1].reshape(-1, 2).sum(1)) / v.sum()
                ax.stairs(y, edges, color=COLOR[s], lw=2.3)
                ax.errorbar(0.5 * (edges[1:] + edges[:-1]), y, dy, color=COLOR[s], fmt="none", elinewidth=1.2)
                ax.text(0.04, 0.95 - 0.08 * i, f"Mean {np.sum(y * 0.5 * (edges[1:] + edges[:-1])) / y.sum():.2f}", color=COLOR[s], transform=ax.transAxes, va="top", fontsize=FS - 1)
            ax.set_xlim(-0.45, 1.45)
            few_fakes(ax, scan, k, 0.75)
        row[0].set_ylim(0, 1.3 * row[0].get_ylim()[1])
    side_column(fig, [line(COLOR[s], label=LABEL[s].replace(": ", ":\n")) for s in ("real", "fake")], r, c, ("Leading summed tower", "Share outside 0–1:", "a layer is negative", "after the UE subtraction"))
    save_fig(fig, out / f"layers/D6_share_{r}_{c[0]}_{c[1]}.png", pdf, dpi=150)
    plt.close(fig)


def plot_class(scan, emb, mb, pp, data, r, c, out, pdf):
    """Every figure of one radius and centrality class."""
    plot_spectra(scan, emb, mb, pp, data, r, c, out, pdf)
    plot_spectra_single(scan, emb, mb, pp, r, c, out, pdf)
    plot_efficiency(scan, r, c, out, pdf)
    plot_roc(scan, r, c, out, pdf)
    plot_purity(scan, r, c, out, pdf)
    plot_truth(emb, r, c, out, pdf)
    plot_shares(scan, emb, mb, r, c, out, pdf)


# Tables
# ---------------------------------------------------------------------------------------------------------------------

def write_tables(scan, out):
    (out / "csv").mkdir(parents=True, exist_ok=True)
    with (out / "csv/efficiency.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["quantity", "source", "tower", "R", "cent", "pt_lo", "pt_hi", "threshold", "value", "error"])
        for quantity, table in (("efficiency", scan.eff), ("purity", scan.pur)):
            for (source, tw, r, c, win), (y, dy) in table.items():
                for t, a, b in zip(DATA_T if source == "data" else scan.t, y, dy):
                    w.writerow([quantity, source, tw, RADII[r][0], f"{c[0]}-{c[1]}", *win, f"{t:.1f}", f"{a:.5g}", f"{b:.3g}"])

    header = ["R", "cent", "pt_lo", "pt_hi", "f_max", "n_fake", "tower", "eff_real", "threshold", "eff_fake", "eff_fake_err",
              "eff_fake_allowed", "purity", "purity_err"]
    with (out / "csv/working_points.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        print("\nThreshold that keeps 95 % of the real jets, with MB HIJING as the fakes")
        print(f"{'R':<5}{'class':<8}{'pT':<8}{'f <=':>6}{'N fake':>8}  {'tower':<8}{'t [GeV]':>8}{'e_fake':>16}{'allowed':>9}{'purity':>9}")
        for r in RADII:
            for c in CENT20:
                for win in WINDOWS:
                    k, f = (r, c, win), F_REAL[r, c].get(win)
                    if f is None or not scan.has_fakes(k):
                        continue
                    for tw in TOWERS:
                        for target in WORKING_EFFS:
                            t, e_fake, d_fake = scan.working_point(tw, k, target)
                            p, dp = purity(f, target, 0.0, e_fake, d_fake)
                            allowed = min(allowed_fake_eff(f, target), 1)
                            w.writerow([RADII[r][0], f"{c[0]}-{c[1]}", *win, f, scan.n_fake[k], tw, target, f"{t:.2f}", f"{e_fake:.4f}",
                                        f"{d_fake:.4f}", f"{allowed:.4f}", f"{p:.4f}", f"{dp:.4f}"])
                            if target == TARGET_EFF:
                                print(f"{RADII[r][0]:<5}{f'{c[0]}-{c[1]}':<8}{f'{win[0]}-{win[1]}':<8}{f:>6}{scan.n_fake[k]:>8}  {tw:<8}{t:>8.2f}"
                                      f"{f'{e_fake:.3f} +- {d_fake:.3f}':>16}{allowed:>9.3f}{p:>9.2f}")
    print("\nSingle layer, purity from the data jets (f e_real / e_data): highest purity with at least 95 / 90 % of the real jets kept")
    for (source, tw, r, c, win), (p, dp) in scan.pur.items():
        if source != "data":
            continue
        e = scan.eff[("real", tw, r, c, win)][0][np.rint(DATA_T / T_BIN).astype(int)]
        best = [max(((p[i], dp[i], DATA_T[i], e[i]) for i in np.flatnonzero(e >= t)), default=None) for t in (0.95, 0.90)]
        print(f"{RADII[r][0]:<5}{f'{c[0]}-{c[1]}':<8}{f'{win[0]}-{win[1]}':<8} f <= {F_REAL[r, c][win]:<5}"
              + "   ".join(f"{b[0]:.2f} +- {b[1]:.2f} at {b[2]:.1f} GeV (real {b[3]:.2f})" if b else "-" for b in best))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-e", "--emb-list", type=Path, default=EMB_LIST, help="Merged Jet-JES files of the embedded samples (default: %(default)s)")
    p.add_argument("--emb-gen-list", type=Path, default=EMB_GEN_LIST, help="Merged Fun4All hist files of the same samples (default: %(default)s)")
    p.add_argument("-m", "--mb-list", type=Path, default=MB_LIST, help="Merged Jet-JES file of MB HIJING (default: %(default)s)")
    p.add_argument("-p", "--pp-list", type=Path, default=PP_LIST, help="Merged Jet-JES files of the p+p samples (default: %(default)s)")
    p.add_argument("--pp-gen-list", type=Path, default=PP_GEN_LIST, help="Merged Fun4All hist files of the p+p samples (default: %(default)s)")
    p.add_argument("-d", "--data-list", type=Path, default=DATA_LIST, help="Merged Jet-V2 files, one per run (default: %(default)s)")
    p.add_argument("--data-stride", type=int, default=20, help="Use every N-th data run (default: %(default)s)")
    p.add_argument("-j", "--jobs", type=int, default=6, help="Parallel processes (data runs, figures) (default: %(default)s)")
    p.add_argument("-o", "--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory (default: %(default)s)")
    p.add_argument("--pdf", action="store_true", help="Also write PDFs")
    args = p.parse_args()

    cents = {c: [f"cent_{lo}_{lo + 10}" for lo in range(*c, 10)] for c in CENT20}
    emb_files, pp_files = parse_sample_list(args.emb_list), parse_sample_list(args.pp_list)
    emb_w = load_weights(parse_sample_list(args.emb_gen_list), emb_files, "wiki", XSEC_WIKI_RUN31, MODES["hijing"]["norm"])
    pp_w = load_weights(parse_sample_list(args.pp_gen_list), pp_files, "wiki", XSEC_WIKI_RUN28, {})
    emb = load_jes(emb_files, emb_w, "iternf_matched", cents)
    pp = load_jes(pp_files, pp_w, "iternf_matched", {"pp": ["cent_0_100"]})
    mb = load_jes({"MB": args.mb_list.read_text().split()[0]}, {"MB": 1.0}, "iternf_incl", cents)
    data = load_data(args.data_list, args.data_stride, args.jobs)
    scan = Scan(emb, mb, pp, data)

    with ProcessPoolExecutor(args.jobs) as pool:
        tasks = [pool.submit(plot_class, scan, emb, mb, pp, data, r, c, args.output_dir, args.pdf) for r in RADII for c in CENT20]
        tasks += [pool.submit(plot_spectra_integrated, emb, mb, pp, r, win, args.output_dir, args.pdf) for r in RADII for win in INTEGRATED]
        tasks += [pool.submit(plot_spectra_grid, emb, mb, pp, r, args.output_dir, args.pdf) for r in RADII]
        tasks += [pool.submit(plot_remaining, emb, mb, pp, r, win, args.output_dir, args.pdf) for r in RADII for win in INTEGRATED]
        tasks += [pool.submit(plot_remaining_grid, emb, mb, pp, r, args.output_dir, args.pdf) for r in RADII]
        for task in tasks:
            task.result()
    write_tables(scan, args.output_dir)


if __name__ == "__main__":
    main()
