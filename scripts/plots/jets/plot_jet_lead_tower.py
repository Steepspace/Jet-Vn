#!/usr/bin/env python3
"""Leading summed tower (EMCal + IHCal + OHCal at the same 0.1 x 0.1 position) of real and fake jets in MC
(tasks/jet-leading-tower.md), from the leading-tower hists of the Jet-JES productions of PYTHIA8 p+p, PYTHIA8 embedded in
HIJING (matched jets of both) and minimum-bias HIJING (every jet, HIJING's own minijets included), and of random cones in the
same minimum-bias HIJING events, calibrated and cut like the jets (Jet-JES, h2ConeLeadSumPtCalib). Jets: iterative UE, no
flow. The samples are weighted as in plot_jet_jes_overlay.py. Errors are statistical. The QA behind these plots is in
plot_jet_lead_tower_qa.py.

The go / no-go study (summed against single-layer tower, purity, data, csv tables) was removed after commit fb5d4a40.

Outputs, under --output-dir (<r> = r02, r03; p+p is the same in every centrality class):
  spectra/D7_lead_sum_<r>_pt_ge10.png        leading summed tower pT per jet, all jets with pT >= 10 GeV, one panel per class
  spectra/D8_lead_sum_grid_<r>.png           the same per pT slice (rows, GRID_WINDOWS) and centrality class (columns)
  efficiency/D9_remaining_<r>_pt_ge10.png    share of the jets left vs the cut on the summed tower, all jets with pT >= 10 GeV
  efficiency/D10_remaining_grid_<r>.png      the same per pT slice and centrality class, slices as in D8
  efficiency/D11_remaining_high_pt_<r>.png   as D10 for the higher pT slices HIGH_WINDOWS, with cuts up to T_MAX_HIGH
  spectra/D12_lead_sum_high_pt_<r>.png       as D8 for the slices of D11, in 1 GeV bins
The cones are drawn in the panels with at least MIN_DRAW of them, and so is MB HIJING in D11 and D12, where it has few jets.
D8 and D10-D12 give both numbers in every panel.
"""

import argparse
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
from plot_jet_jes_overlay import load_weights, parse_sample_list, MODES, XSEC_WIKI_RUN28, XSEC_WIKI_RUN31  # noqa: E402

BASE = Path("/sphenix/user/anarde/sEPD-Study")
EMB_LIST = BASE / "jetAna_JES/12-21-26-Run-31-HIJING/test.list"
EMB_GEN_LIST = BASE / "f4a_bkgsub_mc/12-21-26-hijing/test.list"
MB_LIST = BASE / "jetAna_JES/12-22-26-Run-31-HIJING-MB/test.list"
PP_LIST = BASE / "jetAna_JES/12-21-26-Run-28-MC/test.list"
PP_GEN_LIST = BASE / "f4a_bkgsub_mc/12-21-26-pythia/test.list"
OUTPUT_DIR = BASE / "plots/Jet-Ana/jet_lead_tower"

RADII = {"r02": (0.2, 0.9), "r03": (0.3, 0.8)}              # R, |eta| max
CENT20 = ((0, 20), (20, 40), (40, 60))
INTEGRATED = (10, 100)                                      # calibrated reco pT [GeV] of D7 and D9, from the tree cut
GRID_WINDOWS = ((10, 15), (15, 20), (20, 25))               # pT slices of D8 and D10
HIGH_WINDOWS = ((25, 30), (30, 40), (40, 60))               # pT slices of D11 and D12
MIN_DRAW = 10                                               # random cones (D11, D12: also MB HIJING jets) needed to draw them in a panel
PT_LO = 10                                                  # GeV, start of the jet pT axis, 1 GeV bins
T_BIN = 0.1                                                 # GeV, leading-tower axis of Jet-JES
T_MAX = 8.0                                                 # GeV, last cut of D9 and D10
T_MAX_HIGH = 15.0                                           # GeV, last cut of D11
TARGET_EFF = 0.95                                           # real-jet efficiency aimed for, the line in D9 and D10

COLOR = {"real": "#2166ac", "fake": "#d6604d", "pp": "#4d9221", "cone": "#762a83"}
MC_LABEL = {"pp": "PYTHIA8 p+p (matched jets)", "real": "PYTHIA8 + HIJING (matched jets)", "fake": "Min. bias HIJING (all jets)",
            "cone": "Min. bias HIJING (random cones)"}
MC_MARKER = {"pp": "s", "real": "o", "fake": "^", "cone": "D"}
FAKE_TEXT = "#7f1d1d"                                       # MB HIJING text in D8 and D10-D12, darker than its points
# Applied in Fun4All_HIJING_JES.C, Fun4All_PP_JES.C (EventQA) and Jet-JES.C; no trigger, Calo-MBD or flow cut in these samples
EVENT_CUTS = (r"$\bf{Event\ cuts}$", r"All: $|z_{\mathrm{vtx}}| < 10$ cm", "HIJING: minimum bias,", "    centrality 0–60%",
              r"PYTHIA8: truth-jet $p_{T}$", "    window per sample")
UE_LABEL = "Iterative UE (no flow)"                          # the iternf jets of Jet-JES, in every MC sample
FS_GRID = 27                                                # info text of D8 and D10-D12
FS_ROW = 21                                                 # info text of D7 and D9
REMAIN_STEP = 0.5                                           # GeV, spacing of the cuts drawn in D9 and D10
FS = 19


# Input: every spectrum is (values, variances) along the leading-tower axis, with its flow bins
# ---------------------------------------------------------------------------------------------------------------------

def window_sum(h, lo, hi):
    """Sum of a (jet pT, y) TH2 over the 1 GeV jet pT bins of [lo, hi), y with flow."""
    sel = slice(1 + lo - PT_LO, 1 + hi - PT_LO)
    return np.stack([h.values(flow=True)[sel].sum(0), h.variances(flow=True)[sel].sum(0)])


def load_jes(files, weights, pattern, cents):
    """Weighted sum over the samples of the hists pattern ({r}, {tag}). cents: {class: [Jet-JES class tags]}. Returns {(r, class, window): (values, variances)}."""
    out = {}
    for sample, path in files.items():
        w = np.array([[weights[sample]], [weights[sample] ** 2]])
        with uproot.open(path) as f:
            for r in RADII:
                for c, tags in cents.items():
                    for tag in tags:
                        h = f[pattern.format(r=r, tag=tag)]
                        for win in dict.fromkeys(GRID_WINDOWS + HIGH_WINDOWS + (INTEGRATED,)):
                            out[r, c, win] = out.get((r, c, win), 0) + window_sum(h, *win) * w
    return out


# Figures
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


def density(spec, width, group):
    """Per jet and GeV, grouped bins, without the flow bins (which count in the normalization)."""
    v, var = spec
    n = v.sum()
    v, var = (x[1:-1].reshape(-1, group).sum(1) for x in (v, var))
    edges = np.arange(len(v) + 1) * width * group
    return edges, v / n / (width * group), np.sqrt(var) / n / (width * group)


def draw_spectra(ax, specs, group=5):
    """Summed-tower spectra per jet as steps with errors, group bins of T_BIN together. Returns the highest value, errors included."""
    top = 0
    for s, spec in specs.items():
        edges, y, dy = density(np.asarray(spec, dtype=float), T_BIN, group)
        ax.stairs(y, edges, color=COLOR[s], lw=2.5, label=MC_LABEL[s])
        ax.errorbar(0.5 * (edges[1:] + edges[:-1]), y, dy, color=COLOR[s], fmt="none", elinewidth=1.5)
        top = max(top, (y + dy).max())
    return top


def short(n):
    """Count with three significant figures: 327049 -> 327k, 2007 -> 2.01k; exact below 1000."""
    n = float(f"{n:.3g}") if n >= 1000 else n
    for scale, unit in ((1e6, "M"), (1e3, "k")):
        if n >= scale:
            v = n / scale
            return f"{v:.{2 if v < 10 else 1 if v < 100 else 0}f}{unit}"
    return f"{n:.0f}"


def add_cones(specs, cone, key):
    """The random cones of a panel, if there are enough of them."""
    if cone[key][0].sum() >= MIN_DRAW:
        specs["cone"] = cone[key]
    return specs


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


def plot_spectra_integrated(emb, mb, cone, pp, r, out, pdf):
    """All jets from INTEGRATED[0], summed tower, MC only: one panel per centrality class (p+p is the same in each)."""
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(1, len(CENT20), figsize=(29, 8.6), sharey=True)
    fig.subplots_adjust(left=0.05, right=0.79, top=0.97, bottom=0.12, wspace=0.05)
    top = 0
    for ax, c in zip(axes, CENT20):
        k = (r, c, INTEGRATED)
        top = max(top, draw_spectra(ax, add_cones({"pp": pp[(r, "pp", INTEGRATED)], "real": emb[k], "fake": mb[k]}, cone, k)))
        ax.text(0.96, 0.95, f"HIJING: {c[0]}–{c[1]}%", transform=ax.transAxes, ha="right", va="top", fontsize=FS + 2)
        ax.set_xlim(0, 12)
        ax.set_xlabel(r"Leading tower $p_{T}$ (EMCal + IHCal + OHCal) [GeV]", fontsize=FS + 1)
        ax.tick_params(labelsize=FS)
    axes[0].set_ylim(0, 1.08 * top)
    axes[0].set_ylabel(r"(1/$N_{\mathrm{jet}}$) $dN/dp_{T}$ [GeV$^{-1}$]", fontsize=FS + 3)
    info_column(fig, axes[0], 0.803, r, rf"Calib. jet $p_{{T}} \geq {INTEGRATED[0]}$ GeV", FS_ROW)
    save_fig(fig, out / f"spectra/D7_lead_sum_{r}_pt_ge{INTEGRATED[0]}.png", pdf, dpi=150)
    plt.close(fig)


def plot_grid(emb, mb, cone, pp, r, rows, draw, headroom, ylabel, xlabel, sharey, path, pdf, min_mb=1):
    """Summed tower, MC only: pT slices (rows) x centrality classes (columns), with draw(ax, specs) returning the
    highest value of a panel. The panel text sits in the headroom above the data, the rest in a column on the right."""
    hep.style.use("ATLAS")
    height = 6.4 * len(rows) + 2.2
    fig, axes = plt.subplots(len(rows), len(CENT20), figsize=(30, height), sharex=True, sharey=sharey, squeeze=False)
    fig.subplots_adjust(left=0.06, right=0.795, top=1 - 0.9 / height, bottom=1.2 / height, wspace=0.05, hspace=0.05)
    for row, win in zip(axes, rows):
        top = 0
        for ax, c in zip(row, CENT20):
            k = (r, c, win)
            n = int(round(mb[k][0].sum()))
            specs = {"pp": pp[(r, "pp", win)], "real": emb[k]}
            if n >= min_mb:
                specs["fake"] = mb[k]
            add_cones(specs, cone, k)
            top = max(top, draw(ax, specs))
            ax.text(0.96, 0.96, rf"Jet $p_{{T}}$: {win[0]}–{win[1]} GeV", transform=ax.transAxes, ha="right", va="top", fontsize=FS_GRID)
            ax.text(0.96, 0.86, f"MB HIJING: {short(n)} jets", transform=ax.transAxes, ha="right", va="top", fontsize=FS_GRID - 2, color=FAKE_TEXT)
            ax.text(0.96, 0.77, f"Random cones: {short(cone[k][0].sum())}", transform=ax.transAxes, ha="right", va="top", fontsize=FS_GRID - 2, color=COLOR["cone"])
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


def plot_spectra_grid(emb, mb, cone, pp, r, out, pdf):
    def draw(ax, specs):
        ax.set_xlim(0, 14)
        ax.set_xticks(range(0, 13, 2))
        return draw_spectra(ax, specs)
    plot_grid(emb, mb, cone, pp, r, GRID_WINDOWS, draw, 1.55, r"(1/$N_{\mathrm{jet}}$) $dN/dp_{T}$ [GeV$^{-1}$]", r"Leading summed tower $p_{T}$ [GeV]", "row",
              out / f"spectra/D8_lead_sum_grid_{r}.png", pdf)


def plot_spectra_high(emb, mb, cone, pp, r, out, pdf):
    def draw(ax, specs):
        ax.set_xlim(0, 25)
        ax.set_xticks(range(0, 21, 5))
        return draw_spectra(ax, specs, 10)
    plot_grid(emb, mb, cone, pp, r, HIGH_WINDOWS, draw, 1.55, r"(1/$N_{\mathrm{jet}}$) $dN/dp_{T}$ [GeV$^{-1}$]", r"Leading summed tower $p_{T}$ [GeV]",
              "row", out / f"spectra/D12_lead_sum_high_pt_{r}.png", pdf, MIN_DRAW)


def draw_remaining(ax, specs, t_max=T_MAX, step=REMAIN_STEP):
    """Share of the jets left at each cut (every step up to t_max), as points with errors, not joined."""
    bins = np.arange(0, round(t_max / T_BIN) + 1, round(step / T_BIN))
    for s, spec in specs.items():
        e, d = efficiency(spec)
        marker = {"ms": 12, "mfc": "none", "mew": 2} if s == "cone" else {"ms": 9}      # open, so that MB HIJING stays visible
        ax.errorbar(bins * T_BIN, e[bins], d[bins], color=COLOR[s], fmt=MC_MARKER[s], elinewidth=1.5, label=MC_LABEL[s], **marker)
    ax.axhline(TARGET_EFF, color="gray", lw=1.3, ls=":", label=f"{100 * TARGET_EFF:.0f}%")
    ax.set_xlim(-0.025 * t_max, 1.025 * t_max)
    ax.set_ylim(0, 1.05)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.tick_params(labelsize=FS)


def plot_remaining(emb, mb, cone, pp, r, out, pdf):
    """Share of the jets from INTEGRATED[0] left vs the cut on the summed tower, MC only: one panel per centrality class (p+p is the
    same in each)."""
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(1, len(CENT20), figsize=(29, 8.6), sharey=True)
    fig.subplots_adjust(left=0.045, right=0.79, top=0.92, bottom=0.13, wspace=0.05)
    for ax, c in zip(axes, CENT20):
        k = (r, c, INTEGRATED)
        draw_remaining(ax, add_cones({"pp": pp[(r, "pp", INTEGRATED)], "real": emb[k], "fake": mb[k]}, cone, k))
        ax.set_title(f"HIJING: {c[0]}–{c[1]}%", fontsize=FS + 3, pad=10)
        ax.set_xlabel(r"Leading tower $p_{T}$ cut (EMCal + IHCal + OHCal) [GeV]", fontsize=FS + 1)
    axes[0].set_ylabel("Fraction of jets remaining", fontsize=FS + 3)
    info_column(fig, axes[0], 0.803, r, rf"Calib. jet $p_{{T}} \geq {INTEGRATED[0]}$ GeV", FS_ROW)
    save_fig(fig, out / f"efficiency/D9_remaining_{r}_pt_ge{INTEGRATED[0]}.png", pdf, dpi=150)
    plt.close(fig)


def plot_remaining_grid(emb, mb, cone, pp, r, out, pdf):
    def draw(ax, specs):
        draw_remaining(ax, specs)
        return 1.0
    plot_grid(emb, mb, cone, pp, r, GRID_WINDOWS, draw, 1.48, "Fraction of jets remaining", r"Leading summed tower $p_{T}$ cut [GeV]", True,
              out / f"efficiency/D10_remaining_grid_{r}.png", pdf)


def plot_remaining_high(emb, mb, cone, pp, r, out, pdf):
    def draw(ax, specs):
        draw_remaining(ax, specs, T_MAX_HIGH, 1.0)
        return 1.0
    plot_grid(emb, mb, cone, pp, r, HIGH_WINDOWS, draw, 1.48, "Fraction of jets remaining", r"Leading summed tower $p_{T}$ cut [GeV]", True,
              out / f"efficiency/D11_remaining_high_pt_{r}.png", pdf, MIN_DRAW)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-e", "--emb-list", type=Path, default=EMB_LIST, help="Merged Jet-JES files of the embedded samples (default: %(default)s)")
    p.add_argument("--emb-gen-list", type=Path, default=EMB_GEN_LIST, help="Merged Fun4All hist files of the same samples (default: %(default)s)")
    p.add_argument("-m", "--mb-list", type=Path, default=MB_LIST, help="Merged Jet-JES file of MB HIJING (default: %(default)s)")
    p.add_argument("-p", "--pp-list", type=Path, default=PP_LIST, help="Merged Jet-JES files of the p+p samples (default: %(default)s)")
    p.add_argument("--pp-gen-list", type=Path, default=PP_GEN_LIST, help="Merged Fun4All hist files of the p+p samples (default: %(default)s)")
    p.add_argument("-j", "--jobs", type=int, default=6, help="Parallel processes, one figure each (default: %(default)s)")
    p.add_argument("-o", "--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory (default: %(default)s)")
    p.add_argument("--pdf", action="store_true", help="Also write PDFs")
    args = p.parse_args()

    cents = {c: [f"cent_{lo}_{lo + 10}" for lo in range(*c, 10)] for c in CENT20}
    emb_files, pp_files = parse_sample_list(args.emb_list), parse_sample_list(args.pp_list)
    emb_w = load_weights(parse_sample_list(args.emb_gen_list), emb_files, "wiki", XSEC_WIKI_RUN31, MODES["hijing"]["norm"])
    pp_w = load_weights(parse_sample_list(args.pp_gen_list), pp_files, "wiki", XSEC_WIKI_RUN28, {})
    emb = load_jes(emb_files, emb_w, "h2LeadSumPt_{r}_iternf_matched_{tag}", cents)
    pp = load_jes(pp_files, pp_w, "h2LeadSumPt_{r}_iternf_matched_{tag}", {"pp": ["cent_0_100"]})
    mb_files = {"MB": args.mb_list.read_text().split()[0]}
    mb = load_jes(mb_files, {"MB": 1.0}, "h2LeadSumPt_{r}_iternf_incl_{tag}", cents)
    cone = load_jes(mb_files, {"MB": 1.0}, "h2ConeLeadSumPtCalib_{r}_{tag}", cents)

    with ProcessPoolExecutor(args.jobs) as pool:
        tasks = [pool.submit(plot, emb, mb, cone, pp, r, args.output_dir, args.pdf) for r in RADII
                 for plot in (plot_spectra_integrated, plot_spectra_grid, plot_remaining, plot_remaining_grid, plot_remaining_high,
                              plot_spectra_high)]
        for task in tasks:
            task.result()


if __name__ == "__main__":
    main()
