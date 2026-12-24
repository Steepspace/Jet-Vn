#!/usr/bin/env python3
"""Hard core of real and fake jets in MC (tasks/jet-hard-core.md): S(T), the summed pT of all summed towers (EMCal + IHCal +
OHCal at the same 0.1 x 0.1 position) of a jet with pT >= T, against the leading summed tower alone. From the hard-core and
leading-tower hists of the Jet-JES productions of PYTHIA8 p+p, PYTHIA8 embedded in HIJING (matched jets of both: real) and
minimum-bias HIJING (every jet, HIJING's own minijets included: the stand-in for fakes), and of random cones in the same
minimum-bias HIJING events, calibrated and cut like the jets. Jets: iterative UE, no flow. Weights, windows and panel layout
as in plot_jet_lead_tower.py. Errors are statistical.

Outputs, under --output-dir (<r> = r02, r03; rows: calibrated jet pT slices, columns: centrality classes):
  efficiency/H1_example_r02.png             one panel of H1 (EXAMPLE) to explain it: only the leading tower and S(T_SHOW), with
                                            the cut value at each point
  efficiency/H1_two_variables_<r>.png       H1 with only the leading tower and S(T_SHOW), as the step from the example to H1
  efficiency/H1_fake_vs_real_sum_<r>.png    share of MB HIJING jets kept vs share of real jets kept, for a cut on the leading
                                            tower and on S(T), T = 1, 1.5, 2, 3 GeV. One point per cut value: every 1 GeV (2 GeV
                                            in high_pt), from T on for S(T) (the loosest cut, one tower >= T)
  efficiency/H2_fake_vs_real_frac_<r>.png   the same for a cut on S(T) / raw jet pT, every FRAC_STEP from the loosest cut on
  efficiency/H3_fakes_at_95_<r>.png         share of MB HIJING jets kept where 95 % of the real jets are kept, all variables; a
                                            variable is missing where fewer than 95 % of the real jets have a tower >= T
  spectra/H4_hard_sum_<r>.png               S(T_SHOW) per jet; the jets with S = 0 count in the normalization but are not drawn
  efficiency/H5_remaining_<r>.png           share of the jets left vs the cut on S(T_SHOW); p+p is the same in every class
  <the same names>_high_pt_<r>.png          H1-H5 for the higher pT slices HIGH_WINDOWS; MB HIJING is left out where it has
                                            fewer than MIN_DRAW jets, H4 has 2 GeV bins
  csv/fakes_at_real_eff.csv                 share of MB HIJING jets kept at 95, 90 and 80 % of the real jets, all variables and
                                            pT slices, also for the number of towers in S(T)
"""

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mplhep as hep

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_jet_bkgsub_compare import save_fig                                                              # noqa: E402
from plot_jet_jes_overlay import load_weights, parse_sample_list, MODES, XSEC_WIKI_RUN28, XSEC_WIKI_RUN31  # noqa: E402
from plot_jet_lead_tower import (BASE, CENT20, COLOR, FAKE_TEXT, FS, FS_GRID, FS_ROW, GRID_WINDOWS, HIGH_WINDOWS, MC_LABEL, MIN_DRAW,  # noqa: E402
                                 RADII, T_BIN, TARGET_EFF, density, draw_remaining, efficiency, info_column, load_jes, plot_grid, short)

EMB_LIST = BASE / "jetAna_JES/12-23-26-Run-31-HIJING/test.list"
EMB_GEN_LIST = BASE / "f4a_bkgsub_mc/12-23-26-hijing/test.list"
MB_LIST = BASE / "jetAna_JES/12-23-26-Run-31-HIJING-MB/test.list"
PP_LIST = BASE / "jetAna_JES/12-23-26-Run-28-MC/test.list"
PP_GEN_LIST = BASE / "f4a_bkgsub_mc/12-23-26-pythia/test.list"
OUTPUT_DIR = BASE / "plots/Jet-Ana/jet_hard_core"

THRESHOLDS = {"t1": 1, "t1p5": 1.5, "t2": 2, "t3": 3}       # T [GeV], tags of Jet-JES
T_SHOW = "t2"                                               # T of H4 and H5
KINDS = {"SumPt": r"$S$", "SumFrac": r"$S/p_{T}^{\mathrm{raw}}$", "N": r"$N$"}
LEAD = "lead"
EXAMPLE = ("r02", (0, 20), (15, 20))                        # radius, centrality class and pT slice of H1_example
GOAL = 0.4                                                  # stopping rule: fakes kept at TARGET_EFF must get below this
CSV_EFFS = (0.95, 0.90, 0.80)
# pT slices: file name part, and for H4 and H5 the end of the S axis, the tick step, the bin width and the step of the cut [GeV] (the step also for H1)
SLICES = {GRID_WINDOWS: ("", 17, 4, 1, 1.0), HIGH_WINDOWS: ("_high_pt", 42, 10, 2, 2.0)}
FRAC_BIN, FRAC_STEP = 0.01, 0.1                             # S / raw jet pT: axis of Jet-JES, step of the cut in H2
VAR_COLOR = {LEAD: "black", "t1": "#56b4e9", "t1p5": "#0072b2", "t2": "#d55e00", "t3": "#cc79a7"}
VAR_MARKER = {LEAD: "*", "t1": "o", "t1p5": "s", "t2": "^", "t3": "D"}


def load_all(var, files, weights, state, cents, cone=False):
    """The spectra of one variable (LEAD or (kind, tag)), as load_jes."""
    prefix = "h2Cone" if cone else "h2"
    name = ("LeadSumPt" + ("Calib" if cone else "")) if var == LEAD else f"Hard{var[0]}_{var[1]}"
    return load_jes(files, weights, f"{prefix}{name}_{{r}}_{{tag}}" if cone else f"{prefix}{name}_{{r}}_iternf_{state}_{{tag}}", cents)


def scan(real, fake):
    """Shares of real and fake jets kept, and their errors, from the loosest cut (a tower >= T) on."""
    (er, dr), (ef, df) = efficiency(real), efficiency(fake)
    return er[1:], dr[1:], ef[1:], df[1:]


def fakes_at(real, fake, target):
    """Share of the fakes kept by the cut that keeps target of the real jets, and its error (fakes, and the real jets through
    the slope of the curve). The fakes are unweighted (MB HIJING). NaN if the loosest cut already keeps fewer real jets."""
    er, dr, ef, df = scan(real, fake)
    if not er[0] >= target:
        return np.nan, np.nan
    i = int(np.flatnonzero(er >= target)[-1])               # last cut that still keeps enough
    slope = (ef[i] - ef[i + 1]) / (er[i] - er[i + 1])
    y = ef[i] - slope * (er[i] - target)
    if y in (0, 1):                                         # every fake on one side: the binomial error is 0, use the 68 % limit
        return y, 1 - 0.32 ** (1 / np.asarray(fake)[0].sum())
    return y, np.hypot(max(df[i:i + 2]), slope * max(dr[i:i + 2]))


def var_label(kind, tag):
    return "Leading tower" if tag == LEAD else rf"{KINDS[kind]}, towers $\geq {THRESHOLDS[tag]:g}$ GeV"


def curves(kind, tags=tuple(THRESHOLDS)):
    """(variable, tag) drawn for one kind, the leading tower as reference."""
    return [(LEAD, LEAD)] + [((kind, t), t) for t in tags]


def cut_bins(kind, tag, step):
    """Bin edges of the cuts drawn in H1 and H2: every step [GeV] from T on (leading tower: from one step on), or for
    S / raw jet pT the loosest cut and then every FRAC_STEP."""
    if tag != LEAD and kind == "SumFrac":
        return np.append(1, np.arange(1, round(1 / FRAC_STEP) + 1) * round(FRAC_STEP / FRAC_BIN))
    return np.arange(round((step if tag == LEAD else THRESHOLDS[tag]) / T_BIN), 300, round(step / T_BIN))


def draw_goal(ax):
    ax.plot([0, 1], [0, 1], color="gray", lw=1.5, ls="--", label="No separation")
    ax.plot([TARGET_EFF] * 2, [0, GOAL], color="#1b7837", lw=7, solid_capstyle="butt", label=f"Goal: at most {100 * GOAL:.0f}%\nat {100 * TARGET_EFF:.0f}% real")


def draw_cuts(ax, real, fake, kind, tag, step):
    """One variable in H1 or H2, one point per cut. Returns the bin edges of the cuts and the shares of real and fake jets kept."""
    bins = cut_bins(kind, tag, step)
    (er, dr), (ef, df) = efficiency(real), efficiency(fake)
    ax.errorbar(er[bins], ef[bins], df[bins], dr[bins], fmt=VAR_MARKER[tag], color=VAR_COLOR[tag], ms=19 if tag == LEAD else 11, elinewidth=1.8,
                label=var_label(kind, tag), zorder=2 if tag == LEAD else 3)
    return bins, er[bins], ef[bins]


def plot_example(emb, mb, path, pdf):
    hep.style.use("ATLAS")
    fig, ax = plt.subplots(figsize=(15, 9.6))
    fig.subplots_adjust(left=0.085, right=0.655, top=0.93, bottom=0.105)
    r, c, win = EXAMPLE
    step = SLICES[GRID_WINDOWS][4]
    # cut values: leading tower to the upper left of its points, S to the lower right
    for var, tag, offset, ha, va in ((LEAD, LEAD, (-13, 9), "right", "bottom"), (("SumPt", T_SHOW), T_SHOW, (11, -7), "left", "top")):
        for b, x, y in zip(*draw_cuts(ax, emb[var][EXAMPLE], mb[var][EXAMPLE], "SumPt", tag, step)):
            if x > 0.5:
                ax.annotate(rf"$\geq {b * T_BIN:g}$", (x, y), offset, textcoords="offset points", ha=ha, va=va, fontsize=FS, color=VAR_COLOR[tag],
                            bbox={"fc": "white", "ec": "none", "pad": 1})
    draw_goal(ax)
    ax.annotate("Harder cut", (0.60, 0.62), (0.80, 0.90), ha="center", va="center", fontsize=FS + 1, color="gray", arrowprops={"arrowstyle": "->", "color": "gray", "lw": 2})
    ax.set_xlim(0.48, 1.04)
    ax.set_ylim(0, 1.1)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.tick_params(labelsize=FS)
    ax.set_title(rf"HIJING: {c[0]}–{c[1]}%, jet $p_{{T}}$: {win[0]}–{win[1]} GeV", fontsize=FS + 3, pad=10)
    ax.set_xlabel("Fraction of real jets kept", fontsize=FS + 1)
    ax.set_ylabel("Fraction of MB HIJING jets kept", fontsize=FS + 1)
    info_column(fig, ax, 0.675, r, "Calibrated jet $p_{T}$\nReal: PYTHIA8 + HIJING,\n    matched jets\nNumbers: cut in GeV", FS_ROW)
    save_fig(fig, path, pdf, dpi=150)
    plt.close(fig)


def plot_fake_vs_real(emb, mb, r, rows, kind, path, pdf, tags=tuple(THRESHOLDS)):
    hep.style.use("ATLAS")
    height = 6.4 * len(rows) + 2.2
    fig, axes = plt.subplots(len(rows), len(CENT20), figsize=(30, height), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.06, right=0.795, top=1 - 0.9 / height, bottom=1.2 / height, wspace=0.05, hspace=0.05)
    for row, win in zip(axes, rows):
        for ax, c in zip(row, CENT20):
            k = (r, c, win)
            n = mb[LEAD][k][0].sum()
            for var, tag in curves(kind, tags) if n >= MIN_DRAW else ():
                draw_cuts(ax, emb[var][k], mb[var][k], kind, tag, SLICES[rows][4])
            draw_goal(ax)
            ax.text(0.04, 0.96, rf"Jet $p_{{T}}$: {win[0]}–{win[1]} GeV", transform=ax.transAxes, ha="left", va="top", fontsize=FS_GRID)
            ax.text(0.04, 0.86, f"MB HIJING: {short(n)} jets", transform=ax.transAxes, ha="left", va="top", fontsize=FS_GRID - 2, color=FAKE_TEXT)
            if n < MIN_DRAW:
                ax.text(0.45, 0.4, "Too few\nMB HIJING jets", transform=ax.transAxes, ha="center", va="center", fontsize=FS_GRID - 2, color="gray")
            ax.tick_params(labelsize=FS_GRID - 4)
    axes[0][0].set_xlim(0.48, 1.02)
    axes[0][0].set_ylim(0, 1.3)
    axes[0][0].set_yticks(np.arange(0, 1.01, 0.2))
    for row in axes:
        row[0].set_ylabel("Fraction of MB HIJING jets kept", fontsize=FS_GRID - 1)
    for ax, c in zip(axes[0], CENT20):
        ax.set_title(f"HIJING: {c[0]}–{c[1]}%", fontsize=FS_GRID + 2, pad=12)
    for ax in axes[-1]:
        ax.set_xlabel("Fraction of real jets kept", fontsize=FS_GRID - 1)
    steps = f"One point per cut,\n    every {SLICES[rows][4]:g} GeV" + (rf" (${{S/p_{{T}}^{{\mathrm{{raw}}}}}}$: {FRAC_STEP:g})" if kind == "SumFrac" else "")
    info_column(fig, axes[0][0], 0.807, r, f"Calibrated jet $p_{{T}}$\nReal: PYTHIA8 + HIJING,\n    matched jets\n{steps}", FS_GRID)
    save_fig(fig, path, pdf, dpi=130)
    plt.close(fig)


def plot_fakes_at_target(emb, mb, r, rows, path, pdf):
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(1, len(CENT20), figsize=(29, 8.6), sharey=True)
    fig.subplots_adjust(left=0.045, right=0.79, top=0.92, bottom=0.13, wspace=0.05)
    drawn = [(LEAD, LEAD, None)] + [((kind, t), t, kind) for kind in ("SumPt", "SumFrac") for t in THRESHOLDS]
    for ax, c in zip(axes, CENT20):
        for i, (var, tag, kind) in enumerate(drawn):
            y = np.array([fakes_at(emb[var][r, c, w], mb[var][r, c, w], TARGET_EFF) if mb[var][r, c, w][0].sum() >= MIN_DRAW else (np.nan, np.nan) for w in rows])
            x = np.arange(len(rows)) + 0.09 * (i - (len(drawn) - 1) / 2)
            ax.errorbar(x, y[:, 0], y[:, 1], fmt=VAR_MARKER[tag], color=VAR_COLOR[tag], ms=17 if tag == LEAD else 11, mfc="none" if kind == "SumFrac" else None, mew=2,
                        elinewidth=2, label=var_label(kind, tag))
        ax.axhline(GOAL, color="#1b7837", lw=3, ls="--", label=f"Goal: at most {100 * GOAL:.0f}%")
        for x in range(1, len(rows)):
            ax.axvline(x - 0.5, color="lightgray", lw=1.2)
        ax.set_xlim(-0.5, len(rows) - 0.5)
        ax.set_xticks(range(len(rows)), [f"{lo}–{hi}" for lo, hi in rows])
        ax.tick_params(labelsize=FS)
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax.set_title(f"HIJING: {c[0]}–{c[1]}%", fontsize=FS + 3, pad=10)
        ax.set_xlabel(r"Calibrated jet $p_{T}$ [GeV]", fontsize=FS + 1)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel(f"Fraction of MB HIJING jets kept at {100 * TARGET_EFF:.0f}% real", fontsize=FS + 1)
    info_column(fig, axes[0], 0.803, r, "Real: PYTHIA8 + HIJING,\n    matched jets", FS_ROW - 2)
    save_fig(fig, path, pdf, dpi=150)
    plt.close(fig)


def min_mb(rows):
    """MB HIJING jets needed to draw them in H4 and H5: any in the lower slices, as in D8 and D10."""
    return MIN_DRAW if rows == HIGH_WINDOWS else 1


def plot_sum_spectra(emb, mb, cone, pp, r, rows, path, pdf):
    _, s_max, tick, width, _ = SLICES[rows]

    def draw(ax, specs):
        top = 0
        for s, spec in specs.items():
            edges, y, dy = density(np.asarray(spec, dtype=float), T_BIN, round(width / T_BIN))
            y[0] = dy[0] = np.nan                           # the jets with S = 0
            ax.stairs(y, edges, color=COLOR[s], lw=2.5, label=MC_LABEL[s])
            ax.errorbar(0.5 * (edges[1:] + edges[:-1]), y, dy, color=COLOR[s], fmt="none", elinewidth=1.5)
            top = max(top, np.nanmax(y + dy))
        ax.set_xlim(0, s_max)
        ax.set_xticks(range(0, s_max, tick))
        return top
    v = ("SumPt", T_SHOW)
    plot_grid(emb[v], mb[v], cone[v], pp[v], r, rows, draw, 1.55, r"(1/$N_{\mathrm{jet}}$) $dN/dS$ [GeV$^{-1}$]",
              rf"$S$: summed $p_{{T}}$ of the towers $\geq {THRESHOLDS[T_SHOW]:g}$ GeV [GeV]", "row", path, pdf, min_mb(rows))


def plot_sum_remaining(emb, mb, cone, pp, r, rows, path, pdf):
    _, s_max, tick, _, step = SLICES[rows]

    def draw(ax, specs):
        draw_remaining(ax, specs, s_max, step)
        ax.set_xticks(range(0, s_max + 1, tick))
        return 1.0
    v = ("SumPt", T_SHOW)
    plot_grid(emb[v], mb[v], cone[v], pp[v], r, rows, draw, 1.48, "Fraction of jets remaining",
              rf"Cut on $S$, towers $\geq {THRESHOLDS[T_SHOW]:g}$ GeV [GeV]", True, path, pdf, min_mb(rows))


def write_csv(emb, mb, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["radius", "cent", "pt_lo", "pt_hi", "variable", "tower_pt_min", "real_kept", "mb_hijing_kept", "error", "mb_hijing_jets"])
        for r in RADII:
            for c in CENT20:
                for w in GRID_WINDOWS + HIGH_WINDOWS:
                    for var in emb:
                        kind, tag = ("lead", "") if var == LEAD else (var[0], THRESHOLDS[var[1]])
                        for target in CSV_EFFS:
                            y, dy = fakes_at(emb[var][r, c, w], mb[var][r, c, w], target)
                            out.writerow([r, f"{c[0]}-{c[1]}", *w, kind, tag, target, f"{y:.4f}", f"{dy:.4f}", int(mb[var][r, c, w][0].sum())])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-e", "--emb-list", type=Path, default=EMB_LIST, help="Merged Jet-JES files of the embedded samples (default: %(default)s)")
    p.add_argument("--emb-gen-list", type=Path, default=EMB_GEN_LIST, help="Merged Fun4All hist files of the same samples (default: %(default)s)")
    p.add_argument("-m", "--mb-list", type=Path, default=MB_LIST, help="Merged Jet-JES file of MB HIJING (default: %(default)s)")
    p.add_argument("-p", "--pp-list", type=Path, default=PP_LIST, help="Merged Jet-JES files of the p+p samples (default: %(default)s)")
    p.add_argument("--pp-gen-list", type=Path, default=PP_GEN_LIST, help="Merged Fun4All hist files of the p+p samples (default: %(default)s)")
    p.add_argument("-j", "--jobs", type=int, default=6, help="Parallel processes (default: %(default)s)")
    p.add_argument("-o", "--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory (default: %(default)s)")
    p.add_argument("--pdf", action="store_true", help="Also write PDFs")
    args = p.parse_args()

    cents = {c: [f"cent_{lo}_{lo + 10}" for lo in range(*c, 10)] for c in CENT20}
    emb_files, pp_files = parse_sample_list(args.emb_list), parse_sample_list(args.pp_list)
    emb_w = load_weights(parse_sample_list(args.emb_gen_list), emb_files, "wiki", XSEC_WIKI_RUN31, MODES["hijing"]["norm"])
    pp_w = load_weights(parse_sample_list(args.pp_gen_list), pp_files, "wiki", XSEC_WIKI_RUN28, {})
    mb_files, mb_w = {"MB": args.mb_list.read_text().split()[0]}, {"MB": 1.0}

    with ProcessPoolExecutor(args.jobs) as pool:
        show = ("SumPt", T_SHOW)
        load = {var: (pool.submit(load_all, var, emb_files, emb_w, "matched", cents), pool.submit(load_all, var, mb_files, mb_w, "incl", cents))
                for var in [LEAD] + [(kind, t) for kind in KINDS for t in THRESHOLDS]}
        cone = pool.submit(load_all, show, mb_files, mb_w, "", cents, True)
        pp = pool.submit(load_all, show, pp_files, pp_w, "matched", {"pp": ["cent_0_100"]})
        emb, mb = ({var: tasks[i].result() for var, tasks in load.items()} for i in (0, 1))
        cone, pp = {show: cone.result()}, {show: pp.result()}

        write_csv(emb, mb, args.output_dir / "csv/fakes_at_real_eff.csv")
        eff = args.output_dir / "efficiency"
        tasks = [pool.submit(plot_example, emb, mb, eff / "H1_example_r02.png", args.pdf)]
        for r in RADII:
            for rows, (name, *_) in SLICES.items():
                end = f"{name}_{r}.png"
                tasks += [pool.submit(plot_fake_vs_real, emb, mb, r, rows, "SumPt", eff / f"H1_two_variables{end}", args.pdf, (T_SHOW,)),
                          pool.submit(plot_fake_vs_real, emb, mb, r, rows, "SumPt", eff / f"H1_fake_vs_real_sum{end}", args.pdf),
                          pool.submit(plot_fake_vs_real, emb, mb, r, rows, "SumFrac", eff / f"H2_fake_vs_real_frac{end}", args.pdf),
                          pool.submit(plot_fakes_at_target, emb, mb, r, rows, eff / f"H3_fakes_at_95{end}", args.pdf),
                          pool.submit(plot_sum_spectra, emb, mb, cone, pp, r, rows, args.output_dir / f"spectra/H4_hard_sum{end}", args.pdf),
                          pool.submit(plot_sum_remaining, emb, mb, cone, pp, r, rows, eff / f"H5_remaining{end}", args.pdf)]
        for task in tasks:
            task.result()


if __name__ == "__main__":
    main()
