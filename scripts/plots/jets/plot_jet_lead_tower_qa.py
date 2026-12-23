#!/usr/bin/env python3
"""QA behind the leading-tower plots D7 to D10 of plot_jet_lead_tower.py (tasks/jet-leading-tower.md), for the same three MC
samples: PYTHIA8 p+p, PYTHIA8 embedded in HIJING and minimum-bias HIJING. Everything comes from the merged Fun4All and Jet-JES
hists of the productions; the pT-hat samples are added with the weights of plot_jet_lead_tower.py. Jets: iterative UE, no flow.

Outputs, under --output-dir (<r> = r02, r03):
  Q1_events.png          events left after each event cut, as a share of the generated ones and counted (not weighted),
                         z vertex before the cuts (|z| < 150 cm) and centrality after them
  Q2_truth_windows.png   leading truth-jet pT (R = 0.4) of each weighted pT-hat sample, before (dashed) and in its window, and the
                         sum; below, the ratio of neighbouring samples before the windows, 1 where they can be joined
  Q3_jet_pt_<r>.png      reco pT of the jets and random cones used in D7 to D10, one panel per centrality class
  Q4_matching.png        matching efficiency vs truth pT, and Delta R to the closest free reco jet before the matching cut
  Q5_lead_vs_jet_pt_<r>.png  leading summed tower pT vs jet pT, each jet pT bin normalized to 1, with the mean
  Q6_random_cones.png    random cones of the MB HIJING events, one row per R: position, share and number left after each cut,
                         subtracted cone pT and subtracted UE pT, per centrality class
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
from matplotlib.colors import LinearSegmentedColormap, LogNorm
import mplhep as hep

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_jet_bkgsub_compare import save_fig                                                              # noqa: E402
from plot_jet_jes_overlay import load_weights, parse_sample_list, MODES, XSEC_WIKI_RUN28, XSEC_WIKI_RUN31  # noqa: E402
from plot_jet_lead_tower import (BASE, CENT20, COLOR, EMB_GEN_LIST, EMB_LIST, EVENT_CUTS, FS_ROW as FS, MB_LIST, MC_LABEL, MC_MARKER,  # noqa: E402
                                 PP_GEN_LIST, PP_LIST, RADII, UE_LABEL, info_column, short)

MB_GEN_LIST = BASE / "f4a_bkgsub_mc/12-21-26-hijing-mb/test.list"
OUTPUT_DIR = BASE / "plots/Jet-Ana/jet_lead_tower/qa"

WINDOW_EDGES = {"real": (10, 21, 31), "pp": (12, 25, 31, 41)}    # GeV, lower edges of the truth windows, as run in Jet-JES
CENT_COLOR = dict(zip(CENT20, ("#b2182b", "#ef8a62", "#2166ac")))
SAMPLE_COLOR = ("#1b9e77", "#d95f02", "#7570b3", "#e7298a")
MATCH_FRAC = 0.75                                               # Delta R cut of Jet-JES, in units of R
DR_PT_MIN = 20                                                  # GeV, truth jets of the Delta R panel
# pale, so that the green, blue and red points of Q5 stand out
PALE = LinearSegmentedColormap.from_list("pale", ("#fffdf5", "#fdeebb", "#f8d488", "#eebb66"))
MIN_MEAN = 20                                                   # effective jets needed for a mean in Q5


class Sample:
    """Weighted sum of the hists of one MC sample: hist(name) from Jet-JES, gen(name) from Fun4All, each (values, variances)."""

    def __init__(self, files, gen_files, weights, tags, match):
        self.weights, self.tags, self.match = weights, tags, match
        self.files = {s: uproot.open(p) for s, p in files.items()}
        self.gen_files = {s: uproot.open(gen_files[s]) for s in files}

    def one(self, s, name, gen=False):
        h = (self.gen_files if gen else self.files)[s][name]
        w = self.weights[s]
        return np.stack([h.values() * w, h.variances() * w * w])

    def hist(self, name, gen=False):
        return sum(self.one(s, name, gen) for s in self.files)

    def edges(self, name, axis=0, gen=False):
        return next(iter((self.gen_files if gen else self.files).values()))[name].axes[axis].edges()

    def cent_sum(self, pattern, c):
        """pattern with {tag}, added over the Jet-JES classes of c (p+p has a single one)."""
        return sum(self.hist(pattern.format(tag=t)) for t in self.tags[c])


def rebin(spec, n):
    return spec.reshape(2, -1, n).sum(2)


def steps(ax, edges, spec, norm=1.0, **kw):
    """Density with errors as steps."""
    width = np.diff(edges) * norm
    y, dy = spec[0] / width, np.sqrt(spec[1]) / width
    color = kw.get("color")
    ax.stairs(y, edges, lw=2.5, **kw)
    ax.errorbar(0.5 * (edges[1:] + edges[:-1]), y, dy, fmt="none", color=color, elinewidth=1.3)
    return y


def eff(passed, total):
    """Efficiency of a subset and its weighted binomial error."""
    with np.errstate(divide="ignore", invalid="ignore"):
        e = passed[0] / total[0]
        return e, np.sqrt(np.clip((1 - e) ** 2 * passed[1] + e ** 2 * (total[1] - passed[1]), 0, None)) / total[0]


def style(ax, xlabel="", ylabel=""):
    ax.set_xlabel(xlabel, fontsize=FS + 1)
    ax.set_ylabel(ylabel, fontsize=FS + 1)
    ax.tick_params(labelsize=FS - 2)


def column(fig, x, y, lines):
    fig.text(x, y, "\n".join(lines), ha="left", va="top", fontsize=FS - 1, linespacing=1.4)


# Figures
# ---------------------------------------------------------------------------------------------------------------------

def bar_labels(ax, x, shares, counts, color="white"):
    """Count of each bar (three significant figures) upright inside it, its share on top (not for the first step, which is 1); both on top of a low bar."""
    for k, (xk, v, n) in enumerate(zip(x, shares, counts)):
        share = f"{v:.2f}" if v > 0.05 else f"{100 * v:.2g}%"
        if v > 0.35:
            ax.text(xk, 0.02, short(n), ha="center", va="bottom", rotation=90, fontsize=FS - 4, color=color)
            if k > 0:
                ax.text(xk, v + 0.01, share, ha="center", va="bottom", fontsize=FS - 6)
        else:
            ax.text(xk, v + 0.015, f"{short(n)} ({share})", ha="center", va="bottom", rotation=90, fontsize=FS - 4)


def cut_flow(sample, key):
    """{step: (share of the generated events, weighted over the pT-hat samples; events, not weighted)}."""
    n, events = {}, {}
    for s, w in sample.weights.items():
        for files, names in ((sample.gen_files, {"All": "Generated", "Has Z": "Has vertex", "|z| < 10 cm": "z", "MB": "MB"}),
                             (sample.files, {"Centrality 0-60%": "Cent", "Lead": "Window"})):
            h = files[s]["hEvent"]
            for label, v in zip(h.axis().labels(), h.values()):
                name = names.get("Lead" if label.startswith("Lead") else label)
                if name and not (files is sample.files and label == "All") and not (key == "pp" and name == "MB"):
                    n[name] = n.get(name, 0) + w * v
                    events[name] = events.get(name, 0) + v
    return {k: (v / n["Generated"], events[k]) for k, v in n.items()}


def plot_events(samples, out, pdf):
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(1, 3, figsize=(33, 9), gridspec_kw={"width_ratios": (1.45, 1, 1)})
    fig.subplots_adjust(left=0.04, right=0.83, top=0.95, bottom=0.17, wspace=0.22)
    labels = {"Generated": "Generated", "Has vertex": "Has\nvertex", "z": r"$|z|$" "\n" r"$< 10$ cm", "MB": "Min.\nbias", "Cent": "Cent.\n0–60%",
              "Window": "Truth\nwindow"}
    for i, (key, sample) in enumerate(samples.items()):
        flow = cut_flow(sample, key)
        print(f"Events left, {MC_LABEL[key]}: " + ", ".join(f"{k} {v:.4f} ({n:,.0f})" for k, (v, n) in flow.items()))
        x = [list(labels).index(k) + 0.27 * (i - 1) for k in flow]
        shares, counts = zip(*flow.values())
        axes[0].bar(x, shares, width=0.25, color=COLOR[key], label=MC_LABEL[key].split(" (")[0])
        bar_labels(axes[0], x, shares, counts)

        z = rebin(sample.hist("hVtxZ", gen=True), 10)
        steps(axes[1], sample.edges("hVtxZ", gen=True)[::10], z, z[0].sum(), color=COLOR[key], ls="--" if key == "fake" else "-")
        if key != "pp":
            c = sample.hist("hCentrality")
            steps(axes[2], sample.edges("hCentrality"), c, c[0].sum(), color=COLOR[key], ls="--" if key == "fake" else "-")
            print(f"Centrality, {MC_LABEL[key]}: first filled bin holds {c[0][1] / c[0].sum():.4f}, 10-50 % on average {c[0][11:51].mean() / c[0].sum():.4f} per 1 %")
    axes[0].set_xticks(range(len(labels)), labels.values())
    axes[0].minorticks_off()
    axes[0].set_ylim(0, 1.12)
    style(axes[0], "", "Fraction of generated events")
    axes[0].tick_params(axis="x", labelsize=FS - 4, length=0)
    for z in (-10, 10):
        axes[1].axvline(z, color="gray", ls="--", lw=1.5)
    axes[1].set_xlim(-150, 150)
    axes[1].set_ylim(0, None)
    style(axes[1], r"$z_{\mathrm{vtx}}$ [cm]", r"(1/$N$) $dN/dz$ [cm$^{-1}$]")
    axes[1].text(0.04, 0.95, "Before the cuts", transform=axes[1].transAxes, ha="left", va="top", fontsize=FS)
    axes[2].set_xlim(0, 60)
    axes[2].set_ylim(0, None)
    axes[2].text(0.96, 0.95, "After the cuts", transform=axes[2].transAxes, ha="right", va="top", fontsize=FS)
    style(axes[2], "Centrality [%]", r"(1/$N$) $dN/d$Centrality [%$^{-1}$]")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.842, 0.96), fontsize=FS - 1, frameon=False, handlelength=1.2, borderpad=0, borderaxespad=0)
    column(fig, 0.842, 0.76, EVENT_CUTS)
    save_fig(fig, out / "Q1_events.png", pdf, dpi=130)
    plt.close(fig)


def plot_truth_windows(samples, out, pdf):
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(2, 2, figsize=(22, 13), sharex=True, gridspec_kw={"height_ratios": (2.6, 1)})
    fig.subplots_adjust(left=0.07, right=0.98, top=0.95, bottom=0.08, wspace=0.18, hspace=0.05)
    name = "hMaxPtTruthR04"
    for (ax, low), key in zip(axes.T, ("real", "pp")):
        sample, bounds = samples[key], WINDOW_EDGES[key]
        edges = sample.edges(name)
        before = {s: sample.one(s, name) for s in sample.files}
        for color, lo, hi, s in zip(SAMPLE_COLOR, bounds, bounds[1:] + (None,), before):
            ax.stairs(before[s][0], edges, color=color, lw=1.5, ls="--")
            window = sample.one(s, name + "_window")
            text = rf"{s}: {lo}–{hi} GeV" if hi else rf"{s}: $\geq$ {lo} GeV"
            ax.stairs(window[0], edges, color=color, lw=3, label=text)
        total = sample.hist(name + "_window")
        ax.errorbar(0.5 * (edges[1:] + edges[:-1]), total[0], np.sqrt(total[1]), fmt="o", ms=4, color="black", label="Sum", zorder=5)
        names = list(before)
        for color, s0, s1, edge in zip(SAMPLE_COLOR[1:], names, names[1:], bounds[1:]):
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = before[s1][0] / before[s0][0]
                err = ratio * np.sqrt(before[s1][1] / before[s1][0] ** 2 + before[s0][1] / before[s0][0] ** 2)
            ok = err < 0.3
            low.errorbar((0.5 * (edges[1:] + edges[:-1]))[ok], ratio[ok], err[ok], fmt="o", ms=6, color=color, label=f"{s1} / {s0}")
            i = int(edge)                                       # 1 GeV bins from 0
            v = slice(i, i + 5)
            r5 = before[s1][0][v].sum() / before[s0][0][v].sum()
            print(f"Truth window, {key}: {s1} / {s0} = {r5:.3f} +- {r5 * np.sqrt(sum(before[s][1][v].sum() / before[s][0][v].sum() ** 2 for s in (s0, s1))):.3f}"
                  f" in the 5 GeV above the edge at {edge} GeV")
            for a in (ax, low):
                a.axvline(edge, color="gray", lw=1.2, ls=":")
        ax.set_yscale("log")
        ax.set_xlim(0, 80)
        peak = total[0].max()
        ax.set_ylim(peak * 1e-8, peak * 100)
        ax.set_title(MC_LABEL[key].split(" (")[0], fontsize=FS + 3, pad=10)
        style(ax, "", r"$d\sigma/dp_{T}$ [pb/GeV]")
        ax.stairs([], [0], color="gray", lw=1.5, ls="--", label="Before the window")
        ax.legend(loc="upper right", fontsize=FS - 1, frameon=False, handlelength=1.3)
        low.axhline(1, color="black", lw=1.2)
        low.set_ylim(0, 2)
        style(low, r"Leading truth-jet $p_{T}$ ($R = 0.4$) [GeV]", "Sample ratio")
        low.legend(loc="upper right", ncols=3, fontsize=FS - 4, frameon=False, handlelength=1.0, columnspacing=1.2)
    save_fig(fig, out / "Q2_truth_windows.png", pdf, dpi=130)
    plt.close(fig)


def lead_vs_pt(sample, r, c):
    return sample.cent_sum(f"h2LeadSumPt_{r}_iternf_{sample.match}_{{tag}}", c)


def plot_jet_pt(samples, r, out, pdf):
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(1, 3, figsize=(29, 8.6), sharey=True)
    fig.subplots_adjust(left=0.055, right=0.79, top=0.92, bottom=0.13, wspace=0.05)
    pt_edges = samples["real"].edges(f"h2LeadSumPt_{r}_iternf_matched_{samples['real'].tags[CENT20[0]][0]}")
    for ax, c in zip(axes, CENT20):
        for key, sample in samples.items():
            spec = lead_vs_pt(sample, r, c).sum(2)[:, :50]      # to 60 GeV
            steps(ax, pt_edges[:51:2], rebin(spec, 2), spec[0].sum(), color=COLOR[key], label=MC_LABEL[key])
        # the random cones in the same bins, as points: too few for a readable step line
        cone = samples["fake"].cent_sum(f"h2ConeLeadSumPtCalib_{r}_{{tag}}", c).sum(2)[:, :50]
        v, var = rebin(cone, 2) / cone[0].sum() / 2
        ok = v > 0
        ax.errorbar((pt_edges[:50:2] + 1)[ok], v[ok], np.sqrt(var[ok] / cone[0].sum() / 2), color=COLOR["cone"],
                    fmt=MC_MARKER["cone"], ms=11, mfc="none", mew=2, elinewidth=1.5, label=MC_LABEL["cone"])
        n15 = {"cones": cone[0], "MB HIJING jets": lead_vs_pt(samples["fake"], r, c).sum(2)[0]}
        print(f"Jet pT {r} {c[0]}-{c[1]}%, share above 15 GeV: " + ", ".join(
            f"{k} {n[5:].sum() / n.sum():.4f} +- {np.sqrt(n[5:].sum() * n[:5].sum() / n.sum()) / n.sum():.4f} (of {n.sum():.0f})" for k, n in n15.items()))
        ax.set_yscale("log")
        ax.set_xlim(10, 60)
        ax.set_xticks(range(10, 60, 10))
        ax.set_ylim(1e-7, 2)
        ax.set_title(f"HIJING: {c[0]}–{c[1]}%", fontsize=FS + 3, pad=10)
        style(ax, r"Calib. reco jet or cone $p_{T}$ [GeV]")
    axes[0].set_ylabel(r"(1/$N_{\mathrm{jet}}$) $dN/dp_{T}$ [GeV$^{-1}$]", fontsize=FS + 1)
    info_column(fig, axes[0], 0.803, r, r"Calib. jet $p_{T} \geq 10$ GeV", FS)
    save_fig(fig, out / f"Q3_jet_pt_{r}.png", pdf, dpi=130)
    plt.close(fig)


def plot_matching(samples, out, pdf):
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(2, 2, figsize=(24, 16))
    fig.subplots_adjust(left=0.06, right=0.79, top=0.96, bottom=0.07, wspace=0.17, hspace=0.2)
    classes = [("pp", CENT20[0], COLOR["pp"], "s", "PYTHIA8 p+p")]
    classes += [("real", c, CENT_COLOR[c], "o", f"PYTHIA8 + HIJING\n{c[0]}–{c[1]}%") for c in CENT20]
    for (left, right), (r, (radius, eta)) in zip(axes, RADII.items()):
        for key, c, color, marker, label in classes:
            sample = samples[key]
            total = sum(sample.cent_sum(f"hTruth_{r}_eta{i}_{{tag}}", c) for i in range(4))
            passed = sum(sample.cent_sum(f"hTruthMatched_{r}_iternf_eta{i}_{{tag}}", c) for i in range(4))
            edges = sample.edges(f"hTruth_{r}_eta0_{sample.tags[c][0]}")
            e, de = eff(passed, total)
            left.errorbar(0.5 * (edges[1:] + edges[:-1]), e, de, fmt=marker, ms=9, color=color, label=label)
        for key in ("pp", "real"):
            name = f"h2DeltaR_{r}_iternf"
            spec = samples[key].hist(name)[:, int(DR_PT_MIN // 2):].sum(1)
            steps(right, samples[key].edges(name, 1), spec, spec[0].sum(), color=COLOR[key], label=MC_LABEL[key].split(" (")[0] + (", 0–60%" if key == "real" else ""))
            cut = int(round(MATCH_FRAC * radius / 0.01))
            print(f"Matching, {r}, {key}: {spec[0][:cut].sum() / spec[0].sum():.4f} of the truth jets >= {DR_PT_MIN} GeV with a free reco jet pass the Delta R cut")
        left.axhline(1, color="gray", lw=1.2, ls=":")
        left.set_xlim(0, 60)
        left.set_ylim(0, 1.1)
        style(left, r"Truth jet $p_{T}$ [GeV]", "Matching efficiency")
        left.text(0.96, 0.06, rf"$R = {radius:g}$, $|\eta| < {eta:g}$", transform=left.transAxes, ha="right", va="bottom", fontsize=FS + 1)
        right.axvline(MATCH_FRAC * radius, color="black", lw=1.8, ls="--", label=rf"Matching cut, {MATCH_FRAC:g}$R$")
        right.set_yscale("log")
        right.set_xlim(0, 0.6)
        style(right, r"$\Delta R$ (truth, closest reco jet)", r"(1/$N$) $dN/d\Delta R$")
        right.text(0.96, 0.95, rf"$R = {radius:g}$" "\n" rf"Truth $p_{{T}} \geq {DR_PT_MIN}$ GeV", transform=right.transAxes, ha="right", va="top", fontsize=FS + 1)
    box = axes[0][0].get_position()
    for ax, y, title in ((axes[0][0], box.y1, "Left"), (axes[0][1], box.y1 - 0.31, "Right")):
        fig.text(0.803, y, title, ha="left", va="top", fontsize=FS, weight="bold")
        fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.803, y - 0.03), fontsize=FS - 1, frameon=False, handlelength=1.2,
                   borderpad=0, borderaxespad=0)
    column(fig, 0.803, box.y1 - 0.47, (UE_LABEL, "") + EVENT_CUTS)
    save_fig(fig, out / "Q4_matching.png", pdf, dpi=130)
    plt.close(fig)


def mean_of(h2, centers):
    """Mean along the last axis per row and its error, nan below MIN_MEAN effective entries."""
    v, var = h2
    n = v.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = v @ centers / n
        err = np.sqrt((var * (centers[None, :] - mean[:, None]) ** 2).sum(1)) / n
        few = ~(n ** 2 / var.sum(1) >= MIN_MEAN)
    mean[few] = np.nan
    return mean, err


def plot_lead_vs_jet_pt(samples, r, out, pdf):
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(2, 3, figsize=(29, 15.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.05, right=0.74, top=0.95, bottom=0.07, wspace=0.05, hspace=0.05)
    name = f"h2LeadSumPt_{r}_iternf_matched_{samples['real'].tags[CENT20[0]][0]}"
    pt_edges, t_edges = samples["real"].edges(name)[:31], samples["real"].edges(name, 1)
    x, t = 0.5 * (pt_edges[1:] + pt_edges[:-1]), 0.5 * (t_edges[1:] + t_edges[:-1])
    image = None
    for row, key in zip(axes, ("real", "fake")):
        for ax, c in zip(row, CENT20):
            for s in ("pp", key):
                h2 = lead_vs_pt(samples[s], r, c)[:, :30]
                if s == key:
                    v = h2[0].reshape(30, -1, 5).sum(2)
                    norm = v.sum(1, keepdims=True)
                    v = np.divide(v, norm, out=np.zeros_like(v), where=norm > 0) / 0.5
                    image = ax.pcolormesh(pt_edges, t_edges[::5], np.ma.masked_less_equal(v, 0).T, cmap=PALE, norm=LogNorm(1e-3, 1), rasterized=True)
                mean, err = mean_of(h2, t)
                ax.errorbar(x, mean, err, fmt=MC_MARKER[s], ms=10, color=COLOR[s], mec="white", mew=0.8, label=MC_LABEL[s], zorder=5)
            ax.set_xlim(10, 40)
            ax.set_ylim(0, 20)
            ax.set_yticks(range(0, 20, 5))
            ax.tick_params(labelsize=FS - 2)
            ax.text(0.04, 0.95, MC_LABEL[key].split(" (")[0], transform=ax.transAxes, ha="left", va="top", fontsize=FS + 1)
        row[0].set_ylabel(r"Leading summed tower $p_{T}$ [GeV]", fontsize=FS + 1)
    for ax, c in zip(axes[0], CENT20):
        ax.set_title(f"HIJING: {c[0]}–{c[1]}%", fontsize=FS + 3, pad=10)
    for ax in axes[1]:
        ax.set_xlabel(r"Calib. reco jet $p_{T}$ [GeV]", fontsize=FS + 1)
        ax.set_xticks(range(10, 40, 5))
    box = axes[1][0].get_position()
    cax = fig.add_axes((0.75, box.y0, 0.012, axes[0][0].get_position().y1 - box.y0))
    bar = fig.colorbar(image, cax=cax)
    bar.set_label(r"(1/$N_{\mathrm{jet}}$) $dN/dp_{T}^{\mathrm{tower}}$ per jet $p_{T}$ bin [GeV$^{-1}$]", fontsize=FS)
    bar.ax.tick_params(labelsize=FS - 3)
    # legend entries of the three samples: the fake one is only in the lower row
    axes[0][0].errorbar([], [], [], fmt=MC_MARKER["fake"], ms=10, color=COLOR["fake"], mec="white", mew=0.8, label=MC_LABEL["fake"])
    info_column(fig, axes[0][0], 0.818, r, "Points: mean", FS)
    save_fig(fig, out / f"Q5_lead_vs_jet_pt_{r}.png", pdf, dpi=130)
    plt.close(fig)


def plot_cones(samples, out, pdf):
    hep.style.use("ATLAS")
    mb = samples["fake"]
    fig, axes = plt.subplots(2, 4, figsize=(34, 17))
    fig.subplots_adjust(left=0.035, right=0.985, top=0.95, bottom=0.07, wspace=0.24, hspace=0.24)
    cut_names = ("All", r"$|\eta|$ cut", r"$E > 0$", r"$p_{T}^{\mathrm{calib}}$" "\n" r"$\geq 10$ GeV")
    for row, (r, (radius, eta_max)) in zip(axes, RADII.items()):
        name = f"h2ConeEtaPhi_{r}"
        x, y, n = mb.edges(name), mb.edges(name, 1), mb.hist(name)[0]
        mesh = row[0].pcolormesh(x[::2], y[::4], n.reshape(len(x) // 2, 2, len(y) // 4, 4).sum((1, 3)).T, cmap="viridis", vmin=0, rasterized=True)
        bar = fig.colorbar(mesh, ax=row[0], pad=0.02)
        bar.set_label("Cones", fontsize=FS)
        bar.ax.tick_params(labelsize=FS - 4)
        for v in (-eta_max, eta_max):
            row[0].plot((v, v), (0, y[-1]), color="white", ls="--", lw=3)
        row[0].set_xlim(-1.1, 1.1)
        row[0].set_ylim(0, y[-1])
        style(row[0], rf"Cone $\eta$ (dashed: jet $|\eta| < {eta_max:g}$)", r"Cone $\phi$ [rad]")
        inside = n[np.abs(0.5 * (x[1:] + x[:-1])) < 0.8].sum(0)
        chi2 = ((inside - inside.mean()) ** 2 / inside.mean()).sum()
        n_eta = n.sum(1)[np.abs(0.5 * (x[1:] + x[:-1])) < 0.8]
        chi2_eta = ((n_eta - n_eta.mean()) ** 2 / n_eta.mean()).sum()
        print(f"Cones {r}: flat within |eta| < 0.8, chi2 / ndf = {chi2:.0f} / {len(inside) - 1} in phi, {chi2_eta:.0f} / {len(n_eta) - 1} in eta")

        for i, c in enumerate(CENT20):
            label, color = f"{c[0]}–{c[1]}%", CENT_COLOR[c]
            sel = slice(*c)                                     # 1 % bins from 0
            cuts = mb.hist(f"h2ConeCutsCent_{r}")[0][sel].sum(0)
            x_bar = np.arange(len(cuts)) + 0.27 * (i - 1)
            row[1].bar(x_bar, cuts / cuts[0], width=0.25, color=color, label=label)
            bar_labels(row[1], x_bar, cuts / cuts[0], cuts, "black" if c == (20, 40) else "white")   # the pale bars

            name = f"h2ConeSubPtCent_{r}"
            pt, edges = mb.hist(name)[:, sel].sum(1), mb.edges(name, 1)
            mid = 0.5 * (edges[1:] + edges[:-1])
            mean = np.average(mid, weights=pt[0])
            rms = np.sqrt(np.average((mid - mean) ** 2, weights=pt[0]))
            steps(row[2], edges, pt, pt[0].sum(), color=color, label=f"{label}: mean {mean:.2f}, RMS {rms:.2f} GeV")

            name = f"h2ConeBkgPtCent_{r}"
            bkg, edges = mb.hist(name)[:, sel].sum(1), mb.edges(name, 1)
            mean_bkg = np.average(0.5 * (edges[1:] + edges[:-1]), weights=bkg[0])
            steps(row[3], edges, bkg, bkg[0].sum(), color=color, label=f"{label}: mean {mean_bkg:.1f} GeV")
            print(f"Cones {r} {label}: {cuts.astype(int).tolist()}, subtracted pT mean {mean:.3f} RMS {rms:.3f} GeV, UE pT {mean_bkg:.2f} GeV")
        row[1].set_xticks(range(len(cut_names)), cut_names)
        row[1].minorticks_off()
        row[1].set_ylim(0, 1.5)
        row[1].legend(loc="upper right", fontsize=FS - 1, frameon=False, title=rf"MB HIJING, $R = {radius:g}$", title_fontsize=FS)
        style(row[1], "", "Fraction of cones left")
        row[1].tick_params(axis="x", length=0)                  # a tick would look like a minus sign before the numbers
        row[2].set_yscale("log")
        row[2].set_xlim(-20, 30)
        row[2].set_ylim(1e-6, 50)
        row[2].legend(loc="upper right", fontsize=FS - 2, frameon=False, handlelength=1.2)
        style(row[2], r"Subtracted cone $p_{T}$ (no JES) [GeV]", r"(1/$N$) $dN/dp_{T}$ [GeV$^{-1}$]")
        row[3].set_yscale("log")
        row[3].set_xlim(0, 20 if radius < 0.25 else 40)
        row[3].set_ylim(1e-5, 50)
        row[3].legend(loc="upper right", fontsize=FS - 2, frameon=False, handlelength=1.2)
        style(row[3], r"Subtracted UE $p_{T}$ [GeV]", r"(1/$N$) $dN/dp_{T}$ [GeV$^{-1}$]")
    save_fig(fig, out / "Q6_random_cones.png", pdf, dpi=110)
    plt.close(fig)


def load_samples(args):
    """Opens the files; called in each process, since open files cannot be sent to one."""
    cents = {c: [f"cent_{lo}_{lo + 10}" for lo in range(*c, 10)] for c in CENT20}
    emb, pp = parse_sample_list(args.emb_list), parse_sample_list(args.pp_list)
    emb_gen, pp_gen = parse_sample_list(args.emb_gen_list), parse_sample_list(args.pp_gen_list)
    return {
        "pp": Sample(pp, pp_gen, load_weights(pp_gen, pp, "wiki", XSEC_WIKI_RUN28, {}), {c: ["cent_0_100"] for c in CENT20}, "matched"),
        "real": Sample(emb, emb_gen, load_weights(emb_gen, emb, "wiki", XSEC_WIKI_RUN31, MODES["hijing"]["norm"]), cents, "matched"),
        "fake": Sample({"MB": args.mb_list.read_text().split()[0]}, {"MB": args.mb_gen_list.read_text().split()[0]}, {"MB": 1.0}, cents, "incl"),
    }


def run(args, func, extra):
    func(load_samples(args), *extra, args.output_dir, args.pdf)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-e", "--emb-list", type=Path, default=EMB_LIST, help="Merged Jet-JES files of the embedded samples (default: %(default)s)")
    p.add_argument("--emb-gen-list", type=Path, default=EMB_GEN_LIST, help="Merged Fun4All hist files of the same samples (default: %(default)s)")
    p.add_argument("-m", "--mb-list", type=Path, default=MB_LIST, help="Merged Jet-JES file of MB HIJING (default: %(default)s)")
    p.add_argument("--mb-gen-list", type=Path, default=MB_GEN_LIST, help="Merged Fun4All hist file of MB HIJING (default: %(default)s)")
    p.add_argument("-p", "--pp-list", type=Path, default=PP_LIST, help="Merged Jet-JES files of the p+p samples (default: %(default)s)")
    p.add_argument("--pp-gen-list", type=Path, default=PP_GEN_LIST, help="Merged Fun4All hist files of the p+p samples (default: %(default)s)")
    p.add_argument("-j", "--jobs", type=int, default=6, help="Parallel processes, one figure each (default: %(default)s)")
    p.add_argument("-o", "--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory (default: %(default)s)")
    p.add_argument("--pdf", action="store_true", help="Also write PDFs")
    args = p.parse_args()

    figures = [(plot_events, ()), (plot_truth_windows, ()), (plot_matching, ()), (plot_cones, ())]
    figures += [(func, (r,)) for func in (plot_jet_pt, plot_lead_vs_jet_pt) for r in RADII]
    with ProcessPoolExecutor(args.jobs) as pool:
        for task in [pool.submit(run, args, func, extra) for func, extra in figures]:
            task.result()


if __name__ == "__main__":
    main()
