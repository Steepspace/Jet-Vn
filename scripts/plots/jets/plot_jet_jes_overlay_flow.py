#!/usr/bin/env python3
"""
Jet energy scale (JES) and resolution (JER) vs the angle of the truth jet to the second-order event plane, from the Jet-JES
mode 0 outputs of the flow-modulated data+MC overlay (embed_reboot, run 72955, Jet10 / Jet20, Fun4All_BkgSub --do-flow 3).
Study plan and results: tasks/jet-jes-overlay-flow.md (Step 3).

UE subtraction methods: iter (flow-modulated UE, Psi_2 from the data sEPD), iteremb (flow-modulated UE, Psi_2 from the
data+MC sEPD) and iternf (flat UE). Angles: psiemb (Psi_2 of the data+MC sEPD, the main one) and psidata (data sEPD, cross-check).
Delta phi = |phi_truth - Psi_2| folded to [0, pi/2], 12 bins of pi/24 in Jet-JES, merged here per truth-pT bin (DPHI_PT_BINS).

The samples are weighted and stitched as in plot_jet_jes_overlay.py (wiki weights, from h_gen_integral of the f4a hist files),
and the response pT_reco / pT_truth is fitted with the same iterative Gaussian: JES = mu, JER = sigma / mu.

Modulation fits, by weighted linear least squares over the Delta phi bins, with the basis functions averaged over each bin:
  JES, JER, matching efficiency, reco-jet yield:  y(dphi) = c0 (1 + 2 a2 cos 2 dphi)        (and + 2 a4 cos 4 dphi, a second fit)
  jet-axis shift (phi_reco - phi_truth vs the signed phi_truth - Psi_2):  c0 + A sin 2 dphi (absolute, rad)
a2 is relative to the measured Psi_2 (not corrected for the event-plane resolution). For iternf the subtracted UE is flat,
so in-plane jets are expected to be under-subtracted: a2 > 0. For the reco-jet yield (all reco jets with E > 0 above a
calibrated pT cut) a2 is the fake jet v2 of the reconstruction; the truth jets are flat by construction.

Outputs (in --output-dir). By default pT integrated: truth pT >= 24 GeV for the JES / JER, all reco jets in the trees
(pt_calib >= 10 GeV) for the reco-jet v2. --pt-binned adds the truth-pT bins and the reco pT cuts 16, 20, 30 GeV.
  jes_dphi/<angle>/, jer_dphi/<angle>/   mu (sigma / mu) vs Delta phi: the 6 classes + 0-60% (grid), and one panel per method
                                         with the 6 classes overlaid (*_methods_*), with the fits
  a2/                                    a2 vs centrality, psiemb vs psidata (--pt-binned: also a2 vs truth pT)
  fake_v2/                               reco-jet v2 vs centrality, and the Delta phi distributions (dist/)
  shift/                                 mean phi_reco - phi_truth vs the signed angle
  match_eff/                             matching efficiency vs Delta phi
  fits/                                  response in plane vs out of plane, with the Gaussian fits
  truth/                                 truth-jet Delta phi distribution (flat by construction)
  dphi_fit_table.csv, modulation_table.csv
"""

import argparse
import concurrent.futures
import csv
import os
import textwrap
from pathlib import Path
import re
import sys
import numpy as np
import uproot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mplhep as hep

from plot_jet_bkgsub_compare import save_fig
from plot_jet_noflow_compare import add_header
from plot_jet_jes_overlay import (XSEC_WIKI_OVERLAY, RADII, CALIBS, JES_YLABEL, JER_YLABEL, parse_sample_list, load_weights, add_hists, stitch,
                                  pt_slice, response_in_pt, fit_response, gaussian, jer, binomial_eff, sample_window, print_event_summary)

METHODS = {
    "iter": {"label": r"Iterative, $\Psi_{2}$ data sEPD", "color": "#984ea3", "marker": "o"},
    "iteremb": {"label": r"Iterative, $\Psi_{2}$ data+MC sEPD", "color": "#377eb8", "marker": "D"},
    "iternf": {"label": "Iterative No Flow", "color": "#e41a1c", "marker": "s"},
}
TRUTH_STYLE = {"label": "Truth", "color": "black", "marker": "*"}
ANGLES = {
    "psiemb": {"label": r"$\Psi_{2}$: data+MC sEPD", "marker_fill": True},
    "psidata": {"label": r"$\Psi_{2}$: data sEPD", "marker_fill": False},
}

CENT_CLASSES = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 60)]
CENT_ALL = "0_60"
CENTS = [f"{lo}_{hi}" for lo, hi in CENT_CLASSES] + [CENT_ALL]

N_DPHI = 12
DPHI_MAX = np.pi / 2
DPHI_WIDTH = DPHI_MAX / N_DPHI

# Truth-pT bins (on the 2 GeV grid) of the Delta phi fits, from 24 GeV (below, the reco pt_calib >= 10 GeV tree cut truncates
# the response), with the number of Jet-JES Delta phi bins merged into one (12 / merge bins). n_eff per 10% class and 12 bins
# is ~300 / 640 / 210 at 24-28 / 28-32 / 32-36 GeV and falls fast above (tasks/jet-jes-overlay-flow.md, Delta phi binning)
# PT_INTEGRATED: every truth jet from 24 GeV to the top of the Jet-JES truth-pT axis (100 GeV)
PT_AXIS_MAX = 100
PT_INTEGRATED = (24, PT_AXIS_MAX)
DPHI_PT_BINS = [(24, 28, 1), (28, 32, 1), (32, 36, 1), (24, 36, 1), (36, 40, 2), (40, 46, 3), (46, 52, 6), (52, 60, 6), (*PT_INTEGRATED, 1)]
HEADLINE_PT = (24, 36)
# a2 vs truth pT: the non-overlapping bins
PT_SERIES = [(lo, hi) for lo, hi, _ in DPHI_PT_BINS if (lo, hi) not in (HEADLINE_PT, PT_INTEGRATED)]
# the six classes in one panel (plot_jes_dphi_methods)
CENT_COLORS = ["#440154", "#3b528b", "#21918c", "#5ec962", "#e6a700", "#d62728"]
# matching efficiency vs Delta phi: pT integrated; with --pt-binned also two truth-pT bins
EFF_PT_BINS = [PT_INTEGRATED]
EFF_PT_BINS_BINNED = [PT_INTEGRATED, (24, 36), (36, 60)]
# fit QA: in plane (Delta phi < pi/8) vs out of plane (> 3 pi/8), truth pT integrated, 0-60%
FIT_QA_GROUPS = {"in": (range(0, 3), r"$\Delta\phi < \pi/8$", "#1b9e77"), "out": (range(9, 12), r"$\Delta\phi > 3\pi/8$", "#d95f02")}

# reco-jet yield vs Delta phi: calibrated (raw) pT cuts on the 1 GeV grid of h2RecoDPhi; the truth reference on the 2 GeV grid of
# h2TruthDPhi, so 16 instead of 15. Default: pT integrated, i.e. every reco jet in the trees (pt_calib >= 10 GeV tree cut);
# with --pt-binned the four cuts
FAKE_PT_CUTS = [10]
FAKE_PT_CUTS_BINNED = [10, 16, 20, 30]
# a2 vs centrality: pT integrated; with --pt-binned also the bins up to 36 GeV
A2_CENT_PT_BINS = [PT_INTEGRATED]
A2_CENT_PT_BINS_BINNED = [(24, 28), (28, 32), (32, 36), HEADLINE_PT, PT_INTEGRATED]

RUN = 72955
SAMPLE_TEXT = "Data + PYTHIA8 Overlay (Jet10–20)"
# the flow-fit cuts apply to both flow-modulated subtractions (one common event selection for all three methods)
SELECTION_TEXT = (r"$|z| < 10$ cm & MB, Good Calo-MBD" "\n" r"Calo $v_{2}$ fit OK, $|v_{2}^{\mathrm{calo}}| < 0.48$" "\n"
                  "Event plane calibrated")
DPHI_LABEL = r"$|\phi^{\mathrm{truth}} - \Psi_{2}|$"
DPHI_RECO_LABEL = r"$|\phi^{\mathrm{reco}} - \Psi_{2}|$"
SIGNED_DPHI_LABEL = r"$\phi^{\mathrm{truth}} - \Psi_{2}$"
A2_LABEL = r"$a_{2}$ of $\mu(\Delta\phi) = \mu_{0}(1 + 2 a_{2} \cos 2\Delta\phi)$ [%]"

INPUT_LIST = "/sphenix/user/anarde/sEPD-Study/jetAna_JES/12-03-26-overlay-72955-flow/test.list"
GEN_LIST = "/sphenix/user/anarde/sEPD-Study/f4a_bkgsub/12-02-26-overlay-72955-flow/test.list"
OUTPUT_DIR = "/sphenix/user/anarde/sEPD-Study/plots/Jet-Ana/jes_overlay_flow_72955"

# the Jet-JES histograms this script reads
NEEDED = re.compile(r"^(hEvent|h2Resp_\w+_dphi\d+_cent_\d+_\d+|h2TruthDPhi_\w+|h2TruthMatchedDPhi_\w+|h2DPhiShift_\w+|h2RecoDPhi_\w+)$")


# --------------------------------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------------------------------

def load_sample(path):
    """The Delta phi histograms of a Jet-JES output: {name: {"values", "variances", "edges"}}, plus the hEvent labels."""
    hists = {}
    with uproot.open(path) as rf:
        for name, cls in rf.classnames().items():
            name = name.split(";")[0]
            if not cls.startswith(("TH1", "TH2")) or not NEEDED.match(name):
                continue
            h = rf[name]
            vals, *edges = h.to_numpy()
            variances = h.variances()
            hists[name] = {"values": vals, "variances": variances if variances is not None else vals.copy(), "edges": edges}
        hists["hEvent"]["labels"] = rf["hEvent"].axis().labels()
    return hists


def resp_name(calib, r_tag, ue, angle, k, cent):
    return f"h2Resp_{calib}_{r_tag}_{ue}_{angle}_dphi{k}_cent_{cent}"


def cent_tags(cent):
    """Jet-JES centrality classes summed into cent (a class or CENT_ALL)."""
    return CENTS[:-1] if cent == CENT_ALL else [cent]


def cent_label(cent):
    lo, hi = cent.split("_")
    return f"{lo}–{hi}%"


def sum_cents(hists, name_fn, cent):
    return add_hists(hists[name_fn(c)] for c in cent_tags(cent))


def x_slice_sum(h2, lo, hi):
    """Sum of a TH2 over x in [lo, hi) (hi = None: to the last edge): (values, variances) along y."""
    edges = h2["edges"][0]
    sl = pt_slice(edges, lo, edges[-1] if hi is None else hi)
    return h2["values"][sl].sum(axis=0), h2["variances"][sl].sum(axis=0)


# --------------------------------------------------------------------------------------------------
# Delta phi bins and modulation fits
# --------------------------------------------------------------------------------------------------

def dphi_groups(merge):
    """Jet-JES Delta phi bins merged into 12 / merge bins: [(bins, lo, hi)]."""
    if N_DPHI % merge:
        raise ValueError(f"Cannot merge {N_DPHI} Delta phi bins by {merge}")
    return [(range(g * merge, (g + 1) * merge), g * merge * DPHI_WIDTH, (g + 1) * merge * DPHI_WIDTH) for g in range(N_DPHI // merge)]


def bin_edges_of(merge):
    groups = dphi_groups(merge)
    return np.array([lo for _, lo, _ in groups]), np.array([hi for _, _, hi in groups])


def avg_cos(n, lo, hi):
    """cos(n x) averaged over [lo, hi)."""
    return (np.sin(n * hi) - np.sin(n * lo)) / (n * (hi - lo))


def avg_sin(n, lo, hi):
    return (np.cos(n * lo) - np.cos(n * hi)) / (n * (hi - lo))


def linear_fit(y, yerr, columns):
    """Weighted linear least squares y = sum_i p_i columns_i over the finite points: (p, cov, chi2, ndf), or None."""
    y, yerr = np.asarray(y, dtype=float), np.asarray(yerr, dtype=float)
    ok = np.isfinite(y) & np.isfinite(yerr) & (yerr > 0)
    n_par = len(columns)
    if ok.sum() < n_par:
        return None
    a = np.column_stack([c[ok] for c in columns])
    w = 1.0 / yerr[ok] ** 2
    try:
        cov = np.linalg.inv(a.T @ (a * w[:, None]))
    except np.linalg.LinAlgError:
        return None
    p = cov @ (a.T @ (w * y[ok]))
    chi2 = float(np.sum(w * (y[ok] - a @ p) ** 2))
    return p, cov, chi2, int(ok.sum() - n_par)


def relative_coef(p, cov, i):
    """a_n = p_i / (2 p_0) and its error (p_0, p_i correlated)."""
    a = p[i] / (2 * p[0])
    grad = np.zeros(len(p))
    grad[0], grad[i] = -p[i] / (2 * p[0] ** 2), 1 / (2 * p[0])
    return a, float(np.sqrt(grad @ cov @ grad))


def modulation_fit(y, yerr, lo, hi):
    """y = c0 (1 + 2 a2 cos 2x), and separately y = c0 (1 + 2 a2 cos 2x + 2 a4 cos 4x) (a2_with4, a4; needs >= 4 points)."""
    out = {k: np.nan for k in ("c0", "c0_err", "a2", "a2_err", "chi2", "a2_with4", "a2_with4_err", "a4", "a4_err", "chi2_with4")}
    out.update(ndf=-1, ndf_with4=-1, n_bins=int(np.isfinite(np.asarray(y, dtype=float)).sum()))
    ones = np.ones(len(lo))
    fit = linear_fit(y, yerr, [ones, avg_cos(2, lo, hi)])
    if fit is None:
        return out
    p, cov, chi2, ndf = fit
    out.update(c0=p[0], c0_err=np.sqrt(cov[0, 0]), chi2=chi2 if ndf > 0 else np.nan, ndf=ndf)
    out["a2"], out["a2_err"] = relative_coef(p, cov, 1)
    if out["n_bins"] >= 4:
        fit4 = linear_fit(y, yerr, [ones, avg_cos(2, lo, hi), avg_cos(4, lo, hi)])
        if fit4 is not None:
            p4, cov4, chi24, ndf4 = fit4
            out.update(chi2_with4=chi24 if ndf4 > 0 else np.nan, ndf_with4=ndf4)
            out["a2_with4"], out["a2_with4_err"] = relative_coef(p4, cov4, 1)
            out["a4"], out["a4_err"] = relative_coef(p4, cov4, 2)
    return out


def shift_fit(y, yerr, lo, hi):
    """y = c0 + A sin 2x (absolute): c0, a2 = A."""
    out = {k: np.nan for k in ("c0", "c0_err", "a2", "a2_err", "chi2", "a2_with4", "a2_with4_err", "a4", "a4_err", "chi2_with4")}
    out.update(ndf=-1, ndf_with4=-1, n_bins=int(np.isfinite(np.asarray(y, dtype=float)).sum()))
    fit = linear_fit(y, yerr, [np.ones(len(lo)), avg_sin(2, lo, hi)])
    if fit is None:
        return out
    p, cov, chi2, ndf = fit
    out.update(c0=p[0], c0_err=np.sqrt(cov[0, 0]), a2=p[1], a2_err=np.sqrt(cov[1, 1]), chi2=chi2 if ndf > 0 else np.nan, ndf=ndf)
    return out


def jes_jer_series(results, kind):
    """(y, yerr) per Delta phi bin: mu (kind "jes") or sigma / mu ("jer")."""
    if kind == "jes":
        return np.array([r["mu"] for r in results]), np.array([r["mu_err"] for r in results])
    vals = np.array([jer(r) for r in results])
    return vals[:, 0], vals[:, 1]


# --------------------------------------------------------------------------------------------------
# Fits of one (R, angle)
# --------------------------------------------------------------------------------------------------

def fit_all(hists, r_tag, angle, methods, n_sigma, fake_cuts):
    """Gaussian fits per (calib, ue, cent, pT bin, Delta phi bin) and every modulation fit.
    Returns fits {(calib, ue, cent, (lo, hi)): [fit_response per merged Delta phi bin]} and
    mods {(quantity, calib, ue, cent, (lo, hi) or pT cut): modulation fit}, plus the per-point curves for the plots."""
    fits, mods, points = {}, {}, {}
    for calib in CALIBS:
        for ue in methods:
            # response distributions per Jet-JES Delta phi bin and class, sliced in truth pT
            for lo, hi, merge in DPHI_PT_BINS:
                sliced = {(k, c): response_in_pt(hists[resp_name(calib, r_tag, ue, angle, k, c)], lo, hi) for k in range(N_DPHI) for c in CENTS[:-1]}
                lo_e, hi_e = bin_edges_of(merge)
                for cent in CENTS:
                    res = []
                    for bins, _, _ in dphi_groups(merge):
                        parts = [sliced[(k, c)] for k in bins for c in cent_tags(cent)]
                        vals = sum(p[0] for p in parts)
                        variances = sum(p[1] for p in parts)
                        res.append(fit_response(vals, variances, parts[0][2], n_sigma=n_sigma))
                    fits[(calib, ue, cent, (lo, hi))] = res
                    for kind in ("jes", "jer"):
                        y, yerr = jes_jer_series(res, kind)
                        mods[(kind, calib, ue, cent, (lo, hi))] = modulation_fit(y, yerr, lo_e, hi_e)

    lo_e, hi_e = bin_edges_of(1)
    # reco-jet yield vs Delta phi_reco above pT cuts (fake v2), truth reference
    for cent in CENTS:
        truth = sum_cents(hists, lambda c: f"h2TruthDPhi_{r_tag}_{angle}_cent_{c}", cent)
        # truth jets in the JES pT range: flat in Delta phi by construction
        vals, variances = x_slice_sum(truth, PT_INTEGRATED[0], None)
        points[("truth", None, "truth", cent, PT_INTEGRATED)] = (vals, np.sqrt(variances))
        mods[("truth_v2", None, "truth", cent, PT_INTEGRATED)] = modulation_fit(vals, np.sqrt(variances), lo_e, hi_e)
        for cut in fake_cuts:
            vals, variances = x_slice_sum(truth, cut, None)
            points[("fake", None, "truth", cent, cut)] = (vals, np.sqrt(variances))
            mods[("fake_v2", None, "truth", cent, cut)] = modulation_fit(vals, np.sqrt(variances), lo_e, hi_e)
        for calib in CALIBS:
            for ue in methods:
                reco = sum_cents(hists, lambda c: f"h2RecoDPhi_{calib}_{r_tag}_{ue}_{angle}_cent_{c}", cent)
                for cut in fake_cuts:
                    vals, variances = x_slice_sum(reco, cut, None)
                    points[("fake", calib, ue, cent, cut)] = (vals, np.sqrt(variances))
                    mods[("fake_v2", calib, ue, cent, cut)] = modulation_fit(vals, np.sqrt(variances), lo_e, hi_e)

        for ue in methods:
            # matching efficiency vs Delta phi
            matched = sum_cents(hists, lambda c: f"h2TruthMatchedDPhi_{r_tag}_{ue}_{angle}_cent_{c}", cent)
            for lo, hi in EFF_PT_BINS_BINNED:
                t, t_var = x_slice_sum(truth, lo, hi)
                m, _ = x_slice_sum(matched, lo, hi)
                eff, err = binomial_eff(m, t, t_var)
                points[("eff", None, ue, cent, (lo, hi))] = (eff, err)
                mods[("match_eff", None, ue, cent, (lo, hi))] = modulation_fit(eff, err, lo_e, hi_e)

            # jet-axis shift vs the signed angle: mean of phi_reco - phi_truth per x bin (|shift| < 0.2 rad, the histogram range)
            shift = sum_cents(hists, lambda c: f"h2DPhiShift_{r_tag}_{ue}_{angle}_cent_{c}", cent)
            centers = 0.5 * (shift["edges"][1][1:] + shift["edges"][1][:-1])
            vals, variances = shift["values"], shift["variances"]
            with np.errstate(divide="ignore", invalid="ignore"):
                n = vals.sum(axis=1)
                mean = (vals * centers).sum(axis=1) / n
                rms = np.sqrt((vals * (centers - mean[:, None]) ** 2).sum(axis=1) / n)
                n_eff = n ** 2 / variances.sum(axis=1)
                err = rms / np.sqrt(n_eff)
            mean[n_eff < 10] = np.nan
            sx = shift["edges"][0]
            points[("shift", None, ue, cent, None)] = (mean, err, sx)
            mods[("shift", None, ue, cent, None)] = shift_fit(mean, err, sx[:-1], sx[1:])
    return fits, mods, points


# --------------------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------------------

def dphi_axis(ax, xlabel=DPHI_LABEL, signed=False):
    """Delta phi ticks in units of pi; the upper edge is not labelled, so neighbouring panels' labels don't collide."""
    if signed:
        ax.set_xlim(-DPHI_MAX, DPHI_MAX)
        ax.set_xticks([-np.pi / 2, -np.pi / 4, 0, np.pi / 4, np.pi / 2])
        ax.set_xticklabels([r"$-\pi/2$", r"$-\pi/4$", "0", r"$\pi/4$", ""])
    else:
        ax.set_xlim(0, DPHI_MAX)
        ax.set_xticks([0, np.pi / 8, np.pi / 4, 3 * np.pi / 8, np.pi / 2])
        ax.set_xticklabels(["0", r"$\pi/8$", r"$\pi/4$", r"$3\pi/8$", ""])
    if xlabel:
        ax.set_xlabel(xlabel)


def cent_grid(figsize=(20, 10)):
    """2 x 4 panels: the six classes, 0-60%, and the last one for the legend and text."""
    fig, axes = plt.subplots(2, 4, figsize=figsize, sharex=True, sharey=True)
    side = axes.flat[7]
    side.axis("off")
    return fig, axes, list(zip(axes.flat[:7], CENTS)), side


def finish_grid(fig, axes, side, handles, lines, ylabel, title, run, r_jet, xlabel_fn, ylim):
    for ax in axes[1, :3]:
        xlabel_fn(ax)
    xlabel_fn(axes[0, 3])  # the panel above the legend has no neighbour below
    axes[0, 3].tick_params(labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, fontsize=15)
    axes[0, 0].set_ylim(*ylim)
    side.legend(handles=handles, loc="upper left", frameon=False, fontsize=13)
    # the title and the info lines inside the figure (in the legend panel), not above the panels
    title = textwrap.fill(title, 36)
    side.text(0.02, 0.62, title, transform=side.transAxes, ha="left", va="top", fontsize=14, fontweight="bold")
    side.annotate("\n".join(lines), xy=(0.02, 0.62), xycoords="axes fraction", xytext=(0, -(title.count("\n") + 1) * 14 * 1.3 - 6),
                  textcoords="offset points", ha="left", va="top", fontsize=13)
    add_header(axes[0, 3], run, r_jet, None)
    plt.subplots_adjust(left=0.06, right=0.99, bottom=0.08, top=0.94, wspace=0.04, hspace=0.12)


def panel_info(axes, lines, y0=0.96, first_offset=1, fontsize=14):
    """Info lines under a label already at the top left of each panel (first_offset: lines taken by that label), spread over
    the given panels in order. Common info goes in the first panel only (pass axes[:1])."""
    n = len(axes)
    chunks = [lines[i * len(lines) // n:(i + 1) * len(lines) // n] for i in range(n)]
    for ax, chunk in zip(axes, chunks):
        if chunk:
            ax.annotate("\n".join(chunk), xy=(0.04, y0), xycoords="axes fraction", xytext=(0, -first_offset * fontsize * 1.35 - 4),
                        textcoords="offset points", ha="left", va="top", fontsize=fontsize)


def y_range(ys, below=0.45, above=0.35, floor=0.01):
    ys = np.concatenate([np.asarray(y, dtype=float).ravel() for y in ys]) if ys else np.array([])
    ys = ys[np.isfinite(ys)]
    if len(ys) == 0:
        return 0, 1
    span = max(ys.max() - ys.min(), floor)
    return ys.min() - below * span, ys.max() + above * span


def fmt_pct(m, key="a2"):
    return rf"${100 * m[key]:+.2f} \pm {100 * m[f'{key}_err']:.2f}$%"


def pt_text(lo, hi):
    if hi >= PT_AXIS_MAX:
        return rf"$p_{{T}}^{{\mathrm{{truth}}}} \geq {lo}$ GeV"
    return rf"${lo} \leq p_{{T}}^{{\mathrm{{truth}}}} < {hi}$ GeV"


def plot_dphi_methods(fits, mods, r_tag, angle, calib, pt, kind, methods, run, out_path, save_pdf, ylim=None):
    """mu (kind "jes") or sigma / mu ("jer") vs Delta phi in one truth-pT bin (12 bins), one panel per method with the six
    10% classes, with the a2 fits. ylim: fixed y range (default: from the points); the y range used is returned."""
    hep.style.use("ATLAS")
    lo_e, hi_e = bin_edges_of(1)
    x, xerr = 0.5 * (lo_e + hi_e), 0.5 * (hi_e - lo_e)
    xs = np.linspace(0, DPHI_MAX, 100)
    fig, axes = plt.subplots(1, len(methods), figsize=(7.5 * len(methods), 7.5), sharey=True)
    axes = np.atleast_1d(axes)
    ys = []
    for ax, ue in zip(axes, methods):
        for i, (cent, color) in enumerate(zip(CENTS[:-1], CENT_COLORS)):
            y, yerr = jes_jer_series(fits[(calib, ue, cent, pt)], kind)
            ok = np.isfinite(y)
            m = mods[(kind, calib, ue, cent, pt)]
            label = cent_label(cent) + (r": $a_{2} = $" + fmt_pct(m) if np.isfinite(m["a2"]) else "")
            ax.errorbar(x[ok] + (i - 2.5) * 0.008, y[ok], yerr=yerr[ok], xerr=xerr[ok], fmt="o", color=color, markersize=4, capsize=1.5,
                        linewidth=1.0, label=label)
            if np.isfinite(m["a2"]):
                ax.plot(xs, m["c0"] * (1 + 2 * m["a2"] * np.cos(2 * xs)), color=color, linewidth=1.3)
            ys.append(y[ok])
        if kind == "jes" and calib == "calib":
            ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
        dphi_axis(ax)
        ax.tick_params(labelbottom=True)
        ax.text(0.04, 0.96, METHODS[ue]["label"], transform=ax.transAxes, ha="left", va="top", fontsize=16)
        ax.legend(loc="lower left", frameon=False, fontsize=12, ncol=2, columnspacing=0.8, handletextpad=0.3)
    if ylim is None:
        ylim = y_range(ys, below=0.85, above=1.15)
    axes[0].set_ylim(*ylim)
    axes[0].set_ylabel(JES_YLABEL if kind == "jes" else JER_YLABEL)
    r_jet = RADII[r_tag]
    # the info common to all panels only in the first one
    panel_info(axes[:1], [pt_text(*pt), CALIBS[calib]["label"], ANGLES[angle]["label"], rf"Truth jets $|\eta| < {round(1.1 - r_jet, 1):g}$",
                          SAMPLE_TEXT, r"Fit: $c_{0}(1 + 2 a_{2} \cos 2\Delta\phi)$"])
    add_header(axes[-1], run, r_jet, None)
    plt.tight_layout()
    save_fig(fig, out_path, save_pdf)
    plt.close(fig)
    return ylim


def plot_dphi_grid(fits, mods, r_tag, angle, calib, pt_bin, kind, methods, run, out_path, save_pdf):
    """mu (kind "jes") or sigma / mu ("jer") vs Delta phi in one truth-pT bin, per class and 0-60%, with the a2 fits."""
    hep.style.use("ATLAS")
    lo, hi, merge = pt_bin
    lo_e, hi_e = bin_edges_of(merge)
    x, xerr = 0.5 * (lo_e + hi_e), 0.5 * (hi_e - lo_e)
    xs = np.linspace(0, DPHI_MAX, 100)
    fig, axes, panels, side = cent_grid()
    ys, handles = [], []
    for ax, cent in panels:
        for i, ue in enumerate(methods):
            style = METHODS[ue]
            y, yerr = jes_jer_series(fits[(calib, ue, cent, (lo, hi))], kind)
            ok = np.isfinite(y)
            offset = (i - (len(methods) - 1) / 2) * 0.012
            h = ax.errorbar(x[ok] + offset, y[ok], yerr=yerr[ok], xerr=xerr[ok], fmt=style["marker"], color=style["color"], markersize=5, capsize=2,
                            linewidth=1.0, label=style["label"])
            ys.append(y[ok])
            m = mods[(kind, calib, ue, cent, (lo, hi))]
            if np.isfinite(m["a2"]):
                ax.plot(xs, m["c0"] * (1 + 2 * m["a2"] * np.cos(2 * xs)), color=style["color"], linewidth=1.3)
                ax.text(0.04, 0.05 + 0.08 * (len(methods) - 1 - i), rf"$a_{{2}} = $" + fmt_pct(m), transform=ax.transAxes, ha="left", va="bottom",
                        fontsize=12, color=style["color"])
            if cent == CENTS[0]:
                handles.append(h)
        ax.text(0.96, 0.95, cent_label(cent), transform=ax.transAxes, ha="right", va="top", fontsize=15)
        if kind == "jes" and calib == "calib":
            ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
    r_jet = RADII[r_tag]
    lines = [pt_text(lo, hi), CALIBS[calib]["label"], ANGLES[angle]["label"], SAMPLE_TEXT, SELECTION_TEXT,
             rf"Truth jets $|\eta| < {round(1.1 - r_jet, 1):g}$, matched $\Delta R < 0.75 R$",
             r"Fit: $c_{0}(1 + 2 a_{2} \cos 2\Delta\phi)$"]
    title = ("JES" if kind == "jes" else "JER") + " vs angle to the event plane"
    finish_grid(fig, axes, side, handles, lines, JES_YLABEL if kind == "jes" else JER_YLABEL, title, run, r_jet, dphi_axis, y_range(ys))
    save_fig(fig, out_path, save_pdf)
    plt.close(fig)


def plot_fit_qa(hists, r_tag, angle, calib, methods, n_sigma, run, out_path, save_pdf):
    """Response in plane vs out of plane, headline truth-pT bin, 0-60%, with the Gaussian fits, per method."""
    hep.style.use("ATLAS")
    lo, hi = PT_INTEGRATED
    fig, axes = plt.subplots(1, len(methods), figsize=(6 * len(methods), 6.5), sharey=True)
    axes = np.atleast_1d(axes)
    y_max = 0.0
    for ax, ue in zip(axes, methods):
        texts = []
        for key, (bins, label, color) in FIT_QA_GROUPS.items():
            parts = [response_in_pt(hists[resp_name(calib, r_tag, ue, angle, k, c)], lo, hi) for k in bins for c in CENTS[:-1]]
            vals, variances, edges = sum(p[0] for p in parts), sum(p[1] for p in parts), parts[0][2]
            norm = vals.sum() / 100.0
            if norm <= 0:
                continue
            hep.histplot((vals / norm, edges), ax=ax, histtype="step", color=color, linewidth=2, label=label)
            y_max = max(y_max, (vals / norm).max())
            res = fit_response(vals, variances, edges, n_sigma=n_sigma)
            if np.isfinite(res["mu"]):
                xs = np.linspace(res["lo"], res["hi"], 200)
                ax.plot(xs, gaussian(xs, res["amp"], res["mu"], res["sigma"]) / norm, color=color, linestyle="--", linewidth=2.5)
                texts.append((rf"$\mu = {res['mu']:.3f} \pm {res['mu_err']:.3f}$" "\n" rf"$\sigma/\mu = {res['sigma'] / res['mu']:.3f}$", color))
        ax.set_xlim(0, 2.0)
        ax.set_xlabel(r"$p_{T}^{\mathrm{reco}} / p_{T}^{\mathrm{truth}}$", fontsize=18)
        ax.text(0.04, 0.96, METHODS[ue]["label"], transform=ax.transAxes, ha="left", va="top", fontsize=14)
        for i, (text, color) in enumerate(texts):
            ax.text(0.96, 0.80 - 0.15 * i, text, transform=ax.transAxes, ha="right", va="top", fontsize=14, color=color)
        ax.legend(loc="upper right", frameon=False, fontsize=14)
    axes[0].set_ylim(0, y_max * 1.6)
    axes[0].set_ylabel("Jets [%]", fontsize=18)
    panel_info(axes[:1], [CALIBS[calib]["label"], ANGLES[angle]["label"], pt_text(lo, hi), "0–60%"], fontsize=13)
    add_header(axes[-1], run, RADII[r_tag], None)
    plt.tight_layout()
    save_fig(fig, out_path, save_pdf)
    plt.close(fig)


def panel_row(n):
    """1 x n panels sharing y (a single one wider, for the legend)."""
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 6) if n > 1 else (9, 7), sharey=True)
    return fig, np.atleast_1d(axes)


def plot_a2_vs_cent(mods, r_tag, angle, calib, kind, pt_bins, methods, run, out_path, save_pdf):
    """a2 of the JES (or JER) vs centrality, one panel per truth-pT bin."""
    hep.style.use("ATLAS")
    fig, axes = panel_row(len(pt_bins))
    x = np.array([0.5 * (lo + hi) for lo, hi in CENT_CLASSES])
    ys = []
    for ax, pt in zip(axes, pt_bins):
        for i, ue in enumerate(methods):
            style = METHODS[ue]
            m = [mods[(kind, calib, ue, f"{lo}_{hi}", pt)] for lo, hi in CENT_CLASSES]
            y, yerr = 100 * np.array([v["a2"] for v in m]), 100 * np.array([v["a2_err"] for v in m])
            ok = np.isfinite(y)
            ax.errorbar(x[ok] + (i - 1) * 1.2, y[ok], yerr=yerr[ok], xerr=5, fmt=style["marker"], color=style["color"], markersize=6, capsize=2,
                        label=style["label"])
            ys.append(y[ok] + yerr[ok])
            ys.append(y[ok] - yerr[ok])
        ax.axhline(0, color="gray", linestyle="--", linewidth=1)
        ax.set_xlim(0, 60)
        ax.set_xlabel("Centrality [%]")
        if len(pt_bins) > 1:
            ax.text(0.04, 0.96, pt_text(*pt), transform=ax.transAxes, ha="left", va="top", fontsize=14)
    axes[0].set_ylim(*y_range(ys, below=0.15, above=0.9))
    quantity = r"$\mu$" if kind == "jes" else r"$\sigma/\mu$"
    axes[0].set_ylabel(rf"$a_{{2}}$ of {quantity}$(\Delta\phi)$ [%]")
    axes[-1].legend(loc="upper right", frameon=False, fontsize=12)
    # the info inside the first panel, top left (under its pT label when there are several panels)
    info = ([pt_text(*pt_bins[0])] if len(pt_bins) == 1 else []) + [CALIBS[calib]["label"], ANGLES[angle]["label"], SAMPLE_TEXT]
    panel_info(axes[:1], info, first_offset=0 if len(pt_bins) == 1 else 1, fontsize=13)
    add_header(axes[-1], run, RADII[r_tag], None)
    plt.tight_layout()
    save_fig(fig, out_path, save_pdf)
    plt.close(fig)


def plot_a2_vs_pt(mods, r_tag, angle, calib, methods, run, out_path, save_pdf):
    """a2 of the JES vs truth pT, per class and 0-60%."""
    hep.style.use("ATLAS")
    x = np.array([0.5 * (lo + hi) for lo, hi in PT_SERIES])
    xerr = np.array([0.5 * (hi - lo) for lo, hi in PT_SERIES])
    fig, axes, panels, side = cent_grid()
    ys, handles = [], []
    for ax, cent in panels:
        for i, ue in enumerate(methods):
            style = METHODS[ue]
            m = [mods[("jes", calib, ue, cent, pt)] for pt in PT_SERIES]
            y, yerr = 100 * np.array([v["a2"] for v in m]), 100 * np.array([v["a2_err"] for v in m])
            ok = np.isfinite(y)
            h = ax.errorbar(x[ok] + (i - 1) * 0.6, y[ok], yerr=yerr[ok], xerr=xerr[ok], fmt=style["marker"], color=style["color"], markersize=5,
                            capsize=2, label=style["label"])
            # the y range from the well-measured points only
            good = ok & (yerr < 5)
            ys += [y[good] + yerr[good], y[good] - yerr[good]]
            if cent == CENTS[0]:
                handles.append(h)
        ax.axhline(0, color="gray", linestyle="--", linewidth=1)
        ax.text(0.96, 0.95, cent_label(cent), transform=ax.transAxes, ha="right", va="top", fontsize=15)
    merges = [f"{lo}–{hi}: {N_DPHI // mg}" for lo, hi, mg in DPHI_PT_BINS if (lo, hi) in PT_SERIES]
    merges = [", ".join(merges[i:i + 4]) for i in range(0, len(merges), 4)]
    lines = [CALIBS[calib]["label"], ANGLES[angle]["label"], SAMPLE_TEXT, SELECTION_TEXT, r"$\Delta\phi$ bins per $p_{T}$ bin [GeV]:", *merges]

    def xlabel(ax):
        ax.set_xlabel(r"$p_{T}^{\mathrm{truth}}$ [GeV]")
        ax.set_xlim(PT_SERIES[0][0], PT_SERIES[-1][1])

    finish_grid(fig, axes, side, handles, lines, A2_LABEL, r"$a_{2}$ of the JES vs truth $p_{T}$", run, RADII[r_tag], xlabel, y_range(ys, below=0.1, above=0.2))
    save_fig(fig, out_path, save_pdf)
    plt.close(fig)


def plot_a2_angles(mods_by_angle, r_tag, calib, methods, run, out_path, save_pdf):
    """a2 of the JES vs centrality, truth pT integrated, binned with each angle (filled: psiemb, open: psidata)."""
    hep.style.use("ATLAS")
    fig, ax = plt.subplots(figsize=(9, 7))
    x = np.array([0.5 * (lo + hi) for lo, hi in CENT_CLASSES])
    ys, method_handles, angle_handles = [], [], []
    for i, ue in enumerate(methods):
        style = METHODS[ue]
        for j, (angle, mods) in enumerate(mods_by_angle.items()):
            m = [mods[("jes", calib, ue, f"{lo}_{hi}", PT_INTEGRATED)] for lo, hi in CENT_CLASSES]
            y, yerr = 100 * np.array([v["a2"] for v in m]), 100 * np.array([v["a2_err"] for v in m])
            ok = np.isfinite(y)
            fill = ANGLES[angle]["marker_fill"]
            h = ax.errorbar(x[ok] + (i - 1) * 1.5 + (j - 0.5) * 0.6, y[ok], yerr=yerr[ok], fmt=style["marker"], color=style["color"], markersize=7,
                            capsize=2, markerfacecolor=style["color"] if fill else "white", label=style["label"])
            if j == 0:
                method_handles.append(h)
            ys += [y[ok] + yerr[ok], y[ok] - yerr[ok]]
    for angle in mods_by_angle:
        fill = ANGLES[angle]["marker_fill"]
        angle_handles.append(ax.errorbar([], [], fmt="o", color="black", markerfacecolor="black" if fill else "white", markersize=7,
                                         label=r"$\Delta\phi$ w.r.t. " + ANGLES[angle]["label"].replace(":", " of")))
    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_xlim(0, 60)
    ax.set_ylim(*y_range(ys, below=0.15, above=1.5))
    ax.set_xlabel("Centrality [%]")
    ax.set_ylabel(A2_LABEL, fontsize=15)
    first = ax.legend(handles=method_handles, loc="upper left", frameon=False, fontsize=12,
                      title=f"{pt_text(*PT_INTEGRATED)}, {CALIBS[calib]['label']}", title_fontsize=12)
    first._legend_box.align = "left"
    ax.add_artist(first)
    ax.legend(handles=angle_handles, loc="upper left", bbox_to_anchor=(0.0, 0.74), frameon=False, fontsize=12)
    add_header(ax, run, RADII[r_tag], None)
    plt.subplots_adjust(left=0.15, right=0.97, bottom=0.11, top=0.94)
    save_fig(fig, out_path, save_pdf)
    plt.close(fig)


def plot_fake_v2(mods, r_tag, angle, calib, methods, fake_cuts, run, out_path, save_pdf):
    """Second harmonic of the reco-jet Delta phi_reco distribution vs centrality, one panel per pT cut, with the truth jets."""
    hep.style.use("ATLAS")
    fig, axes = panel_row(len(fake_cuts))
    x = np.array([0.5 * (lo + hi) for lo, hi in CENT_CLASSES])
    ys = []
    series = [(ue, METHODS[ue], calib) for ue in methods] + [("truth", TRUTH_STYLE, None)]
    for ax, cut in zip(axes, fake_cuts):
        for i, (ue, style, c) in enumerate(series):
            m = [mods[("fake_v2", c, ue, f"{lo}_{hi}", cut)] for lo, hi in CENT_CLASSES]
            y, yerr = 100 * np.array([v["a2"] for v in m]), 100 * np.array([v["a2_err"] for v in m])
            ok = np.isfinite(y)
            ax.errorbar(x[ok] + (i - 1.5) * 1.2, y[ok], yerr=yerr[ok], xerr=5, fmt=style["marker"], color=style["color"], markersize=6, capsize=2,
                        label=style["label"])
            ys += [y[ok] + yerr[ok], y[ok] - yerr[ok]]
        ax.axhline(0, color="gray", linestyle="--", linewidth=1)
        ax.set_xlim(0, 60)
        ax.set_xlabel("Centrality [%]")
        cut_text = rf"$p_{{T}}^{{\mathrm{{reco}}}} \geq {cut:g}$ GeV (truth: $\geq {cut:g}$ GeV)"
        ax.text(0.04, 0.96, cut_text, transform=ax.transAxes, ha="left", va="top", fontsize=13)
    axes[0].set_ylim(*y_range(ys, below=0.15, above=1.0))
    axes[0].set_ylabel(r"Jet $v_{2}$ w.r.t. $\Psi_{2}$ [%]")
    axes[-1].legend(loc="upper right", frameon=False, fontsize=11)
    info = [f"Reco jets $E > 0$, $|\\eta| < {round(1.1 - RADII[r_tag], 1):g}$", CALIBS[calib]["label"], ANGLES[angle]["label"], SAMPLE_TEXT]
    panel_info(axes[:1], info, fontsize=13)
    add_header(axes[-1], run, RADII[r_tag], None)
    plt.tight_layout()
    save_fig(fig, out_path, save_pdf)
    plt.close(fig)


def plot_fake_dist(points, mods, r_tag, angle, calib, cut, methods, run, out_path, save_pdf):
    """Reco-jet (and truth-jet) Delta phi distributions above a pT cut, normalized to their mean, per class and 0-60%."""
    hep.style.use("ATLAS")
    lo_e, hi_e = bin_edges_of(1)
    x, xerr = 0.5 * (lo_e + hi_e), 0.5 * (hi_e - lo_e)
    xs = np.linspace(0, DPHI_MAX, 100)
    fig, axes, panels, side = cent_grid()
    ys, handles = [], []
    series = [(ue, METHODS[ue], calib) for ue in methods] + [("truth", TRUTH_STYLE, None)]
    for ax, cent in panels:
        for i, (ue, style, c) in enumerate(series):
            vals, errs = points[("fake", c, ue, cent, cut)]
            m = mods[("fake_v2", c, ue, cent, cut)]
            if not np.isfinite(m["c0"]):
                continue
            y, yerr = vals / m["c0"], errs / m["c0"]
            h = ax.errorbar(x + (i - 1.5) * 0.01, y, yerr=yerr, xerr=xerr, fmt=style["marker"], color=style["color"], markersize=5, capsize=2, label=style["label"])
            ax.plot(xs, 1 + 2 * m["a2"] * np.cos(2 * xs), color=style["color"], linewidth=1.2)
            ax.text(0.04, 0.04 + 0.075 * (len(series) - 1 - i), r"$v_{2} = $" + fmt_pct(m), transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=11, color=style["color"])
            ys.append(y)
            if cent == CENTS[0]:
                handles.append(h)
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
        ax.text(0.96, 0.95, cent_label(cent), transform=ax.transAxes, ha="right", va="top", fontsize=15)
    lines = [rf"$p_{{T}}^{{\mathrm{{reco}}}} \geq {cut:g}$ GeV, truth $\geq {cut:g}$ GeV", CALIBS[calib]["label"], f"Reco jets $E > 0$, $|\\eta| < {round(1.1 - RADII[r_tag], 1):g}$",
             ANGLES[angle]["label"], SAMPLE_TEXT, SELECTION_TEXT, r"Fit: $c_{0}(1 + 2 v_{2} \cos 2\Delta\phi)$"]
    finish_grid(fig, axes, side, handles, lines, r"$dN/d\Delta\phi$ / $c_{0}$", r"Jet yield vs angle to the event plane", run, RADII[r_tag],
                lambda ax: dphi_axis(ax, r"$|\phi - \Psi_{2}|$ (reco or truth jet)"),
                y_range(ys, below=0.5, above=0.4))
    save_fig(fig, out_path, save_pdf)
    plt.close(fig)


def plot_shift(points, mods, r_tag, angle, methods, run, out_path, save_pdf):
    """Mean phi_reco - phi_truth vs the signed phi_truth - Psi_2, per class and 0-60%, with c0 + A sin 2 dphi."""
    hep.style.use("ATLAS")
    xs = np.linspace(-DPHI_MAX, DPHI_MAX, 200)
    fig, axes, panels, side = cent_grid()
    ys, handles = [], []
    for ax, cent in panels:
        for i, ue in enumerate(methods):
            style = METHODS[ue]
            mean, err, edges = points[("shift", None, ue, cent, None)]
            x, xerr = 0.5 * (edges[1:] + edges[:-1]), 0.5 * np.diff(edges)
            ok = np.isfinite(mean)
            h = ax.errorbar(x[ok] + (i - 1) * 0.01, 1e3 * mean[ok], yerr=1e3 * err[ok], xerr=xerr[ok], fmt=style["marker"], color=style["color"],
                            markersize=4, capsize=1.5, label=style["label"])
            ys.append(1e3 * mean[ok])
            m = mods[("shift", None, ue, cent, None)]
            if np.isfinite(m["a2"]):
                ax.plot(xs, 1e3 * (m["c0"] + m["a2"] * np.sin(2 * xs)), color=style["color"], linewidth=1.2)
                ax.text(0.04, 0.04 + 0.075 * (len(methods) - 1 - i), rf"$A = {1e3 * m['a2']:+.2f} \pm {1e3 * m['a2_err']:.2f}$ mrad",
                        transform=ax.transAxes, ha="left", va="bottom", fontsize=11, color=style["color"])
            if cent == CENTS[0]:
                handles.append(h)
        ax.axhline(0, color="gray", linestyle="--", linewidth=1)
        ax.text(0.96, 0.95, cent_label(cent), transform=ax.transAxes, ha="right", va="top", fontsize=15)
    lines = [r"Matched jets, $p_{T}^{\mathrm{truth}} \geq 20$ GeV", r"Mean of $|\phi^{\mathrm{reco}} - \phi^{\mathrm{truth}}| < 0.2$",
             ANGLES[angle]["label"], SAMPLE_TEXT, SELECTION_TEXT, r"Fit: $c_{0} + A \sin 2\Delta\phi$"]
    finish_grid(fig, axes, side, handles, lines, r"$\langle \phi^{\mathrm{reco}} - \phi^{\mathrm{truth}} \rangle$ [mrad]", "Jet-axis shift vs angle to the event plane",
                run, RADII[r_tag], lambda ax: dphi_axis(ax, SIGNED_DPHI_LABEL, signed=True), y_range(ys, below=0.5, above=0.4))
    save_fig(fig, out_path, save_pdf)
    plt.close(fig)


def plot_match_eff(points, mods, r_tag, angle, pt, methods, run, out_path, save_pdf):
    """Matching efficiency of fiducial truth jets vs Delta phi, per class and 0-60%."""
    hep.style.use("ATLAS")
    lo_e, hi_e = bin_edges_of(1)
    x, xerr = 0.5 * (lo_e + hi_e), 0.5 * (hi_e - lo_e)
    fig, axes, panels, side = cent_grid()
    ys, handles = [], []
    for ax, cent in panels:
        for i, ue in enumerate(methods):
            style = METHODS[ue]
            eff, err = points[("eff", None, ue, cent, pt)]
            ok = np.isfinite(eff)
            h = ax.errorbar(x[ok] + (i - 1) * 0.012, eff[ok], yerr=err[ok], xerr=xerr[ok], fmt=style["marker"], color=style["color"], markersize=5,
                            capsize=2, label=style["label"])
            ys.append(eff[ok])
            m = mods[("match_eff", None, ue, cent, pt)]
            if np.isfinite(m["a2"]):
                ax.text(0.04, 0.04 + 0.075 * (len(methods) - 1 - i), r"$a_{2} = $" + fmt_pct(m), transform=ax.transAxes, ha="left", va="bottom",
                        fontsize=11, color=style["color"])
            if cent == CENTS[0]:
                handles.append(h)
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
        ax.text(0.96, 0.95, cent_label(cent), transform=ax.transAxes, ha="right", va="top", fontsize=15)
    lines = [pt_text(*pt), rf"Truth jets $|\eta| < {round(1.1 - RADII[r_tag], 1):g}$, matched $\Delta R < 0.75 R$", ANGLES[angle]["label"], SAMPLE_TEXT,
             SELECTION_TEXT]
    finish_grid(fig, axes, side, handles, lines, "Matching efficiency", "Matching efficiency vs angle to the event plane", run,
                RADII[r_tag], dphi_axis, y_range(ys, below=0.6, above=0.5))
    save_fig(fig, out_path, save_pdf)
    plt.close(fig)


def plot_truth_dphi(points, mods, r_tag, angle, run, out_path, save_pdf):
    """Truth-jet Delta phi distribution in the JES pT range, normalized to c0, per class and 0-60% (flat by construction)."""
    hep.style.use("ATLAS")
    lo_e, hi_e = bin_edges_of(1)
    x, xerr = 0.5 * (lo_e + hi_e), 0.5 * (hi_e - lo_e)
    xs = np.linspace(0, DPHI_MAX, 100)
    fig, axes, panels, side = cent_grid()
    ys, handles = [], []
    for ax, cent in panels:
        vals, errs = points[("truth", None, "truth", cent, PT_INTEGRATED)]
        m = mods[("truth_v2", None, "truth", cent, PT_INTEGRATED)]
        if not np.isfinite(m["c0"]):
            continue
        y, yerr = vals / m["c0"], errs / m["c0"]
        h = ax.errorbar(x, y, yerr=yerr, xerr=xerr, fmt="o", color="black", markersize=5, capsize=2, label="Truth jets")
        ax.plot(xs, 1 + 2 * m["a2"] * np.cos(2 * xs), color="black", linewidth=1.2)
        ax.text(0.04, 0.05, r"$v_{2} = $" + fmt_pct(m), transform=ax.transAxes, ha="left", va="bottom", fontsize=13)
        ys.append(y + yerr)
        ys.append(y - yerr)
        if cent == CENTS[0]:
            handles.append(h)
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
        ax.text(0.96, 0.95, cent_label(cent), transform=ax.transAxes, ha="right", va="top", fontsize=15)
    lines = [pt_text(*PT_INTEGRATED), rf"Truth jets $|\eta| < {round(1.1 - RADII[r_tag], 1):g}$", ANGLES[angle]["label"], SAMPLE_TEXT, SELECTION_TEXT,
             r"Fit: $c_{0}(1 + 2 v_{2} \cos 2\Delta\phi)$"]
    finish_grid(fig, axes, side, handles, lines, r"$dN/d\Delta\phi$ / $c_{0}$", "Truth jets vs angle to the event plane", run, RADII[r_tag], dphi_axis,
                y_range(ys, below=0.6, above=0.5))
    save_fig(fig, out_path, save_pdf)
    plt.close(fig)


# --------------------------------------------------------------------------------------------------
# One (R, angle) group
# --------------------------------------------------------------------------------------------------

def table_rows(fits, mods, r_tag, angle):
    fit_rows, mod_rows = [], []
    for (calib, ue, cent, (lo, hi)), res in fits.items():
        merge = next(mg for a, b, mg in DPHI_PT_BINS if (a, b) == (lo, hi))
        for (_, d_lo, d_hi), r in zip(dphi_groups(merge), res):
            j, j_err = jer(r)
            fit_rows.append({"R": RADII[r_tag], "angle": angle, "ue": ue, "calib": calib, "cent": cent, "pt_lo": lo, "pt_hi": hi, "dphi_lo": d_lo,
                             "dphi_hi": d_hi, **{k: r[k] for k in ("mu", "mu_err", "sigma", "sigma_err")}, "jer": j, "jer_err": j_err,
                             **{k: r[k] for k in ("mean", "mean_err", "n_eff")}})
    for (quantity, calib, ue, cent, sel), m in mods.items():
        pt_lo, pt_hi = (sel if isinstance(sel, tuple) else (sel, np.inf)) if sel is not None else (20, np.inf)
        mod_rows.append({"quantity": quantity, "R": RADII[r_tag], "angle": angle, "ue": ue, "calib": calib or "", "cent": cent, "pt_lo": pt_lo,
                         "pt_hi": pt_hi, **m})
    return fit_rows, mod_rows


def run_group(task):
    r_tag, angle, hists, methods, n_sigma, fake_cuts, pt_binned, run, output_dir, save_pdf = task
    fits, mods, points = fit_all(hists, r_tag, angle, methods, n_sigma, fake_cuts)
    tag = f"{r_tag}_{angle}"
    n = 0
    # By default pT integrated only; the pT-binned fits are always in the tables, their plots with --pt-binned
    dphi_bins = DPHI_PT_BINS if pt_binned else [(*PT_INTEGRATED, 1)]
    for calib in CALIBS:
        for lo, hi, merge in dphi_bins:
            for kind in ("jes", "jer"):
                plot_dphi_grid(fits, mods, r_tag, angle, calib, (lo, hi, merge), kind, methods, run,
                               output_dir / f"{kind}_dphi" / angle / f"{kind}_dphi_{tag}_{calib}_pt{lo}_{hi}.png", save_pdf)
                n += 1
        lo, hi = PT_INTEGRATED
        for kind in ("jes", "jer"):
            ylim = plot_dphi_methods(fits, mods, r_tag, angle, calib, PT_INTEGRATED, kind, methods, run,
                              output_dir / f"{kind}_dphi" / angle / f"{kind}_dphi_methods_{tag}_{calib}_pt{lo}_{hi}.png", save_pdf)
            # the same, one plot per method, with the y range of the 1 x 3 for direct comparison
            for ue in methods:
                plot_dphi_methods(fits, mods, r_tag, angle, calib, PT_INTEGRATED, kind, [ue], run,
                                  output_dir / f"{kind}_dphi" / angle / f"{kind}_dphi_methods_{tag}_{calib}_pt{lo}_{hi}_{ue}.png", save_pdf, ylim)
            n += len(methods)
            plot_a2_vs_cent(mods, r_tag, angle, calib, kind, A2_CENT_PT_BINS_BINNED if pt_binned else A2_CENT_PT_BINS, methods, run,
                            output_dir / "a2" / f"a2_{kind}_vs_cent_{tag}_{calib}.png", save_pdf)
            n += 2
        plot_fit_qa(hists, r_tag, angle, calib, methods, n_sigma, run, output_dir / "fits" / f"fits_dphi_{tag}_{calib}.png", save_pdf)
        if pt_binned:
            plot_a2_vs_pt(mods, r_tag, angle, calib, methods, run, output_dir / "a2" / f"a2_jes_vs_pt_{tag}_{calib}.png", save_pdf)
            n += 1
        plot_fake_v2(mods, r_tag, angle, calib, methods, fake_cuts, run, output_dir / "fake_v2" / f"fake_v2_{tag}_{calib}.png", save_pdf)
        for cut in fake_cuts:
            plot_fake_dist(points, mods, r_tag, angle, calib, cut, methods, run, output_dir / "fake_v2" / "dist" / f"dphi_reco_{tag}_{calib}_pt{cut:g}.png", save_pdf)
        n += 2 + len(fake_cuts)
    plot_shift(points, mods, r_tag, angle, methods, run, output_dir / "shift" / f"shift_{tag}.png", save_pdf)
    eff_bins = EFF_PT_BINS_BINNED if pt_binned else EFF_PT_BINS
    for pt in eff_bins:
        plot_match_eff(points, mods, r_tag, angle, pt, methods, run, output_dir / "match_eff" / f"match_eff_dphi_{tag}_pt{pt[0]}_{pt[1]}.png", save_pdf)
    lo, hi = PT_INTEGRATED
    plot_truth_dphi(points, mods, r_tag, angle, run, output_dir / "truth" / f"truth_dphi_{tag}_pt{lo}_{hi}.png", save_pdf)
    n += 2 + len(eff_bins)
    fit_rows, mod_rows = table_rows(fits, mods, r_tag, angle)
    return r_tag, angle, n, mods, fit_rows, mod_rows


def group_hists(stitched, r_tag, angle):
    return {k: v for k, v in stitched.items() if f"_{r_tag}_" in k and f"_{angle}_" in k}


def print_summary(mods_by_group, methods):
    """a2 [%] of the JES and JER (calibrated), truth pT integrated, per class and 0-60%."""
    for (r_tag, angle), mods in mods_by_group.items():
        for quantity, sel, title in (("jes", PT_INTEGRATED, f"a2 of the JES [%], calib, pT truth >= {PT_INTEGRATED[0]} GeV"),
                                     ("jer", PT_INTEGRATED, f"a2 of the JER [%], calib, pT truth >= {PT_INTEGRATED[0]} GeV")):
            print(f"\n{title}, R = {RADII[r_tag]:g}, {angle}")
            print(f"{'UE':<9}" + "".join(f"{cent_label(c):>18}" for c in CENTS))
            for ue in methods:
                cells = [mods[(quantity, "calib", ue, c, sel)] for c in CENTS]
                print(f"{ue:<9}" + "".join(f"{100 * m['a2']:>+9.2f} +- {100 * m['a2_err']:<5.2f}" for m in cells))
        print(f"\nReco-jet v2 [%] (calib) and truth, R = {RADII[r_tag]:g}, {angle}, 0-60% and 20-30%")
        for ue, calib in [(ue, "calib") for ue in methods] + [("truth", None)]:
            cells = [(cut, mods[("fake_v2", calib, ue, c, cut)]) for c in (CENT_ALL, "20_30") for cut in sorted({k[4] for k in mods if k[0] == "fake_v2"})]
            print(f"{ue:<9}" + "".join(f"  pT>{cut:g}: {100 * m['a2']:+.2f} +- {100 * m['a2_err']:.2f}" for cut, m in cells))


def main():
    parser = argparse.ArgumentParser(description="JES / JER vs the angle to the event plane in the flow-modulated data+MC overlay (Jet-JES mode 0).")
    parser.add_argument("-i", "--input-list", type=Path, default=Path(INPUT_LIST), help=f"Merged Jet-JES outputs, one per sample (default {INPUT_LIST})")
    parser.add_argument("-g", "--gen-list", type=Path, default=Path(GEN_LIST), help=f"Merged f4a hist files with h_gen_integral (default {GEN_LIST})")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path(OUTPUT_DIR), help=f"Plot directory (default {OUTPUT_DIR})")
    parser.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS), help="UE subtraction methods (default: all three)")
    parser.add_argument("--angles", nargs="+", choices=list(ANGLES), default=list(ANGLES), help="Event-plane angles (default: psiemb psidata)")
    parser.add_argument("--n-sigma", type=float, default=1.5, help="Gaussian fit range in sigma around the mean (default: 1.5)")
    parser.add_argument("--pt-binned", action="store_true",
                        help="Also the pT-binned plots: JES / JER vs Delta phi per truth-pT bin, a2 vs centrality per bin, a2 vs truth pT, "
                             "and the reco-jet v2 at the cuts 10 16 20 30 GeV (default: pT integrated only)")
    parser.add_argument("--fake-pt-cuts", nargs="+", type=float,
                        help="pT cuts of the reco-jet v2, on the 2 GeV grid of the truth reference (default: 10, all reco jets in the trees; "
                             "10 16 20 30 with --pt-binned)")
    parser.add_argument("--run", type=int, default=RUN, help=f"Data run of the overlay, for the header (default {RUN})")
    parser.add_argument("-j", "--jobs", type=int, default=min(4, os.cpu_count() or 1), help="Parallel worker processes (one per R and angle)")
    parser.add_argument("--save-pdf", action="store_true", help="Save PDF versions of the plots")
    args = parser.parse_args()

    jes_files = parse_sample_list(args.input_list)
    gen_files = parse_sample_list(args.gen_list)
    if not jes_files:
        print(f"Error: No samples in {args.input_list}")
        sys.exit(1)
    weights = load_weights(gen_files, jes_files, "wiki", XSEC_WIKI_OVERLAY, {})
    samples = {}
    for sample, path in jes_files.items():
        print(f"Loading {sample}: {path}")
        samples[sample] = load_sample(path)
    print_event_summary(samples)

    windows = sorted(sample_window(h) for h in samples.values())
    print("Windows: " + ", ".join(f"[{lo:g}, {hi:g})" for lo, hi in windows))
    for (_, hi), (lo, _) in zip(windows[:-1], windows[1:]):
        if hi != lo:
            print(f"Warning: sample windows do not join ({hi:g} vs {lo:g})")

    names = set.intersection(*(set(h) for h in samples.values())) - {"hEvent"}
    for ue in args.methods:
        for angle in args.angles:
            probe = resp_name("calib", "r02", ue, angle, 0, "0_10")
            if probe not in names:
                print(f"Error: {probe} is not in the inputs (trees without {ue} or {angle}?)")
                sys.exit(1)
    stitched = {name: stitch(samples, weights, name) for name in sorted(names)}
    del samples

    fake_cuts = args.fake_pt_cuts or (FAKE_PT_CUTS_BINNED if args.pt_binned else FAKE_PT_CUTS)
    tasks = [(r_tag, angle, group_hists(stitched, r_tag, angle), args.methods, args.n_sigma, fake_cuts, args.pt_binned, args.run, args.output_dir,
              args.save_pdf)
             for r_tag in RADII for angle in args.angles]
    n_jobs = max(1, min(args.jobs, len(tasks)))
    print(f"Fitting and plotting {len(tasks)} (R, angle) groups with {n_jobs} worker(s)")
    if n_jobs == 1:
        outputs = [run_group(t) for t in tasks]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_jobs) as executor:
            outputs = list(executor.map(run_group, tasks))

    mods_by_group = {(r_tag, angle): mods for r_tag, angle, _, mods, _, _ in outputs}
    n_plots = sum(n for _, _, n, *_ in outputs)
    if len(args.angles) > 1:
        for r_tag in RADII:
            for calib in CALIBS:
                plot_a2_angles({a: mods_by_group[(r_tag, a)] for a in args.angles}, r_tag, calib, args.methods, args.run,
                               args.output_dir / "a2" / f"a2_jes_angles_{r_tag}_{calib}.png", args.save_pdf)
                n_plots += 1
    print_summary(mods_by_group, args.methods)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, idx in (("dphi_fit_table.csv", 4), ("modulation_table.csv", 5)):
        rows = [row for out in outputs for row in out[idx]]
        path = args.output_dir / name
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved: {path}")
    print(f"Generated {n_plots} plots in {args.output_dir}")


if __name__ == "__main__":
    main()
