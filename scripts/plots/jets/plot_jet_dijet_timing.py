#!/usr/bin/env python3
"""Leading-jet checks in the clean dijet sample (tasks/jet-dijet-timing.md), from the Jet-Dijet production with the
dijet timing hists (first in 11-10-26) and the leading-jet pT per selection (from 11-11-26 on). Default production
jetDijet/12-06-26 (f4a_bkgsub 12-04-26, iter = flow-modulated UE subtraction jets; tasks/jet-dijet-timing-iter.md); the
iternf productions up to 11-19-26 are in tasks/jet-dijet-timing.md. The jet type is read from the hEvent title
(productions before 12-06-26: iternf). The C5 / C6 OHCal fraction templates are iternf MC, so they are made for iternf
productions only.

calo_v2/ (iter productions with the calo v2 diagnostics, 12-06-26-v2 on): V1_calo_v2_cent: calo_v2_iter vs centrality
(h2CaloV2Cent, every event without flow failure, before the |calo v2| cut) and the fraction of events at |v2| >= the cut
per 1% centrality bin; V2_calo_v2_leadpt_<r>: per 20% class, calo_v2_iter vs the leading-jet raw pT
(h2CaloV2LeadPt_<r>_cent_<c>) and the fraction of events at |v2| >= the cut vs the leading-jet raw pT;
calo_v2_cut_<r>.csv: events and cut fraction per 20% class and leading-jet pT range.

Jet-Dijet.C applies one pT_sub cut per radius (the 0-20% cut of the purity scan, R = 0.2: 14.25 GeV, R = 0.3: 21.5 GeV,
raw, delta phi > 7pi/8) to every centrality class and fills, per radius:
- h2LeadTimeOHCalFrac_<r>_<dijet|incl>_cent_<c>_ptlead_<a>_<b>: leading jet t - MBD t0 vs OHCal fraction x, for the
  dijet sample and for the inclusive comparison (leading jet raw pT >= the cut, no dijet requirement), on a grid of
  centrality classes (10% up to production 11-12-26, 20% after) x raw pT_lead bins;
- h2JetPtCent_<r>_<dijet|all>: raw pT x centrality of every jet passing the jet cuts, in dijet events and in all events.

This script makes:
1. pt/P1_leadpt_<r>: the leading-jet raw pT of the dijet sample against the inclusive one (h2LeadPtCent_<r>_<sel>, from
   production 11-11-26 on), 0-60%, and their ratio: the dijet leading jets are a subset of the inclusive ones, so the
   ratio is the fraction of inclusive leading jets with a back-to-back partner. A check that the high-pT tail of the
   inclusive spectrum (jets without a balancing partner) is not in the dijet sample. leadpt_tail_<r>.csv: leading jets
   above 40 ... 100 GeV in each selection.
2. ohcal_frac/: the OHCal fraction x of the leading jet (the x projection of the timing hists, every filled jet), as
   unit-area shapes, all pT_lead:
   - X1_cent20_<r>: inclusive (left) and dijet (right), the three 20% classes, ratio to 0-60%;
   - X4_ptlead/X4_cent20_<r>_incl_ptlead<a>_<b>: the inclusive panel of X1 per pT_lead bin (bins from
     --merge-lead-above up merged into one; R = 0.3 from 40 GeV, PTLEAD_PLOT_MERGE_ABOVE), ratio to 0-60% of the same bin;
   - X2_runs_<r>: inclusive (left) and dijet (right), 0-60%, the run groups (light: early, dark: late), ratio to all runs;
     X2_runs2_<r>: the same with two groups, before and from --run-split (75256) on;
   - X5_ptlead/X5_runs2_<r>_incl_ptlead<a>_<b>: the inclusive panel of X2_runs2 per pT_lead bin (the X4 bins);
   - X3_runs_cent20_<r>_<incl|dijet>: one selection, one panel per 20% class, the run groups as in X2, ratio to all runs
     of the class; X3_runs2_cent20_<r>_<incl|dijet>: the same with the two groups of X2_runs2;
   - x_moments_<r>.csv: N, <x> and its error, RMS for every (selection, run group or all, grid class / 20% class or 0-60%,
     pT_lead bin or all).
3. timing/T1_time_vs_x_<r>_<dijet|incl>: leading jet t - MBD t0 vs x of the dijet sample (and of the inclusive leading
   jets, pT_lead >= the cut), 0-60% and all pT_lead, with the profile <t - t0> per x bin, its standard deviation and a
   quartic fitted to the profile (the dijet one is the correction f(x));
   timing/T2_profiles_cent20_<r>_dijet: the profiles of the three 20% classes with the T1 fit, and profile - fit [ns].
   timing/T3_closure_<r>_dijet: uncorrected (left) and corrected (right) t vs x of the dijet sample, with their profiles
   (the _corr hists of Jet-Dijet.C with a timing correction file, production 11-12-26 on).
   timing/T4_leadpt_<r>_<dijet|lead>[_zoom60], T5_jetpt_<r>_<dijet|all>[_zoom60]: the corrected t - t0 - f(x) vs raw pT
   (h2LeadTimeCorrPt / h2JetTimeCorrPt, production 11-12-26-v2 on), summed over the 20% classes, with the profile per
   pT bin; lead / all shown to 150 GeV, and zoomed to 60 GeV. T5_jetpt_<r>_all_uncorr[_zoom60]: T5 all before the
   correction, t - t0 (h2JetTimePt, productions after 11-17-26).
   timing/projections/lead_dijet/T4proj_<r>_dijet*: the corrected time of the dijet leading jets (the sample the
   correction was fitted to), each with a Gaussian fitted iteratively within +-2 sigma of its peak and its mu +- 3 sigma
   marked: full pT range (log over +-75 ns and linear over +-10 ns), per pT window and per 20% class (single plots and
   panels), mu and sigma vs pT and centrality (_fits_vs_pt, _fits_vs_cent), and a CSV of every fit (_fits.csv).
   timing/projections/all_jets/T5proj_<r>_all[_leaddijet3sigma][_zoom10]: every jet of every selected event projected
   on t - t0 - f(x) (every pT), log and +-10 ns; _leaddijet3sigma with the dijet leading-jet full-range mu +- 3 sigma
   marked and the jets outside counted.
   timing/projections/lead_jets/T4proj_<r>_lead[_leaddijet3sigma][_zoom10]: the same for the leading jet of every
   selected event (h2LeadTimeCorrPt_<r>_lead, raw pT >= 7 GeV).
   timing/cut/C1_jetpt_3sigma_<r>: the raw pT spectrum of every jet of every selected event before and after a single
   timing window (the dijet leading-jet full-range fit's mu +- 3 sigma), with the fraction kept per pT bin;
   timing/cut/C2_jett_3sigma_<r>[_panels][_zoom10]: the corrected time of those jets per raw pT class (counts per ns,
   overlaid, or one class per panel) with the same window and the fraction of each class outside it.
   timing/cut/C1_leadpt_3sigma_<r>, C2_leadt_3sigma_<r>[_panels][_zoom10]: C1 and C2 for the leading jet of every
   selected event (h2LeadTimeCorrPt_<r>_lead, raw pT >= 7 GeV, no pT_lead cut).
   timing/cut/C3_x_<pt40_60|pt60>_3sigma_<r>: the OHCal fraction x of the C1 jets at 40-60 GeV and above 60 GeV (all or
   nearly all leading jets of their event, so taken from the inclusive timing grid and its corrected hists), all and
   split by the same window.
   timing/cut/C4_jetx_3sigma_<r>_panels[_logy], C4_leadx_3sigma_<r>_panels[_logy]: the OHCal fraction x of the C2 jets
   (every jet / the leading jet of every selected event) inside and outside the same window, one C2 pT class per panel,
   as unit-area shapes (h2TimeCorrOHCalFrac_<r>_<all|lead>, x vs corrected t per raw pT class, productions after
   11-19-26), and C4_<jetx|leadx>_3sigma_<r>.csv with N, <x> and the fractions at x < 0.05 and x >= 0.95.
   timing/cut/C5_jetx_3sigma_<r>_panels[_logy], C5_leadx_3sigma_<r>_panels[_logy]: the C4 panels with the OHCal fraction
   templates (tasks/jet-ohcal-frac-templates.md): fake jets = minimum-bias HIJING reco jets (Jet-JES mode 3, --mb-file,
   0-60%), real jets = PYTHIA8 p+p reco jets matched to truth (Jet-JES p+p, --pp-list, Jet12-40 with the wiki weights from
   --pp-gen-list); C5_<jetx|leadx>_3sigma_<r>.csv with N, the effective template entries and <x> of the four shapes.
   timing/cut/C6_jetx_3sigma_<r>_panels[_logy], C6_leadx_3sigma_<r>_panels[_logy]: the counts of the C5 data inside the
   window fitted per raw pT class as N_fake * fake + N_real * real (the C5 templates as unit-area shapes; chi2 with the
   data and template errors, f = N_fake / (N_fake + N_real) in [0, 1]; only classes where both templates have
   >= C6_MIN_NEFF effective jets), with data / fit below; C6_<jetx|leadx>_3sigma_<r>.csv with f, its errors, the fitted
   N, N_fake and N_real, chi2, ndf, the unbounded best f and f for x bins of 0.05 ... 0.25 (f_xbin_<w>).
   timing/cut/C6_<jetx|leadx>_chi2scan_3sigma_<r>_panels: the chi2 scans behind the C6 fits (chi2 vs f, and a zoom on
   chi2 - chi2_min with the Delta chi2 = 1 and chi2 / ndf levels of the errors).
   timing/run_groups/: the two run groups of X2_runs2 (before and from --run-split on), late - early in the lower panels:
   R1_time_vs_x_<r>_<dijet|incl>_runs2: the T1 profile (uncorrected, with the dijet T1 quartic) and the corrected
   profile per group;
   R2_jetpt_<r>_all_runs2[_zoom60]: the T5 all profile <t> vs raw pT per group, uncorrected (h2JetTimePt, productions
   after 11-17-26) and corrected; R2_leadpt_<r>_lead_runs2[_zoom60]: the T4 lead profile per group, corrected.
   With --write-calib PATH, the T1 fits are written as the timing correction file of Jet-Dijet.C
   (files/calib/timing_dijet_fit_<jet type>.csv).
"""

import argparse
import bisect
import concurrent.futures
import csv
import hashlib
import os
from pathlib import Path
import pickle
import re
import sys
import numpy as np
import uproot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, NullFormatter
import mplhep as hep
from scipy.optimize import curve_fit
from scipy.special import erf

from plot_jet_bkgsub_compare import save_fig
from plot_jet_noflow_compare import parse_list_file, load_luminosity
from plot_jet_iternf_timing import StageTimer, add_header
from plot_jet_dijet_control import RADII, JET_PT_MIN, cent_label

CACHE_VERSION = 10                                          # 2: leading-jet raw pT per selection (11-11-26 on); 3: t vs x per (class, pT_lead) bin; 4: corrected dijet t (11-12-26 on); 5: grid classes from the hist names; 6: corrected t vs pT (11-12-26-v2 on); 7: sums per X2_runs2 run group, uncorrected lead t vs pT; 8: x vs corrected t per raw pT class (after 11-19-26); 9: jet type in the layout; 10: calo v2 hists and cut

# Jet type label of the plots: set in main from the production (hEvent title); the default is the jet type of the
# productions up to 11-19-26
JET_LABELS = {"iter": "Iterative Flow", "iternf": "Iterative No Flow"}
JET_LABEL = JET_LABELS["iternf"]
SELS = ("dijet", "incl")                                   # timing hists: dijet sample, inclusive comparison
SEL_LABEL = {"dijet": "Dijet", "incl": "Inclusive"}
CLASSES20 = ((0, 20), (20, 40), (40, 60))
# First runs of the blocks in b_run of the timing study (tasks/jet-iternf-timing-ohcal.md, X_RUN_BLOCKS of
# plot_jet_iternf_timing.py): the run groups
RUN_BLOCKS = (67701, 68335, 69129, 73816, 75256, 77680)
# First run of the late group of X2_runs2: the X2 run groups fall into two shapes, before and from this run on
RUN_SPLIT = 75256
# X4 and X5 merge the pT_lead bins from this edge up [GeV], per radius (others: --merge-lead-above); R = 0.3 keeps
# 30-40 GeV separate (20.7 k inclusive jets), the bins above 40 GeV hold about 1 k together
PTLEAD_PLOT_MERGE_ABOVE = {"r03": 40}
# Leading-jet raw pT bins of P1 [GeV]: 1 GeV to 30, 2 GeV to 40, then wider so the tail stays visible
PT_PLOT_EDGES = (list(range(0, 30)) + list(range(30, 40, 2))
                 + [40, 45, 50, 55, 60, 70, 80, 90, 100, 120, 140, 160, 200, 250, 300])
TAIL_THRESHOLDS = (40, 50, 60, 80, 100)
X_LABEL = r"Leading jet OHCal energy fraction $x$"
# Corrected time vs raw pT hists of Jet-Dijet.C (with a timing correction file, 11-12-26-v2 on), per 20% class:
# (kind, name prefix, sample tags)
TPT_HISTS = (("lead", "h2LeadTimeCorrPt", ("dijet", "lead")), ("jet", "h2JetTimeCorrPt", ("dijet", "all")))
# Uncorrected time t - t0 vs raw pT of every jet in all selected events (h2JetTimePt, the binning of h2JetTimeCorrPt_all;
# productions after 11-17-26): T5 uncorrected and R2
TPT_UNC_HISTS = (("jet_unc", "h2JetTimePt", ("all",)),)
TPT_PREFIX = {kind: pre for kind, pre, _ in TPT_HISTS + TPT_UNC_HISTS}
TPT_MAX = 150                                              # [GeV] pT axis of the lead / all plots (jets above are counted in the text)
TPT_ZOOM = 60                                              # [GeV] pT axis of their zoomed versions
NAME_RE = re.compile(r"h2LeadTimeOHCalFrac_(r0\d)_(dijet|incl)_cent_(\d+)_(\d+)_ptlead_([\dp]+)_([\dp]+)$")
# OHCal fraction x vs corrected time per 20% class and raw pT class (productions after 11-19-26): every jet ("all") and
# the leading jet ("lead") of every selected event; the pT classes from the names of the first 20% class
TXPT_RE = re.compile(rf"h2TimeCorrOHCalFrac_(r0\d)_(all|lead)_cent_{CLASSES20[0][0]}_{CLASSES20[0][1]}_pt_(\d+)_(\d+)$")


def txpt_name(r, tag, c, lo, hi):
    return f"h2TimeCorrOHCalFrac_{r}_{tag}_cent_{c[0]}_{c[1]}_pt_{lo}_{hi}"


def edge_tag(x):
    """A bin edge as in the hist names of Jet-Dijet.C: 14.25 -> "14p25", 20 -> "20"."""
    return f"{x:g}".replace(".", "p")


def edge_val(tag):
    return float(tag.replace("p", "."))


# Input
# ---------------------------------------------------------------------------------------------------------------------

def read_layout(path):
    """Per radius: the pT_lead bin edges of the timing grid; the centrality classes of the grid (10% up to production
    11-12-26, 20% after); both from the hist names; and the x and jet pT axes."""
    lead = {r: set() for r in RADII}
    classes = set()
    with uproot.open(path) as f:
        names = f.keys(cycle=False)
        for k in names:
            m = NAME_RE.match(k)
            if m:
                lead[m.group(1)].update((edge_val(m.group(5)), edge_val(m.group(6))))
                classes.add((int(m.group(3)), int(m.group(4))))
        first = next(k for k in names if NAME_RE.match(k))
        h = f[first]
        # jet type from the hEvent title, "Events (<type> jets)" (12-06-26 on); older productions read iternf jets
        m_jt = re.search(r"\((\w+) jets\)", f["hEvent"].title or "")
        jet_type = m_jt.group(1) if m_jt else "iternf"
        # the |calo v2| cut of iter productions (12-06-26-v2 on), from the hEvent bin label "|v_{2}^{calo}| < X"
        calo_v2_max = None
        for lab in f["hEvent"].axis().labels() or []:
            m_v2 = re.search(r"v_\{2\}\^\{calo\}\| < ([\d.]+)", lab)
            if m_v2:
                calo_v2_max = float(m_v2.group(1))
        hp = f["h2JetPtCent_r02_all"]
        layout = {"jet_type": jet_type, "calo_v2_max": calo_v2_max,
                  "lead_edges": {r: sorted(v) for r, v in lead.items()},
                  "cent_classes": sorted(classes),
                  "x_edges": h.axis(0).edges(),
                  "t_edges": h.axis(1).edges(),
                  "pt_edges": hp.axis(0).edges(),
                  "cent_edges": hp.axis(1).edges(),
                  "tpt_edges": {}}
        for kind, pre, tags in TPT_HISTS + TPT_UNC_HISTS:               # from production 11-12-26-v2 on (h2JetTimePt later)
            for r in RADII:
                for tag in tags:
                    name = f"{pre}_{r}_{tag}_cent_{CLASSES20[0][0]}_{CLASSES20[0][1]}"
                    if name in f:
                        layout["tpt_edges"][(kind, r, tag)] = (f[name].axis(0).edges(), f[name].axis(1).edges())
        # x vs corrected t per raw pT class (after 11-19-26): {(r, tag): {"classes": [(lo, hi)], "x_edges", "t_edges"}}
        txpt = {}
        for k in names:
            m = TXPT_RE.match(k)
            if m:
                txpt.setdefault((m.group(1), m.group(2)), {"classes": []})["classes"].append((int(m.group(3)), int(m.group(4))))
        for (r, tag), v in txpt.items():
            v["classes"].sort()
            h = f[txpt_name(r, tag, CLASSES20[0], *v["classes"][0])]
            v["x_edges"], v["t_edges"] = h.axis(0).edges(), h.axis(1).edges()
        layout["txpt"] = txpt
        if "h2CaloV2Cent" in f:                                         # iter, 12-06-26-v2 on
            h = f["h2CaloV2Cent"]
            hl = f[f"h2CaloV2LeadPt_r02_cent_{CLASSES20[0][0]}_{CLASSES20[0][1]}"]
            layout["v2"] = {"cent_edges": h.axis(0).edges(), "v2_edges": h.axis(1).edges(), "pt_edges": hl.axis(0).edges()}
    return layout


def grid_name(r, sel, c, lo, hi):
    tag = lambda x: f"{x:g}".replace(".", "p")
    return f"h2LeadTimeOHCalFrac_{r}_{sel}_cent_{c[0]}_{c[1]}_ptlead_{tag(lo)}_{tag(hi)}"


def load_run(task):
    """Per run: the x projection (all t, flow included) of every timing hist as (cent, pT_lead, x) per (radius,
    selection), the x under/overflow per (radius, selection), the jet pT x centrality hists and the status hists."""
    run, path, layout = task
    d = {"grid": {}, "xflow": {}, "jetpt": {}, "status": {}, "leadpt": {}, "tx": {}, "tx_corr": {}, "tpt": {}, "txpt": {},
         "v2": {}}
    try:
        with uproot.open(path) as f:
            for r in RADII:
                le = layout["lead_edges"][r]
                for sel in SELS:
                    classes = layout["cent_classes"]
                    g = np.zeros((len(classes), len(le) - 1, len(layout["x_edges"]) - 1), dtype=np.float32)
                    fl = 0.0
                    tx = np.zeros((len(classes), len(le) - 1, len(layout["x_edges"]) - 1, len(layout["t_edges"]) - 1),
                                  dtype=np.float32)
                    txc = np.zeros_like(tx)
                    has_corr = True
                    for ic, c in enumerate(classes):
                        for il in range(len(le) - 1):
                            v = f[grid_name(r, sel, c, le[il], le[il + 1])].values(flow=True)   # (x+2, t+2)
                            px = v.sum(axis=1)
                            g[ic, il] = px[1:-1]
                            tx[ic, il] = v[1:-1, 1:-1]
                            cname = grid_name(r, sel, c, le[il], le[il + 1]) + "_corr"      # dijet only, from 11-12-26 on
                            if has_corr and cname in f:
                                txc[ic, il] = f[cname].values(flow=True)[1:-1, 1:-1]
                            else:
                                has_corr = False
                            fl += px[0] + px[-1]
                    d["grid"][(r, sel)] = g
                    d["xflow"][(r, sel)] = fl
                    d["tx"][(r, sel)] = tx
                    if has_corr:
                        d["tx_corr"][(r, sel)] = txc
                    d["status"][(r, sel)] = f[f"hLeadTimingStatus_{r}_{sel}"].values().astype(np.float64)
                    lname = f"h2LeadPtCent_{r}_{sel}"                       # from production 11-11-26 on
                    if lname in f:
                        d["leadpt"][(r, sel)] = f[lname].values(flow=True).astype(np.float64)
                for s in ("dijet", "all"):
                    d["jetpt"][(r, s)] = f[f"h2JetPtCent_{r}_{s}"].values(flow=True).astype(np.float64)
            # corrected time vs raw pT per 20% class, with flow: (class, pT + 2, t + 2)
            for key in layout.get("tpt_edges", {}):
                kind, r, tag = key
                names = [f"{TPT_PREFIX[kind]}_{r}_{tag}_cent_{lo}_{hi}" for lo, hi in CLASSES20]
                if all(n in f for n in names):
                    d["tpt"][key] = np.stack([f[n].values(flow=True) for n in names]).astype(np.float32)
            # x vs corrected t per raw pT class, summed over the 20% classes (0-60%), with flow: (pT class, x + 2, t + 2)
            for (r, tag), v in layout.get("txpt", {}).items():
                names = [[txpt_name(r, tag, c, lo, hi) for c in CLASSES20] for lo, hi in v["classes"]]
                if all(n in f for row in names for n in row):
                    d["txpt"][(r, tag)] = np.stack([sum(f[n].values(flow=True) for n in row) for row in names]).astype(np.float32)
            # calo v2 diagnostics (iter, 12-06-26-v2 on), with flow: "cent" (cent + 2, v2 + 2); r: (class, pT + 2, v2 + 2)
            if "v2" in layout:
                d["v2"]["cent"] = f["h2CaloV2Cent"].values(flow=True)
                for r in RADII:
                    d["v2"][r] = np.stack([f[f"h2CaloV2LeadPt_{r}_cent_{lo}_{hi}"].values(flow=True) for lo, hi in CLASSES20])
    except (KeyError, OSError) as e:
        print(f"Warning: run {run}: {e}, skipping")
        return run, None
    return run, d


def cache_key(tasks, lumi_paths, run_split):
    h = hashlib.sha1(f"v{CACHE_VERSION}|split{run_split}".encode())
    for run, path in tasks:
        st = path.stat()
        h.update(f"{run}|{path}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    for path in lumi_paths:
        st = path.stat()
        h.update(f"L|{path}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    return h.hexdigest()[:16]


def load_inputs(tasks, lumi_files, n_jobs, run_split):
    """Every per-run hist summed over the runs. tx, tx_corr and tpt are also summed per X2_runs2 run group ("grp":
    {name: {(key, group): sum}}, group 0: runs before run_split, 1: from it on)."""
    layout = read_layout(tasks[0][1])
    runs, grids, xflow, jetpt, status, leadpt, tx, tx_corr = [], {}, {}, {}, {}, {}, {}, {}
    ex = concurrent.futures.ProcessPoolExecutor(max_workers=n_jobs) if n_jobs > 1 else None
    n_corr = 0                                                          # runs with the corrected dijet timing hists
    tpt, n_tpt = {}, {}                                                 # corrected t vs pT, and the runs that have it
    txpt, n_txpt = {}, {}                                               # x vs corrected t per pT class, and the runs that have it
    v2 = {}                                                             # calo v2 diagnostics
    grp = {"tx": {}, "tx_corr": {}, "tpt": {}}                          # per run group
    jobs = [(r, p, layout) for r, p in tasks]
    for run, d in (ex.map(load_run, jobs, chunksize=8) if ex else map(load_run, jobs)):
        if d is None:
            continue
        runs.append(run)
        g = int(run >= run_split)
        for name in grp:
            for k, v in d[name].items():
                grp[name][(k, g)] = grp[name].get((k, g), 0) + v.astype(np.float64)
        for k, v in d["grid"].items():
            grids.setdefault(k, []).append(v)
        for k, v in d["xflow"].items():
            xflow[k] = xflow.get(k, 0) + v
        for k, v in d["jetpt"].items():
            jetpt[k] = jetpt.get(k, 0) + v
        for k, v in d["status"].items():
            status[k] = status.get(k, 0) + v
        for k, v in d["leadpt"].items():
            leadpt[k] = leadpt.get(k, 0) + v
        for k, v in d["tx"].items():                               # summed over runs: (cent, pT_lead, x, t)
            tx[k] = tx.get(k, 0) + v.astype(np.float64)
        for k, v in d["tx_corr"].items():
            tx_corr[k] = tx_corr.get(k, 0) + v.astype(np.float64)
        n_corr = n_corr + bool(d["tx_corr"])
        for k, v in d["tpt"].items():
            tpt[k] = tpt.get(k, 0) + v.astype(np.float64)
            n_tpt[k] = n_tpt.get(k, 0) + 1
        for k, v in d["txpt"].items():
            txpt[k] = txpt.get(k, 0) + v.astype(np.float64)
            n_txpt[k] = n_txpt.get(k, 0) + 1
        for k, v in d["v2"].items():
            v2[k] = v2.get(k, 0) + v.astype(np.float64)
    if ex:
        ex.shutdown()
    order = np.argsort(runs)
    runs = [runs[i] for i in order]
    grids = {k: np.stack(v)[order] for k, v in grids.items()}          # (run, cent, pT_lead, x)

    lumi = None
    missing = [r for r in runs if r not in lumi_files or not lumi_files[r].exists()]
    if missing:
        print(f"Warning: no luminosity file for {len(missing)} run(s) (e.g. {missing[:5]}), omitting the luminosity label")
    else:
        lumis = [load_luminosity(lumi_files[r]) for r in runs]
        lumi = None if any(l is None for l in lumis) else float(sum(lumis))
    return {"runs": runs, "grids": grids, "xflow": xflow, "jetpt": jetpt, "status": status, "leadpt": leadpt,
            "tx": tx, "tx_corr": tx_corr if n_corr == len(runs) else {},
            "tpt": {k: v for k, v in tpt.items() if n_tpt[k] == len(runs)},
            "txpt": {k: v for k, v in txpt.items() if n_txpt[k] == len(runs)}, "layout": layout, "lumi": lumi,
            "grp": {"tx": grp["tx"], "tx_corr": grp["tx_corr"] if n_corr == len(runs) else {},
                    "tpt": {(k, g): v for (k, g), v in grp["tpt"].items() if n_tpt[k] == len(runs)}},
            "run_split": run_split, "v2": v2}


# Helpers
# ---------------------------------------------------------------------------------------------------------------------

def run_groups(runs, blocks):
    """Index of the run group of every run, and the group labels (first-last run)."""
    edges = sorted(blocks)
    gi = np.array([bisect.bisect_right(edges, r) for r in runs])
    labels = []
    for g in range(len(edges) + 1):
        rr = [r for r, k in zip(runs, gi) if k == g]
        labels.append(f"{min(rr)}–{max(rr)}" if rr else "")
    return gi, labels


def moments(n, xc):
    """N, <x>, error of <x> (RMS / sqrt N) and RMS of a binned distribution."""
    tot = n.sum()
    if tot <= 0:
        return 0.0, np.nan, np.nan, np.nan
    m = (n * xc).sum() / tot
    rms = np.sqrt(max((n * xc ** 2).sum() / tot - m ** 2, 0))
    return tot, m, rms / np.sqrt(tot), rms


def rebin(a, k):
    """Sum groups of k bins along the last axis."""
    return a.reshape(*a.shape[:-1], a.shape[-1] // k, k).sum(axis=-1)


def density(n, edges):
    tot = n.sum()
    if tot <= 0:
        return np.full(len(n), np.nan), np.full(len(n), np.nan)
    w = np.diff(edges)
    return n / tot / w, np.sqrt(n) / tot / w


def ratio(a, ea, b, eb):
    with np.errstate(invalid="ignore", divide="ignore"):
        r = a / b
        e = np.abs(r) * np.sqrt((ea / a) ** 2 + (eb / b) ** 2)
    return r, e


def gap_steps(ax, y, edges, **kw):
    """Step line that leaves empty bins blank."""
    y = np.where(np.isfinite(y) & (y > 0), y, np.nan)
    ax.stairs(y, edges, **kw)


def header(ax, runs, r_tag, lumi, extra=""):
    add_header(ax, runs, RADII[r_tag]["r"], lumi, extra=extra)


# P1: leading-jet pT, inclusive vs dijet
# ---------------------------------------------------------------------------------------------------------------------

def plot_p1(inputs, r_tag, cut, runs, lumi, out_dir, save_pdf=False):
    """Leading-jet raw pT, inclusive against dijet, 0-60%, and the dijet fraction of the inclusive leading jets."""
    if (r_tag, "dijet") not in inputs.get("leadpt", {}):
        print(f"Warning: no h2LeadPtCent_{r_tag}_<sel> in the production (needs 11-11-26 or later), skipping P1")
        return []
    hep.style.use("ATLAS")
    pe = inputs["layout"]["pt_edges"]
    edges = np.array(PT_PLOT_EDGES, dtype=float)
    idx = np.searchsorted(pe, edges[:-1])
    w = np.diff(edges)
    cen = 0.5 * (edges[1:] + edges[:-1])
    n1 = {s: inputs["leadpt"][(r_tag, s)][1:-1, 1:-1].sum(axis=1) for s in SELS}       # 1 GeV bins, 0-60%
    over = {s: inputs["leadpt"][(r_tag, s)][-1, :].sum() for s in SELS}               # above 300 GeV
    n = {s: np.add.reduceat(n1[s], idx) for s in SELS}

    fig = plt.figure(figsize=(11, 10))
    gs = fig.add_gridspec(2, 1, height_ratios=(3, 1), hspace=0.05)
    ax, axr = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    for s, col, lab in (("incl", "black", "Inclusive"), ("dijet", "#e41a1c", "Dijet")):
        gap_steps(ax, n[s] / w, edges, color=col, linewidth=2.5, label=f"{lab}: {fmt_n(n1[s].sum() + over[s])} leading jets")
    # dijet / inclusive = the fraction of inclusive leading jets with a back-to-back partner; binomial errors. Bins with
    # no dijet leading jets are left empty, so the panel ends where the dijet sample does
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = n["dijet"] / n["incl"]
        efrac = np.sqrt(frac * (1 - frac) / n["incl"])
    ok = n["incl"] > 0
    has = ok & (n["dijet"] > 0)
    axr.errorbar(cen[has], frac[has], yerr=efrac[has], xerr=w[has] / 2, fmt="o", color="#e41a1c", markersize=4)

    rows, txt = [], []
    for t in TAIL_THRESHOLDS:
        ni, nd = n1["incl"][int(t):].sum() + over["incl"], n1["dijet"][int(t):].sum() + over["dijet"]
        rows.append({"radius": r_tag, "pt_lead_min": t, "n_incl": f"{ni:.0f}", "n_dijet": f"{nd:.0f}",
                     "dijet_fraction": f"{nd / ni:.4g}" if ni else ""})
        txt.append(rf"$\geq {t}$ GeV: {nd:.0f} / {ni:.0f}")
    hi = {s: pe[np.nonzero(n1[s])[0][-1] + 1] if n1[s].sum() else np.nan for s in SELS}
    rows.append({"radius": r_tag, "pt_lead_min": "highest", "n_incl": f"{hi['incl']:.0f}", "n_dijet": f"{hi['dijet']:.0f}", "dijet_fraction": ""})

    ax.set_yscale("log")
    ymax = max(np.nanmax(n[s] / w) for s in SELS)
    ymin = 0.5 * min(np.nanmin(np.where(n[s] > 0, n[s] / w, np.nan)) for s in SELS)
    ax.set_ylim(ymin, ymax * 3e3)
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=20))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10), numticks=50))
    ax.yaxis.set_minor_formatter(NullFormatter())
    xlim = (10, edges[-1])
    for a in (ax, axr):
        a.set_xlim(*xlim)
        a.axvline(cut, color="gray", linestyle=":")
    ax.tick_params(labelbottom=False)
    ax.set_ylabel(r"Leading jets / GeV")
    lines = [r"$\bf{Leading\ jet,\ 0\text{–}60\%}$".replace(r"\text{–}", "-"),
             rf"Inclusive: raw $p_{{T,\mathrm{{lead}}}} \geq {cut:g}$ GeV",
             rf"Dijet: $\Delta\phi > 7\pi/8$, raw $p_{{T,\mathrm{{sub}}}} \geq {cut:g}$ GeV",
             r"$|z| < 10$ cm & MB, Good Calo-Cent, " + JET_LABEL,
             rf"Jets: $|\eta| < {RADII[r_tag]['eta_max']:g}$, Energy > 0, raw $p_{{T}} \geq {JET_PT_MIN}$ GeV"]
    t = ax.text(0.97, 0.96, "\n".join(lines), transform=ax.transAxes, ha="right", va="top", fontsize=18, linespacing=1.3)
    leg = ax.legend(loc="upper right", bbox_to_anchor=(0.985, axes_bottom(fig, ax, t) - 0.01), fontsize=18, frameon=False)
    ax.text(0.97, axes_bottom(fig, ax, leg) - 0.02,
            "Dijet / inclusive leading jets\n" + "\n".join(txt) + f"\nhighest: {hi['dijet']:.0f} / {hi['incl']:.0f} GeV",
            transform=ax.transAxes, ha="right", va="top", fontsize=17, linespacing=1.3, color="0.25")
    header(ax, runs, r_tag, lumi)
    top = np.nanmax(np.where(has, frac + efrac, np.nan)) if has.any() else 1
    axr.set_ylim(0, min(1.05, 1.25 * top))
    axr.set_xlabel(r"Leading jet raw $p_{T}$ [GeV]")
    axr.set_ylabel("Dijet / Inclusive", fontsize=15)
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.09, top=0.95)
    save_fig(fig, out_dir / f"P1_leadpt_{r_tag}.png", save_pdf)
    plt.close(fig)
    return rows


# T1: leading-jet time vs OHCal fraction
# ---------------------------------------------------------------------------------------------------------------------

T_LABEL = r"Leading jet $t - t_{0}^{\mathrm{MBD}}$ [ns]"
PROFILE_MIN_N = 10                                         # x bins with fewer jets are left out of the profile
T1_YLIM = (-12, 12)                                        # [ns]; jets outside are counted on the plot
T1_FIT_DEG = 4                                             # quartic fitted to the profile (pol2 leaves an S-shaped residual)


T_DISPLAY_BIN = 0.5                                        # [ns] t bins of the 2D plots (the hists have 0.1 ns bins within +-5 ns from 11-12-26-v2 on)


def merge_t(h, te, width=T_DISPLAY_BIN):
    """h (..., t) on the edges te, merged to uniform bins of width (every new edge must be an edge of te; the fine core
    bins of the variable time axis are, so this gives back the 0.5 ns binning). Returns (merged h, new edges)."""
    new = np.arange(te[0], te[-1] + width / 2, width)
    idx = np.searchsorted(te, new - 1e-9)
    if len(idx) < 2 or not np.allclose(te[np.minimum(idx, len(te) - 1)], new, atol=1e-6):
        raise ValueError(f"the time edges cannot be merged to {width} ns bins")
    return np.add.reduceat(h, idx[:-1], axis=-1), new


def time_profile(inputs, r_tag, sel, x_rebin, cents=None, key="tx", arr=None):
    """t - t0 vs x summed over runs, pT_lead and the grid classes cents (all if None), with x rebinned, and its profile:
    <t - t0> per x bin from the bin centres of the t axis, the standard deviation, and the mask of bins with N >= PROFILE_MIN_N."""
    xe = inputs["layout"]["x_edges"][::x_rebin]
    te = inputs["layout"]["t_edges"]
    tc = 0.5 * (te[1:] + te[:-1])
    g = inputs[key][(r_tag, sel)] if arr is None else arr              # (cent, pT_lead, x, t), fine x bins
    h = (g if cents is None else g[list(cents)]).sum(axis=(0, 1))
    h = h.reshape(len(xe) - 1, x_rebin, len(tc)).sum(axis=1)
    n = h.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (h * tc).sum(axis=1) / n
        rms = np.sqrt(np.maximum((h * tc ** 2).sum(axis=1) / n - mean ** 2, 0))
    return {"xe": xe, "te": te, "tc": tc, "xc": 0.5 * (xe[1:] + xe[:-1]), "h": h, "n": n, "mean": mean, "rms": rms,
            "err": rms / np.sqrt(n), "ok": n >= PROFILE_MIN_N}


def fit_profile(P):
    """Quartic fitted to the profile points (weights 1 / error^2): coefficients (highest power first), chi2, ndf and the
    fitted x range (first and last bin centre); outside it the correction uses f at the nearest edge."""
    ok = P["ok"]
    xf, yf, ef = P["xc"][ok], P["mean"][ok], P["err"][ok]
    c = np.polyfit(xf, yf, T1_FIT_DEG, w=1 / ef)
    chi2, ndf = (((yf - np.polyval(c, xf)) / ef) ** 2).sum(), len(xf) - T1_FIT_DEG - 1
    return {"c": c, "chi2": chi2, "ndf": ndf, "x_lo": xf[0], "x_hi": xf[-1]}


def fit_eval(fit, x):
    return np.polyval(fit["c"], np.clip(x, fit["x_lo"], fit["x_hi"]))


def sel_lines(r_tag, cut, sel):
    return [rf"$\Delta\phi > 7\pi/8$, raw $p_{{T,\mathrm{{sub}}}} \geq {cut:g}$ GeV" if sel == "dijet"
            else rf"Leading jet raw $p_{{T}} \geq {cut:g}$ GeV",
            r"$|z| < 10$ cm & MB, Good Calo-Cent, " + JET_LABEL,
            rf"Jets: $|\eta| < {RADII[r_tag]['eta_max']:g}$, Energy > 0, raw $p_{{T}} \geq {JET_PT_MIN}$ GeV"]


def plot_t1(inputs, r_tag, cut, x_rebin, runs, lumi, out_dir, sel="dijet", save_pdf=False):
    """t - t0 vs x of the leading jet, 0-60% and all pT_lead, with the profile (<t - t0> per x bin, from the bin centres
    of the t axis; error sigma / sqrt N) and the quartic fitted to it. Returns the fit."""
    hep.style.use("ATLAS")
    P = time_profile(inputs, r_tag, sel, x_rebin)
    xe, te, tc, xc, h, n, mean, rms, ok = (P[k] for k in ("xe", "te", "tc", "xc", "h", "n", "mean", "rms", "ok"))

    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    hd, ted = merge_t(h, te)                                             # 2D shown in 0.5 ns bins; the profile uses the hist bins
    z = np.where(hd > 0, hd, np.nan)
    pcm = ax.pcolormesh(xe, ted, z.T, cmap="viridis", norm=LogNorm(vmin=1, vmax=np.nanmax(z)), rasterized=True)
    fig.colorbar(pcm, ax=ax, pad=0.02).set_label("Leading jets")
    ax.errorbar(xc[ok], mean[ok], yerr=rms[ok] / np.sqrt(n[ok]), fmt="o", color="black", markersize=5, capsize=0,
                linewidth=1.4, label=r"Profile: $\langle t - t_{0} \rangle$", zorder=3)
    ax.errorbar(xc[ok], mean[ok], yerr=rms[ok], fmt="none", color="black", alpha=0.35, linewidth=4, capsize=0,
                label=r"$\sigma$ (std. dev.)", zorder=2)
    # quartic fitted to the profile points, drawn over the fitted x range
    fit = fit_profile(P)
    print(f"  T1 {r_tag} {sel} quartic: chi2/ndf = {fit['chi2']:.1f}/{fit['ndf']}, x in [{fit['x_lo']:.3f}, {fit['x_hi']:.3f}], "
          f"coefficients (highest first) {np.round(fit['c'], 4)}")
    xs = np.linspace(fit["x_lo"], fit["x_hi"], 300)
    ax.plot(xs, np.polyval(fit["c"], xs), "-", color="#e41a1c", linewidth=2.2, zorder=4,
            label=rf"Quartic fit: $\chi^2$/ndf = {fit['chi2']:.0f}/{fit['ndf']}")
    N = h.sum()
    n_out = h[:, (tc < T1_YLIM[0]) | (tc > T1_YLIM[1])].sum()
    print(f"  T1 {r_tag} {sel} profile <t - t0> [ns]: " + ", ".join(f"x={x:.3f}: {m:.2f}" for x, m in zip(xc[ok], mean[ok])))
    lines = ([rf"$\bf{{{SEL_LABEL[sel]},\ 0\text{{–}}60\%}}$".replace(r"\text{–}", "-")] + sel_lines(r_tag, cut, sel) +
             [             rf"$N$ = {fmt_n(N)} leading jets" + (f", {n_out:.0f} outside the y range" if n_out else "")])
    box = dict(facecolor="white", alpha=0.8, edgecolor="none", pad=3)
    ax.text(0.97, 0.97, "\n".join(lines), transform=ax.transAxes, ha="right", va="top", fontsize=13, linespacing=1.3,
            bbox=box)
    leg = ax.legend(loc="lower left", fontsize=13, frameon=True, framealpha=0.8, facecolor="0.75", edgecolor="none")
    ax.set_xlim(xe[0], xe[-1])
    ax.set_ylim(*T1_YLIM)
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(T_LABEL)
    header(ax, runs, r_tag, lumi)
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.11, top=0.94)
    save_fig(fig, out_dir / f"T1_time_vs_x_{r_tag}_{sel}.png", save_pdf)
    plt.close(fig)
    return fit


T2_COLORS = ("#1b9e77", "#d95f02", "#7570b3")             # 0-20, 20-40, 40-60 %
T2_ERR_RANGE = 0.25                                        # [ns] profile points with larger errors do not set the lower panel range


def plot_t2(inputs, r_tag, cut, x_rebin, fit, runs, lumi, out_dir, sel="dijet", save_pdf=False):
    """The profiles <t - t0> of the three 20% classes (all pT_lead) with the 0-60% quartic of T1, and below them each
    profile minus the fit in ns (f clamped to the fitted x range, as the correction will use it)."""
    hep.style.use("ATLAS")
    fig = plt.figure(figsize=(10.5, 9.5))
    gs = fig.add_gridspec(2, 1, height_ratios=(3, 1), hspace=0.05)
    ax, axr = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    xs = np.linspace(fit["x_lo"], fit["x_hi"], 300)
    dmax = 0.0                                                          # largest |profile - fit| + error, for the lower panel
    ax.plot(xs, np.polyval(fit["c"], xs), "-", color="black", linewidth=2, zorder=2,
            label=rf"Quartic fit, 0–60%: $\chi^2$/ndf = {fit['chi2']:.0f}/{fit['ndf']}")
    for k, c in enumerate(CLASSES20):
        P = time_profile(inputs, r_tag, sel, x_rebin, cents=cent_idx(c, inputs["layout"]["cent_classes"]))
        ok = P["ok"]
        x, m, e = P["xc"][ok], P["mean"][ok], P["err"][ok]
        f = fit_eval(fit, x)
        chi2 = (((m - f) / e) ** 2).sum()
        dx = (k - 1) * 0.008                                              # offset so the points do not overlap
        ax.errorbar(x + dx, m, yerr=e, fmt="o", color=T2_COLORS[k], markersize=5, capsize=0, linewidth=1.3, zorder=3,
                    label=rf"{cent_label(c)}: $N$ = {fmt_n(P['n'].sum())}, $\chi^2$/$n$ to fit = {chi2:.0f}/{ok.sum()}")
        axr.errorbar(x + dx, m - f, yerr=e, fmt="o", color=T2_COLORS[k], markersize=4, capsize=0, linewidth=1.2)
        well = e < T2_ERR_RANGE                                         # sparse points do not set the range
        if well.any():
            dmax = max(dmax, np.max(np.abs(m - f)[well] + e[well]))
        print(f"  T2 {r_tag} {sel} {cent_label(c)}: profile - fit [ns] = " + ", ".join(f"x={a:.3f}: {b:+.3f}" for a, b in zip(x, m - f)))
    t = ax.text(0.97, 0.96, "\n".join([rf"$\bf{{{SEL_LABEL[sel]}}}$"] + sel_lines(r_tag, cut, sel)), transform=ax.transAxes,
                ha="right", va="top", fontsize=17, linespacing=1.3)
    ax.legend(loc="lower left", fontsize=17, frameon=False)
    ax.set_xlim(fit["x_lo"] - 0.1, fit["x_hi"] + 0.1)
    lo = np.polyval(fit["c"], fit["x_hi"])
    ax.set_ylim(lo - 1.6, 1.2)                                           # room for the legend below, the text above
    ax.tick_params(labelbottom=False)
    ax.set_ylabel(r"$\langle t - t_{0}^{\mathrm{MBD}} \rangle$ [ns]")
    axr.axhline(0, color="gray", linestyle="--")
    axr.set_xlim(*ax.get_xlim())
    lim = np.ceil(1.15 * max(dmax, 0.2) * 10) / 10                      # symmetric, rounded up to 0.1 ns
    axr.set_ylim(-lim, lim)
    axr.set_xlabel(X_LABEL)
    axr.set_ylabel("Profile − fit [ns]", fontsize=15)
    header(ax, runs, r_tag, lumi)
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.09, top=0.95)
    save_fig(fig, out_dir / f"T2_profiles_cent20_{r_tag}_{sel}.png", save_pdf)
    plt.close(fig)


def plot_t3(inputs, r_tag, cut, x_rebin, fit, runs, lumi, out_dir, sel="dijet", save_pdf=False):
    """Closure of the timing correction, 1 x 2: t - t0 vs x (left, with the quartic of T1) and the corrected
    t - t0 - f(x) (right, with 0), dijet, 0-60%, all pT_lead, each with its profile and standard deviation; one colour
    scale for both."""
    if (r_tag, sel) not in inputs.get("tx_corr", {}):
        print(f"Warning: no corrected {sel} timing hists of {r_tag} in every run (needs a production with a timing correction "
              "file, 11-12-26 on), skipping T3")
        return
    hep.style.use("ATLAS")
    P = {k: time_profile(inputs, r_tag, sel, x_rebin, key=k) for k in ("tx", "tx_corr")}
    D = {k: merge_t(P[k]["h"], P[k]["te"]) for k in P}                  # 2D shown in 0.5 ns bins
    vmax = max(np.nanmax(D[k][0]) for k in P)
    fig = plt.figure(figsize=(19, 8.5))
    # columns: left panel, a spacer for the right panel's y title, right panel, colour bar (close to the right panel)
    gs = fig.add_gridspec(1, 4, width_ratios=(1, 0.17, 1, 0.035), wspace=0.025)
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 2])]
    cax = fig.add_subplot(gs[0, 3])
    box = dict(facecolor="white", alpha=0.8, edgecolor="none", pad=3)
    for ax, k in zip(axs, ("tx", "tx_corr")):
        Q = P[k]
        hd, ted = D[k]
        z = np.where(hd > 0, hd, np.nan)
        pcm = ax.pcolormesh(Q["xe"], ted, z.T, cmap="viridis", norm=LogNorm(vmin=1, vmax=vmax), rasterized=True)
        ok = Q["ok"]
        ax.errorbar(Q["xc"][ok], Q["mean"][ok], yerr=Q["rms"][ok], fmt="none", color="black", alpha=0.35, linewidth=4,
                    capsize=0, label=r"$\sigma$ (std. dev.)", zorder=2)
        ax.errorbar(Q["xc"][ok], Q["mean"][ok], yerr=Q["err"][ok], fmt="o", color="black", markersize=5, capsize=0,
                    linewidth=1.4, label="Profile", zorder=3)
        if k == "tx":
            xs = np.linspace(fit["x_lo"], fit["x_hi"], 300)
            ax.plot(xs, np.polyval(fit["c"], xs), "-", color="#e41a1c", linewidth=2.2, zorder=4, label=r"Quartic fit $f(x)$")
            title = r"$\bf{Uncorrected}$: $t - t_{0}$"
        else:
            ax.axhline(0, color="#e41a1c", linewidth=2.2, zorder=4, label="0")
            title = r"$\bf{Corrected}$: $t - t_{0} - f(x)$"
            print(f"  T3 {r_tag} {sel} corrected profile [ns]: " + ", ".join(
                f"x={a:.3f}: {b:+.3f}" for a, b in zip(Q["xc"][ok], Q["mean"][ok])))
        N, n_out = Q["h"].sum(), Q["h"][:, (Q["tc"] < T1_YLIM[0]) | (Q["tc"] > T1_YLIM[1])].sum()
        lines = [title, rf"$N$ = {fmt_n(N)} leading jets" + (f", {n_out:.0f} outside the y range" if n_out else "")]
        ax.text(0.97, 0.97, "\n".join(lines), transform=ax.transAxes, ha="right", va="top", fontsize=16, linespacing=1.3,
                bbox=box)
        ax.legend(loc="lower left", fontsize=15, frameon=True, framealpha=0.8, facecolor="0.75", edgecolor="none")
        ax.set_xlim(Q["xe"][0], Q["xe"][-1])
        ax.set_ylim(*T1_YLIM)
        ax.set_xlabel(X_LABEL)
    axs[0].set_ylabel(T_LABEL)
    axs[1].set_ylabel(r"Leading jet $t - t_{0}^{\mathrm{MBD}} - f(x)$ [ns]")
    # the selection, bottom right of the corrected panel (empty: the corrected band is around 0)
    axs[1].text(0.97, 0.03, "\n".join([rf"$\bf{{{SEL_LABEL[sel]},\ 0\text{{–}}60\%}}$".replace(r"\text{–}", "-")]
                                      + sel_lines(r_tag, cut, sel)), transform=axs[1].transAxes, ha="right", va="bottom",
                fontsize=13, linespacing=1.3, color="0.2")
    fig.colorbar(pcm, cax=cax).set_label("Leading jets")
    header(axs[1], runs, r_tag, lumi)
    fig.subplots_adjust(left=0.06, right=0.94, bottom=0.11, top=0.93)
    save_fig(fig, out_dir / f"T3_closure_{r_tag}_{sel}.png", save_pdf)
    plt.close(fig)


def plot_t45(inputs, r_tag, cut, kind, tag, runs, lumi, out_dir, x_max=None, suffix="", save_pdf=False):
    """Corrected t - t0 - f(x) vs raw pT, 0-60% (the three 20% classes summed), with the profile per pT bin (N >= 10)
    and its standard deviation. kind "lead": the leading jet (T4; tag dijet or lead = every selected event's leading
    jet); kind "jet": every jet passing the cuts (T5; tag dijet = in dijet events, all = in all selected events).
    x_max: upper end of the pT axis (no rebinning; default the hist's top edge); suffix: added to the file name."""
    key = (kind, r_tag, tag)
    if key not in inputs.get("tpt", {}):
        print(f"Warning: no {TPT_PREFIX[kind]}_{r_tag}_{tag} hists in every run (production 11-12-26-v2 on; "
              "h2JetTimePt after 11-17-26), skipping")
        return
    unc = kind.endswith("_unc")                                          # uncorrected t - t0
    hep.style.use("ATLAS")
    xe, te = inputs["layout"]["tpt_edges"][key]
    hf = inputs["tpt"][key].sum(axis=0)                                  # (pT + 2, t + 2), with flow
    h = hf[1:-1, 1:-1]
    tc = 0.5 * (te[1:] + te[:-1])
    xc = 0.5 * (xe[1:] + xe[:-1])
    n = h.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (h * tc).sum(axis=1) / n
        rms = np.sqrt(np.maximum((h * tc ** 2).sum(axis=1) / n - mean ** 2, 0))
    ok = n >= PROFILE_MIN_N
    hi = xe[-1] if x_max is None else x_max
    n_tot = hf.sum()
    n_t_out = hf[:, 0].sum() + hf[:, -1].sum()                          # outside +-75 ns (every pT)
    n_above = hf[-1, :].sum() + (hf[1:-1][xe[:-1] >= hi].sum() if x_max is not None else 0)

    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    hd, ted = merge_t(h, te)                                             # 2D shown in 0.5 ns bins; the profile uses the hist bins
    z = np.where(hd > 0, hd, np.nan)
    pcm = ax.pcolormesh(xe, ted, z.T, cmap="viridis", norm=LogNorm(vmin=1, vmax=np.nanmax(z)), rasterized=True)
    fig.colorbar(pcm, ax=ax, pad=0.02).set_label("Leading jets" if kind == "lead" else "Jets")
    if not unc:
        ax.axhline(0, color="#e41a1c", linewidth=1.8, zorder=2, label="0")
    ax.errorbar(xc[ok], mean[ok], yerr=rms[ok], fmt="none", color="black", alpha=0.35, linewidth=3, capsize=0,
                label=r"$\sigma$ (std. dev.)", zorder=3)
    ax.errorbar(xc[ok], mean[ok], yerr=rms[ok] / np.sqrt(n[ok]), fmt="o", color="black", markersize=3, capsize=0,
                linewidth=1.2, label=rf"Profile ($N \geq {PROFILE_MIN_N}$ per bin)", zorder=4)
    title = {("lead", "dijet"): "Dijet, leading jet", ("lead", "lead"): "Leading jet, every selected event",
             ("jet", "dijet"): "Every jet in dijet events", ("jet", "all"): "Every jet, every selected event",
             ("jet_unc", "all"): "Every jet, every selected event, uncorrected"}[(kind, tag)]
    common = sel_lines(r_tag, cut, "dijet")
    bold = title.replace(" ", r"\ ") + r",\ 0-60\%"
    lines = ([rf"$\bf{{{bold}}}$"]
             + (common if tag == "dijet" else common[1:])
             + [rf"$N$ = {fmt_n(n_tot)}" + (rf", {n_t_out:.0f} outside $\pm${te[-1]:g} ns" if n_t_out else "")
                + (f", {n_above:.0f} above {hi:g} GeV" if n_above else "")])
    ax.text(0.97, 0.97, "\n".join(lines), transform=ax.transAxes, ha="right", va="top", fontsize=13, linespacing=1.3,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=3))
    ax.legend(loc="lower right", fontsize=13, frameon=True, framealpha=0.8, facecolor="0.75", edgecolor="none")
    ax.set_xlim(xe[0], hi)
    ax.set_ylim(te[0], te[-1])
    ax.set_xlabel(("Leading jet" if kind == "lead" else "Jet") + r" raw $p_{T}$ [GeV]")
    ax.set_ylabel(r"Jet $t - t_{0}^{\mathrm{MBD}}$ [ns]" if unc else r"Jet $t - t_{0}^{\mathrm{MBD}} - f(x)$ [ns]")
    header(ax, runs, r_tag, lumi)
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.11, top=0.94)
    stem = f"{'T4_leadpt' if kind == 'lead' else 'T5_jetpt'}_{r_tag}_{tag}{'_uncorr' if unc else ''}{suffix}"
    save_fig(fig, out_dir / f"{stem}.png", save_pdf)
    plt.close(fig)
    print(f"  {stem}: N {n_tot:.0f}, outside +-{te[-1]:g} ns {n_t_out:.0f}, above {hi:g} GeV {n_above:.0f}")


PROJ_ZOOM = 10                                             # [ns] range of the linear (zoomed) projections
PROJ_FIT_NSIG = 2                                          # Gaussian fit window: +-2 sigma around the fitted mean
PROJ_FAR = 10                                              # [ns] |t_corr| above this counts as far out of time


def fit_gauss_core(n, edges, nsig=PROJ_FIT_NSIG, max_iter=20):
    """Gaussian fitted to the core of a binned distribution: start from the mean and RMS, fit the bins whose centres are
    within +-nsig sigma of the mean, move the window to the new mean and sigma, until both change by less than 1e-4 ns.
    The model is the Gaussian integrated over each bin (the bins are not small against sigma); errors sqrt(N) (empty
    bins: 1). Returns the parameters, errors, chi2, ndf, window and the iterations used, or None."""
    c = 0.5 * (edges[1:] + edges[:-1])
    tot = n.sum()
    if tot <= 0:
        return None
    mu = (n * c).sum() / tot
    sig = np.sqrt(max((n * c ** 2).sum() / tot - mu ** 2, 1e-6))

    def model(lo_hi, a, m, s):
        lo, hi = lo_hi
        return a * 0.5 * (erf((hi - m) / (np.sqrt(2) * s)) - erf((lo - m) / (np.sqrt(2) * s)))

    res = None
    for it in range(1, max_iter + 1):
        sel = np.abs(c - mu) <= nsig * sig
        if sel.sum() < 4:
            return None
        x = (edges[:-1][sel], edges[1:][sel])
        y = n[sel]
        e = np.sqrt(np.maximum(y, 1))
        try:
            p, cov = curve_fit(model, x, y, p0=(y.sum(), mu, sig), sigma=e, absolute_sigma=True)
        except RuntimeError:
            return None
        a, m, s = p[0], p[1], abs(p[2])
        chi2 = (((y - model(x, a, m, s)) / e) ** 2).sum()
        res = {"a": a, "mu": m, "sigma": s, "err": np.sqrt(np.diag(cov)), "chi2": chi2, "ndf": int(sel.sum()) - 3,
               "window": (mu - nsig * sig, mu + nsig * sig), "iter": it}
        done = abs(m - mu) < 1e-4 and abs(s - sig) < 1e-4
        mu, sig = m, s
        if done:
            break
    return res


def plot_t5_proj(inputs, r_tag, cut, runs, lumi, out_dir, zoom=None, ref_fit=None, sample="all", save_pdf=False):
    """The T5 hist of every jet in every selected event (sample "all": h2JetTimeCorrPt_<r>_all, file T5proj_<r>_all) or
    the T4 hist of the leading jet of every selected event (sample "lead": h2LeadTimeCorrPt_<r>_lead, file
    T4proj_<r>_lead; CUT_SAMPLES) projected on t - t0 - f(x), every pT, 0-60%. zoom None: log scale over the whole axis; zoom z: linear over +-z ns. ref_fit: the dijet leading-jet
    full-range fit (plot_lead_dijet_proj), whose mu +- 3 sigma is marked and counted (file suffix _leaddijet3sigma)."""
    (kind, tag), title, noun, _ = CUT_SAMPLES[sample]
    key = (kind, r_tag, tag)
    if key not in inputs.get("tpt", {}):
        return
    hep.style.use("ATLAS")
    xe, te = inputs["layout"]["tpt_edges"][key]
    hf = inputs["tpt"][key].sum(axis=0).sum(axis=0)                     # t with flow, every pT (flow included)
    n = hf[1:-1]
    tc = 0.5 * (te[1:] + te[:-1])
    dens = n / np.diff(te)                                               # jets per ns (the bins are not all equal)
    tot, n_out = hf.sum(), hf[0] + hf[-1]
    mean = (n * tc).sum() / n.sum()
    rms = np.sqrt((n * tc ** 2).sum() / n.sum() - mean ** 2)
    far = n[np.abs(tc) > PROJ_FAR].sum() + n_out
    stem = "T5proj" if sample == "all" else "T4proj"

    fig, ax = plt.subplots(figsize=(10.5, 8))
    ax.stairs(dens, te, color="black", linewidth=1.6, label=f"{noun}s")
    lines = [rf"$N$ = {fmt_n(tot)}" + (rf", {n_out:.0f} outside $\pm${te[-1]:g} ns" if n_out else ""),
             rf"Mean {mean:+.3f} ns, RMS {rms:.3f} ns (within $\pm${te[-1]:g} ns)",
             rf"$|t_{{\mathrm{{corr}}}}| > {PROJ_FAR}$ ns: {fmt_n(far)} ({far / tot:.2e})"]
    if ref_fit is not None:
        lo3, hi3 = ref_fit["mu"] - 3 * ref_fit["sigma"], ref_fit["mu"] + 3 * ref_fit["sigma"]
        for x3 in (lo3, hi3):
            ax.axvline(x3, color="#377eb8", linestyle=":", linewidth=2,
                       label=r"Dijet leading-jet $\mu \pm 3\sigma$" if x3 == lo3 else None)
        # jets outside the window: bins whose centre is outside, and the flow (the window edges fall inside 0.1 ns bins)
        out3 = n[(tc < lo3) | (tc > hi3)].sum() + n_out
        lines += [rf"Dijet leading-jet fit $\mu \pm 3\sigma$ (full $p_{{T}}$ range): [{lo3:+.2f}, {hi3:+.2f}] ns",
                  rf"Outside: {fmt_n(out3)} ({out3 / tot:.2e}); below {fmt_n(n[tc < lo3].sum() + hf[0])}, "
                  rf"above {fmt_n(n[tc > hi3].sum() + hf[-1])}"]
        if zoom is None:
            print(f"  {stem} {r_tag} {sample}: outside the dijet leading-jet mu +- 3 sigma [{lo3:+.3f}, {hi3:+.3f}]: "
                  f"{out3:.0f} / {tot:.0f} ({out3 / tot:.4f})")
    head = [rf"$\bf{{{title},\ 0-60\%}}$"] + sel_lines(r_tag, cut, "dijet")[1:]
    ax.text(0.97, 0.97, "\n".join(head + lines), transform=ax.transAxes, ha="right", va="top", fontsize=12,
            linespacing=1.3, bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=3))
    ax.legend(loc="upper left", fontsize=13, frameon=False)
    if zoom is None:
        ax.set_yscale("log")
        ax.set_xlim(te[0], te[-1])
        ax.set_ylim(0.5, dens.max() * 3e4)                              # peak below the text
    else:
        ax.set_xlim(-zoom, zoom)
        ax.set_ylim(0, dens.max() * 1.6)
    ax.set_xlabel(noun + r" $t - t_{0}^{\mathrm{MBD}} - f(x)$ [ns]")
    ax.set_ylabel(f"{noun}s / ns")
    header(ax, runs, r_tag, lumi)
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.11, top=0.94)
    suffix = ("_leaddijet3sigma" if ref_fit is not None else "") + ("" if zoom is None else f"_zoom{zoom:g}")
    save_fig(fig, out_dir / f"{stem}_{r_tag}_{tag}{suffix}.png", save_pdf)
    plt.close(fig)


# Projections of the dijet leading jets (the sample the correction was fitted to): full pT range, pT windows, 20% classes
LEAD_PT_WINDOWS = {"r02": ((14.25, 16), (16, 18), (18, 20), (20, 25), (25, 30), (30, 60)),
                   "r03": ((21.5, 24), (24, 27), (27, 30), (30, 35), (35, 60))}


def proj_stats(nf, te):
    """Counts, mean, RMS, |t| > PROJ_FAR and the Gaussian core fit of a projection nf (t with flow)."""
    n = nf[1:-1]
    tc = 0.5 * (te[1:] + te[:-1])
    st = {"n_flow": nf, "n": n, "tc": tc, "tot": nf.sum(), "out": nf[0] + nf[-1]}
    st["mean"] = (n * tc).sum() / n.sum() if n.sum() else np.nan
    st["rms"] = np.sqrt((n * tc ** 2).sum() / n.sum() - st["mean"] ** 2) if n.sum() else np.nan
    st["far"] = n[np.abs(tc) > PROJ_FAR].sum() + st["out"]
    st["fit"] = fit_gauss_core(n, te)
    if st["fit"] is not None:
        f = st["fit"]
        st["out3"] = n[np.abs(tc - f["mu"]) > 3 * f["sigma"]].sum() + st["out"]
    return st


def draw_proj(st, te, head, path, runs, r_tag, lumi, zoom=None, save_pdf=False):
    """One projection with its Gaussian core fit and mu +- 3 sigma: log over the whole axis (zoom None) or linear over
    +-zoom ns."""
    hep.style.use("ATLAS")
    n, tc, tot = st["n"], st["tc"], st["tot"]
    dens = n / np.diff(te)
    fig, ax = plt.subplots(figsize=(10.5, 8))
    ax.stairs(dens, te, color="black", linewidth=1.6, label="Leading jets")
    lines = [rf"$N$ = {fmt_n(tot)}" + (rf", {st['out']:.0f} outside $\pm${te[-1]:g} ns" if st["out"] else ""),
             rf"Mean {st['mean']:+.3f} ns, RMS {st['rms']:.3f} ns (within $\pm${te[-1]:g} ns)",
             rf"$|t_{{\mathrm{{corr}}}}| > {PROJ_FAR}$ ns: {st['far']:.0f} ({st['far'] / tot:.2e})"]
    f = st["fit"]
    if f is not None:
        lo, hi = f["window"]
        xs = np.linspace(-PROJ_ZOOM * 2, PROJ_ZOOM * 2, 2000)
        g = f["a"] / (np.sqrt(2 * np.pi) * f["sigma"]) * np.exp(-0.5 * ((xs - f["mu"]) / f["sigma"]) ** 2)
        inwin = (xs >= lo) & (xs <= hi)
        ax.plot(xs[inwin], g[inwin], "-", color="#e41a1c", linewidth=2.2, label=rf"Gaussian fit ($\pm{PROJ_FIT_NSIG}\sigma$)")
        ax.plot(xs, np.where(inwin, np.nan, g), "--", color="#e41a1c", linewidth=1.4, label="Fit, extrapolated")
        for sgn in (-1, 1):
            ax.axvline(f["mu"] + sgn * 3 * f["sigma"], color="#377eb8", linestyle=":", linewidth=2,
                       label=r"$\mu \pm 3\sigma$" if sgn < 0 else None)
        lines += [rf"Fit: $\mu$ = {f['mu']:+.3f} $\pm$ {f['err'][1]:.3f} ns, $\sigma$ = {f['sigma']:.3f} $\pm$ {f['err'][2]:.3f} ns",
                  rf"$\chi^2$/ndf = {f['chi2']:.1f}/{f['ndf']}, window [{lo:+.2f}, {hi:+.2f}] ns",
                  rf"Outside $\mu \pm 3\sigma$ [{f['mu'] - 3 * f['sigma']:+.2f}, {f['mu'] + 3 * f['sigma']:+.2f}] ns: "
                  rf"{st['out3']:.0f} ({st['out3'] / tot:.2e})"]
    else:
        lines.append("Gaussian fit failed")
    ax.text(0.97, 0.97, "\n".join(head + lines), transform=ax.transAxes, ha="right", va="top", fontsize=12,
            linespacing=1.3, bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=3), zorder=5)
    ax.legend(loc="upper left", fontsize=13, frameon=False)
    if zoom is None:
        ax.set_yscale("log")
        ax.set_xlim(te[0], te[-1])
        ax.set_ylim(0.5, dens.max() * 30)
    else:
        ax.set_xlim(-zoom, zoom)
        ax.set_ylim(0, dens.max() * 1.6)
    ax.set_xlabel(r"Leading jet $t - t_{0}^{\mathrm{MBD}} - f(x)$ [ns]")
    ax.set_ylabel("Leading jets / ns")
    header(ax, runs, r_tag, lumi)
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.11, top=0.94)
    save_fig(fig, path, save_pdf)
    plt.close(fig)


def draw_proj_panels(stats, labels, te, head, path, runs, r_tag, lumi, zoom=PROJ_ZOOM, save_pdf=False):
    """The projections of draw_proj (linear, +-zoom ns) one per panel, in 1 row (up to 3 slices) or 2, plus a slot with
    the selection text and the legend. Each panel: the slice, N, the Gaussian core fit and the fraction outside its
    mu +- 3 sigma."""
    hep.style.use("ATLAS")
    n_sl = len(stats)
    nrows = 1 if n_sl <= 3 else 2
    ncols = int(np.ceil((n_sl + 1) / nrows))
    fig, axs = plt.subplots(nrows, ncols, figsize=(5.6 * ncols, 5.6 * nrows + 0.8), squeeze=False)
    handles = None
    for k, ax in enumerate(axs.flat):
        if k >= n_sl:
            ax.axis("off")
            continue
        st = stats[k]
        dens = st["n"] / np.diff(te)
        ax.stairs(dens, te, color="black", linewidth=1.4, label="Leading jets")
        lines = [labels[k], rf"$N$ = {fmt_n(st['tot'])}"]
        f = st["fit"]
        if f is not None:
            lo, hi = f["window"]
            xs = np.linspace(-zoom, zoom, 2000)
            g = f["a"] / (np.sqrt(2 * np.pi) * f["sigma"]) * np.exp(-0.5 * ((xs - f["mu"]) / f["sigma"]) ** 2)
            inwin = (xs >= lo) & (xs <= hi)
            ax.plot(xs[inwin], g[inwin], "-", color="#e41a1c", linewidth=2, label=rf"Gaussian fit ($\pm{PROJ_FIT_NSIG}\sigma$)")
            ax.plot(xs, np.where(inwin, np.nan, g), "--", color="#e41a1c", linewidth=1.3, label="Fit, extrapolated")
            for sgn in (-1, 1):
                ax.axvline(f["mu"] + sgn * 3 * f["sigma"], color="#377eb8", linestyle=":", linewidth=2,
                           label=r"$\mu \pm 3\sigma$" if sgn < 0 else None)
            lines += [rf"$\mu$ = {f['mu']:+.3f} $\pm$ {f['err'][1]:.3f} ns",
                      rf"$\sigma$ = {f['sigma']:.3f} $\pm$ {f['err'][2]:.3f} ns",
                      rf"$\chi^2$/ndf = {f['chi2']:.1f}/{f['ndf']}",
                      rf"Outside $\mu \pm 3\sigma$: {st['out3'] / st['tot']:.3f}"]
            if handles is None:
                handles = ax.get_legend_handles_labels()
        else:
            lines.append("Gaussian fit failed")
        ax.text(0.04, 0.96, "\n".join(lines), transform=ax.transAxes, ha="left", va="top", fontsize=13, linespacing=1.3,
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=2), zorder=5)
        ax.set_xlim(-zoom, zoom)
        ax.set_ylim(0, dens.max() * 1.75)
        ax.ticklabel_format(axis="y", style="plain")                     # no x10^n label under the header
        if k % ncols == 0:
            ax.set_ylabel("Leading jets / ns")
        ax.set_xlabel(r"Leading jet $t - t_{0}^{\mathrm{MBD}} - f(x)$ [ns]", fontsize=15)
    header(axs[0, -1] if n_sl >= ncols else axs[0, n_sl - 1], runs, r_tag, lumi)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.1 if nrows == 2 else 0.17, top=0.93 if nrows == 2 else 0.88,
                        wspace=0.28, hspace=0.32)
    slot = axs.flat[n_sl]
    if handles is not None:
        slot.legend(*handles, loc="lower left", fontsize=15, frameon=False, borderaxespad=0)
    fit_text_box(fig, slot, head, fs_max=20, top=0.95, bottom=0.42 if handles is not None else 0.0)
    save_fig(fig, path, save_pdf)
    plt.close(fig)


def plot_fit_summary(rows, ref, xlabel, path, runs, r_tag, lumi, head, save_pdf=False):
    """mu and sigma of the Gaussian core fits vs the slice variable (rows: dicts with lo, hi, fit), with the full-range
    fit (ref) as a line and band; below, the mu +- 3 sigma window of each slice (a box over the slice, marker at mu) against
    the full-range window (dashed lines)."""
    hep.style.use("ATLAS")
    fig = plt.figure(figsize=(10.5, 11))
    gs = fig.add_gridspec(3, 1, height_ratios=(1, 1, 1), hspace=0.06)
    axs = [fig.add_subplot(gs[i]) for i in range(3)]
    ok = [r for r in rows if r["fit"] is not None]
    xc = np.array([0.5 * (r["lo"] + r["hi"]) for r in ok])
    xw = np.array([0.5 * (r["hi"] - r["lo"]) for r in ok])
    rf = ref["fit"]
    lo3_ref, hi3_ref = rf["mu"] - 3 * rf["sigma"], rf["mu"] + 3 * rf["sigma"]
    for ax, key, ie, lab in ((axs[0], "mu", 1, r"$\mu$ [ns]"), (axs[1], "sigma", 2, r"$\sigma$ [ns]")):
        y = np.array([r["fit"][key] for r in ok]); e = np.array([r["fit"]["err"][ie] for r in ok])
        ax.errorbar(xc, y, xerr=xw, yerr=e, fmt="o", color="black", markersize=6, capsize=0, label="Slice fit")
        ax.axhline(rf[key], color="#e41a1c", linewidth=1.8, label="Full range")
        ax.axhspan(rf[key] - rf["err"][ie], rf[key] + rf["err"][ie], color="#e41a1c", alpha=0.2)
        ax.set_ylabel(lab)
        pad = max(0.05, 0.25 * (np.max(y + e) - np.min(y - e)))
        ax.set_ylim(min(np.min(y - e), rf[key]) - pad, max(np.max(y + e), rf[key]) + 3 * pad)
    # the mu +- 3 sigma window of each slice as a box over the slice, mu as a marker; the full-range window as lines
    for k, r in enumerate(ok):
        f = r["fit"]
        axs[2].fill_between([r["lo"], r["hi"]], f["mu"] - 3 * f["sigma"], f["mu"] + 3 * f["sigma"], color="#377eb8",
                            alpha=0.35, linewidth=0, label=r"Slice $\mu \pm 3\sigma$" if k == 0 else None)
        axs[2].plot([r["lo"], r["hi"]], [f["mu"] - 3 * f["sigma"]] * 2, color="#377eb8", linewidth=1.5)
        axs[2].plot([r["lo"], r["hi"]], [f["mu"] + 3 * f["sigma"]] * 2, color="#377eb8", linewidth=1.5)
    axs[2].plot(xc, [r["fit"]["mu"] for r in ok], "o", color="black", markersize=5, label=r"Slice $\mu$")
    axs[2].axhline(rf["mu"], color="#e41a1c", linewidth=1.5)
    for k, y in enumerate((lo3_ref, hi3_ref)):
        axs[2].axhline(y, color="#e41a1c", linestyle="--", linewidth=1.8, label=r"Full range $\mu \pm 3\sigma$" if k == 0 else None)
    edges = np.r_[[r["fit"]["mu"] - 3 * r["fit"]["sigma"] for r in ok], [r["fit"]["mu"] + 3 * r["fit"]["sigma"] for r in ok],
                  lo3_ref, hi3_ref]
    span = edges.max() - edges.min()
    axs[2].set_ylim(edges.min() - 0.15 * span, edges.max() + 0.45 * span)
    axs[2].set_ylabel(r"$\mu \pm 3\sigma$ [ns]")
    axs[2].legend(loc="upper right", fontsize=15, ncol=3, frameon=False)
    for ax in axs:
        ax.set_xlim(min(r["lo"] for r in rows), max(r["hi"] for r in rows))
    for ax in axs[:2]:
        ax.tick_params(labelbottom=False)
    axs[2].set_xlabel(xlabel)
    axs[0].legend(loc="upper right", fontsize=15, frameon=False)
    axs[0].text(0.03, 0.95, "\n".join(head + [rf"Full range: $\mu \pm 3\sigma$ = [{lo3_ref:+.2f}, {hi3_ref:+.2f}] ns"]),
                transform=axs[0].transAxes, ha="left", va="top", fontsize=15, linespacing=1.25)
    header(axs[0], runs, r_tag, lumi)
    fig.subplots_adjust(left=0.13, right=0.96, bottom=0.07, top=0.95)
    save_fig(fig, path, save_pdf)
    plt.close(fig)


def plot_lead_dijet_proj(inputs, r_tag, cut, runs, lumi, out_dir, save_pdf=False):
    """Projections of the dijet leading jets' corrected time (h2LeadTimeCorrPt_<r>_dijet): the full pT range (log and
    +-10 ns), each pT window of LEAD_PT_WINDOWS and each 20% class (+-10 ns), each with a Gaussian core fit; summaries of
    mu and sigma vs pT and vs centrality; panel versions of the slices; and T4proj_<r>_dijet_fits.csv, all in out_dir.
    Returns the full-range fit."""
    key = ("lead", r_tag, "dijet")
    if key not in inputs.get("tpt", {}):
        return None
    xe, te = inputs["layout"]["tpt_edges"][key]
    h = inputs["tpt"][key]                                               # (class, pT + 2, t + 2)
    common = sel_lines(r_tag, cut, "dijet")
    title = lambda extra: [rf"$\bf{{Dijet,\ leading\ jet,\ {extra}}}$"] + common

    full = proj_stats(h.sum(axis=(0, 1)), te)
    for zoom in (None, PROJ_ZOOM):
        draw_proj(full, te, title(r"0-60\%"), out_dir / f"T4proj_{r_tag}_dijet{'' if zoom is None else f'_zoom{zoom:g}'}.png",
                  runs, r_tag, lumi, zoom=zoom, save_pdf=save_pdf)
    rows = [{"slice": "all", "lo": "", "hi": "", **full}]

    pt_rows = []
    for lo, hi in LEAD_PT_WINDOWS[r_tag]:
        sel = (xe[:-1] >= lo - 1e-9) & (xe[1:] <= hi + 1e-9)            # pT bins inside the window (edges coincide)
        st = proj_stats(h.sum(axis=0)[1:-1][sel].sum(axis=0), te)
        pt_rows.append({"slice": "pt", "lo": lo, "hi": hi, **st})
        txt = rf"0-60\%,\ {lo:g} \leq p_{{T}} < {hi:g}\ GeV"
        draw_proj(st, te, title(txt), out_dir / f"T4proj_{r_tag}_dijet_pt_{edge_tag(lo)}_{edge_tag(hi)}.png",
                  runs, r_tag, lumi, zoom=PROJ_ZOOM, save_pdf=save_pdf)
    cent_rows = []
    for k, (lo, hi) in enumerate(CLASSES20):
        st = proj_stats(h[k].sum(axis=0), te)
        cent_rows.append({"slice": "cent", "lo": lo, "hi": hi, **st})
        draw_proj(st, te, title(rf"{lo}-{hi}\%"), out_dir / f"T4proj_{r_tag}_dijet_cent_{lo}_{hi}.png",
                  runs, r_tag, lumi, zoom=PROJ_ZOOM, save_pdf=save_pdf)
    rows += pt_rows + cent_rows
    panel_head = [r"$\bf{Dijet,\ leading\ jet}$"] + common
    draw_proj_panels(pt_rows, [rf"${lo:g} \leq p_{{T}} < {hi:g}$ GeV" for lo, hi in LEAD_PT_WINDOWS[r_tag]], te,
                     panel_head + ["0-60%"], out_dir / f"T4proj_{r_tag}_dijet_pt_panels.png", runs, r_tag, lumi,
                     save_pdf=save_pdf)
    draw_proj_panels(cent_rows, [f"{lo}-{hi}%" for lo, hi in CLASSES20], te, panel_head + [r"All leading-jet $p_{T}$"],
                     out_dir / f"T4proj_{r_tag}_dijet_cent_panels.png", runs, r_tag, lumi, save_pdf=save_pdf)

    if full["fit"] is not None:
        head = [r"$\bf{Dijet,\ leading\ jet}$", common[0]]
        plot_fit_summary(pt_rows, full, r"Leading jet raw $p_{T}$ [GeV]", out_dir / f"T4proj_{r_tag}_dijet_fits_vs_pt.png",
                         runs, r_tag, lumi, head + [r"0-60%"], save_pdf)
        plot_fit_summary(cent_rows, full, "Centrality [%]", out_dir / f"T4proj_{r_tag}_dijet_fits_vs_cent.png",
                         runs, r_tag, lumi, head + [r"All leading-jet $p_{T}$"], save_pdf)

    # table: every slice, with the mu +- 3 sigma edges and their shift against the full range
    rf = full["fit"]
    out = []
    for r in rows:
        f = r["fit"]
        row = {"radius": r_tag, "slice": r["slice"], "lo": f"{r['lo']:g}" if r["lo"] != "" else "", "hi": f"{r['hi']:g}" if r["hi"] != "" else "",
               "n": f"{r['tot']:.0f}", "mean": f"{r['mean']:.4f}", "rms": f"{r['rms']:.4f}"}
        if f is not None:
            lo3, hi3 = f["mu"] - 3 * f["sigma"], f["mu"] + 3 * f["sigma"]
            row.update({"mu": f"{f['mu']:.4f}", "mu_err": f"{f['err'][1]:.4f}", "sigma": f"{f['sigma']:.4f}",
                        "sigma_err": f"{f['err'][2]:.4f}", "chi2": f"{f['chi2']:.1f}", "ndf": f["ndf"],
                        "mu_minus_3sigma": f"{lo3:.4f}", "mu_plus_3sigma": f"{hi3:.4f}",
                        "shift_lo_vs_all": f"{lo3 - (rf['mu'] - 3 * rf['sigma']):.4f}" if rf else "",
                        "shift_hi_vs_all": f"{hi3 - (rf['mu'] + 3 * rf['sigma']):.4f}" if rf else "",
                        "frac_outside_3sigma": f"{r['out3'] / r['tot']:.5f}"})
        out.append(row)
        if f is not None:
            print(f"  lead dijet {r_tag} {r['slice']:4s} {str(r['lo']):>5s}-{str(r['hi']):<5s} N {r['tot']:7.0f}: mu {f['mu']:+.3f}+-{f['err'][1]:.3f} "
                  f"sigma {f['sigma']:.3f}+-{f['err'][2]:.3f} chi2/ndf {f['chi2']:.0f}/{f['ndf']} 3sigma [{f['mu'] - 3 * f['sigma']:+.3f}, {f['mu'] + 3 * f['sigma']:+.3f}]")
        else:
            print(f"  lead dijet {r_tag} {r['slice']} {r['lo']}-{r['hi']}: fit failed (N {r['tot']:.0f})")
    keys = list(dict.fromkeys(k for row in out for k in row))
    for row in out:
        for k in keys:
            row.setdefault(k, "")
    write_csv([{k: row[k] for k in keys} for row in out], out_dir / f"T4proj_{r_tag}_dijet_fits.csv")
    return full["fit"]


CUT_PT_MAX = 150                                           # [GeV] pT axis of the cut-effect plot (jets above counted in the text)
# C1 / C2 samples: the tpt key, the bold title, the jet noun, the file stems (C1, C2)
CUT_SAMPLES = {
    "all": (("jet", "all"), r"Every\ jet,\ every\ selected\ event", "Jet", ("C1_jetpt", "C2_jett")),
    "lead": (("lead", "lead"), r"Leading\ jet,\ every\ selected\ event", "Leading jet", ("C1_leadpt", "C2_leadt")),
}


def plot_cut_effect(inputs, r_tag, fit, runs, lumi, out_dir, nsig=3, sample="all", save_pdf=False):
    """Effect of a single timing window, the dijet leading-jet full-range fit's mu +- nsig sigma, on every jet of every
    selected event (sample "all": h2JetTimeCorrPt_<r>_all) or on the leading jet of every selected event (sample "lead":
    h2LeadTimeCorrPt_<r>_lead), 0-60%: the raw pT spectrum before and after the cut, and the fraction kept per pT bin
    (binomial errors). Jets count as inside when their t bin centre is inside the window (the window
    edges fall inside 0.1 ns bins, so the edges are good to +-0.05 ns). pT bins: PT_PLOT_EDGES from 7 GeV."""
    (kind, tag), title, noun, (stem, _) = CUT_SAMPLES[sample]
    key = (kind, r_tag, tag)
    if key not in inputs.get("tpt", {}):
        return
    hep.style.use("ATLAS")
    xe, te = inputs["layout"]["tpt_edges"][key]
    hf = inputs["tpt"][key].sum(axis=0)                                  # (pT + 2, t + 2)
    tc = 0.5 * (te[1:] + te[:-1])
    lo_t, hi_t = fit["mu"] - nsig * fit["sigma"], fit["mu"] + nsig * fit["sigma"]
    inside = np.r_[False, (tc >= lo_t) & (tc <= hi_t), False]             # t flow bins are outside
    n_all1 = hf[1:-1].sum(axis=1)                                        # per 1 GeV pT bin, every t (flow included)
    n_in1 = hf[1:-1][:, inside].sum(axis=1)
    edges = np.array([e for e in PT_PLOT_EDGES if e >= xe[0]], dtype=float)
    idx = np.searchsorted(xe, edges[:-1] - 1e-9)
    n_all = np.add.reduceat(n_all1, idx)
    n_in = np.add.reduceat(n_in1, idx)
    w = np.diff(edges)
    cen = 0.5 * (edges[1:] + edges[:-1])
    tot_all, tot_in = hf.sum(), hf[:, inside].sum()
    above = n_all1[xe[:-1] >= CUT_PT_MAX].sum() + hf[-1].sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = n_in / n_all
        efrac = np.sqrt(frac * (1 - frac) / n_all)

    fig = plt.figure(figsize=(11, 10))
    gs = fig.add_gridspec(2, 1, height_ratios=(3, 1.3), hspace=0.05)
    ax, axr = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    gap_steps(ax, n_all / w, edges, color="black", linewidth=2.2, label=f"Every {noun.lower()}: {fmt_n(tot_all)}")
    gap_steps(ax, n_in / w, edges, color="#e41a1c", linewidth=2.2,
              label=rf"$|t_{{\mathrm{{corr}}}} - \mu| \leq {nsig}\sigma$: {fmt_n(tot_in)} ({tot_in / tot_all:.3f})")
    ok = n_all > 0
    axr.errorbar(cen[ok], frac[ok], xerr=w[ok] / 2, yerr=efrac[ok], fmt="o", color="#e41a1c", markersize=3.5, capsize=0)
    axr.axhline(1, color="gray", linestyle="--")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=20))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10), numticks=50))
    ax.yaxis.set_minor_formatter(NullFormatter())
    pos = (n_all > 0) & (cen < CUT_PT_MAX)
    ax.set_ylim(0.3 * np.min(n_in[pos & (n_in > 0)] / w[pos & (n_in > 0)]), 100 * np.max(n_all / w))
    for a in (ax, axr):
        a.set_xlim(edges[0], CUT_PT_MAX)
    ax.tick_params(labelbottom=False)
    ax.set_ylabel(f"{noun}s / GeV")
    lines = [rf"$\bf{{{title},\ 0-60\%}}$"] + sel_lines(r_tag, 0, "all")[1:] + [
        rf"Timing window: dijet leading-jet fit $\mu \pm {nsig}\sigma$ = [{lo_t:+.2f}, {hi_t:+.2f}] ns",
        rf"($\mu$ = {fit['mu']:+.3f} ns, $\sigma$ = {fit['sigma']:.3f} ns, full $p_{{T}}$ range, 0-60%)"] + (
        [f"{above:.0f} {noun.lower()}s above {CUT_PT_MAX} GeV, not shown"] if above else [])
    t = ax.text(0.97, 0.97, "\n".join(lines), transform=ax.transAxes, ha="right", va="top", fontsize=14, linespacing=1.3)
    ax.legend(loc="upper right", bbox_to_anchor=(0.985, axes_bottom(fig, ax, t) - 0.01), fontsize=15, frameon=False)
    header(ax, runs, r_tag, lumi)
    axr.set_ylim(0, 1.1)
    axr.set_xlabel(noun + r" raw $p_{T}$ [GeV]")
    axr.set_ylabel("Kept fraction", fontsize=16)
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.09, top=0.95)
    save_fig(fig, out_dir / f"{stem}_{nsig}sigma_{r_tag}.png", save_pdf)
    plt.close(fig)
    show = [(7, 10), (10, 15), (15, 20), (20, 30), (30, 40), (40, 60), (60, 150)]
    print(f"  C1 {r_tag} {sample}: window [{lo_t:+.3f}, {hi_t:+.3f}] ns, kept {tot_in:.0f} / {tot_all:.0f} = {tot_in / tot_all:.4f}; kept fraction: "
          + ", ".join(f"{a}-{b} GeV {n_in1[(xe[:-1] >= a) & (xe[:-1] < b)].sum() / max(n_all1[(xe[:-1] >= a) & (xe[:-1] < b)].sum(), 1):.3f}"
                      for a, b in show))


CUT_X_PT_RANGES = ((40, 60), (60, None))                   # [GeV] raw pT ranges of C3 (None: no upper edge)
CUT_X_REBIN = 4                                            # x bins of C3 merged (0.025 -> 0.1: few jets)


def plot_cut_x_highpt(inputs, r_tag, fit, runs, lumi, out_dir, pt_lo, pt_hi=None, nsig=3, save_pdf=False):
    """C3: OHCal fraction x of the C1 jets with pt_lo <= raw pT < pt_hi (None: no upper edge), all and split by the same
    single timing window (dijet leading-jet fit mu +- nsig sigma), counts per bin, 0-60%. Every jet above 60 GeV, and
    nearly every one at 40-60 GeV, is the leading jet of its event (the cut is far below), so they are taken as the
    inclusive leading jets of the pT_lead bins in the range: x from the timing grid (every t), the time from its
    corrected hists (t - t0 - f(x), |t| < 25 ns; jets outside that range are outside the window). Inside as in C1: t
    bin centre inside the window. The edges must be pT_lead bin edges. The C1 count in the range is printed for
    comparison (the difference: jets that are not the leading jet)."""
    key = (r_tag, "incl")
    if key not in inputs.get("tx_corr", {}):
        return
    hep.style.use("ATLAS")
    le = inputs["layout"]["lead_edges"][r_tag]
    il = [i for i in range(len(le) - 1) if le[i] >= pt_lo and (pt_hi is None or le[i + 1] <= pt_hi)]
    if not il:
        return
    tag = f"pt{pt_lo:g}_{pt_hi:g}" if pt_hi is not None else f"pt{pt_lo:g}"
    n_c1 = None
    ckey = ("jet", r_tag, "all")
    if ckey in inputs.get("tpt", {}):
        pe = np.asarray(inputs["layout"]["tpt_edges"][ckey][0])
        hp = inputs["tpt"][ckey].sum(axis=0).sum(axis=1)                  # (pT + 2), every t
        sel_pt = (pe[:-1] >= pt_lo) & ((pe[:-1] < pt_hi) if pt_hi is not None else True)
        n_c1 = hp[1:-1][sel_pt].sum() + (hp[-1] if pt_hi is None else 0)
    xe = np.asarray(inputs["layout"]["x_edges"])
    te = np.asarray(inputs["layout"]["t_edges"])
    tc = 0.5 * (te[1:] + te[:-1])
    lo_t, hi_t = fit["mu"] - nsig * fit["sigma"], fit["mu"] + nsig * fit["sigma"]
    inside = (tc >= lo_t) & (tc <= hi_t)
    g = inputs["grids"][key].sum(axis=0, dtype=np.float64)                # (cent, lead, x), every t, all runs
    txc = inputs["tx_corr"][key].astype(np.float64)                       # (cent, lead, x, t), |t| < 25 ns
    n_all = rebin(g[:, il].sum(axis=(0, 1)), CUT_X_REBIN)
    n_in = rebin(txc[:, il][..., inside].sum(axis=(0, 1, 3)), CUT_X_REBIN)
    n_out = n_all - n_in
    xr = xe[::CUT_X_REBIN]
    flow = inputs["xflow"].get(key, 0)
    per_bin = [(le[i], le[i + 1], g[:, i].sum(), txc[:, i][..., inside].sum()) for i in il]
    per_cent = [(c, g[k][il].sum(), txc[k][il][..., inside].sum()) for k, c in enumerate(inputs["layout"]["cent_classes"])]
    tot, tin = n_all.sum(), n_in.sum()

    fig, ax = plt.subplots(figsize=(11, 9))
    gap_steps(ax, n_all, xr, color="black", linewidth=2.5, label=f"All: {tot:.0f}")
    gap_steps(ax, n_out, xr, color="#377eb8", linewidth=2.2, linestyle="--",
              label=rf"$|t_{{\mathrm{{corr}}}} - \mu| > {nsig}\sigma$ (cut): {n_out.sum():.0f}")
    gap_steps(ax, n_in, xr, color="#e41a1c", linewidth=2.5,
              label=rf"$|t_{{\mathrm{{corr}}}} - \mu| \leq {nsig}\sigma$ (kept): {tin:.0f}")
    ax.set_xlim(xe[0], xe[-1])
    ax.set_ylim(0, max(n_all.max(), 1) * 1.1)
    ax.set_xlabel(r"Jet OHCal energy fraction $x$")
    ax.set_ylabel(f"Jets / {xr[1] - xr[0]:g}")
    # the jets sit at x ~ 0 and x ~ 1: the selection text and the legend go in the middle, over the gap between them
    head_rng = (rf"\geq\ {pt_lo:g}\ GeV" if pt_hi is None else rf"\ {pt_lo:g}-{pt_hi:g}\ GeV")
    lines = [rf"$\bf{{Leading\ jets,\ raw\ p_{{T}}{head_rng}}}$",
             "0–60%" + (f", {n_c1 - tot:.0f} more jets in range not leading (not shown)"
                        if n_c1 is not None and n_c1 > tot else ""),
             r"$|z| < 10$ cm & MB, Good Calo-Cent", JET_LABEL,
             rf"Jets: $|\eta| < {RADII[r_tag]['eta_max']:g}$, $E > 0$, raw $p_{{T}} \geq {JET_PT_MIN}$ GeV",
             rf"Window: $\mu \pm {nsig}\sigma$ = [{lo_t:+.2f}, {hi_t:+.2f}] ns"]
    if len(per_bin) > 1:
        lines.append("Kept / all: " + ", ".join(f"{a:g}–{b:g} GeV {ni:.0f}/{na:.0f}" for a, b, na, ni in per_bin))
    lines.append("Kept / all: " + ", ".join(f"{c[0]}–{c[1]}% {ni:.0f}/{na:.0f}" for c, na, ni in per_cent))
    t = ax.text(0.5, 0.97, "\n".join(lines), transform=ax.transAxes, ha="center", va="top", fontsize=17,
                linespacing=1.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, axes_bottom(fig, ax, t) - 0.01), fontsize=18, frameon=False)
    fit_ylim(fig, ax, type("E", (), {"xe": xr})(), [n_all], [t, ax.get_legend()])
    header(ax, runs, r_tag, lumi)
    fig.subplots_adjust(left=0.11, right=0.96, bottom=0.1, top=0.94)
    save_fig(fig, out_dir / f"C3_x_{tag}_{nsig}sigma_{r_tag}.png", save_pdf)
    plt.close(fig)
    print(f"  C3 {r_tag} {tag}: leading jets {tot:.0f} (C1 every jet {n_c1}; x outside the axis in the whole sample: {flow:.0f}), kept {tin:.0f}; "
          f"x >= 0.9: every {n_all[xr[:-1] >= 0.9 - 1e-9].sum():.0f}, kept {n_in[xr[:-1] >= 0.9 - 1e-9].sum():.0f}; "
          f"x < 0.1: every {n_all[xr[1:] <= 0.1 + 1e-9].sum():.0f}, kept {n_in[xr[1:] <= 0.1 + 1e-9].sum():.0f}")


CUT_LOG_BIN = 2.5                                         # [ns] t bins of the log (whole-axis) C2 plot
CUT_PT_CLASSES = ((7, 10), (10, 15), (15, 20), (20, 30), (30, 40), (40, 60), (60, 150))   # [GeV]


def cut_tdist_classes(inputs, r_tag, fit, nsig, zoom, sample="all"):
    """Per CUT_PT_CLASSES class of the CUT_SAMPLES hist of sample (0-60%): (lo, hi, N with flow, fraction outside mu +- nsig
    sigma, counts per ns, t edges). zoom None: CUT_LOG_BIN wide t bins (the sparse high-pT classes would be noise in the
    hist bins); otherwise the hist bins. None if the hist is missing."""
    kind, tag = CUT_SAMPLES[sample][0]
    key = (kind, r_tag, tag)
    if key not in inputs.get("tpt", {}):
        return None
    xe, te = inputs["layout"]["tpt_edges"][key]
    hf = inputs["tpt"][key].sum(axis=0)                                  # (pT + 2, t + 2)
    tc = 0.5 * (te[1:] + te[:-1])
    lo_t, hi_t = fit["mu"] - nsig * fit["sigma"], fit["mu"] + nsig * fit["sigma"]
    inside = np.r_[False, (tc >= lo_t) & (tc <= hi_t), False]
    rows = []
    for lo, hi in CUT_PT_CLASSES:
        sel = (xe[:-1] >= lo - 1e-9) & (xe[1:] <= hi + 1e-9)
        nf = hf[1:-1][sel].sum(axis=0)                                   # t with flow
        tot = nf.sum()
        if tot <= 0:
            continue
        nd, ted = merge_t(nf[1:-1], te, CUT_LOG_BIN) if zoom is None else (nf[1:-1], te)
        rows.append((lo, hi, tot, 1 - nf[inside].sum() / tot, nd / np.diff(ted), ted))
    return rows, (lo_t, hi_t), te


def log_ylim(d, frac):
    """(lo, hi) of a log y axis with the lowest nonzero point near the bottom and the highest at frac of the height."""
    lo_y = 10 ** np.floor(np.log10(d[d > 0].min())) * 0.5
    return lo_y, lo_y * (d.max() / lo_y) ** (1 / frac)


def cut_tdist_text(r_tag, nsig, sample="all"):
    return [rf"$\bf{{{CUT_SAMPLES[sample][1]},\ 0-60\%}}$"] + sel_lines(r_tag, 0, "all")[1:] + [
        rf"Window: dijet leading-jet fit $\mu \pm {nsig}\sigma$ (full $p_{{T}}$ range)",
        "Counts per ns; outside = fraction beyond the window"]


T_CORR_LABEL = r"Jet $t - t_{0}^{\mathrm{MBD}} - f(x)$ [ns]"


def plot_cut_tdist(inputs, r_tag, fit, runs, lumi, out_dir, nsig=3, zoom=None, sample="all", save_pdf=False):
    """The corrected time of the C1 sample (every jet or the leading jet of every selected event, CUT_SAMPLES; 0-60%) in the raw pT classes
    CUT_PT_CLASSES as counts per ns (dN/dt, not normalized to the class total), overlaid (light: low pT, dark: high pT),
    with the single timing window of C1 (the dijet leading-jet full-range fit's mu +- nsig sigma) and the fraction of each
    class outside it. Log y, since the classes differ by many decades. zoom None: the whole axis in CUT_LOG_BIN wide t
    bins; zoom z: +-z ns in the hist bins. The legend is upper left, the text upper right."""
    got = cut_tdist_classes(inputs, r_tag, fit, nsig, zoom, sample)
    if got is None:
        return
    rows, (lo_t, hi_t), te = got
    hep.style.use("ATLAS")
    cols = plt.get_cmap("viridis")(np.linspace(0.85, 0.0, len(CUT_PT_CLASSES)))
    fig, ax = plt.subplots(figsize=(11, 8.5))
    for k, (lo, hi, tot, out_frac, d, ted) in enumerate(rows):
        ax.stairs(np.where(d > 0, d, np.nan), ted, color=cols[k], linewidth=1.8,
                  label=rf"${lo} \leq p_{{T}} < {hi}$ GeV: $N$ = {fmt_n(tot)}, outside {out_frac:.3f}")
    for k, x3 in enumerate((lo_t, hi_t)):
        ax.axvline(x3, color="#e41a1c", linestyle="--", linewidth=1.8,
                   label=rf"$\mu \pm {nsig}\sigma$ = [{lo_t:+.2f}, {hi_t:+.2f}] ns" if k == 0 else None)
    t = ax.text(0.97, 0.97, "\n".join(cut_tdist_text(r_tag, nsig, sample)), transform=ax.transAxes, ha="right", va="top",
                fontsize=12, linespacing=1.3, bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=3), zorder=5)
    leg = ax.legend(loc="upper left", fontsize=11, frameon=True, facecolor="white", framealpha=0.8, edgecolor="none")
    leg.set_zorder(5)
    ax.set_yscale("log")
    ax.set_xlim(*((te[0], te[-1]) if zoom is None else (-zoom, zoom)))
    ax.set_ylim(*log_ylim(np.concatenate([r[4] for r in rows]), axes_bottom(fig, ax, t) - 0.03))   # peak just below the text
    ax.set_xlabel(T_CORR_LABEL)
    ax.set_ylabel(r"$dN/dt$ [ns$^{-1}$]")
    header(ax, runs, r_tag, lumi)
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.11, top=0.94)
    save_fig(fig, out_dir / f"{CUT_SAMPLES[sample][3][1]}_{nsig}sigma_{r_tag}{'' if zoom is None else f'_zoom{zoom:g}'}.png", save_pdf)
    plt.close(fig)
    if zoom is None:
        print(f"  C2 {r_tag} {sample}: fraction outside [{lo_t:+.3f}, {hi_t:+.3f}] ns: " + ", ".join(f"{lo}-{hi} GeV {f:.3f} (N {n:.0f})" for lo, hi, n, f, *_ in rows))


def split_commas(line):
    """Pieces of line split at ", " outside $...$ math; each but the last keeps its comma."""
    parts, cur, in_math = [], "", False
    i = 0
    while i < len(line):
        c = line[i]
        if c == "$":
            in_math = not in_math
        if not in_math and line.startswith(", ", i):
            parts.append(cur + ",")
            cur, i = "", i + 2
            continue
        cur += c
        i += 1
    return parts + [cur]


def fit_text_box(fig, ax, lines, fs_max=24, fs_min=10, top=0.98, bottom=0.0, linespacing=1.35):
    """Write lines into the (hidden) axes ax at the largest font size that fits its width and height, wrapping long lines
    at commas (continuations indented), between top and bottom (axes fractions). Call after the figure layout is
    final."""
    ax.axis("off")
    rend = fig.canvas.get_renderer()
    box = ax.get_window_extent(rend)

    def width(txt, fs):
        t = ax.text(0, 0, txt, fontsize=fs, transform=ax.transAxes)
        w = t.get_window_extent(rend).width
        t.remove()
        return w

    for fs in range(fs_max, fs_min - 1, -1):
        out = []
        for line in lines:
            parts = split_commas(line)
            cur = parts[0]
            for p_ in parts[1:]:
                if width(cur + " " + p_, fs) <= box.width:
                    cur = cur + " " + p_
                else:
                    out.append(cur)
                    cur = "    " + p_
            out.append(cur)
        if max(width(o, fs) for o in out) > box.width:
            continue
        t = ax.text(0.0, top, "\n".join(out), transform=ax.transAxes, ha="left", va="top", fontsize=fs,
                    linespacing=linespacing)
        bb = t.get_window_extent(rend)
        if bb.height <= (top - bottom) * box.height or fs == fs_min:
            return t
        t.remove()


def plot_cut_tdist_panels(inputs, r_tag, fit, runs, lumi, out_dir, nsig=3, zoom=None, sample="all", save_pdf=False):
    """C2 with one panel per pT class: 2 rows (4 + 3), each panel with its own log y range, the window, N and the
    fraction outside; the last slot holds the selection text. Same binning as plot_cut_tdist."""
    got = cut_tdist_classes(inputs, r_tag, fit, nsig, zoom, sample)
    if got is None:
        return
    rows, (lo_t, hi_t), te = got
    hep.style.use("ATLAS")
    cols = plt.get_cmap("viridis")(np.linspace(0.85, 0.0, len(CUT_PT_CLASSES)))
    fig, axs = plt.subplots(2, 4, figsize=(22, 10.5), sharex=True)
    for k, ax in enumerate(axs.flat):
        if k >= len(rows):
            ax.axis("off")
            continue
        lo, hi, tot, out_frac, d, ted = rows[k]
        ax.stairs(np.where(d > 0, d, np.nan), ted, color=cols[k], linewidth=1.8)
        for x3 in (lo_t, hi_t):
            ax.axvline(x3, color="#e41a1c", linestyle="--", linewidth=1.5)
        ax.set_yscale("log")
        ax.set_xlim(*((te[0], te[-1]) if zoom is None else (-zoom, zoom)))
        vis = d if zoom is None else d[(ted[1:] > -zoom) & (ted[:-1] < zoom)]   # y range from the visible bins
        ax.set_ylim(*log_ylim(vis, 0.72))
        ax.text(0.04, 0.96, rf"${lo} \leq p_{{T}} < {hi}$ GeV" + f"\n$N$ = {fmt_n(tot)}\noutside {out_frac:.3f}",
                transform=ax.transAxes, ha="left", va="top", fontsize=14, linespacing=1.3)
        if k % 4 == 0:
            ax.set_ylabel(r"$dN/dt$ [ns$^{-1}$]")
        if k >= len(rows) - 4:                                           # bottom of each column
            ax.set_xlabel(T_CORR_LABEL, fontsize=16)
            ax.xaxis.set_tick_params(labelbottom=True)
    header(axs[0, -1], runs, r_tag, lumi)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.09, top=0.95, wspace=0.22, hspace=0.12)
    if len(rows) < axs.size:                                             # selection text filling the empty slot
        fit_text_box(fig, axs.flat[len(rows)], [
            rf"$\bf{{{CUT_SAMPLES[sample][1]}}}$", r"$\bf{0-60\%}$"] + sel_lines(r_tag, 0, "all")[1:3] + [
            "Window (dashed): dijet leading-jet fit",
            rf"$\mu \pm {nsig}\sigma$ = [{lo_t:+.2f}," + "\u00a0" + f"{hi_t:+.2f}] ns",          # no-break space: no wrap there
            rf"(full $p_{{T}}$ range)",
            "Counts per ns",
            "Outside = fraction beyond the window"], top=0.88)
    save_fig(fig, out_dir / f"{CUT_SAMPLES[sample][3][1]}_{nsig}sigma_{r_tag}_panels{'' if zoom is None else f'_zoom{zoom:g}'}.png", save_pdf)
    plt.close(fig)


# C4: OHCal fraction of the C2 jets inside and outside the window, per pT class
C4_STEMS = {"all": "C4_jetx", "lead": "C4_leadx"}
C4_REBIN = 2                                               # x bins merged (0.025 -> 0.05)
C4_REBIN_SPARSE = 4                                        # (-> 0.1) when the inside or outside part has fewer jets than
C4_SPARSE_N = 2000                                         # this
C4_X_LO, C4_X_HI = 0.05, 0.95                              # the x regions of the CSV (as the C3 table)
C_IN, C_OUT = "#e41a1c", "#377eb8"


def cut_x_classes(inputs, r_tag, fit, nsig, sample="all"):
    """Per CUT_PT_CLASSES class of h2TimeCorrOHCalFrac_<r>_<sample> (0-60%): (lo, hi, x+2 counts inside, x+2 counts
    outside the window mu +- nsig sigma). Inside as in C1 / C2: t bin centre in the window, t flow outside. None if the
    hists are missing."""
    key = (r_tag, sample)
    if key not in inputs.get("txpt", {}):
        return None
    lay = inputs["layout"]["txpt"][key]
    te = np.asarray(lay["t_edges"])
    tc = 0.5 * (te[1:] + te[:-1])
    lo_t, hi_t = fit["mu"] - nsig * fit["sigma"], fit["mu"] + nsig * fit["sigma"]
    inside = np.r_[False, (tc >= lo_t) & (tc <= hi_t), False]
    rows = []
    for lo, hi in CUT_PT_CLASSES:
        if (lo, hi) not in lay["classes"]:
            continue
        h = inputs["txpt"][key][lay["classes"].index((lo, hi))]            # (x + 2, t + 2)
        if h.sum() <= 0:                                                 # empty classes are skipped, as in C2
            continue
        n_in = h[:, inside].sum(axis=1)
        rows.append((lo, hi, n_in, h.sum(axis=1) - n_in))
    return rows, (lo_t, hi_t), np.asarray(lay["x_edges"])


def plot_cut_x_panels(inputs, r_tag, fit, runs, lumi, out_dir, nsig=3, sample="all", logy=False, save_pdf=False):
    """C4: the OHCal fraction x of the C2 jets (every jet, or the leading jet of every selected event; 0-60%) inside
    (red) and outside (blue dashed) the C1 / C2 window, one C2 pT class per panel in the C2 panel layout, each part as
    a unit-area shape (1/N dN/dx over the x axis; jets with x outside it count in N only) with statistical errors.
    x bins of 0.05, or 0.1 when either part has fewer than C4_SPARSE_N jets. The last slot holds the selection text
    and the legend. logy: log y axis (file suffix _logy). Also checks the counts against C2 and writes the CSV."""
    got = cut_x_classes(inputs, r_tag, fit, nsig, sample)
    if got is None:
        return
    rows, (lo_t, hi_t), xe = got
    hep.style.use("ATLAS")
    fig, axs = plt.subplots(2, 4, figsize=(22, 10.5), sharex=True)
    csv_rows = []
    for k, ax in enumerate(axs.flat):
        if k >= len(rows):
            ax.axis("off")
            continue
        lo, hi, n_in, n_out = rows[k]
        tot_in, tot_out = n_in.sum(), n_out.sum()
        kb = C4_REBIN if min(tot_in, tot_out) >= C4_SPARSE_N else C4_REBIN_SPARSE
        xr = xe[::kb]
        xc = 0.5 * (xr[1:] + xr[:-1])
        vis = []
        for n, tot, col, ls in ((n_in, tot_in, C_IN, "-"), (n_out, tot_out, C_OUT, "--")):
            if tot <= 0:
                continue
            nb = rebin(n[1:-1], kb)
            d, e = nb / tot / np.diff(xr), np.sqrt(nb) / tot / np.diff(xr)
            gap_steps(ax, d, xr, color=col, linewidth=2.0, linestyle=ls)
            ok = nb > 0
            ax.errorbar(xc[ok], d[ok], yerr=e[ok], fmt="none", ecolor=col, elinewidth=1.0, capsize=0)
            vis.append(d[ok] + e[ok] if not logy else d[ok])
        ax.set_xlim(xe[0], xe[-1])
        if logy:
            ax.set_yscale("log")
            ax.set_ylim(*log_ylim(np.concatenate(vis), 0.62))
        else:
            ax.set_ylim(0, 1.55 * max(v.max() for v in vis))
        tot = tot_in + tot_out
        ax.text(0.04, 0.96, rf"${lo} \leq p_{{T}} < {hi}$ GeV" + "\n" +
                f"inside: $N$ = {fmt_n(tot_in)}\noutside: $N$ = {fmt_n(tot_out)} ({tot_out / tot:.3f})\nbins of {xr[1] - xr[0]:g}",
                transform=ax.transAxes, ha="left", va="top", fontsize=13, linespacing=1.3)
        if k % 4 == 0:
            ax.set_ylabel(r"$\frac{1}{N}\frac{dN}{dx}$")
        if k >= len(rows) - 4:                                           # bottom of each column
            ax.set_xlabel(r"Jet OHCal energy fraction $x$", fontsize=16)
            ax.xaxis.set_tick_params(labelbottom=True)
        xcf = 0.5 * (xe[1:] + xe[:-1])
        for part, n, ntot in (("inside", n_in, tot_in), ("outside", n_out, tot_out)):
            nd = n[1:-1]
            csv_rows.append({"radius": r_tag, "sample": sample, "pt_lo": lo, "pt_hi": hi, "part": part,
                             "n": f"{ntot:.0f}", "n_x_outside_axis": f"{n[0] + n[-1]:.0f}",
                             "mean_x": f"{(nd * xcf).sum() / nd.sum():.4f}" if nd.sum() else "",
                             f"frac_x_below_{C4_X_LO:g}": f"{nd[xe[1:] <= C4_X_LO + 1e-9].sum() / ntot:.4f}" if ntot else "",
                             f"frac_x_above_{C4_X_HI:g}": f"{nd[xe[:-1] >= C4_X_HI - 1e-9].sum() / ntot:.4f}" if ntot else ""})
    header(axs[0, -1], runs, r_tag, lumi)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.09, top=0.95, wspace=0.22, hspace=0.12)
    stem = C4_STEMS[sample]
    if len(rows) < axs.size:                                             # selection text and legend in the empty slot
        tax = axs.flat[len(rows)]
        fit_text_box(fig, tax, [
            rf"$\bf{{{CUT_SAMPLES[sample][1]}}}$", r"$\bf{0-60\%}$"] + sel_lines(r_tag, 0, "all")[1:3] + [
            "Window: dijet leading-jet fit",
            rf"$\mu \pm {nsig}\sigma$ = [{lo_t:+.2f}," + " " + f"{hi_t:+.2f}] ns",
            "Each curve: unit area",
            "(outside) = fraction beyond the window"], top=0.98, bottom=0.3)
        tax.legend(handles=[plt.Line2D([], [], color=C_IN, linewidth=2.0, label=rf"$|t_{{\mathrm{{corr}}}} - \mu| \leq {nsig}\sigma$ (inside)"),
                            plt.Line2D([], [], color=C_OUT, linewidth=2.0, linestyle="--", label=rf"$|t_{{\mathrm{{corr}}}} - \mu| > {nsig}\sigma$ (outside)")],
                   loc="lower left", fontsize=15, frameon=False)
    save_fig(fig, out_dir / f"{stem}_{nsig}sigma_{r_tag}_panels{'_logy' if logy else ''}.png", save_pdf)
    plt.close(fig)
    if logy:
        return
    write_csv(csv_rows, out_dir / f"{stem}_{nsig}sigma_{r_tag}.csv")
    # cross-check: N and the fraction outside per class against C2 (the t vs pT hists; jets with x NaN are in neither)
    c2 = cut_tdist_classes(inputs, r_tag, fit, nsig, PROJ_ZOOM, sample)
    c2 = {(lo, hi): (tot, f) for lo, hi, tot, f, *_ in c2[0]} if c2 else {}
    print(f"  C4 {r_tag} {sample}: N / outside (C2 N / outside): " + ", ".join(
        f"{lo}-{hi} GeV {n_in.sum() + n_out.sum():.0f} / {n_out.sum() / (n_in.sum() + n_out.sum()):.3f}"
        + (f" ({c2[(lo, hi)][0]:.0f} / {c2[(lo, hi)][1]:.3f})" if (lo, hi) in c2 else "")
        for lo, hi, n_in, n_out in rows))


# C5: the C4 data with the OHCal fraction templates (tasks/jet-ohcal-frac-templates.md): fake jets from minimum-bias
# HIJING (Jet-JES mode 3), real jets from PYTHIA8 p+p reco jets matched to truth (Jet-JES p+p, wiki-weighted Jet12-40)
# ---------------------------------------------------------------------------------------------------------------------

C5_STEMS = {"all": "C5_jetx", "lead": "C5_leadx"}
C_FAKE, C_REAL = "#ff7f00", "#4daf4a"
MB_CENTS = ((0, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 60))   # Jet-JES 10% classes, summed to 0-60% as the data
MB_FILE = Path("/sphenix/user/anarde/sEPD-Study/jetAna_JES/11-24-26-Run-31-HIJING-MB/merged/output/MB.root")
PP_LIST = Path("/sphenix/user/anarde/sEPD-Study/jetAna_JES/11-23-26-Run-28-MC-xfrac/test.list")
PP_GEN_LIST = Path("/sphenix/user/anarde/sEPD-Study/f4a_bkgsub_mc/11-23-26-pythia/test.list")


def load_templates(mb_file, pp_list, pp_gen_list, radii):
    """The OHCal fraction templates per (radius, sample all / lead): "fake" = MB HIJING h2OHCalFracPt_<r>_iternf_<s>_incl,
    0-60%; "real" = PYTHIA8 p+p h2OHCalFracPt_<r>_iternf_<s>_matched_cent_0_100, summed over the pT-hat samples with the
    wiki weights sigma_wiki / NEvents_job (as the p+p JES plots). Each as (values, variances, x edges, pT edges), values
    and variances (x + 2, pT + 2) with flow. Also returns the p+p samples."""
    from plot_jet_jes_overlay import parse_sample_list, load_weights, XSEC_WIKI_RUN28

    def read(rf, name):
        h = rf[name]
        return (h.values(flow=True).astype(np.float64), h.variances(flow=True).astype(np.float64),
                np.asarray(h.axis(0).edges()), np.asarray(h.axis(1).edges()))

    out = {}
    with uproot.open(mb_file) as rf:
        for r in radii:
            for s in C5_STEMS:
                parts = [read(rf, f"h2OHCalFracPt_{r}_iternf_{s}_incl_cent_{lo}_{hi}") for lo, hi in MB_CENTS]
                out[(r, s)] = {"fake": (sum(p[0] for p in parts), sum(p[1] for p in parts), parts[0][2], parts[0][3])}
    samples = parse_sample_list(pp_list)
    weights = load_weights(parse_sample_list(pp_gen_list), samples, "wiki", XSEC_WIKI_RUN28, {})
    for smp, path in samples.items():
        w = weights[smp]
        with uproot.open(path) as rf:
            for r in radii:
                for s in C5_STEMS:
                    v, var, xe, pe = read(rf, f"h2OHCalFracPt_{r}_iternf_{s}_matched_cent_0_100")
                    prev = out[(r, s)].get("real")
                    out[(r, s)]["real"] = (v * w, var * w * w, xe, pe) if prev is None else (prev[0] + v * w, prev[1] + var * w * w, xe, pe)
    return out, list(samples)


def template_class(t, lo, hi):
    """x counts and variances (x + 2, with flow) of template t in the raw pT class [lo, hi) (its 1 GeV pT bins)."""
    v, var, _, pe = t
    sel = np.r_[False, (pe[:-1] >= lo - 1e-9) & (pe[1:] <= hi + 1e-9), False]
    return v[:, sel].sum(axis=1), var[:, sel].sum(axis=1)


def class_templates(tpl, lo, hi, data):
    """The fake / real templates of the raw pT class [lo, hi): {name: (counts, variances)} (x + 2, with flow), their
    effective entries over the x axis (0 if empty) and the x bins merged: C4_REBIN, or C4_REBIN_SPARSE when any of the
    data counts (list, x + 2) or nonzero templates has fewer than C4_SPARSE_N (effective) jets."""
    t = {name: template_class(tpl[name], lo, hi) for name in ("fake", "real")}
    neff = {name: (n[1:-1].sum() ** 2 / v[1:-1].sum() if v[1:-1].sum() > 0 else 0.0) for name, (n, v) in t.items()}
    n_min = min([n[1:-1].sum() for n in data] + [x for x in neff.values() if x > 0])
    return t, neff, C4_REBIN if n_min >= C4_SPARSE_N else C4_REBIN_SPARSE


def shape(n, nv, kb):
    """Unit-area shape over the x axis (flow left out) of counts n with variances nv, kb bins merged: per-bin fractions
    and their variances (the normalization taken as exact). None if empty."""
    nb, vb = rebin(n[1:-1], kb), rebin(nv[1:-1], kb)
    tot = nb.sum()
    return None if tot <= 0 else (nb / tot, vb / tot ** 2)


def plot_cut_x_templates(inputs, templates, pp_samples, r_tag, fit, runs, lumi, out_dir, nsig=3, sample="all", logy=False,
                         save_pdf=False):
    """C5: the C4 panels (data x inside / outside the window per raw pT class, 0-60%) with the fake-jet template (MB HIJING
    reco jets, 0-60%) and the real-jet template (PYTHIA8 p+p reco jets matched to truth), all unit-area shapes over the x
    axis (jets with x outside it left out). A template is drawn whenever it has jets in the class, however few. Binning
    as C4, 0.1 when any of the four has fewer than C4_SPARSE_N (effective) jets. Returns the CSV rows (logy False)."""
    got = cut_x_classes(inputs, r_tag, fit, nsig, sample)
    tpl = templates.get((r_tag, sample)) if templates else None
    if got is None or tpl is None:
        return []
    rows, (lo_t, hi_t), xe = got
    if not np.allclose(tpl["fake"][2], xe) or not np.allclose(tpl["real"][2], xe):
        sys.exit(f"C5: the template x axis differs from the data one ({r_tag} {sample})")
    hep.style.use("ATLAS")
    fig, axs = plt.subplots(2, 4, figsize=(22, 10.5), sharex=True)
    csv_rows, y_ranges = [], []
    for k, ax in enumerate(axs.flat):
        if k >= len(rows):
            ax.axis("off")
            continue
        lo, hi, n_in, n_out = rows[k]
        t, neff, kb = class_templates(tpl, lo, hi, [n_in, n_out])
        (Fn, Fv), (Rn, Rv) = t["fake"], t["real"]
        xr = xe[::kb]
        xc = 0.5 * (xr[1:] + xr[:-1])
        w = np.diff(xr)
        parts = {"in": shape(n_in, n_in, kb), "out": shape(n_out, n_out, kb), "fake": shape(Fn, Fv, kb), "real": shape(Rn, Rv, kb)}
        vis = []
        for key, col, ls, lw in (("fake", C_FAKE, "-", 2.6), ("real", C_REAL, "-", 2.6), ("in", C_IN, "-", 1.8), ("out", C_OUT, "--", 1.8)):
            p = parts[key]
            if p is None:
                continue
            d, e = p[0] / w, np.sqrt(p[1]) / w
            gap_steps(ax, d, xr, color=col, linewidth=lw, linestyle=ls, alpha=0.85 if key in ("fake", "real") else 1.0)
            ok = p[0] > 0
            ax.errorbar(xc[ok], d[ok], yerr=e[ok], fmt="none", ecolor=col, elinewidth=1.0, capsize=0)
            vis.append(d[ok] + e[ok] if not logy else d[ok])
        ax.set_xlim(xe[0], xe[-1])
        if logy:
            ax.set_yscale("log")
        txt = [rf"${lo} \leq p_{{T}} < {hi}$ GeV",
               f"data in / out: {fmt_n(n_in.sum())} / {fmt_n(n_out.sum())}",
               f"MB HIJING: {fmt_n(neff['fake'])}" if neff["fake"] > 0 else "MB HIJING: no jets",
               f"p+p: $N_{{\\mathrm{{eff}}}}$ = {fmt_n(neff['real'])}" if neff["real"] > 0 else "p+p: no jets"]
        t = ax.text(0.04, 0.96, "\n".join(txt), transform=ax.transAxes, ha="left", va="top", fontsize=11.5, linespacing=1.3)
        y_ranges.append((ax, np.concatenate(vis), t))                     # set once the layout is final
        if k % 4 == 0:
            ax.set_ylabel(r"$\frac{1}{N}\frac{dN}{dx}$")
        if k >= len(rows) - 4:
            ax.set_xlabel(r"Jet OHCal energy fraction $x$", fontsize=16)
            ax.xaxis.set_tick_params(labelbottom=True)
        if logy:
            continue
        row = {"radius": r_tag, "sample": sample, "pt_lo": lo, "pt_hi": hi, "x_bin": f"{xr[1] - xr[0]:g}",
               "n_in": f"{n_in[1:-1].sum():.0f}", "n_out": f"{n_out[1:-1].sum():.0f}",
               "neff_fake": f"{neff['fake']:.0f}", "neff_real": f"{neff['real']:.0f}"}
        for key in ("in", "out", "fake", "real"):
            p = parts[key]
            row[f"mean_x_{key}"] = f"{(p[0] * xc).sum():.4f}" if p is not None else ""
        csv_rows.append(row)
    header(axs[0, -1], runs, r_tag, lumi)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.09, top=0.95, wspace=0.22, hspace=0.12)
    for ax, vals, t in y_ranges:                                         # highest point just below the panel text
        frac = axes_bottom(fig, ax, t) - 0.03
        ax.set_ylim(*log_ylim(vals, frac)) if logy else ax.set_ylim(0, vals.max() / frac)
    if len(rows) < axs.size:
        tax = axs.flat[len(rows)]
        fit_text_box(fig, tax, [
            rf"$\bf{{{CUT_SAMPLES[sample][1]}}}$", r"$\bf{0-60\%}$"] + sel_lines(r_tag, 0, "all")[1:3] + [
            rf"Window: dijet leading-jet fit $\mu \pm {nsig}\sigma$",
            "Fake: MB HIJING reco jets, 0-60%",
            rf"Real: PYTHIA8 p+p reco jets matched to truth ({pp_samples[0]}-{pp_samples[-1][3:]}, weighted by $\sigma$ / $N_{{\mathrm{{events}}}}$)",
            "Each curve: unit area"], top=0.98, bottom=0.42)
        tax.legend(handles=[plt.Line2D([], [], color=C_IN, linewidth=1.8, label="data inside"),
                            plt.Line2D([], [], color=C_OUT, linewidth=1.8, linestyle="--", label="data outside"),
                            plt.Line2D([], [], color=C_FAKE, linewidth=2.6, label="fake (MB HIJING)"),
                            plt.Line2D([], [], color=C_REAL, linewidth=2.6, label="real (PYTHIA8 p+p)")],
                   loc="lower left", fontsize=13, frameon=False)
    save_fig(fig, out_dir / f"{C5_STEMS[sample]}_{nsig}sigma_{r_tag}_panels{'_logy' if logy else ''}.png", save_pdf)
    plt.close(fig)
    if not logy:
        print(f"  C5 {r_tag} {sample}: <x> in / out / fake / real: " + ", ".join(
            f"{r['pt_lo']}-{r['pt_hi']} GeV {r['mean_x_in']} / {r['mean_x_out']} / {r['mean_x_fake'] or '-'} / {r['mean_x_real'] or '-'}"
            for r in csv_rows))
    return csv_rows


# C6: two-template fit of the data inside the window (tasks/jet-ohcal-frac-templates.md, Step 4): per raw pT class the
# inside x counts as N_fake * fake + N_real * real, with the C5 templates as unit-area shapes
# ---------------------------------------------------------------------------------------------------------------------

C6_STEMS = {"all": "C6_jetx", "lead": "C6_leadx"}
C6_MIN_NEFF = 50                                           # a class is fitted only if both templates have this many (effective)
                                                           # jets (50: R = 0.2 20-30 GeV has 53 MB HIJING jets)
C6_F_GRID = np.linspace(0, 1, 2001)                        # the f scan (bounded)
C6_F_FREE = np.linspace(-2, 3, 5001)                       # the unbounded scan (CSV only: how far the best f is from [0, 1])
C6_NCOL = 3                                                # panels per row
C6_SCAN_REBINS = (2, 3, 4, 5, 6, 10)                       # x bins merged (0.05 ... 0.25) for the bin-width scan in the CSV
C6_N_ITER = 30                                             # iterations of the normalization at fixed f
C_FIT = "black"


def fit_two_templates(d, F, vF, R, vR):
    """chi2 fit of the data counts d (variance d) as N * (f * F + (1 - f) * R), F and R unit-area templates with
    variances vF, vR, i.e. N_fake * F + N_real * R with N_fake = f N, N_real = (1 - f) N. f is scanned on C6_F_GRID; at
    each f the normalization N is fitted by iterating the weighted least-squares solution with the bin variances
    d + N^2 (f^2 vF + (1 - f)^2 vR) (bins where that is 0 are left out). ndf = bins - 2 (f, N). The f error is the
    Delta chi2 = 1 range of the profiled scan (one-sided at a bound). Returns f, its lower and upper errors, N, chi2,
    ndf, the unbounded scan's f and chi2, and both scans (scan_f / scan_chi2 on C6_F_GRID, free_f / free_chi2 on
    C6_F_FREE) for the chi2 scan plot."""
    def scan(fs):
        fs = fs[:, None]
        S = fs * F + (1 - fs) * R
        vS = fs ** 2 * vF + (1 - fs) ** 2 * vR
        N = np.full((len(fs), 1), d.sum())
        with np.errstate(invalid="ignore", divide="ignore"):
            for _ in range(C6_N_ITER):
                v = d + N ** 2 * vS
                iv = np.where(v > 0, 1 / v, 0)
                N = ((d * S * iv).sum(axis=1) / (S * S * iv).sum(axis=1))[:, None]
            v = d + N ** 2 * vS
            c = np.where(v > 0, (d - N * S) ** 2 / v, 0).sum(axis=1)
        return c, N[:, 0]

    used = (d + vF + vR) > 0
    c, N = scan(C6_F_GRID)
    i = int(np.argmin(c))
    f = C6_F_GRID[i]
    band = C6_F_GRID[c <= c[i] + 1]
    cf, _ = scan(C6_F_FREE)
    j = int(np.argmin(cf))
    return {"f": f, "err_lo": f - band.min(), "err_hi": band.max() - f, "n": N[i], "chi2": c[i],
            "ndf": int(used.sum()) - 2, "f_free": C6_F_FREE[j], "chi2_free": cf[j],
            "scan_f": C6_F_GRID, "scan_chi2": c, "free_f": C6_F_FREE, "free_chi2": cf}


def plot_cut_x_fit(inputs, templates, pp_samples, r_tag, fit, runs, lumi, out_dir, nsig=3, sample="all", logy=False,
                   save_pdf=False):
    """C6: the counts of the data inside the window (0-60%) fitted per raw pT class as N_fake * fake + N_real * real
    (fit_two_templates; unit-area C5 templates, f = N_fake / (N_fake + N_real) in [0, 1]) when both templates have at
    least C6_MIN_NEFF effective jets. One panel per fitted class, C6_NCOL per row, the selection text and legend in the
    slots after the last. Top: the inside data (jets per bin, points), N_fake * fake and N_real * real stacked, their sum
    (line); bottom: data / fit, errors from the data and the templates. Binning as C5 without the outside jets (in the
    sparse classes f moves by up to about 0.3 with the bin width: tasks/jet-ohcal-frac-templates.md). The f error shown
    is the Delta chi2 = 1 one, scaled by sqrt(chi2 / ndf) when that is above 1. Returns the CSV rows of every class,
    fitted or not (logy False)."""
    got = cut_x_classes(inputs, r_tag, fit, nsig, sample)
    tpl = templates.get((r_tag, sample)) if templates else None
    if got is None or tpl is None:
        return []
    rows, _, xe = got
    classes, csv_rows = [], []
    for lo, hi, n_in, _ in rows:
        t, neff, kb = class_templates(tpl, lo, hi, [n_in])
        xr = xe[::kb]
        d = rebin(n_in[1:-1], kb)
        F, R = shape(*t["fake"], kb), shape(*t["real"], kb)
        ok_fit = d.sum() > 0 and F is not None and R is not None and min(neff.values()) >= C6_MIN_NEFF
        res = fit_two_templates(d, F[0], F[1], R[0], R[1]) if ok_fit else None
        if res is not None:
            classes.append((lo, hi, xr, d, F, R, neff, res))
        row = {"radius": r_tag, "sample": sample, "pt_lo": lo, "pt_hi": hi, "x_bin": f"{xr[1] - xr[0]:g}",
               "n_in": f"{d.sum():.0f}", "neff_fake": f"{neff['fake']:.0f}", "neff_real": f"{neff['real']:.0f}",
               "fitted": int(res is not None)}
        for key in ("f", "err_lo", "err_hi", "chi2", "ndf", "f_free", "chi2_free"):
            row[key] = "" if res is None else (f"{res[key]:.4f}" if key != "ndf" else str(res[key]))
        row["n_fit"] = "" if res is None else f"{res['n']:.0f}"
        row["n_fake"] = "" if res is None else f"{res['f'] * res['n']:.0f}"
        row["n_real"] = "" if res is None else f"{(1 - res['f']) * res['n']:.0f}"
        for kb_s in C6_SCAN_REBINS:                                      # the same fit at other x bin widths
            r_s = None
            if res is not None:
                F_s, R_s = shape(*t["fake"], kb_s), shape(*t["real"], kb_s)
                r_s = fit_two_templates(rebin(n_in[1:-1], kb_s), F_s[0], F_s[1], R_s[0], R_s[1])
            row[f"f_xbin_{(xe[1] - xe[0]) * kb_s:g}"] = "" if r_s is None else f"{r_s['f']:.4f}"
        csv_rows.append(row)
    if not classes:
        return csv_rows
    if not logy:
        plot_cut_x_chi2scan(classes, r_tag, runs, lumi, out_dir, nsig, sample, save_pdf)
    n = len(classes)
    nrow = -(-(n + 1) // C6_NCOL)                                        # room for the legend after the last panel
    hep.style.use("ATLAS")
    fig = plt.figure(figsize=(5.5 * C6_NCOL + 0.5, 6.5 * nrow))
    outer = fig.add_gridspec(nrow, 1, hspace=0.16, left=0.08, right=0.98, bottom=0.14 / nrow, top=1 - 0.1 / nrow)
    inner = [outer[i].subgridspec(2, C6_NCOL, height_ratios=(3, 1), hspace=0.05, wspace=0.25) for i in range(nrow)]
    y_ranges, axs = [], []
    for k, (lo, hi, xr, d, F, R, neff, res) in enumerate(classes):
        g = inner[k // C6_NCOL]
        ax = fig.add_subplot(g[0, k % C6_NCOL])
        axr = fig.add_subplot(g[1, k % C6_NCOL], sharex=ax)
        axs.append(ax)
        xc = 0.5 * (xr[1:] + xr[:-1])
        f, N = res["f"], res["n"]
        fake, real = f * N * F[0], (1 - f) * N * R[0]
        m = fake + real
        vm = N ** 2 * (f ** 2 * F[1] + (1 - f) ** 2 * R[1])
        ax.stairs(fake, xr, fill=True, color=C_FAKE, alpha=0.55, linewidth=0)
        ax.stairs(m, xr, baseline=fake, fill=True, color=C_REAL, alpha=0.55, linewidth=0)
        gap_steps(ax, m, xr, color=C_FIT, linewidth=1.8)
        okd = d > 0
        e = np.sqrt(d)
        ax.errorbar(xc[okd], d[okd], yerr=e[okd], fmt="o", color=C_IN, markersize=4, capsize=0, linewidth=1.2, zorder=5)
        vis = [m[m > 0], d[okd] + e[okd] if not logy else d[okd]]
        with np.errstate(invalid="ignore", divide="ignore"):
            r_ = d / m
            er = np.sqrt(d + vm) / m
        okr = okd & (m > 0)
        axr.errorbar(xc[okr], r_[okr], yerr=er[okr], fmt="o", color=C_IN, markersize=4, capsize=0, linewidth=1.2)
        axr.axhline(1, color="gray", linestyle="--")
        axr.set_ylim(0, 2.2)
        ax.set_xlim(xe[0], xe[-1])
        ax.xaxis.set_tick_params(labelbottom=False)
        if logy:
            ax.set_yscale("log")
        sc = np.sqrt(max(res["chi2"] / res["ndf"], 1)) if res["ndf"] > 0 else 1
        txt = [rf"${lo} \leq p_{{T}} < {hi}$ GeV (bins of {xr[1] - xr[0]:g})",
               f"data inside: {fmt_n(d.sum())}",
               f"MB HIJING / p+p $N_{{\\mathrm{{eff}}}}$: {fmt_n(neff['fake'])} / {fmt_n(neff['real'])}",
               rf"$f_{{\mathrm{{fake}}}}$ = {f:.3f}$^{{+{sc * res['err_hi']:.3f}}}_{{-{sc * res['err_lo']:.3f}}}$"
               + rf", $N_{{\mathrm{{fake}}}}$ = {fmt_n(f * N)}",
               rf"$\chi^2$/ndf = {res['chi2']:.0f} / {res['ndf']}"]
        tt = ax.text(0.04, 0.96, "\n".join(txt), transform=ax.transAxes, ha="left", va="top", fontsize=12.5, linespacing=1.3)
        y_ranges.append((ax, np.concatenate(vis), tt))
        if k % C6_NCOL == 0:
            ax.set_ylabel("Jets per bin")
            axr.set_ylabel("data / fit", fontsize=14)
        if k + C6_NCOL >= n:                                             # nothing below it: x label
            axr.set_xlabel(r"Jet OHCal energy fraction $x$", fontsize=16)
    header(axs[min(C6_NCOL, n) - 1], runs, r_tag, lumi)
    for ax, vals, tt in y_ranges:                                        # highest point just below the panel text
        frac = axes_bottom(fig, ax, tt) - 0.03
        ax.set_ylim(*log_ylim(vals, frac)) if logy else ax.set_ylim(0, vals.max() / frac)
    slot = inner[n // C6_NCOL][:, n % C6_NCOL:].subgridspec(1, 2, width_ratios=(1.9, 1), wspace=0.02)  # the rest of the last row
    tax, lax = fig.add_subplot(slot[0]), fig.add_subplot(slot[1])          # text (full height) | legend
    lax.axis("off")
    fit_text_box(fig, tax, [
        rf"$\bf{{{CUT_SAMPLES[sample][1]},\ 0-60\%}}$"] + sel_lines(r_tag, 0, "all")[1:3] + [
        rf"Data: inside the window $\mu \pm {nsig}\sigma$",
        r"Fit: $N_{\mathrm{fake}}\,$fake + $N_{\mathrm{real}}\,$real",
        "    (unit-area templates)",
        r"$f = N_{\mathrm{fake}} / (N_{\mathrm{fake}} + N_{\mathrm{real}}) \in [0, 1]$",
        r"$\chi^2$: data and template errors",
        r"Error: $\Delta\chi^2$ = 1, $\times \sqrt{\chi^2/\mathrm{ndf}}$ if > 1",
        rf"Fitted: both templates $N_{{\mathrm{{eff}}}} \geq {C6_MIN_NEFF}$",
        "Fake: MB HIJING reco jets, 0-60%",
        rf"Real: PYTHIA8 p+p matched ({pp_samples[0]}-{pp_samples[-1][3:]})"],
        fs_max=40, top=1.0, bottom=0.02)
    lax.legend(handles=[plt.Line2D([], [], color=C_IN, marker="o", markersize=12, linestyle="none", label="data inside"),
                        plt.Line2D([], [], color=C_FIT, linewidth=2.5, label="fit"),
                        Patch(color=C_FAKE, alpha=0.55, label="fake\n(MB HIJING)"),
                        Patch(color=C_REAL, alpha=0.55, label="real\n(PYTHIA8 p+p)")],
               loc="center left", bbox_to_anchor=(-0.08, 0.5), fontsize=23, frameon=False, handlelength=1.3,
               handletextpad=0.5, labelspacing=0.9)
    save_fig(fig, out_dir / f"{C6_STEMS[sample]}_{nsig}sigma_{r_tag}_panels{'_logy' if logy else ''}.png", save_pdf)
    plt.close(fig)
    if not logy:
        print(f"  C6 {r_tag} {sample}: f (chi2/ndf; unbounded f): " + ", ".join(
            f"{r['pt_lo']}-{r['pt_hi']} GeV " + (f"{float(r['f']):.3f} ({float(r['chi2']):.0f}/{r['ndf']}; {float(r['f_free']):.2f})" if r["fitted"] else "-")
            for r in csv_rows))
    return csv_rows


C6_SCAN_STEMS = {"all": "C6_jetx_chi2scan", "lead": "C6_leadx_chi2scan"}
C6_SCAN_RANGE = (-0.5, 2.5)                                # f range of the full scan panels
C6_ZOOM_MIN, C6_ZOOM_MAX = 0.01, 0.5                       # smallest / largest half width of the zoom around the best f


def plot_cut_x_chi2scan(classes, r_tag, runs, lumi, out_dir, nsig=3, sample="all", save_pdf=False):
    """The chi2 scans behind the C6 fits, one panel per fitted class in the C6 layout. Top: chi2 (minimized over N at
    each f) vs f, log y: solid on [0, 1] (the range of the fit), dashed outside it (the unbounded scan), the best f in
    [0, 1] (orange) and without the limit (grey) marked. Bottom: chi2 - chi2_min near the best f, with Delta chi2 = 1
    (the error before scaling) and Delta chi2 = chi2 / ndf (the scaled error shown on C6)."""
    n = len(classes)
    nrow = -(-(n + 1) // C6_NCOL)
    hep.style.use("ATLAS")
    fig = plt.figure(figsize=(5.5 * C6_NCOL + 0.5, 6.5 * nrow))
    outer = fig.add_gridspec(nrow, 1, hspace=0.2, left=0.08, right=0.98, bottom=0.14 / nrow, top=1 - 0.1 / nrow)
    inner = [outer[i].subgridspec(2, C6_NCOL, height_ratios=(1.4, 1), hspace=0.3, wspace=0.28) for i in range(nrow)]
    axs = []
    for k, (lo, hi, xr, d, F, R, neff, res) in enumerate(classes):
        g = inner[k // C6_NCOL]
        ax, axz = fig.add_subplot(g[0, k % C6_NCOL]), fig.add_subplot(g[1, k % C6_NCOL])
        axs.append(ax)
        f, c0, ndf = res["f"], res["chi2"], res["ndf"]
        ff, cf = res["free_f"], res["free_chi2"]
        win = (ff >= C6_SCAN_RANGE[0]) & (ff <= C6_SCAN_RANGE[1])
        inside = (ff >= 0) & (ff <= 1)
        ax.axvspan(C6_SCAN_RANGE[0], 0, color="0.92", zorder=0)
        ax.axvspan(1, C6_SCAN_RANGE[1], color="0.92", zorder=0)
        ax.plot(ff[win & (ff <= 0)], cf[win & (ff <= 0)], "--", color="0.35", linewidth=1.6)
        ax.plot(ff[win & (ff >= 1)], cf[win & (ff >= 1)], "--", color="0.35", linewidth=1.6)
        ax.plot(res["scan_f"], res["scan_chi2"], "-", color="black", linewidth=2.2)
        ax.axvline(f, color=C_FAKE, linewidth=2.2)
        if abs(res["f_free"] - f) > 1e-3:
            ax.axvline(res["f_free"], color="0.45", linestyle=":", linewidth=2.0)
        ax.set_yscale("log")
        vals = cf[win & np.isfinite(cf) & (cf > 0)]
        ax.set_ylim(vals.min() / 1.5, vals.max() * 30)
        ax.set_xlim(*C6_SCAN_RANGE)
        ax.set_xlabel(r"$f$", fontsize=16, labelpad=0)
        sc = np.sqrt(max(c0 / ndf, 1)) if ndf > 0 else 1
        ax.text(0.04, 0.96, "\n".join([
            rf"${lo} \leq p_{{T}} < {hi}$ GeV",
            rf"best $f$ in [0, 1]: {f:.3f}, $\chi^2$/ndf = {c0:.0f} / {ndf}",
            rf"without the limit: $f$ = {res['f_free']:.2f}, $\chi^2$ = {res['chi2_free']:.0f}"]),
            transform=ax.transAxes, ha="left", va="top", fontsize=12.5, linespacing=1.3,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
        # zoom: chi2 - chi2_min around the best f
        hw = min(max(2.5 * sc * max(res["err_lo"], res["err_hi"]), C6_ZOOM_MIN), C6_ZOOM_MAX)
        zl, zh = f - hw, f + hw
        zf = (ff >= zl) & (ff <= zh)
        zs = (res["scan_f"] >= zl) & (res["scan_f"] <= zh)
        axz.plot(ff[zf & ~inside], cf[zf & ~inside] - c0, ".", color="0.35", markersize=2.5)
        axz.plot(res["scan_f"][zs], res["scan_chi2"][zs] - c0, "-", color="black", linewidth=2.2)
        top = 2.5 * max(1.0, c0 / ndf)
        axz.axhline(1, color="tab:blue", linestyle="--", linewidth=1.6)
        if c0 / ndf > 1:
            axz.axhline(c0 / ndf, color="tab:red", linestyle="--", linewidth=1.6)
            axz.axvspan(f - sc * res["err_lo"], f + sc * res["err_hi"], color="tab:red", alpha=0.12, linewidth=0)
        axz.axvspan(f - res["err_lo"], f + res["err_hi"], color="tab:blue", alpha=0.25, linewidth=0)
        axz.axvline(f, color=C_FAKE, linewidth=2.2)
        zv = np.r_[res["scan_chi2"][zs] - c0, cf[zf] - c0]
        axz.set_ylim(max(min(zv.min(), 0) * 1.1, -top), top)
        axz.set_xlim(zl, zh)
        axz.set_xlabel(r"$f$ (zoom)", fontsize=16, labelpad=0)
        if k % C6_NCOL == 0:
            ax.set_ylabel(r"$\chi^2$ (best $N$ at each $f$)", fontsize=16)
            axz.set_ylabel(r"$\chi^2 - \chi^2_{\min}$", fontsize=16)
    header(axs[min(C6_NCOL, n) - 1], runs, r_tag, lumi)
    slot = inner[n // C6_NCOL][:, n % C6_NCOL:].subgridspec(1, 2, width_ratios=(1.9, 1), wspace=0.02)
    tax, lax = fig.add_subplot(slot[0]), fig.add_subplot(slot[1])
    lax.axis("off")
    fit_text_box(fig, tax, [
        rf"$\bf{{{CUT_SAMPLES[sample][1]},\ 0-60\%}}$",
        rf"Data inside the window $\mu \pm {nsig}\sigma$",
        r"Model: $N\,[f\,$fake + $(1 - f)\,$real$]$",
        r"At each $f$: $N$ fitted, $\chi^2$ computed",
        r"Fit result: the $f$ in [0, 1] with the lowest $\chi^2$",
        r"Error: where $\chi^2$ rises by 1,",
        r"    widened by $\sqrt{\chi^2/\mathrm{ndf}}$ (rise by $\chi^2$/ndf)",
        "Grey: outside [0, 1], not allowed in the fit"],
        fs_max=40, top=1.0, bottom=0.02)
    lax.legend(handles=[plt.Line2D([], [], color="black", linewidth=2.2, label=r"$\chi^2$, $f$ in [0, 1]"),
                        plt.Line2D([], [], color="0.35", linestyle="--", linewidth=1.6, label=r"$\chi^2$, $f$ outside"),
                        plt.Line2D([], [], color=C_FAKE, linewidth=2.2, label=r"best $f$"),
                        plt.Line2D([], [], color="0.45", linestyle=":", linewidth=2.0, label="best $f$,\nno limit"),
                        Patch(color="tab:blue", alpha=0.25, label=r"$\Delta\chi^2 = 1$"),
                        Patch(color="tab:red", alpha=0.12, label=r"$\Delta\chi^2 = \chi^2$/ndf")],
               loc="center left", bbox_to_anchor=(-0.08, 0.5), fontsize=21, frameon=False, handlelength=1.3,
               handletextpad=0.5, labelspacing=0.8)
    save_fig(fig, out_dir / f"{C6_SCAN_STEMS[sample]}_{nsig}sigma_{r_tag}_panels.png", save_pdf)
    plt.close(fig)


# R1 / R2: timing profiles of the two run groups of X2_runs2 (before and from --run-split on)
# ---------------------------------------------------------------------------------------------------------------------

RG_DIFF_ERR_RANGE = 0.3                                    # [ns] late - early points with larger errors do not set the lower panel range


def pt_profile(hf, xe, te, edges):
    """Profile <t> per pT bin of a (pT + 2, t + 2) hist with flow, its 1 GeV pT bins merged to edges (every edge must be
    an edge of xe; the flow is left out, as in T4)."""
    h = hf[1:-1, 1:-1]
    i0, i1 = np.searchsorted(xe, [edges[0] - 1e-9, edges[-1] - 1e-9])
    idx = np.searchsorted(xe, np.asarray(edges[:-1]) - 1e-9) - i0
    h = np.add.reduceat(h[i0:i1], idx, axis=0)
    tc = 0.5 * (te[1:] + te[:-1])
    n = h.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (h * tc).sum(axis=1) / n
        rms = np.sqrt(np.maximum((h * tc ** 2).sum(axis=1) / n - mean ** 2, 0))
    edges = np.asarray(edges, dtype=float)
    return {"xe": edges, "xc": 0.5 * (edges[1:] + edges[:-1]), "n": n, "mean": mean, "rms": rms, "err": rms / np.sqrt(n),
            "ok": n >= PROFILE_MIN_N}


RG_RANGE_ERR = 0.5                                         # [ns] points with larger errors do not set the top panel range
RG_FS = {"title": 22, "legend": 17, "text": 16, "label": 22, "rlabel": 18, "header": 16}
RG_CORNERS = ("upper left", "upper right", "lower left", "lower right")


def draw_runs2_column(ax, axr, P, glabels, ref=None, dx=0.0):
    """Top: the profiles of all runs (grey open squares) and of the two run groups (light: early, dark: late; offset by
    -dx / +dx); ref(ax) draws the reference (the fit or 0). Bottom: late - early, errors in quadrature. Returns the
    points that set the top panel range (x, y - err, y + err; err < RG_RANGE_ERR) and the late - early weighted mean,
    its error, chi2 against 0 and the number of points."""
    cols = group_colors(2)
    A = P["all"]
    ok = A["ok"]
    ax.errorbar(A["xc"][ok], A["mean"][ok], yerr=A["err"][ok], fmt="s", mfc="none", color="0.45", markersize=7,
                capsize=0, linewidth=1.4, zorder=3, label=rf"All runs: $N$ = {fmt_n(A['n'].sum())}")
    pts, soft = [], []
    for g in (0, 1):
        Q = P[g]
        k = Q["ok"]
        ax.errorbar(Q["xc"][k] + (2 * g - 1) * dx, Q["mean"][k], yerr=Q["err"][k], fmt="o", color=cols[g], markersize=6,
                    capsize=0, linewidth=1.5, zorder=4, label=rf"Runs {glabels[g]}: $N$ = {fmt_n(Q['n'].sum())}")
    for Q in (A, P[0], P[1]):
        k = Q["ok"] & (Q["err"] < RG_RANGE_ERR)
        pts.append(np.c_[Q["xc"][k], Q["mean"][k] - Q["err"][k], Q["mean"][k] + Q["err"][k]])
        k = Q["ok"]
        soft.append(np.c_[Q["xc"][k], Q["mean"][k] - Q["err"][k], Q["mean"][k] + Q["err"][k]])
    if ref is not None:
        ref(ax)
    both = P[0]["ok"] & P[1]["ok"]
    d = P[1]["mean"] - P[0]["mean"]
    e = np.sqrt(P[0]["err"] ** 2 + P[1]["err"] ** 2)
    x = P[0]["xc"]
    axr.errorbar(x[both], d[both], yerr=e[both], fmt="o", color=cols[1], markersize=5, capsize=0, linewidth=1.4)
    axr.axhline(0, color="gray", linestyle="--")
    well = both & (e < RG_DIFF_ERR_RANGE)
    dmax = np.max(np.abs(d[well]) + e[well]) if well.any() else 0.2
    lim = np.ceil(1.15 * max(dmax, 0.2) * 10) / 10
    axr.set_ylim(-lim, lim)
    pts = (np.vstack(pts), np.vstack(soft))                            # (range-setting points, every drawn point)
    if not both.any():
        return pts, (np.nan, np.nan, np.nan, 0)
    w = 1 / e[both] ** 2
    wm = (d[both] * w).sum() / w.sum()
    return pts, (wm, 1 / np.sqrt(w.sum()), ((d[both] / e[both]) ** 2).sum(), int(both.sum()))


def ylim_for_boxes(fig, ax, pts, boxes, pad=0.05, gap=0.02):
    """y range of ax that holds pts (x, ylo, yhi) with pad (fraction of their span) above and below, raised (boxes at the
    top) or lowered (boxes at the bottom) until no point under a box reaches into it; the boxes sit at fixed axes
    positions."""
    lo0, hi0 = pts[:, 1].min(), pts[:, 2].max()
    span = max(hi0 - lo0, 0.1)
    lo, hi = lo0 - pad * span, hi0 + pad * span
    rend = fig.canvas.get_renderer()
    xf = ax.transAxes.inverted().transform(ax.transData.transform(np.c_[pts[:, 0], np.zeros(len(pts))]))[:, 0]
    bbs = [b.get_window_extent(rend).transformed(ax.transAxes.inverted()) for b in boxes]
    for _ in range(30):
        for bb in bbs:
            under = (xf >= bb.x0 - 0.01) & (xf <= bb.x1 + 0.01)
            if not under.any():
                continue
            if bb.y0 > 0.5:                                              # top box: points below it
                f = bb.y0 - gap
                hi = max(hi, lo + (pts[under, 2].max() - lo) / f)
            else:                                                        # bottom box: points above it
                f = bb.y1 + gap
                lo = min(lo, (pts[under, 1].min() - f * hi) / (1 - f))
    return lo, hi


def place_box(fig, ax, pts, make):
    """make(loc) draws a box (legend or text) in the corner loc of ax and returns it. pts: (range-setting points, every
    drawn point), each (x, ylo, yhi). Kept: the corner whose box covers the fewest drawn points (error bars included)
    once the y range is set, then the one needing the smallest y range. Sets the y range and returns the box."""
    hard, soft = pts
    rend = fig.canvas.get_renderer()
    best = None
    for loc in RG_CORNERS:
        box = make(loc)
        lo, hi = ylim_for_boxes(fig, ax, hard, [box])
        ax.set_ylim(lo, hi)
        bb = box.get_window_extent(rend).transformed(ax.transData.inverted())
        cover = int(((soft[:, 0] >= bb.x0) & (soft[:, 0] <= bb.x1) & (soft[:, 2] >= bb.y0) & (soft[:, 1] <= bb.y1)
                     & (soft[:, 2] >= lo) & (soft[:, 1] <= hi)).sum())
        score = (cover, hi - lo)
        if best is None or score < best[0]:
            best = (score, loc, lo, hi)
        box.remove()
    box = make(best[1])
    ax.set_ylim(best[2], best[3])
    return box


def corner_text(ax, lines, fs):
    """A make(loc) for place_box: lines as a text block in the corner loc."""
    def make(loc):
        top, left = loc.startswith("upper"), loc.endswith("left")
        return ax.text(0.03 if left else 0.97, 0.96 if top else 0.04, "\n".join(lines), transform=ax.transAxes,
                       ha="left" if left else "right", va="top" if top else "bottom", fontsize=fs, linespacing=1.3,
                       zorder=6, bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=2))
    return make


def corner_legend(ax, fs, title=None):
    def make(loc):
        return ax.legend(loc=loc, fontsize=fs, frameon=True, framealpha=0.85, facecolor="white", edgecolor="none",
                         title=title, title_fontsize=fs - 1, alignment="left")
    return make


def finish_runs2(fig, axes, pts, sel_lines_, runs, r_tag, lumi):
    """Legend in the first panel and the selection text in the last (one box with the legend if there is one panel),
    each in the corner that needs the least y range; larger header."""
    fig.canvas.draw()
    if len(axes) == 1:
        place_box(fig, axes[0][0], pts[0], corner_legend(axes[0][0], RG_FS["legend"], title="\n".join(sel_lines_)))
    else:
        place_box(fig, axes[0][0], pts[0], corner_legend(axes[0][0], RG_FS["legend"]))
        place_box(fig, axes[-1][0], pts[-1], corner_text(axes[-1][0], sel_lines_, RG_FS["text"]))
    header(axes[-1][0], runs, r_tag, lumi)
    axes[-1][0].texts[-1].set_fontsize(RG_FS["header"])


def runs2_figure(ncol):
    fig = plt.figure(figsize=(11.5 * ncol, 10))
    gs = fig.add_gridspec(2, ncol, height_ratios=(3, 1), hspace=0.05, wspace=0.2)
    axes = [(fig.add_subplot(gs[0, c]), fig.add_subplot(gs[1, c])) for c in range(ncol)]
    for ax, axr in axes:
        ax.tick_params(labelbottom=False)
        for a in (ax, axr):
            a.tick_params(labelsize=18)
    fig.subplots_adjust(left=0.08 if ncol > 1 else 0.13, right=0.98, bottom=0.1, top=0.93)
    return fig, axes


def set_runs2_labels(ax, axr, title, ylab, xlab):
    ax.set_title(title, loc="left", fontsize=RG_FS["title"], pad=8)
    ax.set_ylabel(ylab, fontsize=RG_FS["label"])
    axr.set_xlabel(xlab, fontsize=RG_FS["label"])
    axr.set_ylabel("Late − early [ns]", fontsize=RG_FS["rlabel"])


def plot_r1(inputs, r_tag, cut, x_rebin, fit, glabels, runs, lumi, out_dir, sel="dijet", save_pdf=False):
    """R1: the T1 profile <t - t0> vs x of the two run groups of X2_runs2 and of all runs (sel, 0-60%, all pT_lead), with
    the dijet T1 quartic f(x) (all runs, the correction; also for sel incl); right, the same for the corrected
    t - t0 - f(x), with 0. Lower panels: late - early."""
    grp = inputs.get("grp", {})
    if ((r_tag, sel), 0) not in grp.get("tx", {}):
        print(f"Warning: no per-run-group timing sums in the inputs, skipping R1")
        return
    hep.style.use("ATLAS")
    keys = ["tx"] + (["tx_corr"] if ((r_tag, sel), 0) in grp.get("tx_corr", {}) else [])
    fig, axes = runs2_figure(len(keys))
    sel_txt = [rf"$\bf{{{SEL_LABEL[sel]},\ 0\text{{–}}60\%}}$".replace(r"\text{–}", "-")] + sel_lines(r_tag, cut, sel)
    xs = np.linspace(fit["x_lo"], fit["x_hi"], 300)
    all_pts = []
    for (ax, axr), key in zip(axes, keys):
        P = {"all": time_profile(inputs, r_tag, sel, x_rebin, key=key)}
        for g in (0, 1):
            P[g] = time_profile(inputs, r_tag, sel, x_rebin, key=key, arr=grp[key][((r_tag, sel), g)])
        if key == "tx":
            title = r"$\bf{Uncorrected}$: $t - t_{0}$"
            ref = lambda a: a.plot(xs, np.polyval(fit["c"], xs), "-", color="#e41a1c", linewidth=2.2, zorder=2,
                                   label="Dijet quartic fit $f(x)$, all runs")
            ylab = r"$\langle t - t_{0}^{\mathrm{MBD}} \rangle$ [ns]"
        else:
            title = r"$\bf{Corrected}$: $t - t_{0} - f(x)$"
            ref = lambda a: a.axhline(0, color="#e41a1c", linewidth=2, zorder=2, label="0")
            ylab = r"$\langle t - t_{0}^{\mathrm{MBD}} - f(x) \rangle$ [ns]"
        pts, (wm, ewm, chi2, npt) = draw_runs2_column(ax, axr, P, glabels, ref=ref, dx=0.006)
        if key == "tx":                                                  # the fit curve is part of the range too
            curve = np.c_[xs, np.polyval(fit["c"], xs), np.polyval(fit["c"], xs)]
            pts = (np.vstack([pts[0], curve]), np.vstack([pts[1], curve]))
        all_pts.append(pts)
        xc_ok = P["all"]["xc"][P["all"]["ok"]]                           # the filled x bins, with a half-bin margin
        hw = 0.5 * (P["all"]["xe"][1] - P["all"]["xe"][0])
        ax.set_xlim(min(xc_ok.min(), fit["x_lo"]) - 2 * hw, max(xc_ok.max(), fit["x_hi"]) + 2 * hw)
        axr.set_xlim(*ax.get_xlim())
        set_runs2_labels(ax, axr, title, ylab, X_LABEL)
        print(f"  R1 {r_tag} {sel} {key}: late - early weighted mean {wm:+.3f} +- {ewm:.3f} ns, chi2/n vs 0 = {chi2:.1f}/{npt}; "
              + ", ".join(f"x={x:.3f}: {d:+.3f}" for x, d, k in zip(P[0]["xc"], P[1]["mean"] - P[0]["mean"], P[0]["ok"] & P[1]["ok"]) if k))
    finish_runs2(fig, axes, all_pts, sel_txt, runs, r_tag, lumi)
    save_fig(fig, out_dir / f"R1_time_vs_x_{r_tag}_{sel}_runs2.png", save_pdf)
    plt.close(fig)


# R2 samples: (uncorrected kind or None, corrected kind, tag, bold title, pT axis noun, file stem)
R2_SAMPLES = {"lead": (None, "lead", "lead", "Leading jet, every selected event", "Leading jet", "R2_leadpt"),
              "all": ("jet_unc", "jet", "all", "Every jet, every selected event", "Jet", "R2_jetpt")}


def plot_r2(inputs, r_tag, cut, glabels, runs, lumi, out_dir, sample="all", x_max=TPT_MAX, suffix="", save_pdf=False):
    """R2: the T4 / T5 profile <t> vs raw pT of the two run groups of X2_runs2 and of all runs, 0-60%. sample lead: the
    leading jet of every selected event (corrected only); all: every jet of every selected event, left uncorrected
    t - t0 (h2JetTimePt; skipped in productions without it), right corrected t - t0 - f(x). pT bins: PT_PLOT_EDGES up
    to x_max. Lower panels: late - early. The top panel range is set by the points with errors below RG_RANGE_ERR."""
    unc_kind, corr_kind, tag, head, noun, stem = R2_SAMPLES[sample]
    grp = inputs.get("grp", {}).get("tpt", {})
    cols = [(k, t) for k, t in ((unc_kind, r"$\bf{Uncorrected}$: $t - t_{0}$"),
                               (corr_kind, r"$\bf{Corrected}$: $t - t_{0} - f(x)$"))
            if k is not None and ((k, r_tag, tag), 0) in grp]
    if not cols:
        print(f"Warning: no {sample} time vs pT hists per run group, skipping R2")
        return
    if unc_kind is not None and cols[0][0] != unc_kind:
        print(f"Warning: no {TPT_PREFIX[unc_kind]}_{r_tag}_{tag} in every run (productions after 11-17-26), "
              "R2 without the uncorrected panel")
    hep.style.use("ATLAS")
    fig, axes = runs2_figure(len(cols))
    all_pts = []
    for (ax, axr), (kind, title) in zip(axes, cols):
        key = (kind, r_tag, tag)
        unc = kind.endswith("_unc")
        xe, te = inputs["layout"]["tpt_edges"][key]
        edges = [xe[0]] + [e for e in PT_PLOT_EDGES if xe[0] + 1e-9 < e <= min(x_max, xe[-1])]
        P = {"all": pt_profile(inputs["tpt"][key].sum(axis=0), xe, te, edges)}
        for g in (0, 1):
            P[g] = pt_profile(grp[(key, g)].sum(axis=0), xe, te, edges)
        ref = None if unc else (lambda a: a.axhline(0, color="#e41a1c", linewidth=2, zorder=2, label="0"))
        pts, (wm, ewm, chi2, npt) = draw_runs2_column(ax, axr, P, glabels, ref=ref, dx=0.15 if x_max <= 60 else 0.3)
        all_pts.append(pts)
        for a in (ax, axr):
            a.set_xlim(xe[0], x_max)
        set_runs2_labels(ax, axr, title, r"$\langle t - t_{0}^{\mathrm{MBD}} \rangle$ [ns]" if unc
                         else r"$\langle t - t_{0}^{\mathrm{MBD}} - f(x) \rangle$ [ns]", noun + r" raw $p_{T}$ [GeV]")
        print(f"  R2 {r_tag} {sample} {kind}{suffix}: late - early weighted mean {wm:+.4f} +- {ewm:.4f} ns, chi2/n vs 0 = {chi2:.1f}/{npt}")
    common = sel_lines(r_tag, cut, "dijet")
    lines = [rf"$\bf{{{head.replace(' ', chr(92) + ' ')},\ 0-60\%}}$"] + common[1:] + [
        rf"Profile over $\pm${te[-1]:g} ns ($N \geq {PROFILE_MIN_N}$ per bin)"]
    finish_runs2(fig, axes, all_pts, lines, runs, r_tag, lumi)
    save_fig(fig, out_dir / f"{stem}_{r_tag}_{tag}_runs2{suffix}.png", save_pdf)
    plt.close(fig)


# P2: OHCal fraction
# ---------------------------------------------------------------------------------------------------------------------

class XGrid:
    """x distributions of the leading jet per (selection, run, centrality class, pT_lead bin), rebinned in x and with the
    pT_lead bins from merge_above merged."""

    def __init__(self, inputs, r_tag, x_rebin, merge_above):
        self.r_tag = r_tag
        le = inputs["layout"]["lead_edges"][r_tag]
        xe = inputs["layout"]["x_edges"]
        self.xe = xe[::x_rebin]
        self.xc = 0.5 * (self.xe[1:] + self.xe[:-1])
        # merged pT_lead bins: index lists into the original bins
        self.lead_bins, self.lead_idx = [], []
        cur = []
        for i in range(len(le) - 1):
            if le[i] >= merge_above:
                cur.append(i)
            else:
                self.lead_bins.append((le[i], le[i + 1]))
                self.lead_idx.append([i])
        if cur:
            self.lead_bins.append((le[cur[0]], le[cur[-1] + 1]))
            self.lead_idx.append(cur)
        self.cut = le[0]
        self.classes = inputs["layout"]["cent_classes"]                 # centrality classes of the grid
        self.g = {sel: rebin(inputs["grids"][(r_tag, sel)].astype(np.float64), x_rebin) for sel in SELS}   # (run, cent, lead, x)

    def get(self, sel, runs_mask=None, cents=None, leads=None):
        """Summed x counts over the runs in runs_mask, the grid classes in cents and the merged pT_lead bins in leads."""
        g = self.g[sel] if runs_mask is None else self.g[sel][runs_mask]
        g = g.sum(axis=0)                                                   # (cent, lead, x)
        ci = range(len(self.classes)) if cents is None else cents
        li = [i for k in (range(len(self.lead_bins)) if leads is None else leads) for i in self.lead_idx[k]]
        return g[np.ix_(list(ci), li)].sum(axis=(0, 1))


def cent_idx(c, classes):
    """Indices of the grid classes inside the class c; they must cover it exactly (a 10% class cannot be taken from a
    20% grid)."""
    idx = [i for i, (lo, hi) in enumerate(classes) if lo >= c[0] and hi <= c[1]]
    covered = sum(classes[i][1] - classes[i][0] for i in idx)
    if covered != c[1] - c[0]:
        raise ValueError(f"centrality class {c[0]}-{c[1]}% is not a union of the grid classes {classes}")
    return idx


X1_COLORS = ("#000000", "#e41a1c", "#377eb8")             # 0-20, 20-40, 40-60 %: black, red, blue


def fmt_mean(m, e):
    """<x> with 3 decimals; errors below 0.0005 are shown as < 0.001."""
    return f"{m:.3f} ± {e:.3f}" if e >= 0.0005 else f"{m:.3f} ± <0.001"


def fmt_n(n):
    """Counts: every digit below 1000, otherwise 3 significant figures with k, M or B (5578 -> 5.58 k,
    2873552053 -> 2.87 B)."""
    n = float(n)
    if round(n) < 1000:
        return f"{n:.0f}"
    n = float(f"{n:.3g}")                                               # round first, so 999.6 k becomes 1.00 M
    for div, unit in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if n >= div:
            v = n / div
            return f"{v:.{max(0, 2 - int(np.floor(np.log10(v))))}f} {unit}"


def axes_bottom(fig, ax, artist):
    """Bottom edge of a drawn text or legend, in the axes coordinates of ax."""
    bb = artist.get_window_extent(fig.canvas.get_renderer())
    return ax.transAxes.inverted().transform((bb.x0, bb.y0))[1]


def draw_cent_panel(fig, ax, axr, X, sel, title_lines, leads=None, common=None, text_fs=15, legend_fs=14):
    """One centrality panel (X1, X4): the three 20% classes of sel in the merged pT_lead bins leads (all if None) as
    unit-area shapes, ratio of each class to 0-60% of the same pT_lead bins. Inside the panel, top right: title_lines
    (first line bold), the legend below it and the event and jet cuts common below that (each placed under the measured
    bottom of the one above)."""
    rd, red = density(X.get(sel, leads=leads), X.xe)
    ymax = 0
    dens = []
    for k, c in enumerate(CLASSES20):
        n = X.get(sel, cents=cent_idx(c, X.classes), leads=leads)
        d, ed = density(n, X.xe)
        N, m, em, _ = moments(n, X.xc)
        ymax = max(ymax, np.nanmax(d))
        dens.append(d)
        gap_steps(ax, d, X.xe, color=X1_COLORS[k], linewidth=2.5,
                  label=rf"{cent_label(c)}: $\langle x\rangle$ = {fmt_mean(m, em)}, $N$ = {fmt_n(N)}")
        r_, e_ = ratio(d, ed, rd, red)
        ok = np.isfinite(r_) & (n > 0)
        axr.errorbar(X.xc[ok], r_[ok], yerr=e_[ok], fmt="o", color=X1_COLORS[k], markersize=4, linewidth=1.2)
    ax.set_ylim(0, ymax * 1.12)
    t = ax.text(0.97, 0.96, "\n".join([rf"$\bf{{{title_lines[0]}}}$"] + list(title_lines[1:])), transform=ax.transAxes,
                ha="right", va="top", fontsize=text_fs, linespacing=1.3)
    leg = ax.legend(loc="upper right", bbox_to_anchor=(0.985, axes_bottom(fig, ax, t) - 0.01), fontsize=legend_fs,
                    frameon=False)
    boxes = [t, leg]
    if common:
        boxes.append(ax.text(0.97, axes_bottom(fig, ax, leg) - 0.02, "\n".join(common), transform=ax.transAxes, ha="right",
                             va="top", fontsize=legend_fs, linespacing=1.3, color="0.25"))
    fit_ylim(fig, ax, X, dens, boxes)
    ax.set_xlim(X.xe[0], X.xe[-1])
    ax.tick_params(labelbottom=False)
    axr.axhline(1, color="gray", linestyle="--")
    axr.set_ylim(0, 2)
    axr.set_xlim(X.xe[0], X.xe[-1])
    axr.set_xlabel(X_LABEL)
    axr.set_ylabel("Class / 0–60%", fontsize=15)
    ax.set_ylabel(r"$\frac{1}{N}\frac{dN}{dx}$")


def plot_x1(X, runs, lumi, out_dir, save_pdf=False):
    """1 x 2: inclusive (left) and dijet (right), the three 20% classes, all pT_lead; ratio to 0-60% of the selection.
    The selection and cuts are written inside the panels."""
    hep.style.use("ATLAS")
    fig = plt.figure(figsize=(17, 9.5))
    gs = fig.add_gridspec(2, 2, height_ratios=(3, 1), hspace=0.05, wspace=0.18)
    sel_text, common = x_sel_text(X)
    for col, sel in enumerate(("incl", "dijet")):
        ax, axr = fig.add_subplot(gs[0, col]), fig.add_subplot(gs[1, col])
        draw_cent_panel(fig, ax, axr, X, sel, sel_text[sel], common=common if col == 1 else None)
        if col == 1:
            ax.set_ylabel("")
            header(ax, runs, X.r_tag, lumi)
    fig.subplots_adjust(left=0.07, right=0.965, bottom=0.09, top=0.95)
    save_fig(fig, out_dir / f"X1_cent20_{X.r_tag}.png", save_pdf)
    plt.close(fig)


def plot_x4(X, runs, lumi, out_dir, sel="incl", save_pdf=False):
    """One figure per merged pT_lead bin: the X1 panel of sel (the three 20% classes, ratio to 0-60%) for the leading
    jets in that bin."""
    hep.style.use("ATLAS")
    sel_text, common = x_sel_text(X)
    for j, (lo, hi) in enumerate(X.lead_bins):
        fig = plt.figure(figsize=(10, 9.5))
        gs = fig.add_gridspec(2, 1, height_ratios=(3, 1), hspace=0.05)
        ax, axr = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        lines = [sel_text[sel][0], rf"Leading jet raw $p_{{T}}$: {lo:g}–{hi:g} GeV"] + sel_text[sel][2:]
        draw_cent_panel(fig, ax, axr, X, sel, lines, leads=[j], common=common, text_fs=14, legend_fs=13)
        header(ax, runs, X.r_tag, lumi)
        fig.subplots_adjust(left=0.13, right=0.96, bottom=0.09, top=0.95)
        save_fig(fig, out_dir / f"X4_cent20_{X.r_tag}_{sel}_ptlead{edge_tag(lo)}_{edge_tag(hi)}.png", save_pdf)
        plt.close(fig)


def fit_ylim(fig, ax, X, dens, boxes):
    """Raise the y range until no curve reaches into a text block or the legend (they sit at fixed axes positions)."""
    top = ax.get_ylim()[1]
    dmax = np.nanmax(np.vstack(dens), axis=0)
    for b in boxes:
        bb = b.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transAxes.inverted())
        x0, x1 = (X.xe[0] + f * (X.xe[-1] - X.xe[0]) for f in (bb.x0, bb.x1))
        under = (X.xe[1:] > x0) & (X.xe[:-1] < x1)
        if under.any() and np.isfinite(dmax[under]).any():
            top = max(top, np.nanmax(dmax[under]) / max(bb.y0 - 0.02, 0.05))
    ax.set_ylim(0, top)


def x_sel_text(X):
    """Selection lines of the inclusive and dijet panels, and the event and jet cuts (X1, X2)."""
    r_info = RADII[X.r_tag]
    sel_text = {
        "incl": ["Inclusive", rf"Leading jet raw $p_{{T}} \geq {X.cut:g}$ GeV", "No dijet requirement"],
        "dijet": ["Dijet", rf"$\Delta\phi > 7\pi/8$", rf"Raw $p_{{T,\mathrm{{sub}}}} \geq {X.cut:g}$ GeV"],
    }
    common = [r"$|z| < 10$ cm & MB", "Good Calo-Cent, " + JET_LABEL,
              rf"Jets: $|\eta| < {r_info['eta_max']:g}$, Energy > 0", rf"raw $p_{{T}} \geq {JET_PT_MIN}$ GeV"]
    return sel_text, common


def group_colors(n):
    """Sequential colours for n run groups, light (early runs) to dark (late runs)."""
    return [plt.get_cmap("viridis")(v) for v in np.linspace(0.85, 0.0, n)]


def draw_group_panel(fig, ax, axr, X, sel, gi, glabels, title_lines, cents=None, left_lines=None, legend_fs=11.5,
                     text_fs=15, leads=None):
    """One run-group panel (X2, X3): the run groups of sel in the classes cents (light: early, dark: late) and all runs
    (grey dashed) as unit-area shapes in the merged pT_lead bins leads (all if None), ratio of each group to all runs. title_lines top right (first line bold), the
    legend under them, left_lines (grey) top left."""
    groups = [g for g in range(len(glabels)) if glabels[g]]
    cols = group_colors(len(groups))
    ref = X.get(sel, cents=cents, leads=leads)
    rd, red = density(ref, X.xe)
    N, m, em, _ = moments(ref, X.xc)
    gap_steps(ax, rd, X.xe, color="0.5", linewidth=1.5, linestyle="--",
              label=rf"All runs: $\langle x\rangle$ = {fmt_mean(m, em)}, $N$ = {fmt_n(N)}")
    dens = [rd]
    for k, g in enumerate(groups):
        n = X.get(sel, runs_mask=(gi == g), cents=cents, leads=leads)
        d, ed = density(n, X.xe)
        N, m, em, _ = moments(n, X.xc)
        dens.append(d)
        gap_steps(ax, d, X.xe, color=cols[k], linewidth=2,
                  label=rf"{glabels[g]}: $\langle x\rangle$ = {fmt_mean(m, em)}, $N$ = {fmt_n(N)}")
        r_, e_ = ratio(d, ed, rd, red)
        ok = np.isfinite(r_) & (n > 0)
        axr.errorbar(X.xc[ok] + (k - (len(groups) - 1) / 2) * 0.003, r_[ok], yerr=e_[ok], fmt="o", color=cols[k],
                     markersize=3.5, linewidth=1)
    ax.set_ylim(0, np.nanmax(np.vstack(dens)) * 1.12)
    t = ax.text(0.97, 0.96, "\n".join([rf"$\bf{{{title_lines[0]}}}$"] + list(title_lines[1:])),
                transform=ax.transAxes, ha="right", va="top", fontsize=text_fs, linespacing=1.3)
    leg = ax.legend(loc="upper right", bbox_to_anchor=(0.985, axes_bottom(fig, ax, t) - 0.005), fontsize=legend_fs,
                    frameon=False, labelspacing=0.25, handlelength=1.6)
    boxes = [t, leg]
    if left_lines:
        boxes.append(ax.text(0.03, 0.96, "\n".join(left_lines), transform=ax.transAxes, ha="left", va="top",
                             fontsize=text_fs - 1, linespacing=1.3, color="0.25"))
    fit_ylim(fig, ax, X, dens, boxes)
    ax.set_xlim(X.xe[0], X.xe[-1])
    ax.tick_params(labelbottom=False)
    axr.axhline(1, color="gray", linestyle="--")
    axr.set_ylim(0.5, 1.5)
    axr.set_xlim(X.xe[0], X.xe[-1])
    axr.set_xlabel(X_LABEL)
    axr.set_ylabel("Group / all runs", fontsize=15)


def plot_x2(X, gi, glabels, runs, lumi, out_dir, name="X2_runs", save_pdf=False):
    """1 x 2: inclusive (left) and dijet (right), 0-60%, all pT_lead, one curve per run group (light: early, dark: late);
    ratio to all runs of the selection."""
    hep.style.use("ATLAS")
    fig = plt.figure(figsize=(17, 9.5))
    gs = fig.add_gridspec(2, 2, height_ratios=(3, 1), hspace=0.05, wspace=0.18)
    sel_text, common = x_sel_text(X)
    for col, sel in enumerate(("incl", "dijet")):
        ax, axr = fig.add_subplot(gs[0, col]), fig.add_subplot(gs[1, col])
        # event and jet cuts top left of the dijet panel, beside the selection
        draw_group_panel(fig, ax, axr, X, sel, gi, glabels, sel_text[sel] + ["0–60%"],
                         left_lines=common if col == 1 else None)
        if col == 0:
            ax.set_ylabel(r"$\frac{1}{N}\frac{dN}{dx}$")
        else:
            header(ax, runs, X.r_tag, lumi)
    fig.subplots_adjust(left=0.07, right=0.965, bottom=0.09, top=0.95)
    save_fig(fig, out_dir / f"{name}_{X.r_tag}.png", save_pdf)
    plt.close(fig)


def plot_x5(X, gi, glabels, runs, lumi, out_dir, sel="incl", name="X5_runs2", save_pdf=False):
    """One figure per merged pT_lead bin: the X2 panel of sel (0-60%, one curve per run group, ratio to all runs) for
    the leading jets in that bin."""
    hep.style.use("ATLAS")
    sel_text, common = x_sel_text(X)
    for j, (lo, hi) in enumerate(X.lead_bins):
        fig = plt.figure(figsize=(10, 9.5))
        gs = fig.add_gridspec(2, 1, height_ratios=(3, 1), hspace=0.05)
        ax, axr = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        lines = [sel_text[sel][0], rf"Leading jet raw $p_{{T}}$: {lo:g}–{hi:g} GeV"] + sel_text[sel][2:] + ["0–60%"]
        draw_group_panel(fig, ax, axr, X, sel, gi, glabels, lines, left_lines=common, legend_fs=12, text_fs=14,
                         leads=[j])
        ax.set_ylabel(r"$\frac{1}{N}\frac{dN}{dx}$")
        header(ax, runs, X.r_tag, lumi)
        fig.subplots_adjust(left=0.13, right=0.96, bottom=0.09, top=0.95)
        save_fig(fig, out_dir / f"{name}_{X.r_tag}_{sel}_ptlead{edge_tag(lo)}_{edge_tag(hi)}.png", save_pdf)
        plt.close(fig)


def plot_x3(X, sel, gi, glabels, runs, lumi, out_dir, name="X3_runs", save_pdf=False):
    """1 x 3: one selection, one panel per 20% class, all pT_lead, one curve per run group (as X2); ratio to all runs of
    the class."""
    hep.style.use("ATLAS")
    fig = plt.figure(figsize=(25, 9.5))
    gs = fig.add_gridspec(2, 3, height_ratios=(3, 1), hspace=0.05, wspace=0.16)
    sel_text, common = x_sel_text(X)
    for col, c in enumerate(CLASSES20):
        ax, axr = fig.add_subplot(gs[0, col]), fig.add_subplot(gs[1, col])
        # selection on the first panel, event and jet cuts on the second, the class on each
        left = {0: sel_text[sel][1:], 1: common}.get(col)
        draw_group_panel(fig, ax, axr, X, sel, gi, glabels, [rf"{SEL_LABEL[sel]},\ {c[0]}–{c[1]}\%"],
                         cents=cent_idx(c, X.classes), left_lines=left, legend_fs=11)
        if col == 0:
            ax.set_ylabel(r"$\frac{1}{N}\frac{dN}{dx}$")
        if col == 2:
            header(ax, runs, X.r_tag, lumi)
    fig.subplots_adjust(left=0.05, right=0.975, bottom=0.09, top=0.95)
    save_fig(fig, out_dir / f"{name}_cent20_{X.r_tag}_{sel}.png", save_pdf)
    plt.close(fig)


def x_moment_rows(X, gi, glabels):
    rows = []
    groups = [("all", None)] + [(glabels[g], gi == g) for g in range(len(glabels)) if glabels[g]]
    for sel in SELS:
        for gname, mask in groups:
            for c in dict.fromkeys(tuple(X.classes) + CLASSES20 + ((0, 60),)):   # grid classes, 20%, 0-60%, no repeats
                for j, (lo, hi) in [(-1, (X.lead_bins[0][0], X.lead_bins[-1][1]))] + list(enumerate(X.lead_bins)):
                    n = X.get(sel, runs_mask=mask, cents=cent_idx(c, X.classes), leads=None if j < 0 else [j])
                    N, m, em, rms = moments(n, X.xc)
                    rows.append({"radius": X.r_tag, "selection": sel, "run_group": gname, "cent_lo": c[0], "cent_hi": c[1],
                                 "ptlead_lo": f"{lo:g}", "ptlead_hi": f"{hi:g}", "n": f"{N:.0f}", "mean_x": f"{m:.5f}",
                                 "mean_x_err": f"{em:.5f}", "rms_x": f"{rms:.5f}"})
    return rows


# V1 / V2: calo v2 diagnostics (iter)
# ---------------------------------------------------------------------------------------------------------------------

V2_PT_EDGES = (7, 10, 15, 20, 30, 40, 60, 80, 100, 150, 200, 300)  # [GeV] leading-jet raw pT ranges of the V2 cut fraction
V2_YLIM = (-1, 1.75)                                              # v2 axis of the 2D plots: the text sits above v2 = 1


def v2_cut_mask(edges, v2_max):
    """For the v2 axis with flow (len(edges) + 1 bins): True for bins at |v2| >= v2_max, under/overflow included. The cut
    falls on a bin edge for the 0.01 bins."""
    c = 0.5 * (edges[:-1] + edges[1:])
    return np.concatenate([[True], np.abs(c) >= v2_max, [True]])


def plot_v1(inputs, runs, lumi, out_dir, save_pdf=False):
    """calo_v2_iter vs centrality (every event without flow failure, before the cut) and the cut fraction per 1% bin."""
    L, v2_max = inputs["layout"]["v2"], inputs["layout"]["calo_v2_max"]
    h = inputs["v2"]["cent"]                                            # (cent + 2, v2 + 2)
    ce, ve = L["cent_edges"], L["v2_edges"]
    hep.style.use("ATLAS")
    fig = plt.figure(figsize=(11, 11))
    gs = fig.add_gridspec(2, 1, height_ratios=(2.2, 1), hspace=0.05)
    ax, axr = fig.add_subplot(gs[0]), fig.add_subplot(gs[1], sharex=None)
    z = np.where(h[1:-1, 1:-1] > 0, h[1:-1, 1:-1], np.nan)
    pcm = ax.pcolormesh(ce, ve, z.T, cmap="viridis", norm=LogNorm(vmin=1, vmax=np.nanmax(z)), rasterized=True)
    fig.colorbar(pcm, ax=[ax, axr], pad=0.015, fraction=0.04).set_label("Events")
    n = h[1:-1].sum(axis=1)                                             # per 1% bin, flow in v2 included
    lines = [r"$\bf{Calorimeter\ v_{2},\ before\ the\ cut}$", "Events without flow failure",
             r"$|z| < 10$ cm & MB, Good Calo-Cent", JET_LABELS["iter"]]
    if v2_max is not None:
        m = v2_cut_mask(ve, v2_max)
        nc = h[1:-1][:, m].sum(axis=1)
        for a in (ax,):
            for y in (-v2_max, v2_max):
                a.axhline(y, color="#e41a1c", linestyle="--", linewidth=1.5)
        with np.errstate(invalid="ignore", divide="ignore"):
            fr = nc / n
        ok = nc > 0
        cc = 0.5 * (ce[:-1] + ce[1:])
        axr.errorbar(cc[ok], fr[ok], yerr=np.sqrt(nc[ok]) / n[ok], fmt="o", color="#e41a1c", markersize=4)
        axr.set_yscale("log")
        axr.set_ylabel(rf"$|v_{{2}}| \geq {v2_max:g}$ fraction", fontsize=15)
        lines.append(rf"Cut (dashed): $|v_{{2}}| < {v2_max:g}$")
        per = []
        for lo in range(0, 60, 10):
            sel = (cc >= lo) & (cc < lo + 10)
            per.append(f"{lo}–{lo + 10}%: {nc[sel].sum() / n[sel].sum():.2e}")
        lines.append(r"Fraction cut ($|v_{2}| > 1$, not drawn: " + f"{h[1:-1, 0].sum() + h[1:-1, -1].sum():.0f} events)")
        lines += [", ".join(per[:3]), ", ".join(per[3:])]
    ax.text(0.03, 0.97, "\n".join(lines), transform=ax.transAxes, ha="left", va="top", fontsize=14, linespacing=1.3)
    ax.axhline(1, color="0.6", linewidth=0.8)
    ax.set_ylim(V2_YLIM[0], 2.3)                                        # 8 text lines above v2 = 1
    ax.set_ylabel(r"Calorimeter $v_{2}$")
    ax.tick_params(labelbottom=False)
    for a in (ax, axr):
        a.set_xlim(ce[0], ce[-1])
    axr.set_xlabel("Centrality [%]")
    add_header(ax, runs, None, lumi)
    fig.subplots_adjust(left=0.11, right=0.86, bottom=0.08, top=0.95)
    save_fig(fig, out_dir / "V1_calo_v2_cent.png", save_pdf)
    plt.close(fig)


def plot_v2(inputs, r_tag, runs, lumi, out_dir, save_pdf=False):
    """Per 20% class: calo_v2_iter vs the leading-jet raw pT (before the cut), and the fraction of events at |v2| >= the
    cut vs the leading-jet raw pT (V2_PT_EDGES; above 300 GeV in the last range). Returns the CSV rows."""
    L, v2_max = inputs["layout"]["v2"], inputs["layout"]["calo_v2_max"]
    h = inputs["v2"][r_tag]                                             # (class, pT + 2, v2 + 2)
    pe, ve = L["pt_edges"], L["v2_edges"]
    hep.style.use("ATLAS")
    fig = plt.figure(figsize=(21, 10))
    gs = fig.add_gridspec(2, len(CLASSES20), height_ratios=(2, 1), hspace=0.06, wspace=0.06)
    zmax = np.nanmax(h[:, 1:-1, 1:-1])
    m = v2_cut_mask(ve, v2_max) if v2_max is not None else None
    edges = np.array(V2_PT_EDGES, dtype=float)
    rows, pcm = [], None
    for k, (lo, hi) in enumerate(CLASSES20):
        ax, axr = fig.add_subplot(gs[0, k]), fig.add_subplot(gs[1, k])
        z = h[k, 1:-1, 1:-1]
        z = np.where(z > 0, z, np.nan)
        pcm = ax.pcolormesh(pe, ve, z.T, cmap="viridis", norm=LogNorm(vmin=1, vmax=zmax), rasterized=True)
        hk = h[k].copy()
        hk[-2] += hk[-1]                                                # above 300 GeV into the last pT bin
        lines = [rf"$\bf{{{lo}\text{{–}}{hi}\%}}$".replace(r"\text{–}", "-"),
                 f"Events: {fmt_n(h[k].sum())}, no jet: {fmt_n(h[k, 1].sum())}"]
        if m is not None:
            for y in (-v2_max, v2_max):
                ax.axhline(y, color="#e41a1c", linestyle="--", linewidth=1.5)
            cut_tot = h[k][:, m].sum()
            lines.append(rf"$|v_{{2}}| \geq {v2_max:g}$: {fmt_n(cut_tot)} ({cut_tot / h[k].sum():.1e})")
            ib = np.searchsorted(pe, edges) + 1                         # flow index of the first bin of each range
            fr, ef, cen, wid = [], [], [], []
            for j in range(len(edges) - 1):
                blk = hk[ib[j]:ib[j + 1]]
                nt, nc = blk.sum(), blk[:, m].sum()
                rows.append({"radius": r_tag, "cent_lo": lo, "cent_hi": hi, "pt_lo": edges[j], "pt_hi": edges[j + 1],
                             "n_events": f"{nt:.0f}", "n_cut": f"{nc:.0f}", "frac_cut": f"{nc / nt:.4g}" if nt else ""})
                if nc > 0:                                              # ranges with no event cut are left empty
                    f_ = nc / nt
                    fr.append(f_)
                    ef.append(np.sqrt(max(f_ * (1 - f_), 1 / nt) / nt))
                    cen.append(0.5 * (edges[j] + edges[j + 1]))
                    wid.append(0.5 * (edges[j + 1] - edges[j]))
            axr.errorbar(cen, fr, yerr=ef, xerr=wid, fmt="o", color="#e41a1c", markersize=4)
            axr.set_yscale("log")
            axr.set_ylim(1e-7, 3)
            hi_rows = [r for r in rows if r["cent_lo"] == lo and r["pt_lo"] >= 60 and r["n_events"] != "0"]
            nh, nch = sum(float(r["n_events"]) for r in hi_rows), sum(float(r["n_cut"]) for r in hi_rows)
            lines.append(rf"Lead. $p_{{T}} \geq 60$ GeV: {nch:.0f} / {nh:.0f} cut")
        ax.text(0.04, 0.97, "\n".join(lines), transform=ax.transAxes, ha="left", va="top", fontsize=14, linespacing=1.3)
        ax.axhline(1, color="0.6", linewidth=0.8)
        for a in (ax, axr):
            a.set_xscale("log")
            a.set_xlim(edges[0], edges[-1])
        ax.set_ylim(*V2_YLIM)
        ax.tick_params(labelbottom=False)
        axr.set_xlabel(r"Leading jet raw $p_{T}$ [GeV]")
        if k == 0:
            ax.set_ylabel(r"Calorimeter $v_{2}$")
            axr.set_ylabel(rf"$|v_{{2}}| \geq {v2_max:g}$ fraction" if v2_max is not None else "", fontsize=15)
        else:
            ax.tick_params(labelleft=False)
            axr.tick_params(labelleft=False)
        if k == len(CLASSES20) - 1:
            add_header(ax, runs, RADII[r_tag]["r"], lumi)
    fig.colorbar(pcm, ax=fig.axes, pad=0.01, fraction=0.02).set_label("Events")
    fig.subplots_adjust(left=0.06, right=0.9, bottom=0.09, top=0.94)
    save_fig(fig, out_dir / f"V2_calo_v2_leadpt_{r_tag}.png", save_pdf)
    plt.close(fig)
    return rows


def write_timing_calib(fits, source, path, jet_type):
    """The Jet-Dijet timing correction (one 0-60% row per radius), in the columns of timing_correction_iternf.csv:
    t_corr = t - t0 - f(clamp(x, x_lo, x_hi)), f = sum_i c_i x^i (coefficients lowest power first)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        f.write(f"# t_corr = t - t0 - f(clamp(x, x_lo, x_hi)), f = sum_i c_i x^i; quartic fitted to the dijet leading-jet "
                f"profile <t - t0> vs x (T1 of plot_jet_dijet_timing.py), 0-60%, all pT_lead; {jet_type} jets; input {source}\n")
        f.write("radius,cent_lo,cent_hi,x_lo,x_hi," + ",".join(f"c{i}" for i in range(T1_FIT_DEG + 1)) + "\n")
        for r_tag, fit in sorted(fits.items()):
            c = fit["c"][::-1]                                           # lowest power first
            f.write(f"{r_tag},0,60,{fit['x_lo']:.6g},{fit['x_hi']:.6g}," + ",".join(f"{v:.10g}" for v in c) + "\n")
    print(f"Saved: {path}")


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved: {path}")


# Main
# ---------------------------------------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Leading-jet checks in the clean dijet sample: jet pT tail and OHCal "
                                                 "fraction (Jet-Dijet output with the dijet timing hists).")
    parser.add_argument("-f", "--file", type=Path, default=Path("/sphenix/user/anarde/sEPD-Study/jetDijet/12-07-26/test.list"),
                        help="List of Jet-Dijet merged ROOT files named <run>.root (default: %(default)s)")
    parser.add_argument("-l", "--lumi-list", type=Path, default=Path("/sphenix/user/anarde/sEPD-Study/f4a_bkgsub/12-04-26/test.list"),
                        help="List of Event QA ROOT files named <run>.root with hLuminosity (default: %(default)s)")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("/sphenix/user/anarde/sEPD-Study/plots/Jet-Ana/dijet_timing_iter"),
                        help="Output directory (default: %(default)s)")
    parser.add_argument("--runs", nargs="*", type=int, help="Specific run number(s) to combine (default: all runs in the list)")
    parser.add_argument("--radii", nargs="+", choices=list(RADII), default=list(RADII), help="Jet radii (default: both)")
    parser.add_argument("--x-rebin", type=int, default=2, help="Merge this many OHCal fraction bins (60 bins of 0.025; default: %(default)s)")
    parser.add_argument("--merge-lead-above", type=float, default=30,
                        help="Merge the pT_lead bins from this edge up into one, for the pT_lead bins of X4, X5 and x_moments_<r>.csv (default: %(default)s GeV)")
    parser.add_argument("--run-blocks", nargs="*", type=int, default=list(RUN_BLOCKS),
                        help="First runs of the run groups after the first (default: the b_run blocks %(default)s)")
    parser.add_argument("--run-split", type=int, default=RUN_SPLIT,
                        help="First run of the late group of X2_runs2, X3_runs2 and X5 (default: %(default)s)")
    parser.add_argument("-j", "--jobs", type=int, default=min(8, os.cpu_count() or 1), help="Parallel workers (default: %(default)s)")
    parser.add_argument("--save-pdf", action="store_true", help="Save PDF versions in addition to PNG")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Input cache directory (default: <output-dir>/cache)")
    parser.add_argument("--no-cache", action="store_true", help="Neither read nor write the input cache")
    parser.add_argument("--refresh-cache", action="store_true", help="Reread the ROOT files and overwrite the cache")
    parser.add_argument("--mb-file", type=Path, default=MB_FILE,
                        help="C5 fake-jet template: merged Jet-JES mode 3 output of minimum-bias HIJING (default: %(default)s)")
    parser.add_argument("--pp-list", type=Path, default=PP_LIST,
                        help="C5 real-jet template: merged Jet-JES p+p outputs JetNN.root with the x templates (default: %(default)s)")
    parser.add_argument("--pp-gen-list", type=Path, default=PP_GEN_LIST,
                        help="Merged Fun4All p+p hist files with h_gen_integral, for the sample weights (default: %(default)s)")
    parser.add_argument("--no-templates", action="store_true", help="Skip C5 and C6 (the template comparison and fit)")
    parser.add_argument("--write-calib", type=Path, default=None,
                        help="Write the T1 quartic of every radius as the Jet-Dijet timing correction file, e.g. "
                             "files/calib/timing_dijet_fit_<jet type>.csv (needs both radii; default: not written)")
    args = parser.parse_args()
    if args.write_calib is not None and set(args.radii) != set(RADII):
        sys.exit("--write-calib needs both radii (the macro requires a row for each)")
    tick = StageTimer()
    if 60 % args.x_rebin:
        sys.exit("--x-rebin must divide 60")

    run_files = parse_list_file(args.file)
    if not run_files:
        sys.exit(f"Error: No ROOT files found in {args.file}")
    tasks = [(r, run_files[r]) for r in (sorted(args.runs) if args.runs else sorted(run_files)) if r in run_files and run_files[r].exists()]
    lumi_files = parse_list_file(args.lumi_list) if args.lumi_list.exists() else {}
    lumi_paths = [lumi_files[r] for r, _ in tasks if r in lumi_files and lumi_files[r].exists()]

    cache_path = None
    if not args.no_cache:
        cache_dir = args.cache_dir if args.cache_dir is not None else args.output_dir / "cache"
        cache_path = cache_dir / f"inputs_{cache_key(tasks, lumi_paths, args.run_split)}.pkl"
    if cache_path is not None and cache_path.exists() and not args.refresh_cache:
        print(f"Reading the inputs from the cache {cache_path}")
        with cache_path.open("rb") as f:
            inputs = pickle.load(f)
    else:
        n_jobs = max(1, min(args.jobs, len(tasks)))
        print(f"Reading {len(tasks)} runs with {n_jobs} worker(s)")
        inputs = load_inputs(tasks, lumi_files, n_jobs, args.run_split)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("wb") as f:
                pickle.dump(inputs, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"Saved the input cache {cache_path}")
    tick("inputs")
    runs, lumi = inputs["runs"], inputs["lumi"]
    gi, glabels = run_groups(runs, args.run_blocks)
    gi2, glabels2 = run_groups(runs, [args.run_split])
    print(f"{len(runs)} runs; run groups: " + ", ".join(f"{l} ({(gi == g).sum()} runs)" for g, l in enumerate(glabels) if l))

    out = args.output_dir
    jet_type = inputs["layout"]["jet_type"]
    global JET_LABEL
    JET_LABEL = JET_LABELS.get(jet_type, jet_type)
    v2_max = inputs["layout"].get("calo_v2_max")
    if v2_max is not None:
        JET_LABEL += rf", $|v_{{2}}^{{\mathrm{{calo}}}}| < {v2_max:g}$"
    print(f"Jet type: {jet_type}" + (f", |calo v2| < {v2_max:g}" if v2_max is not None else ""))
    if inputs.get("v2"):                                                # calo v2 diagnostics (iter, 12-06-26-v2 on)
        plot_v1(inputs, runs, lumi, out / "calo_v2", args.save_pdf)
        for r_tag in args.radii:
            rows_v2 = plot_v2(inputs, r_tag, runs, lumi, out / "calo_v2", args.save_pdf)
            if rows_v2:
                write_csv(rows_v2, out / "calo_v2" / f"calo_v2_cut_{r_tag}.csv")
        tick("calo v2")
    templates, pp_samples = None, []
    if not args.no_templates and jet_type != "iternf":
        print(f"C5 / C6 skipped: the templates are iternf MC, the production has {jet_type} jets")
    elif not args.no_templates:
        missing = [p for p in (args.mb_file, args.pp_list, args.pp_gen_list) if not p.exists()]
        if missing:
            print(f"C5 skipped, missing: {', '.join(map(str, missing))}")
        else:
            templates, pp_samples = load_templates(args.mb_file, args.pp_list, args.pp_gen_list, args.radii)
            tick("templates")
    fits = {}
    for r_tag in args.radii:
        cut = inputs["layout"]["lead_edges"][r_tag][0]
        st = {s: inputs["status"][(r_tag, s)] for s in SELS}
        print(f"\n{r_tag}: cut {cut:g} GeV; leading jets selected / filled: dijet {st['dijet'][0]:.0f} / {st['dijet'][1]:.0f}, "
              f"inclusive {st['incl'][0]:.0f} / {st['incl'][1]:.0f}; x outside [-0.25, 1.25]: dijet {inputs['xflow'][(r_tag, 'dijet')]:.0f}, "
              f"inclusive {inputs['xflow'][(r_tag, 'incl')]:.0f}")
        rows = plot_p1(inputs, r_tag, cut, runs, lumi, out / "pt", args.save_pdf)
        if rows:
            write_csv(rows, out / "pt" / f"leadpt_tail_{r_tag}.csv")
            for row in rows:
                print(f"  leading jets >= {row['pt_lead_min']} GeV: inclusive {row['n_incl']}, dijet {row['n_dijet']}")

        fit = plot_t1(inputs, r_tag, cut, args.x_rebin, runs, lumi, out / "timing", save_pdf=args.save_pdf)
        fits[r_tag] = fit
        plot_t2(inputs, r_tag, cut, args.x_rebin, fit, runs, lumi, out / "timing", save_pdf=args.save_pdf)
        plot_t3(inputs, r_tag, cut, args.x_rebin, fit, runs, lumi, out / "timing", save_pdf=args.save_pdf)
        plot_t1(inputs, r_tag, cut, args.x_rebin, runs, lumi, out / "timing", sel="incl", save_pdf=args.save_pdf)
        rd = out / "timing" / "run_groups"                               # the two run groups of X2_runs2
        for sel in SELS:                                                 # the dijet f(x) as the reference for both
            plot_r1(inputs, r_tag, cut, args.x_rebin, fit, glabels2, runs, lumi, rd, sel=sel, save_pdf=args.save_pdf)
        for sample in R2_SAMPLES:
            plot_r2(inputs, r_tag, cut, glabels2, runs, lumi, rd, sample=sample, save_pdf=args.save_pdf)
            plot_r2(inputs, r_tag, cut, glabels2, runs, lumi, rd, sample=sample, x_max=TPT_ZOOM,
                    suffix=f"_zoom{TPT_ZOOM:g}", save_pdf=args.save_pdf)
        for kind, _, tags in TPT_HISTS + TPT_UNC_HISTS:
            for tag in tags:
                if tag == "dijet":                                       # up to 60 GeV: the whole hist
                    plot_t45(inputs, r_tag, cut, kind, tag, runs, lumi, out / "timing", save_pdf=args.save_pdf)
                else:                                                    # lead / all: to 150 GeV, and zoomed to 60 GeV
                    plot_t45(inputs, r_tag, cut, kind, tag, runs, lumi, out / "timing", x_max=TPT_MAX, save_pdf=args.save_pdf)
                    plot_t45(inputs, r_tag, cut, kind, tag, runs, lumi, out / "timing", x_max=TPT_ZOOM,
                             suffix=f"_zoom{TPT_ZOOM:g}", save_pdf=args.save_pdf)
        pdir = out / "timing" / "projections"
        lead_fit = plot_lead_dijet_proj(inputs, r_tag, cut, runs, lumi, pdir / "lead_dijet", save_pdf=args.save_pdf)
        if lead_fit is not None:
            cd = out / "timing" / "cut"
            for sample in CUT_SAMPLES:                                   # every jet, and the leading jet, of every selected event
                plot_cut_effect(inputs, r_tag, lead_fit, runs, lumi, cd, sample=sample, save_pdf=args.save_pdf)
                for zoom in (None, PROJ_ZOOM):
                    plot_cut_tdist(inputs, r_tag, lead_fit, runs, lumi, cd, zoom=zoom, sample=sample, save_pdf=args.save_pdf)
                    plot_cut_tdist_panels(inputs, r_tag, lead_fit, runs, lumi, cd, zoom=zoom, sample=sample, save_pdf=args.save_pdf)
                for logy in (False, True):                               # x inside / outside the window per C2 class
                    plot_cut_x_panels(inputs, r_tag, lead_fit, runs, lumi, cd, sample=sample, logy=logy, save_pdf=args.save_pdf)
                if templates:                                            # C5: with the fake / real templates and the fit
                    rows5 = plot_cut_x_templates(inputs, templates, pp_samples, r_tag, lead_fit, runs, lumi, cd, sample=sample,
                                                 save_pdf=args.save_pdf)
                    plot_cut_x_templates(inputs, templates, pp_samples, r_tag, lead_fit, runs, lumi, cd, sample=sample, logy=True,
                                         save_pdf=args.save_pdf)
                    if rows5:
                        write_csv(rows5, cd / f"{C5_STEMS[sample]}_3sigma_{r_tag}.csv")
                    rows6 = plot_cut_x_fit(inputs, templates, pp_samples, r_tag, lead_fit, runs, lumi, cd, sample=sample,
                                           save_pdf=args.save_pdf)
                    plot_cut_x_fit(inputs, templates, pp_samples, r_tag, lead_fit, runs, lumi, cd, sample=sample, logy=True,
                                   save_pdf=args.save_pdf)
                    if rows6:
                        write_csv(rows6, cd / f"{C6_STEMS[sample]}_3sigma_{r_tag}.csv")
            for pt_lo, pt_hi in CUT_X_PT_RANGES:
                plot_cut_x_highpt(inputs, r_tag, lead_fit, runs, lumi, cd, pt_lo, pt_hi, save_pdf=args.save_pdf)
        for sample, sub in (("all", "all_jets"), ("lead", "lead_jets")):   # every jet / the leading jet; with the dijet leading-jet window
            for zoom in (None, PROJ_ZOOM):
                plot_t5_proj(inputs, r_tag, cut, runs, lumi, pdir / sub, zoom=zoom, sample=sample, save_pdf=args.save_pdf)
                if lead_fit is not None:
                    plot_t5_proj(inputs, r_tag, cut, runs, lumi, pdir / sub, zoom=zoom, ref_fit=lead_fit, sample=sample,
                                 save_pdf=args.save_pdf)
        X = XGrid(inputs, r_tag, args.x_rebin, args.merge_lead_above)
        xd = out / "ohcal_frac"
        plot_x1(X, runs, lumi, xd, args.save_pdf)
        Xp = X if r_tag not in PTLEAD_PLOT_MERGE_ABOVE else XGrid(inputs, r_tag, args.x_rebin, PTLEAD_PLOT_MERGE_ABOVE[r_tag])
        plot_x4(Xp, runs, lumi, xd / "X4_ptlead", sel="incl", save_pdf=args.save_pdf)
        plot_x2(X, gi, glabels, runs, lumi, xd, save_pdf=args.save_pdf)
        plot_x2(X, gi2, glabels2, runs, lumi, xd, name="X2_runs2", save_pdf=args.save_pdf)
        plot_x5(Xp, gi2, glabels2, runs, lumi, xd / "X5_ptlead", sel="incl", save_pdf=args.save_pdf)
        for sel in ("incl", "dijet"):
            plot_x3(X, sel, gi, glabels, runs, lumi, xd, save_pdf=args.save_pdf)
            plot_x3(X, sel, gi2, glabels2, runs, lumi, xd, name="X3_runs2", save_pdf=args.save_pdf)
        write_csv(x_moment_rows(X, gi, glabels), xd / f"x_moments_{r_tag}.csv")
        tick(r_tag)

    if args.write_calib is not None:
        write_timing_calib(fits, args.file, args.write_calib, inputs["layout"]["jet_type"])


if __name__ == "__main__":
    main()
