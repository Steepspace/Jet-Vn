#!/usr/bin/env python3
"""Jet v2{SP} vs centrality with the sEPD as the reference (tasks/jet-v2-sp.md), from the Jet-V2 production (one merged
file per run, macros/analysis/Jet-V2.C; from jetV2/12-07-26 on: recentered Q from the tree, the calo v2 event cut and
the in-time jet hists).

Jet selections ("sel"): "all" (every jet passing the jet cuts) and "tw" (in time: t - t0 - f(x) inside the single dijet
window of the radius, tasks/jet-dijet-timing-iter.md). The events are the same, so the reference-flow term <Q_S Q_N*> is shared.
The in-time jets are the nominal (NOMINAL): every plot uses them, except the timing-cut comparison (timing_cut/, all vs
in time) and the plots of quantities the macro stores for all jets only (F1 jets, F2, D1 Re(u Q*)). The CSVs have both.
The events cut by |calo_v2_iter| >= 0.48 (both jet types) are stored apart (_v2cut); "with the cut events" adds them back.

Method (tasks/jet-v2-sp.md, "Combining in the plot script"):
1. per run: the sums of every profile (Sum w y, Sum w y^2, Sum w) per 1% centrality bin (and 1 GeV calibrated pT bin for
   the jets), at the raw, recentered (qx_rec_* of the tree) and flattened Q levels;
2. the runs are summed into G groups of consecutive runs with about equal selected events (the jackknife groups);
3. per 1% bin: v2^h = <u Q_opp*>_h / sqrt(<Q_S Q_N*>), for the jets at eta > 0 (with Q_S) and eta < 0 (with Q_N);
4. per centrality class: the jet-weighted average of the 1% values, per eta half and for both together. The exclusive pT_calib
   windows (PT_WINDOWS: 5 GeV up to 40 GeV, then 40-50 and 50-60 GeV) are merged from the 1 GeV bins before step 3;
5. errors: delete-one jackknife over the G groups, sigma^2 = (G - 1)/G Sum (v_g - v_mean)^2. Differences (iter - iternf,
   same - opposite side, with - without flow-failure events, level ratios) are jackknifed as differences, so their
   correlation is kept. The naive per-jet error (profile spread, jets of one event treated as independent) is written to
   the CSV as a lower bound.

Jets: every plot shows the iter (flow) jets only (MAIN), except the one flow vs no-flow comparison X1 and the
flow-failure plots F1 (jets) and F2, which can only use iternf (the only jet type stored for flow-failure events). The
CSVs keep both jet types.

Outputs, under --output-dir (pt<lo>_<hi>: the pT window of --pt-window, unless the plot scans the windows). C1 has no raw level (the
in-time jets have none):
  q_vectors/Q1_ref_levels.png                 <Re(Q_S Q_N*)> vs centrality (1% bins) at the raw, recentered and flattened levels
  q_vectors/Q1_arm_scale.png                  <|Q_S|^2>, <|Q_N|^2> and their ratio
  q_vectors/Q2_ref_imag.png                   Im/Re of <Q_S Q_N*> and its phase (the S-N event-plane rotation), recentered and flattened
  q_vectors/Q2_jet_u_<r>.png                  <cos 2phi>, <sin 2phi> of the jets vs pT_calib, 0-60%
  q_vectors/Q2_imag_v2_<r>_pt<lo>_<hi>.png    Im<u Q_opp*> / sqrt(<Q_S Q_N*>) against the real v2
  q_vectors/Q2_ep_status.png                  ep_status fractions per 1% bin
  q_vectors/Q2_runs_q.png                     per run: <Q_raw> and <Q> (flattened) of each arm, 0-60%
  q_vectors/Q2_runs_ref.png                   per run: <Q_S Q_N*> (20-40%), its phase and <|Q_S|^2>/<|Q_N|^2> (0-60%)
  flow_failure/F1_failure_events.png          flow-failure fraction of events vs centrality and per run
  flow_failure/F1_failure_jets_<r>.png        fraction of the iternf jets in flow-failure events per class and pT window
  flow_failure/F1_seeds_calov2.png            seeds_iter and calo_v2_iter, failed vs OK events
  flow_failure/F2_iternf_ffail_<r>_pt<lo>_<hi>.png iternf v2 with and without the flow-failure events
  v2/V1_<r>_pt<lo>_<hi>.png                   v2{SP} vs centrality (the -b window and 35-40 GeV)
  v2/V1_eta_<r>_pt<lo>_<hi>.png               v2 of the eta > 0 and eta < 0 jets, their average and sqrt(v2^{eta>0} v2^{eta<0})
  v2/V2_<r>_ptwindows.png                     V1 for every pT window
  v2/V3_<r>_ptbins.png                        v2 vs pT_calib (the windows) per 20% class
  v2/V4_<r>.png                               v2 and its jackknife (and naive) error vs pT window per 20% class
  nonflow/N1_<r>_pt<lo>_<hi>.png              same- vs opposite-side v2 and the difference (non-flow)
  q_levels/C1_levels_<r>_pt<lo>_<hi>.png      v2 at the recentered and flattened Q levels
  distributions/D1_qsqn.png                   Re(Q_S Q_N*) distributions per 10% class with the exact means
  distributions/D1_uq_<r>.png                 Re(u Q_opp*) distributions per pT class and 20% class with the exact means
  distributions/D2_dphi_<r>.png               |Q_opp|-weighted phi_jet - Psi_opp per pT class and 20% class, with the Fourier fit
  distributions/D2_terms_<r>.png              the fit coefficients vs pT: c2 fit / c2 SP (= 1 by construction), s2, c4, s4, c6, chi2/ndf
  csv/d2_fits.csv                             every D2 fit, both jet types
  run_groups/R1_runs_<r>.png                  per-run v2 (10-15 GeV, 0-20%) with the nominal and the run's own reference flow; central share
  run_groups/R2_corr_<r>.png                  per-run v2: 0-20% vs the central share and the run's reference flow; 20-40% (normal-band
                                              runs) vs the jets per event, and the jets per event vs run
  run_groups/R3_jk_<r>.png                    jackknife / naive error and v2(own ref.) / v2(nominal) - 1 vs pT window
  run_groups/R4_groups_<r>.png                v2 of each run group alone (naive errors) vs group, per pT window and 20% class,
                                              with the full sample and its jackknife error
  run_groups/R5_loo_<r>.png                   the leave-one-out values v_(-g) of the jackknife, per pT window and 20% class
  distributions/D1_uq_main_<r>.png            Re(u Q_opp*) for 10-15, 30-40, 40-60 GeV with mean, RMS and a Gaussian (all jets)
  v2/V0_terms_<r>_pt<lo>_<hi>.png             the two SP terms per 10% class: numerator per eta half and reference flow
  walkthrough/S1_jets_<r>_pt<lo>_<hi>.png     step by step to v2 vs centrality (nominal jets, the pT window): 1 the jets (pT
                                              spectrum with the window, jets per 1% bin and eta half)
  walkthrough/S2_reference_flow.png           2 Re<Q_S Q_N*> and its square root per 1% bin (all selected events)
  walkthrough/S2d_qsqn_dist.png               2 the per-event Re(Q_S Q_N*) distribution in three 1% bins (mean = the S2 point)
  walkthrough/S3_numerator_<r>_pt<lo>_<hi>.png 3 Re<u Q_opp*> per 1% bin and eta half
  walkthrough/S3d_uq_dist_<r>_pt<lo>_<hi>.png 3 the per-jet Re(u Q_opp*) distribution in three 1% bins (all jets of the
                                              stored pT classes that cover the window, both eta halves: the only per-jet
                                              distribution the macro stores)
  walkthrough/S4_ratio_<r>_pt<lo>_<hi>.png    4 v2 per 1% bin, per eta half and both halves
  walkthrough/S5_average_<r>_pt<lo>_<hi>.png  5 the jet-weighted mean into 10% classes, with the weight of each 1% bin
  walkthrough/S5d_v2_per_jet_<r>_pt<lo>_<hi>.png 5 per jet Re(u Q_opp*) / v2^ref of its 1% bin per 10% class: the class v2 is its mean
  walkthrough/S6_errors_<r>_pt<lo>_<hi>.png   6 the leave-one-out values v_(-g) - v per class and the jackknife error
  csv/walkthrough_<r>_pt<lo>_<hi>.csv         every number of S1-S6 per 1% bin and 10% class
  timing_cut/T1_<r>_pt<lo>_<hi>.png           v2 vs centrality, all jets vs in-time jets, and in time - all
  timing_cut/T2_<r>.png                       v2 vs pT window per 20% class, all and in time, and in time - all
  timing_cut/T3_kept_<r>.png                  in-time fraction of the jets vs pT_calib (the windows, 60-100, >= 100) per 20% class (selected and calo v2 cut events)
  timing_cut/T4_tcorr_<r>.png                 t - t0 - f(x) per pT class and 20% class, with the window
  timing_cut/T5_spectra_<r>.png               pT_calib spectrum (jets per GeV) of all and in-time jets at 0-60%, and in time / all
  calo_v2_cut/W1_calo_v2.png                  calo v2 (flow subtraction): cut fraction per 1% bin, distributions per 10% class, per run
  calo_v2_cut/W2_leadpt_<r>.png               calo v2 vs leading-jet pT_calib per 20% class (before the cut)
  calo_v2_cut/W2_cutfrac_<r>.png              fraction of events cut vs leading-jet pT_calib per 20% class
  calo_v2_cut/W3_cutjets_<r>.png              jets of the cut events / all jets vs pT window per 20% class
  calo_v2_cut/W4_<r>_pt<lo>_<hi>.png          v2 with and without the cut events
  flow_vs_noflow/X1_<r>.png                   the flow vs no-flow comparison: v2 vs pT window per 20% class of both jet types, and
                                              flow - no flow
  csv/v2.csv                                  every v2 (jet, radius, jet selection, level, pairing, flow-failure / calo v2 cut events,
                                              reference-flow normalization, pT, class)
  csv/reference_flow.csv                      the event terms per 1% bin and 10% class
  csv/runs.csv                                per run: events, the f4a event count, luminosity, group, <Q_S Q_N*>, phase,
                                              the per-run v2 (in-time jets)
  csv/timing_kept.csv                         jets, all and in time, per jet, radius, 20% class and pT bin (selected events)
  csv/calo_v2_cut_jets.csv                    jets of the selected and of the cut events, all and in time, per class and pT window
"""

import argparse
import concurrent.futures
import csv
import hashlib
import os
import logging
from pathlib import Path
import pickle
import sys

import numpy as np
import uproot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mplhep as hep

logging.getLogger('matplotlib.mathtext').setLevel(logging.ERROR)   # tall-radical glyph warnings

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "jets"))
from plot_jet_bkgsub_compare import save_fig                      # noqa: E402
from plot_jet_noflow_compare import parse_list_file                # noqa: E402
from plot_jet_iternf_timing import StageTimer, add_header          # noqa: E402
from plot_jet_dijet_control import RADII                           # noqa: E402
from plot_jet_dijet_timing import fmt_n                            # noqa: E402

CACHE_VERSION = 6                                          # 6: jrun and jthr per exclusive pT window (PT_WINDOWS) instead of per threshold; 5: nrm rows and jrun for the in-time jets (the nominal); 2: per-run jet sums (jrun), h2DphiQw variances, per-run calo v2 / seeds means; 3: per-run reference-flow normalization (nrm rows); 4: jetV2/12-07-26 (recentered Q from the tree, in-time jets, calo v2 cut events, timing and calo v2 QA)

JETS = ("iter", "iternf")
MAIN = "iter"                                              # the jets of every plot; iternf only in the X1 comparison
JET_LABEL = {"iter": "Iterative (flow)", "iternf": "Iterative No Flow"}
JET_COLOR = {"iter": "#e41a1c", "iternf": "#377eb8"}
SELS = ("all", "tw")                                       # all jets, in-time jets
SEL_SUFFIX = {"all": "", "tw": "_tw"}                        # of the macro hists
NOMINAL = "tw"                                             # the jet selection of every plot except the timing-cut comparison
SEL_LABEL = {"all": "All jets", "tw": "In-time jets"}
DEFAULT_WINDOW_FILE = Path(__file__).resolve().parents[3] / "files" / "calib" / "timing_window_dijet_iter.csv"
HEMIS = ("etapos", "etaneg")
HEMI_LABEL = {"etapos": r"$\eta > 0$", "etaneg": r"$\eta < 0$"}
OPP = {"etapos": "S", "etaneg": "N"}                       # the arm on the other side of eta = 0 (south = -eta)
SAME = {"etapos": "N", "etaneg": "S"}
LEVELS = ("raw", "rec", "flat")
LEVEL_LABEL = {"raw": "Raw", "rec": "Recentered", "flat": "Flattened"}
LEVEL_COLOR = {"raw": "0.55", "rec": "#377eb8", "flat": "black"}

N_CENT = 60                                                # 1% bins, 0-60%
N_PT = 91                                                  # 1 GeV calibrated pT bins 10-100 GeV + overflow
PT_LO = np.append(np.arange(10, 100), 100.0)               # low edge of each pT bin
PT_HI = np.append(np.arange(11, 101), np.inf)
# Exclusive pT_calib windows of every v2 plot (no thresholds): 5 GeV up to 40 GeV, then 10 GeV (few jets above 40 GeV)
PT_WINDOWS = ((10, 15), (15, 20), (20, 25), (25, 30), (30, 35), (35, 40), (40, 50), (50, 60))
PT_QA = PT_WINDOWS + ((60, 100), (100, np.inf))            # jet counts (in-time fraction): the windows and the tail
DIST_PT = ((10, 15), (15, 20), (20, 25), (25, 30), (30, 40), (40, 60), (60, 100))     # pT classes of h2uQ_re / h2DphiQw
CENT1 = tuple((c, c + 1) for c in range(N_CENT))
CENT10 = tuple((c, c + 10) for c in range(0, N_CENT, 10))
CENT20 = ((0, 20), (20, 40), (40, 60))

# Event profiles (TProfile vs centrality) read per run
EV_PROFILES = ("pQSQN_re", "pQSQN_im", "pQSQNRec_re", "pQSQNRec_im", "pQSQNRaw_re", "pQSQNRaw_im", "pQS2", "pQN2",
               "pQx_S", "pQy_S", "pQx_N", "pQy_N", "pQxRec_S", "pQyRec_S", "pQxRec_N", "pQyRec_N", "pQxRaw_S",
               "pQyRaw_S", "pQxRaw_N", "pQyRaw_N", "pQSQN_re_ffail", "pQSQN_re_v2cut")
EV = {n: i for i, n in enumerate(EV_PROFILES)}
N_EV = len(EV_PROFILES)
RES_ROW = {("re", "flat"): EV["pQSQN_re"], ("im", "flat"): EV["pQSQN_im"], ("re", "raw"): EV["pQSQNRaw_re"],
           ("im", "raw"): EV["pQSQNRaw_im"], ("re", "rec"): EV["pQSQNRec_re"], ("im", "rec"): EV["pQSQNRec_im"]}
SY, SY2, SW = 0, 1, 2                                      # Sum w y, Sum w y^2, Sum w

# Jet arrays per (jet, radius, hemisphere, sel): rows of (row, cent, pT)
# nrm_<arm>, y2n_<arm>, cntn: Re(u Q*) / sqrt(res_run) and Re(u Q*)^2 / res_run, with res_run = <Re(Q_S Q_N*)> of the jet's own
# run and 1% bin (flattened), and the jets of bins with res_run > 0: the per-run reference-flow normalization (norm="run").
# sel "tw" has no raw level (left 0)
JROWS = ("cnt", "re_S", "re_N", "im_S", "im_N", "raw_S", "raw_N", "rec_S", "rec_N", "y2_S", "y2_N", "ux", "uy",
         "nrm_S", "nrm_N", "y2n_S", "y2n_N", "cntn")
JR = {n: i for i, n in enumerate(JROWS)}
# Jets of the excluded events, flattened real part: iternf jets of flow-failure events per (radius, hemisphere), and
# the jets of the calo v2 cut events per (jet, radius, hemisphere, sel)
FROWS = ("cnt", "re_S", "re_N")
FR = {n: i for i, n in enumerate(FROWS)}

HEVENT_SEL = -1                                            # the last hEvent bin: the selected events
HEVENT_NOFF = 5                                            # "No Flow Failure": before the calo v2 cut
# Per-run jet summary (jrun): per (jet, radius) of JRUN_KEYS, pT window of PT_WINDOWS, (Sum Re(u Q_opp*), Sum Re(u Q_opp*)^2,
# jets, Sum Re(u Q_opp*) / sqrt(res_run)) per 1% bin, opposite-side arm, flattened Q, NOMINAL jet selection
JRUN_KEYS = tuple((j, r) for j in JETS for r in RADII)


# Input
# ---------------------------------------------------------------------------------------------------------------------

def prof_sums(h):
    """(Sum w y, Sum w y^2, Sum w) of a TProfile or TProfile2D with flow, in the layout of values(flow=True)."""
    (arr,) = h.base(uproot.models.TArray.Model_TArray)
    out = [np.asarray(arr, dtype=np.float64), np.asarray(h.member("fSumw2"), dtype=np.float64),
           np.asarray(h.member("fBinEntries"), dtype=np.float64)]
    if len(h.axes) == 2:
        nx, ny = h.member("fXaxis").member("fNbins"), h.member("fYaxis").member("fNbins")
        out = [a.reshape(ny + 2, nx + 2).T for a in out]
    return out


def div(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b != 0, a / np.where(b != 0, b, 1), 0.0)


def cdiv(a, b):
    """a / b, NaN where b = 0: a class without jets has no v2 (not 0)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b != 0, a / np.where(b != 0, b, 1), np.nan)


def read_layout(path):
    with uproot.open(path) as f:
        return {"qsqn_edges": f["h2QSQN_re"].axis(1).edges(),
                "seeds_edges": f["h2SeedsCent_ok"].axis(1).edges(),
                "calov2_edges": f["h2CaloV2Cent_ok"].axis(1).edges(),
                "uq_edges": f["h2uQ_re_iter_r02_pt_10_15"].axis(1).edges(),
                "dphi_edges": f["h2DphiQw_iter_r02_pt_10_15"].axis(1).edges(),
                "pt_edges": f["h2JetPtCent_iter_r02_etapos"].axis(1).edges(),
                "time_edges": f["h2TimeCorrPt_iter_r02_cent_0_20"].axis(1).edges(),
                "leadpt_edges": f["h2CaloV2LeadPt_iter_r02_cent_0_20"].axis(0).edges(),
                "hevent_labels": list(f["hEvent"].axis().labels())}


def to_classes(v, width):
    """(60, ...) per 1% bin -> (60 / width, ...) summed per class."""
    return v.reshape((N_CENT // width, width) + v.shape[1:]).sum(axis=1)


def load_events(task):
    """Pass 1, per run: the event profiles per 1% bin, the cut flow, the flow-failure, calo v2 cut and ep_status counts,
    the f4a event count and luminosity, and the event distributions (10% / 20% classes; calo v2 also per 1% bin)."""
    run, path, f4a = task
    d = {}
    try:
        with uproot.open(path) as f:
            ev = np.zeros((N_EV, 3, N_CENT))
            for n in EV_PROFILES:
                ev[EV[n]] = np.stack([a[1:-1] for a in prof_sums(f[n])])
            d["ev"] = ev
            d["hevent"] = f["hEvent"].values().astype(np.float64)
            d["ffail"] = f["hFlowFailCent"].values()[:N_CENT].astype(np.float64)
            d["v2cut"] = f["hCaloV2CutCent"].values()[:N_CENT].astype(np.float64)
            d["cent"] = f["hCentrality"].values()[:N_CENT].astype(np.float64)
            d["calov2_1"] = f["h2CaloV2Cent_ok"].values(flow=True)[1:-1].astype(np.float64)       # (60, y + 2)
            d["epstatus"] = f["h2EPStatusCent"].values().astype(np.float64)                     # (60, 5)
            d["qsqn"] = to_classes(f["h2QSQN_re"].values(flow=True)[1:-1], 10)                   # (6, y + 2)
            d["seeds"] = np.stack([to_classes(f[f"h2SeedsCent_{s}"].values(flow=True)[1:-1], 20) for s in ("ok", "ffail")])
            d["calov2"] = np.stack([to_classes(f[f"h2CaloV2Cent_{s}"].values(flow=True)[1:-1], 20) for s in ("ok", "ffail")])
            # per 20% class, OK events: mean calo_v2_iter (within the axis, so without the 9999 fill value) and mean seeds
            for key, name in (("calov2_mean", "h2CaloV2Cent_ok"), ("seeds_mean", "h2SeedsCent_ok")):
                hh = f[name]
                v = to_classes(hh.values(), 20)
                yc = hh.axis(1).centers()
                d[key] = div((v * yc).sum(-1), v.sum(-1))
        d["f4a_cent"], d["lumi"] = np.nan, np.nan
        if f4a is not None and f4a.exists():
            with uproot.open(f4a) as g:
                h = g["hEvent"]
                labels = list(h.axis().labels())
                if "Cent" in labels:
                    d["f4a_cent"] = float(h.values()[labels.index("Cent")])
                if "hLuminosity" in g:
                    d["lumi"] = float(g["hLuminosity"].values()[0]) * 1000.0                    # nb^-1 -> ub^-1
    except (KeyError, OSError, ValueError) as e:
        print(f"Warning: run {run}: {e}, skipping")
        return run, None
    return run, d


def excluded_rows(f, name, cs, ps):
    """FROWS of the jets of excluded events: (Sum Re(u Q_S*), Sum Re(u Q_N*), jets) from p2uQ<arm>_re_<name>."""
    b = np.zeros((len(FROWS), N_CENT, N_PT))
    for arm in ("S", "N"):
        s = prof_sums(f[f"p2uQ{arm}_re_{name}"])
        b[FR[f"re_{arm}"]] = s[SY][cs, ps]
        if arm == "S":
            b[FR["cnt"]] = s[SW][cs, ps]
    return b.astype(np.float32)


def load_jets(task):
    """Pass 2, per run: the jet rows of JROWS per (jet, radius, hemisphere, sel) as (row, cent, pT), the iternf rows of
    the flow-failure events and the rows of the calo v2 cut events, the jet distributions (10% classes), and the timing
    and calo v2 QA hists."""
    run, path = task
    d = {"jets": {}, "ff": {}, "v2c": {}, "uq": {}, "dphi": {}, "tcorr": {}, "tnan": {}, "leadpt": {}, "pt_under": 0.0}
    cs, ps = slice(1, 1 + N_CENT), slice(1, 1 + N_PT)                                          # no cent flow, pT overflow kept
    try:
        with uproot.open(path) as f:
            s = prof_sums(f["pQSQN_re"])
            res_run = div(s[SY][cs], s[SW][cs])
            good = (res_run > 0)[:, None]
            rsq = np.sqrt(np.where(res_run > 0, res_run, 1.0))[:, None]
            for j in JETS:
                for r in RADII:
                    for h in HEMIS:
                        for sel in SELS:
                            t, x = f"{j}_{r}_{h}", SEL_SUFFIX[sel]
                            a = np.zeros((len(JROWS), N_CENT, N_PT))
                            for arm in ("S", "N"):
                                s = prof_sums(f[f"p2uQ{arm}_re_{t}{x}"])
                                a[JR[f"re_{arm}"]] = s[SY][cs, ps]
                                a[JR[f"y2_{arm}"]] = s[SY2][cs, ps]
                                if arm == "S":
                                    a[JR["cnt"]] = s[SW][cs, ps]
                                    if sel == "all":
                                        d["pt_under"] += s[SW][:, 0].sum()
                                a[JR[f"im_{arm}"]] = prof_sums(f[f"p2uQ{arm}_im_{t}{x}"])[SY][cs, ps]
                                a[JR[f"rec_{arm}"]] = prof_sums(f[f"p2uQ{arm}Rec_re_{t}{x}"])[SY][cs, ps]
                                if sel == "all":
                                    a[JR[f"raw_{arm}"]] = prof_sums(f[f"p2uQ{arm}Raw_re_{t}"])[SY][cs, ps]
                            a[JR["ux"]] = prof_sums(f[f"p2ux_{t}{x}"])[SY][cs, ps]
                            a[JR["uy"]] = prof_sums(f[f"p2uy_{t}{x}"])[SY][cs, ps]
                            for arm in ("S", "N"):
                                a[JR[f"nrm_{arm}"]] = np.where(good, a[JR[f"re_{arm}"]] / rsq, 0.0)
                                a[JR[f"y2n_{arm}"]] = np.where(good, a[JR[f"y2_{arm}"]] / rsq ** 2, 0.0)
                            a[JR["cntn"]] = np.where(good, a[JR["cnt"]], 0.0)
                            d["jets"][(j, r, h, sel)] = a.astype(np.float32)
                            d["v2c"][(j, r, h, sel)] = excluded_rows(f, f"{t}_v2cut{x}", cs, ps)
                        if j == "iternf":
                            d["ff"][(r, h)] = excluded_rows(f, f"{t}_ffail", cs, ps)
                    for lo, hi in DIST_PT:
                        d["uq"][(j, r, lo)] = to_classes(f[f"h2uQ_re_{j}_{r}_pt_{lo}_{hi}"].values(flow=True)[1:-1], 10)
                        for sel in SELS:
                            hd = f[f"h2DphiQw_{j}_{r}_pt_{lo}_{hi}{SEL_SUFFIX[sel]}"]
                            d["dphi"][(j, r, lo, sel)] = np.stack([to_classes(hd.values(flow=True)[1:-1], 10),
                                                                   to_classes(hd.variances(flow=True)[1:-1], 10)])
                    for ic, (clo, chi) in enumerate(CENT20):
                        d["tcorr"][(j, r, ic)] = f[f"h2TimeCorrPt_{j}_{r}_cent_{clo}_{chi}"].values(flow=True).astype(np.float64)
                        d["leadpt"][(j, r, ic)] = f[f"h2CaloV2LeadPt_{j}_{r}_cent_{clo}_{chi}"].values(flow=True).astype(np.float64)
                    d["tnan"][(j, r)] = f[f"hTimeNaNPt_{j}_{r}"].values(flow=True).astype(np.float64)
            jr = np.zeros((len(JRUN_KEYS), len(PT_WINDOWS), 4, N_CENT))
            for ik, (j, r) in enumerate(JRUN_KEYS):
                for h in HEMIS:
                    a, arm = d["jets"][(j, r, h, NOMINAL)], OPP[h]
                    for it, (lo, hi) in enumerate(PT_WINDOWS):
                        m = pt_mask(lo, hi)
                        jr[ik, it, 0] += a[JR[f"re_{arm}"]][:, m].sum(-1, dtype=np.float64)
                        jr[ik, it, 1] += a[JR[f"y2_{arm}"]][:, m].sum(-1, dtype=np.float64)
                        jr[ik, it, 2] += a[JR["cnt"]][:, m].sum(-1, dtype=np.float64)
                        jr[ik, it, 3] += a[JR[f"nrm_{arm}"]][:, m].sum(-1, dtype=np.float64)
            d["jrun"] = jr
    except (KeyError, OSError, ValueError) as e:
        print(f"Warning: run {run}: {e}, skipping")
        return run, None
    return run, d


def cache_key(tasks, n_groups):
    h = hashlib.sha1(f"v{CACHE_VERSION}|G{n_groups}".encode())
    for run, path, f4a in tasks:
        for p in (path, f4a):
            if p is not None and p.exists():
                st = p.stat()
                h.update(f"{run}|{p}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    return h.hexdigest()[:16]


def assign_groups(sel_events, n_groups):
    """Consecutive runs (in run order) into n_groups groups of about equal selected events."""
    before = np.cumsum(sel_events) - sel_events
    return np.minimum((before / sel_events.sum() * n_groups).astype(int), n_groups - 1)


def load_inputs(tasks, n_jobs, n_groups, timer):
    layout = read_layout(tasks[0][1])
    ex = concurrent.futures.ProcessPoolExecutor(max_workers=n_jobs) if n_jobs > 1 else None
    mapper = (lambda fn, it: ex.map(fn, it, chunksize=4)) if ex else map

    # Pass 1: events
    runs, per_run, sums = [], {}, {}
    for run, d in mapper(load_events, tasks):
        if d is None:
            continue
        runs.append(run)
        for k in ("ev", "hevent", "ffail", "v2cut", "cent", "f4a_cent", "lumi", "calov2_mean", "seeds_mean"):
            per_run.setdefault(k, []).append(d[k])
        for k in ("epstatus", "qsqn", "seeds", "calov2", "calov2_1"):
            sums[k] = sums.get(k, 0) + d[k]
    order = np.argsort(runs)
    runs = [runs[i] for i in order]
    per_run = {k: np.asarray(v)[order] for k, v in per_run.items()}
    groups = assign_groups(per_run["hevent"][:, HEVENT_SEL], n_groups)
    gmap = dict(zip(runs, groups))
    timer(f"pass 1 (events, {len(runs)} runs)")

    # Pass 2: jets, summed per group
    jets, ff, v2c, qa = {}, {}, {}, {k: {} for k in ("uq", "dphi", "tcorr", "tnan", "leadpt")}
    pt_under, jthr, jrun = 0.0, {}, {}
    jtasks = [(run, path) for run, path, _ in tasks if run in gmap]
    for run, d in mapper(load_jets, jtasks):
        if d is None:
            raise RuntimeError(f"run {run} has events but its jet hists could not be read")
        g = gmap[run]
        for store, key in ((jets, "jets"), (ff, "ff"), (v2c, "v2c")):
            for k, v in d[key].items():
                if k not in store:
                    store[k] = np.zeros((n_groups,) + v.shape)
                store[k][g] += v
        for key, store in qa.items():
            for k, v in d[key].items():
                store[k] = store.get(k, 0) + v
        pt_under += d["pt_under"]
        jrun[run] = d["jrun"]
        # per run, per radius: iternf jets (OK, failure events) per pT window, 0-60%
        for r in RADII:
            arr = np.zeros((2, len(PT_WINDOWS)))
            for h in HEMIS:
                ok = d["jets"][("iternf", r, h, "all")][JR["cnt"]].sum(axis=0)
                fl = d["ff"][(r, h)][FR["cnt"]].sum(axis=0)
                for it, (lo, hi) in enumerate(PT_WINDOWS):
                    arr[0, it] += ok[pt_mask(lo, hi)].sum()
                    arr[1, it] += fl[pt_mask(lo, hi)].sum()
            jthr[(run, r)] = arr
    if ex:
        ex.shutdown()
    timer("pass 2 (jets)")

    ev_grp = np.zeros((n_groups,) + per_run["ev"].shape[1:])
    np.add.at(ev_grp, groups, per_run["ev"])
    return {"runs": runs, "groups": groups, "n_groups": n_groups, "per_run": per_run, "sums": sums,
            "ev_grp": ev_grp, "jets": jets, "ff": ff, "v2c": v2c, **qa, "pt_under": pt_under,
            "jthr": {r: np.stack([jthr[(run, r)] for run in runs]) for r in RADII},
            "jrun": np.stack([jrun[run] for run in runs]), "layout": layout}


# SP computation
# ---------------------------------------------------------------------------------------------------------------------

def jk_rows(grp):
    """(G, ...) group sums -> (G + 1, ...): the full sum, then the G leave-one-out sums."""
    full = grp.sum(axis=0)
    return np.concatenate([full[None], full[None] - grp])


def jk(rows):
    """(G + 1, ...) -> (value of the full sample, delete-one jackknife error)."""
    g = rows.shape[0] - 1
    loo = rows[1:]
    return rows[0], np.sqrt((g - 1) / g * ((loo - loo.mean(axis=0)) ** 2).sum(axis=0))


def pt_mask(lo, hi=np.inf):
    return (PT_LO >= lo) & (PT_HI <= hi)


def win_x(wins=PT_WINDOWS, top=130):
    """Centres and half widths of pT windows (an open last window drawn up to top)."""
    lo = np.array([w[0] for w in wins], dtype=float)
    hi = np.array([min(w[1], top) for w in wins], dtype=float)
    return 0.5 * (lo + hi), 0.5 * (hi - lo)


def win_label(lo, hi):
    return rf"${lo:g} \leq p_{{T}}^{{\mathrm{{calib}}}} < {hi:g}$ GeV"


def win_tag(lo, hi):
    return f"pt{lo:g}_{hi:g}"


def dist_cover(lo, hi):
    """The DIST_PT classes (the pT classes of the stored distributions) that overlap the window [lo, hi), and their range."""
    cl = [(a, b) for a, b in DIST_PT if a < hi and b > lo]
    return cl, (cl[0][0], cl[-1][1])


def cls_idx(classes):
    return [np.arange(lo, hi) for lo, hi in classes]


class SP:
    """The SP terms with the jackknife rows: every array has a leading axis of G + 1 (full, then leave-one-out)."""

    def __init__(self, inputs):
        self.G = inputs["n_groups"]
        self.E = jk_rows(inputs["ev_grp"])                                      # (G+1, N_EV, 3, 60)
        self.J = {k: jk_rows(v) for k, v in inputs["jets"].items()}            # (G+1, rows, 60, 91)
        self.F = {k: jk_rows(v) for k, v in inputs["ff"].items()}
        self.V = {k: jk_rows(v) for k, v in inputs["v2c"].items()}

    # Event terms
    def ev_mean(self, row, extra_rows=()):
        s, n = self.E[:, row, SY], self.E[:, row, SW]
        for x in extra_rows:
            s, n = s + self.E[:, x, SY], n + self.E[:, x, SW]
        return np.where(n > 0, div(s, n), np.nan), n                         # bins without events (centrality 0) blank

    def ev_class(self, row, classes):
        """Event-weighted mean of an event profile per class: (G+1, n_cls)."""
        s, n = self.E[:, row, SY], self.E[:, row, SW]
        return np.stack([div(s[:, i].sum(-1), n[:, i].sum(-1)) for i in cls_idx(classes)], axis=-1)

    def res(self, level="flat", ffail=False, v2cut=False):
        extra = ([EV["pQSQN_re_ffail"]] if ffail else []) + ([EV["pQSQN_re_v2cut"]] if v2cut else [])
        return self.ev_mean(RES_ROW[("re", level)], extra)[0]

    # Jet terms
    def jet_sums(self, j, r, h, row, mask, ffail=False, cnt="cnt", sel="all", v2cut=False):
        """(sum, jets) per 1% bin over the pT bins of mask: (G+1, 60) each. ffail adds the iternf jets of the flow-failure
        events (all jets), v2cut the jets of the calo v2 cut events (of the same sel); both flattened real part only."""
        a = self.J[(j, r, h, sel)]
        s, n = a[:, JR[row]][..., mask].sum(-1), a[:, JR[cnt]][..., mask].sum(-1)
        for on, b in ((ffail, self.F.get((r, h))), (v2cut, self.V.get((j, r, h, sel)))):
            if on:
                s, n = s + b[:, FR[row]][..., mask].sum(-1), n + b[:, FR["cnt"]][..., mask].sum(-1)
        return s, n

    def v2(self, j, r, mask, classes, level="flat", pairing="opp", ffail=False, part="re", norm="global", sel="all",
           v2cut=False):
        """v2 per class: {"etapos", "etaneg", "avg", "sf": (G+1, n_cls), "n": jets (n_cls,), "naive": (n_cls,)}.
        part = "im" gives Im<u Q*> / sqrt(Re<Q_S Q_N*>) (flattened only).
        norm = "global": the numerator summed over runs per 1% bin, divided by sqrt of the reference flow <Q_S Q_N*> of all runs (nominal);
        norm = "run": each run's numerator divided by sqrt of its own reference flow per 1% bin, then summed (flattened Q,
        real part, no excluded events).
        sel: "all" or "tw" (in-time jets; no raw level). ffail / v2cut: with the flow-failure (iternf, all jets) / the
        calo v2 cut events (flattened real part only)."""
        run_norm = norm == "run"
        if run_norm and (level != "flat" or part != "re" or ffail or v2cut):
            raise ValueError("norm='run' exists for the flattened real part without excluded events only")
        if (ffail or v2cut) and (level != "flat" or part != "re"):
            raise ValueError("the excluded events have the flattened real part only")
        if ffail and (j != "iternf" or sel != "all"):
            raise ValueError("the flow-failure events have iternf jets (all jets) only")
        if sel == "tw" and level == "raw":
            raise ValueError("the in-time jets have no raw level")
        res = self.res(level, ffail, v2cut)
        sq = np.sqrt(np.where(res > 0, res, np.nan))
        idx = cls_idx(classes)
        out, wsum, nsum, var = {}, 0, 0, 0
        for h in HEMIS:
            arm = OPP[h] if pairing == "opp" else SAME[h]
            if run_norm:
                row = f"nrm_{arm}"
            else:
                row = f"{part}_{arm}" if part == "im" else (f"re_{arm}" if level == "flat" else f"{level}_{arm}")
            s, n = self.jet_sums(j, r, h, row, mask, ffail, cnt="cntn" if run_norm else "cnt", sel=sel, v2cut=v2cut)
            with np.errstate(invalid="ignore", divide="ignore"):
                w = s if run_norm else np.where(n > 0, s / sq, 0.0)              # n * v2 per 1% bin
            out[h] = np.stack([cdiv(w[:, i].sum(-1), n[:, i].sum(-1)) for i in idx], axis=-1)
            wsum, nsum = wsum + w, nsum + n
            if level == "flat" and part == "re" and not ffail and not v2cut:
                y2 = self.J[(j, r, h, sel)][0, JR[f"y2n_{arm}" if run_norm else f"y2_{arm}"]][..., mask].sum(-1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    vy = np.maximum(np.where(n[0] > 0, y2 / np.where(n[0] > 0, n[0], 1) - div(s[0], n[0]) ** 2, 0.0), 0.0)
                # Sum n^2 sigma^2(v2_bin), sigma^2 = vy / (n res) (vy already divided by res_run for norm="run")
                var = var + (n[0] * vy if run_norm else n[0] * vy / sq[0] ** 2)
        out["avg"] = np.stack([cdiv(wsum[:, i].sum(-1), nsum[:, i].sum(-1)) for i in idx], axis=-1)
        with np.errstate(invalid="ignore"):
            p, q = out["etapos"], out["etaneg"]
            out["sf"] = np.where((p > 0) & (q > 0), np.sqrt(np.abs(p * q)), np.nan)
        out["n"] = np.array([nsum[0][i].sum() for i in idx])
        if np.ndim(var):
            out["naive"] = np.array([np.sqrt(np.nansum(var[i])) for i in idx]) / np.where(out["n"] > 0, out["n"], np.nan)
        return out


def ve(rows):
    return jk(rows)


# Plot helpers
# ---------------------------------------------------------------------------------------------------------------------

# Second line set in main() from the production's calo v2 cut (the last hEvent label)
EVENT_LINES = [r"$|z| < 10$ cm & MB, Good Calo-Cent", r"Calibrated sEPD $Q$, no flow failure"]
V2_CUT = {"label": None, "value": None, "cut": None}       # the calo v2 cut of the production (main); cut: the events cut


def set_event_lines(hevent_labels):
    lab = hevent_labels[-1]
    if "v_{2}^{calo}" in lab and "<" in lab:
        V2_CUT["value"] = float(lab.split("<")[-1])
        V2_CUT["label"] = rf"$|v_{{2}}^{{\mathrm{{calo}}}}| < {V2_CUT['value']:g}$"
        V2_CUT["cut"] = rf"$|v_{{2}}^{{\mathrm{{calo}}}}| \geq {V2_CUT['value']:g}$"
        EVENT_LINES[1] = rf"Calibrated sEPD $Q$, no flow failure, {V2_CUT['label']}"


def read_windows(path):
    """The single timing window per radius (pt_lo = pt_hi = -1 rows) of the window CSV, for the labels; {} if missing."""
    out = {}
    if path is None or not Path(path).exists():
        return out
    with Path(path).open() as f:
        for row in csv.DictReader(l for l in f if not l.startswith("#")):
            if float(row["pt_lo"]) == -1 and float(row["pt_hi"]) == -1:
                out[row["radius"]] = (float(row["t_lo"]), float(row["t_hi"]))
    return out


def jet_line(r, lo, hi=np.inf):
    pt = rf"{lo:g} \leq p_{{T}}^{{\mathrm{{calib}}}} < {hi:g}" if np.isfinite(hi) else rf"p_{{T}}^{{\mathrm{{calib}}}} \geq {lo:g}"
    return rf"Jets: $|\eta| < {RADII[r]['eta_max']:g}$, $E > 0$, ${pt}$ GeV"


T_CORR = r"$t_{\mathrm{jet}}^{\mathrm{corr}} - t_{0}^{\mathrm{MBD}}$"   # jet time corrected by f(x), minus the MBD t0
ALL_JETS_LINE = "All jets (no timing cut: stored for all jets only)"
SP_LINE = r"SP: $\eta_{\mathrm{jet}} > 0$ with $Q_{S}$, $\eta_{\mathrm{jet}} < 0$ with $Q_{N}$"


def info(ax, lines, x=0.04, y=0.96, ha="left", fs=15):
    """Text block, the first line bold."""
    lines = [l for l in lines if l]
    lines[0] = rf"$\bf{{{title_bold(lines[0])}}}$"
    return ax.text(x, y, "\n".join(lines), transform=ax.transAxes, ha=ha, va="top", fontsize=fs, linespacing=1.35)


def title_bold(s):
    """Plain text escaped for a mathtext \\bf{} block."""
    return s.replace("_", r"\_").replace(" ", r"\ ").replace("%", r"\%").replace("-", "{-}")


def cent_x(classes):
    return np.array([0.5 * (lo + hi) for lo, hi in classes]), np.array([0.5 * (hi - lo) for lo, hi in classes])


def points(ax, classes, val, err, off=0.0, xerr=False, **kw):
    x, w = cent_x(classes)
    ok = np.isfinite(val)
    kw.setdefault("fmt", "o")
    kw.setdefault("markersize", 7)
    return ax.errorbar(x[ok] + off, val[ok], yerr=None if err is None else err[ok], xerr=w[ok] if xerr else None,
                       capsize=0, elinewidth=1.6, **kw)


def ratio_fig(figsize=(11, 10), hr=(3, 1.3)):
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 1, height_ratios=hr, hspace=0.05)
    ax, axr = fig.add_subplot(gs[0]), fig.add_subplot(gs[1], sharex=None)
    ax.tick_params(labelbottom=False)
    return fig, ax, axr


def finish_cent(ax, axr, xmax=N_CENT):
    for a in (ax, axr):
        if a is not None:
            a.set_xlim(0, xmax)
    if axr is not None:
        axr.axhline(0, color="gray", linestyle=":")
        axr.set_xlabel("Centrality [%]")
    else:
        ax.set_xlabel("Centrality [%]")


def tight_ylim(axs, top=0.3, pad=0.05):
    """Common y range of axs from their data (points and error bars) and 0, with the top fraction top left free for the
    text and legend."""
    axs = np.ravel(axs)
    lo = min(min(a.dataLim.y0 for a in axs), 0.0)
    hi = max(max(a.dataLim.y1 for a in axs), 0.0)
    lo -= pad * (hi - lo)
    for a in axs:
        a.set_ylim(lo, lo + (hi - lo) / (1 - top))


def headroom(ax, frac=1.6, bottom=None):
    lo, hi = ax.get_ylim()
    b = lo if bottom is None else bottom
    ax.set_ylim(b, b + (hi - b) * frac)


class Ctx:
    """What every plot needs: the SP object, the runs, the luminosity, the output dir and options. sel: the jet
    selection of the V, N, C and D2 plots (set per pass in main)."""

    def __init__(self, sp, inputs, lumi, out, win, save_pdf, windows):
        self.sp, self.inputs, self.runs, self.lumi = sp, inputs, inputs["runs"], lumi
        self.out, self.win, self.save_pdf, self.G = out, win, save_pdf, inputs["n_groups"]
        self.windows, self.sel = windows, NOMINAL
        self.dist = None                                        # the walk-through distributions (load_walk_dists)

    def header(self, ax, r=None, fontsize=13):
        add_header(ax, self.runs, RADII[r]["r"] if r else None, self.lumi, fontsize=fontsize)

    def save(self, fig, rel):
        fig.subplots_adjust(left=0.13, right=0.96, bottom=0.09, top=0.95)
        save_fig(fig, self.out / rel, self.save_pdf)
        plt.close(fig)

    @property
    def jk_line(self):
        return f"Errors: jackknife ({self.G} run groups)"

    @property
    def sfx(self):
        return SEL_SUFFIX[self.sel]

    @property
    def wtag(self):
        """File-name tag of the selected pT window, e.g. pt30_35."""
        return win_tag(*self.win)

    @property
    def wmask(self):
        return pt_mask(*self.win)

    def tline(self, r, sel=None):
        """The in-time line of sel (default: self.sel); empty for all jets."""
        if (sel or self.sel) != "tw":
            return ""
        w = self.windows.get(r)
        win = rf"$\in [{w[0]:.2f}, {w[1]:.2f}]$ ns" if w else "in the dijet window"
        return rf"In time: {T_CORR} {win}"


# Q: event terms
# ---------------------------------------------------------------------------------------------------------------------

def plot_q1(c):
    sp = c.sp
    hep.style.use("ATLAS")
    fig, ax, axr = ratio_fig()
    vals = {}
    for i, lv in enumerate(LEVELS):
        v, e = jk(sp.res(lv))
        vals[lv] = sp.res(lv)
        points(ax, CENT1, v * 1e4, e * 1e4, off=(i - 1) * 0.2, color=LEVEL_COLOR[lv], label=LEVEL_LABEL[lv], markersize=5)
    for lv in ("raw", "rec"):
        v, e = jk(div(vals[lv], vals["flat"]))
        points(axr, CENT1, v, e, color=LEVEL_COLOR[lv], markersize=5)
    ax.axhline(0, color="gray", linestyle=":")
    ax.set_ylabel(r"$\langle \mathrm{Re}(Q_{S} Q_{N}^{*}) \rangle \times 10^{4}$")
    headroom(ax, 1.5)
    t = info(ax, ["sEPD n = 2, opposite arms", *EVENT_LINES, c.jk_line])
    ax.legend(loc="upper right", fontsize=15, frameon=False)
    c.header(ax)
    axr.set_ylabel("Level / Flattened", fontsize=15)
    axr.set_ylim(-0.5, 1.5)
    finish_cent(ax, axr)
    axr.axhline(1, color="gray", linestyle="--")
    c.save(fig, "q_vectors/Q1_ref_levels.png")

    fig, ax, axr = ratio_fig()
    m = {}
    for i, (a, col) in enumerate((("S", "#e41a1c"), ("N", "#377eb8"))):
        m[a] = sp.ev_mean(EV[f"pQ{a}2"])[0]
        v, e = jk(m[a])
        points(ax, CENT1, v * 1e3, e * 1e3, off=(i - 0.5) * 0.25, color=col, markersize=5,
               label=rf"$\langle |Q_{{{a}}}|^{{2}} \rangle$ ({'south' if a == 'S' else 'north'})")
    v, e = jk(div(m["S"], m["N"]))
    points(axr, CENT1, v, e, color="black", markersize=5)
    ax.set_ylabel(r"$\langle |Q|^{2} \rangle \times 10^{3}$ (flattened)")
    headroom(ax, 1.4, bottom=0)
    info(ax, ["sEPD n = 2 arm scales", *EVENT_LINES])
    ax.legend(loc="upper right", fontsize=15, frameon=False)
    c.header(ax)
    axr.set_ylabel("S / N", fontsize=15)
    finish_cent(ax, axr)
    axr.axhline(1, color="gray", linestyle="--")
    lo = np.nanmin(v)
    hi = np.nanmax(v)
    axr.set_ylim(min(0.9, lo - 0.02), max(1.1, hi + 0.02))
    c.save(fig, "q_vectors/Q1_arm_scale.png")


def plot_q2_ref_imag(c):
    sp = c.sp
    hep.style.use("ATLAS")
    fig, ax, axr = ratio_fig()
    for i, lv in enumerate(("rec", "flat")):
        re = sp.ev_mean(RES_ROW[("re", lv)])[0]
        im = sp.ev_mean(RES_ROW[("im", lv)])[0]
        v, e = jk(div(im, re))
        points(ax, CENT1, v, e, off=(i - 0.5) * 0.25, color=LEVEL_COLOR[lv], markersize=5, label=LEVEL_LABEL[lv])
        # 10% classes: phase of the summed terms
        ph = np.arctan2(sp.ev_class(RES_ROW[("im", lv)], CENT10), sp.ev_class(RES_ROW[("re", lv)], CENT10))
        v, e = jk(ph)
        points(axr, CENT10, v, e, off=(i - 0.5) * 1.0, color=LEVEL_COLOR[lv], xerr=True)
    ax.axhline(0, color="gray", linestyle=":")
    ax.set_ylabel(r"$\mathrm{Im} / \mathrm{Re}\ \langle Q_{S} Q_{N}^{*} \rangle$")
    ax.set_ylim(-0.05, 0.2)
    info(ax, ["S-N event-plane rotation", *EVENT_LINES, c.jk_line])
    ax.legend(loc="upper right", fontsize=15, frameon=False)
    c.header(ax)
    axr.set_ylabel(r"Phase $2(\Psi_{S} - \Psi_{N})$", fontsize=14)
    axr.set_ylim(0, 0.15)
    finish_cent(ax, axr)
    c.save(fig, "q_vectors/Q2_ref_imag.png")


def plot_q2_jet_u(c, r):
    sp = c.sp
    hep.style.use("ATLAS")
    edges = np.array([10, 12, 14, 16, 18, 20, 25, 30, 35, 40, 50, 60, 80, 100, 130])
    fig, axs = plt.subplots(2, 1, figsize=(11, 10), sharex=True, gridspec_kw={"hspace": 0.05})
    x = 0.5 * (edges[1:] + edges[:-1])
    x[-1] = 115
    a = sum(sp.J[(MAIN, r, h, c.sel)][0] for h in HEMIS)                           # full sample, (rows, 60, 91)
    for ax, row, lab in ((axs[0], "ux", r"$\langle \cos 2\phi \rangle$"), (axs[1], "uy", r"$\langle \sin 2\phi \rangle$")):
        v, n = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = pt_mask(lo, np.inf if hi == edges[-1] else hi)
            s, nn = a[JR[row]][:, m].sum(), a[JR["cnt"]][:, m].sum()
            v.append(s / nn if nn else np.nan)
            n.append(nn)
        n = np.array(n, dtype=float)
        ax.errorbar(x, v, yerr=1 / np.sqrt(2 * np.where(n > 0, n, np.nan)), fmt="o", color=JET_COLOR[MAIN], markersize=6)
        ax.set_ylabel(lab)
        ax.axhline(0, color="gray", linestyle=":")
    axs[0].set_ylim(-0.06, 0.1)
    axs[1].set_ylim(-0.06, 0.06)
    info(axs[0], [f"Jet acceptance, 0-60%", JET_LABEL[MAIN], *EVENT_LINES, jet_line(r, 10), c.tline(r)], fs=14)
    c.header(axs[0], r)
    axs[1].set_xlabel(r"Jet $p_{T}^{\mathrm{calib}}$ [GeV] (last bin $\geq 100$)")
    axs[1].set_xlim(10, 130)
    c.save(fig, f"q_vectors/Q2_jet_u_{r}.png")


def plot_q2_imag_v2(c, r):
    sp = c.sp
    hep.style.use("ATLAS")
    fig, ax, axr = ratio_fig()
    m = c.wmask
    re = sp.v2(MAIN, r, m, CENT10, sel=c.sel)["avg"]
    im = sp.v2(MAIN, r, m, CENT10, part="im", sel=c.sel)["avg"]
    v, e = jk(re)
    points(ax, CENT10, v, e, color=JET_COLOR[MAIN], label="Re", xerr=True)
    v, e = jk(im)
    points(ax, CENT10, v, e, color=JET_COLOR[MAIN], mfc="white", label="Im")
    points(axr, CENT10, v / np.where(e > 0, e, np.nan), None, color=JET_COLOR[MAIN], mfc="white")
    ax.axhline(0, color="gray", linestyle=":")
    ax.set_ylabel(r"$\langle u\, Q_{\mathrm{opp}}^{*} \rangle / \sqrt{\langle Q_{S} Q_{N}^{*} \rangle}$")
    headroom(ax, 1.7)
    info(ax, ["Imaginary part", JET_LABEL[MAIN], *EVENT_LINES, jet_line(r, *c.win), c.tline(r), SP_LINE, c.jk_line], fs=14)
    ax.legend(loc="upper right", fontsize=13, frameon=False, ncol=1)
    c.header(ax, r)
    axr.set_ylabel(r"Im / $\sigma$", fontsize=15)
    axr.set_ylim(-4, 4)
    finish_cent(ax, axr)
    c.save(fig, f"q_vectors/Q2_imag_v2_{r}_{c.wtag}.png")


def plot_q2_ep_status(c):
    hep.style.use("ATLAS")
    h = c.inputs["sums"]["epstatus"]                                       # (60, 5)
    tot = h.sum(axis=1)
    fig, ax = plt.subplots(figsize=(11, 8))
    labels = ("0: calibrated", "1: zero charge", "2: cent. out of range", "3: no calibration", "4: non-finite Q")
    x = np.arange(N_CENT) + 0.5
    for k in range(5):
        f = div(h[:, k], tot)
        ok = f > 0
        if k == 0:
            f = 1 - f
            ok = f > 0
            lab = "not calibrated (1 - status 0)"
        else:
            lab = labels[k]
        if ok.any():
            ax.plot(x[ok], f[ok], "o-", markersize=5, label=lab)
    ax.set_yscale("log")
    ax.set_ylabel("Fraction of events")
    info(ax, ["ep_status after the Calo-MBD cut", r"$|z| < 10$ cm & MB, Good Calo-Cent",
              f"{fmt_n(tot.sum())} events, {fmt_n(h[:, 1:].sum())} with status > 0"], fs=14)
    ax.legend(loc="upper right", fontsize=13, frameon=False)
    c.header(ax)
    finish_cent(ax, None)
    ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] * 50)
    c.save(fig, "q_vectors/Q2_ep_status.png")


def run_means(ev, row):
    """Per run, 0-60%: event-weighted mean of an event profile."""
    return div(ev[:, row, SY].sum(-1), ev[:, row, SW].sum(-1))


def plot_q2_runs(c):
    hep.style.use("ATLAS")
    ev = c.inputs["per_run"]["ev"]
    runs = np.array(c.runs)
    fig, axs = plt.subplots(2, 1, figsize=(13, 10), sharex=True, gridspec_kw={"hspace": 0.06})
    for ax, a in zip(axs, ("S", "N")):
        for comp, col in (("x", "#e41a1c"), ("y", "#377eb8")):
            ax.plot(runs, run_means(ev, EV[f"pQ{comp}Raw_{a}"]), ".", color=col, markersize=3,
                    label=rf"$\langle Q_{{{comp}}} \rangle$ raw")
            ax.plot(runs, run_means(ev, EV[f"pQ{comp}_{a}"]), ".", color=col, alpha=0.35, markersize=3,
                    label=rf"$\langle Q_{{{comp}}} \rangle$ flattened")
        ax.axhline(0, color="gray", linestyle=":")
        ax.set_ylabel(rf"{'South' if a == 'S' else 'North'} $\langle Q \rangle$, 0-60%")
        ax.legend(loc="upper right", fontsize=12, frameon=False, ncol=2, markerscale=4)
    c.header(axs[0])
    axs[1].set_xlabel("Run")
    c.save(fig, "q_vectors/Q2_runs_q.png")

    fig, axs = plt.subplots(3, 1, figsize=(13, 12), sharex=True, gridspec_kw={"hspace": 0.06})
    i20 = slice(20, 40)
    re = div(ev[:, EV["pQSQN_re"], SY, i20].sum(-1), ev[:, EV["pQSQN_re"], SW, i20].sum(-1))
    n20 = ev[:, EV["pQSQN_re"], SW, i20].sum(-1)
    # per-run error of <Q_S Q_N*> from the profile spread
    y2 = ev[:, EV["pQSQN_re"], SY2, i20].sum(-1)
    err = np.sqrt(np.maximum(div(y2, n20) - re ** 2, 0) / np.where(n20 > 0, n20, np.nan))
    axs[0].errorbar(runs, re * 1e4, yerr=err * 1e4, fmt=".", color="black", markersize=3, elinewidth=0.6)
    tot = div(ev[:, EV["pQSQN_re"], SY, i20].sum(), n20.sum())
    axs[0].axhline(tot * 1e4, color="#e41a1c", linestyle="--", label=f"all runs: {tot * 1e4:.3f}")
    axs[0].set_ylabel(r"$\langle Q_{S} Q_{N}^{*} \rangle \times 10^{4}$, 20-40%", fontsize=15)
    axs[0].legend(loc="upper right", fontsize=13, frameon=False)
    ph = np.arctan2(ev[:, EV["pQSQN_im"], SY].sum(-1), ev[:, EV["pQSQN_re"], SY].sum(-1))
    axs[1].plot(runs, ph, ".", color="black", markersize=3)
    pall = np.arctan2(ev[:, EV["pQSQN_im"], SY].sum(), ev[:, EV["pQSQN_re"], SY].sum())
    axs[1].axhline(pall, color="#e41a1c", linestyle="--", label=f"all runs: {pall:.3f}")
    axs[1].axhline(0, color="gray", linestyle=":")
    axs[1].set_ylabel(r"Phase $2(\Psi_{S} - \Psi_{N})$, 0-60%", fontsize=15)
    axs[1].set_ylim(-1, 1)
    axs[1].legend(loc="upper right", fontsize=13, frameon=False)
    sn = div(run_means(ev, EV["pQS2"]), run_means(ev, EV["pQN2"]))
    axs[2].plot(runs, sn, ".", color="black", markersize=3)
    axs[2].axhline(1, color="gray", linestyle=":")
    axs[2].set_ylabel(r"$\langle |Q_{S}|^{2} \rangle / \langle |Q_{N}|^{2} \rangle$, 0-60%", fontsize=15)
    axs[2].set_xlabel("Run")
    c.header(axs[0])
    c.save(fig, "q_vectors/Q2_runs_ref.png")


# F: flow-failure events
# ---------------------------------------------------------------------------------------------------------------------

def plot_f1(c):
    hep.style.use("ATLAS")
    pr = c.inputs["per_run"]
    ff, ok = pr["ffail"].sum(0), pr["cent"].sum(0)
    fig, axs = plt.subplots(2, 1, figsize=(12, 11), gridspec_kw={"hspace": 0.3})
    frac = div(ff, ff + ok)
    x = np.arange(N_CENT) + 0.5
    axs[0].errorbar(x, frac, yerr=np.sqrt(np.maximum(ff, 0)) / np.where(ff + ok > 0, ff + ok, np.nan), fmt="o",
                    color="black", markersize=5)
    axs[0].set_yscale("log")
    axs[0].set_xlabel("Centrality [%]")
    axs[0].set_ylabel("Flow-failure fraction")
    axs[0].set_xlim(0, N_CENT)
    info(axs[0], [f"Flow-failure events: {fmt_n(ff.sum())} of {fmt_n(ff.sum() + ok.sum())}",
                  r"$|z| < 10$ cm & MB, Good Calo-Cent, calibrated sEPD $Q$"], x=0.96, ha="right", fs=14)
    c.header(axs[0])
    runs = np.array(c.runs)
    rf = div(pr["ffail"].sum(1), pr["ffail"].sum(1) + pr["cent"].sum(1))
    axs[1].plot(runs, rf, ".", color="black", markersize=3)
    axs[1].set_yscale("symlog", linthresh=1e-5)
    axs[1].set_xlabel("Run")
    axs[1].set_ylabel("Flow-failure fraction, 0-60%")
    c.save(fig, "flow_failure/F1_failure_events.png")

    for r in RADII:
        fig, ax = plt.subplots(figsize=(11, 8))
        nw = len(PT_WINDOWS)
        for it, (lo, hi) in enumerate(PT_WINDOWS):
            m = pt_mask(lo, hi)
            n_ok = sum(c.sp.J[("iternf", r, h, "all")][0, JR["cnt"]][:, m].sum(-1) for h in HEMIS)
            n_ff = sum(c.sp.F[(r, h)][0, FR["cnt"]][:, m].sum(-1) for h in HEMIS)
            a, b = to_classes(n_ff, 10), to_classes(n_ok, 10)
            f = div(a, a + b)
            e = np.sqrt(np.maximum(a, 0)) / np.where(a + b > 0, a + b, np.nan)
            points(ax, CENT10, np.where(f > 0, f, np.nan), e, off=(it - (nw - 1) / 2) * 0.8,
                   color=plt.cm.viridis(it / (nw - 1)), label=win_label(lo, hi))
        ax.set_yscale("log")
        ax.set_ylabel("No-flow jets in flow-failure events / all")
        info(ax, ["Jets lost by the flow-failure cut", ALL_JETS_LINE, r"$|z| < 10$ cm & MB, Good Calo-Cent, calibrated sEPD $Q$",
                  jet_line(r, 10).replace(r", $p_{T}^{\mathrm{calib}} \geq 10$ GeV", "")], fs=14)
        ax.legend(loc="upper right", fontsize=12, frameon=False, ncol=2)
        finish_cent(ax, None)
        ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] * 300)
        c.header(ax, r)
        c.save(fig, f"flow_failure/F1_failure_jets_{r}.png")

    lay, s = c.inputs["layout"], c.inputs["sums"]
    fig, axs = plt.subplots(1, 2, figsize=(18, 8))
    for ax, key, edges, xl in ((axs[0], "seeds", lay["seeds_edges"], "Seeds (flow subtraction)"),
                               (axs[1], "calov2", lay["calov2_edges"], r"$v_{2}^{\mathrm{calo}}$ (flow subtraction)")):
        for k, (lab, col) in enumerate((("OK", "black"), ("Flow failure", "#e41a1c"))):
            hv = s[key][k].sum(0)                                          # 0-60%, with y flow
            core = hv[1:-1]
            tot = hv.sum()
            if tot <= 0:
                continue
            ax.stairs(core / tot, edges, color=col, linewidth=2,
                      label=f"{lab}: {fmt_n(tot)} events" + (f", {hv[-1] / tot:.1%} overflow" if hv[-1] else ""))
        ax.set_yscale("log")
        ax.set_xlabel(xl)
        ax.set_ylabel("Fraction of events")
        ax.legend(loc="upper right", fontsize=13, frameon=False)
        c.header(ax)
    axs[0].set_xlim(0, 200)
    fig.subplots_adjust(wspace=0.25)
    save_fig(fig, c.out / "flow_failure/F1_seeds_calov2.png", c.save_pdf)
    plt.close(fig)


def plot_f2(c, r):
    sp = c.sp
    hep.style.use("ATLAS")
    m = c.wmask
    fig, ax, axr = ratio_fig()
    a = sp.v2("iternf", r, m, CENT10)["avg"]
    b = sp.v2("iternf", r, m, CENT10, ffail=True)["avg"]
    for i, (rows, lab, mfc) in enumerate(((a, "without flow-failure events (nominal)", None),
                                          (b, "with flow-failure events", "white"))):
        v, e = jk(rows)
        points(ax, CENT10, v, e, off=(i - 0.5) * 1.2, color=JET_COLOR["iternf"], mfc=mfc, label=lab, xerr=i == 0)
    v, e = jk(b - a)
    points(axr, CENT10, v, e, color="black", xerr=True)
    ax.set_ylabel(r"Jet $v_{2}\{\mathrm{SP}\}$")
    headroom(ax, 1.9, bottom=0)
    info(ax, [JET_LABEL["iternf"], ALL_JETS_LINE, r"$|z| < 10$ cm & MB, Good Calo-Cent, calibrated sEPD $Q$", jet_line(r, *c.win),
              SP_LINE, c.jk_line], fs=14)
    ax.legend(loc="upper right", fontsize=13, frameon=False)
    c.header(ax, r)
    axr.set_ylabel("With - without", fontsize=15)
    finish_cent(ax, axr)
    c.save(fig, f"flow_failure/F2_iternf_ffail_{r}_{c.wtag}.png")


# V: v2{SP}
# ---------------------------------------------------------------------------------------------------------------------

def draw_jets(ax, sp, r, mask, classes, xerr=True, sel=NOMINAL, **kw):
    """v2 of the main jets."""
    row = sp.v2(MAIN, r, mask, classes, sel=sel)["avg"]
    v, e = jk(row)
    points(ax, classes, v, e, color=JET_COLOR[MAIN], label=JET_LABEL[MAIN], xerr=xerr, **kw)
    return row


V1_EXTRA_WINDOWS = ((35, 40),)                             # V1 is made for the -b window and these


def plot_v1(c, r):
    sp = c.sp
    hep.style.use("ATLAS")
    m = c.wmask
    fig, ax = plt.subplots(figsize=(11, 10))
    v, e = jk(draw_jets(ax, sp, r, m, CENT10, sel=c.sel))
    ax.set_ylabel(r"Jet $v_{2}\{\mathrm{SP}\}$")
    finish_cent(ax, None)
    t = info(ax, [f"Jet v2 SP, R = {RADII[r]['r']:g}", JET_LABEL[MAIN], *EVENT_LINES, jet_line(r, *c.win), c.tline(r),
                  SP_LINE, c.jk_line], fs=19)
    c.header(ax, r, fontsize=19)
    fig.subplots_adjust(left=0.13, right=0.96, bottom=0.09, top=0.95)
    fig.canvas.draw()
    x, w = cent_x(CENT10)
    ok = np.isfinite(v)
    lo, hi = np.minimum(v[ok] - e[ok], 0), v[ok] + e[ok]                    # 0 always inside, full error bars
    fit_y(ax, np.r_[x[ok] - w[ok], x[ok] + w[ok]], np.r_[lo, lo], np.r_[hi, hi], top=[t])
    ax.axhline(0, color="gray", linestyle=":")
    c.save(fig, f"v2/V1_{r}_{c.wtag}.png")


def plot_v1_eta(c, r):
    sp = c.sp
    hep.style.use("ATLAS")
    m = c.wmask
    j = MAIN
    o = sp.v2(j, r, m, CENT10, sel=c.sel)
    fig, ax, axr = ratio_fig()
    spec = (("etapos", r"$\eta > 0$ with $Q_{S}$", "#4daf4a", "o"), ("etaneg", r"$\eta < 0$ with $Q_{N}$", "#984ea3", "s"),
            ("avg", "Both (jet-weighted)", "black", "o"), ("sf", r"$\sqrt{v_{2}^{\eta>0} v_{2}^{\eta<0}}$", "#ff7f00", "D"))
    for i, (k, lab, col, mk) in enumerate(spec):
        v, e = jk(o[k])
        points(ax, CENT10, v, e, off=(i - 1.5) * 0.9, color=col, label=lab, fmt=mk, xerr=k == "avg")
    v, e = jk(o["etapos"] - o["etaneg"])
    points(axr, CENT10, v, e, color="black", xerr=True)
    ax.set_ylabel(r"Jet $v_{2}\{\mathrm{SP}\}$")
    headroom(ax, 2.0, bottom=0)
    info(ax, [JET_LABEL[j], *EVENT_LINES, jet_line(r, *c.win), c.tline(r), c.jk_line], fs=14)
    ax.legend(loc="upper right", fontsize=13, frameon=False)
    c.header(ax, r)
    axr.set_ylabel(r"$v_{2}^{\eta>0} - v_{2}^{\eta<0}$", fontsize=15)
    finish_cent(ax, axr)
    c.save(fig, f"v2/V1_eta_{r}_{c.wtag}.png")


def side_lines(c, rs, legend=False):
    """The header and the selection as short lines, for a text column right of the axes (V2, V3). rs: the radii shown;
    legend: the radii are in a legend above the text (overlay), so no R line."""
    runs = c.runs
    lines = [f"{len(runs)} runs ({min(runs)}–{max(runs)})"]
    if c.lumi is not None:
        lines.append(rf"$\mathcal{{L}} = {c.lumi / 1e3:.2f}\ \mathrm{{nb}}^{{-1}}$")    # lumi is in ub^-1
    lines += ["", rf"$\bf{{{title_bold(JET_LABEL[MAIN])}\ jets}}$"]
    if not legend:
        lines += [", ".join(rf"$R = {RADII[r]['r']:g}$" for r in rs)]
    lines += ["", r"$|z| < 10$ cm & MB", "Good Calo-Cent", r"Calibrated sEPD $Q$", "No flow failure", V2_CUT["label"] or "", ""]
    if len(rs) == 1:
        lines += [rf"$|\eta| < {RADII[rs[0]]['eta_max']:g}$, $E > 0$"]
    else:
        lines += [rf"$|\eta| < {RADII[r]['eta_max']:g}$ ($R = {RADII[r]['r']:g}$)" for r in rs] + [r"$E > 0$"]
    if c.sel == "tw":
        lines += [rf"In time: {T_CORR}"]
        for r in rs:
            w = c.windows.get(r)
            win = rf"$\in [{w[0]:.2f}, {w[1]:.2f}]$ ns" if w else "in the dijet window"
            lines += [win + (rf" ($R = {RADII[r]['r']:g}$)" if len(rs) > 1 else "")]
    lines += ["", r"SP: $\eta_{\mathrm{jet}} > 0$ with $Q_{S}$,", r"$\eta_{\mathrm{jet}} < 0$ with $Q_{N}$", "",
              "Jackknife errors", f"({c.G} run groups)"]
    return lines


V2_YLIM = (-0.2, 0.5)                                      # V2 / V3: the last windows' large errors are clipped
# one radius: the jet colour; the overlay: R = 0.2 filled red circles, R = 0.3 filled blue squares
R_STYLE = {"r02": {"color": "#e41a1c", "fmt": "o", "mfc": None}, "r03": {"color": "#377eb8", "fmt": "s", "mfc": None}}


def side_column(fig, c, rs, handles, fontsize, x=0.765, top=0.93):
    """The text column right of the axes; for an overlay, a legend of the radii first and the text under it."""
    if len(rs) > 1:
        leg = fig.legend(handles, [rf"$R = {RADII[r]['r']:g}$" for r in rs], loc="upper left", bbox_to_anchor=(x - 0.008, top),
                         fontsize=fontsize, frameon=False, handletextpad=0.3, borderaxespad=0)
        fig.canvas.draw()
        top = leg.get_window_extent().transformed(fig.transFigure.inverted()).y0 - 0.01
    fig.text(x, top, "\n".join(side_lines(c, rs, legend=len(rs) > 1)), fontsize=fontsize, va="top", ha="left",
             linespacing=1.35)


def v2_tag(rs):
    return "_".join(rs)


def plot_v2_windows(c, rs):
    """V1 for every pT window; rs: one radius, or both overlaid."""
    sp = c.sp
    hep.style.use("ATLAS")
    fig, axs = plt.subplots(2, 4, figsize=(26, 14), sharex=True, sharey=True, gridspec_kw={"hspace": 0.2, "wspace": 0.05})
    handles = []
    for ax, (lo, hi) in zip(axs.flat, PT_WINDOWS):
        for i, r in enumerate(rs):
            v, e = jk(sp.v2(MAIN, r, pt_mask(lo, hi), CENT10, sel=c.sel)["avg"])
            st = R_STYLE[r] if len(rs) > 1 else {"color": JET_COLOR[MAIN], "fmt": "o", "mfc": None}
            off = (i - (len(rs) - 1) / 2) * 1.6
            h = points(ax, CENT10, v, e, off=off, xerr=i == 0, markersize=9 if len(rs) > 1 else 7, **st)
            if ax is axs.flat[0]:
                handles.append(h)
        ax.axhline(0, color="gray", linestyle=":")
        ax.set_title(win_label(lo, hi), fontsize=26, pad=10)                 # above the axes: never on the points
    for ax in axs[-1]:
        ax.set_xlabel("Centrality [%]", fontsize=26)
        ax.set_xlim(0, N_CENT)
    for ax in axs[:, 0]:
        ax.set_ylabel(r"Jet $v_{2}\{\mathrm{SP}\}$", fontsize=28)
    for ax in axs.flat:
        ax.tick_params(labelsize=20)
        ax.set_xticks([10, 20, 30, 40, 50])                                # no 0 / 60 labels running into the next panel
    axs[0, 0].set_ylim(*V2_YLIM)
    fig.subplots_adjust(left=0.065, right=0.75, bottom=0.08, top=0.92)
    side_column(fig, c, rs, handles, 29 if len(rs) == 1 else 25)       # the header in the column too
    save_fig(fig, c.out / f"v2/V2_{v2_tag(rs)}_ptwindows.png", c.save_pdf)
    plt.close(fig)


def plot_v3(c, rs):
    """v2 vs pT window per 20% class; rs: one radius, or both overlaid."""
    sp = c.sp
    hep.style.use("ATLAS")
    fig, axs = plt.subplots(1, 3, figsize=(26, 12 if len(rs) == 1 else 13.5), sharey=True, gridspec_kw={"wspace": 0.05})
    x, xw = win_x()
    handles = []
    for ax, cl in zip(axs, CENT20):
        for i, r in enumerate(rs):
            v, e = np.full(len(PT_WINDOWS), np.nan), np.full(len(PT_WINDOWS), np.nan)
            for k, (lo, hi) in enumerate(PT_WINDOWS):
                v[k], e[k] = jk(sp.v2(MAIN, r, pt_mask(lo, hi), (cl,), sel=c.sel)["avg"][:, 0])
            ok = np.isfinite(v)
            st = R_STYLE[r] if len(rs) > 1 else {"color": JET_COLOR[MAIN], "fmt": "o", "mfc": None}
            off = (i - (len(rs) - 1) / 2) * 0.8
            h = ax.errorbar(x[ok] + off, v[ok], yerr=e[ok], xerr=xw[ok] if i == 0 else None, markersize=9, elinewidth=2, **st)
            if ax is axs[0]:
                handles.append(h)
        ax.axhline(0, color="gray", linestyle=":")
        ax.set_xlim(PT_WINDOWS[0][0], PT_WINDOWS[-1][1])
        ax.set_xticks([20, 30, 40, 50])                                    # no 10 / 60 labels running into the next panel
        ax.set_xlabel(r"Jet $p_{T}^{\mathrm{calib}}$ [GeV]", fontsize=26)
        ax.tick_params(labelsize=20)
        ax.set_title(f"{cl[0]}-{cl[1]}%", fontsize=28, weight="bold", pad=10)
    axs[0].set_ylabel(r"Jet $v_{2}\{\mathrm{SP}\}$", fontsize=28)
    axs[0].set_ylim(*V2_YLIM)
    fig.subplots_adjust(left=0.065, right=0.75, bottom=0.09, top=0.92)
    side_column(fig, c, rs, handles, 26 if len(rs) == 1 else 24)
    save_fig(fig, c.out / f"v2/V3_{v2_tag(rs)}_ptbins.png", c.save_pdf)
    plt.close(fig)


def plot_v4(c, r):
    sp = c.sp
    hep.style.use("ATLAS")
    fig, axs = plt.subplots(2, 3, figsize=(22, 12), sharex=True, gridspec_kw={"hspace": 0.06, "wspace": 0.22})
    t, tw = win_x()
    j = MAIN
    for col, cl in enumerate(CENT20):
        v, e, nv = [], [], []
        for lo, hi in PT_WINDOWS:
            o = sp.v2(j, r, pt_mask(lo, hi), (cl,), sel=c.sel)
            vv, ee = jk(o["avg"][:, 0])
            v.append(vv)
            e.append(ee)
            nv.append(o["naive"][0] if "naive" in o else np.nan)
        v, e, nv = map(np.array, (v, e, nv))
        axs[0, col].errorbar(t, v, yerr=e, xerr=tw, fmt="o", color=JET_COLOR[j], label=JET_LABEL[j], markersize=7)
        axs[1, col].plot(t, e, "o-", color=JET_COLOR[j], label="jackknife")
        axs[1, col].plot(t, nv, "o--", color=JET_COLOR[j], alpha=0.5, mfc="white", label="naive (per jet)")
        axs[0, col].text(0.05, 0.94, f"{cl[0]}-{cl[1]}%", transform=axs[0, col].transAxes, fontsize=20, va="top", weight="bold")
        axs[0, col].axhline(0, color="gray", linestyle=":")
        tight_ylim(axs[0, col], top=0.25)
        axs[1, col].set_yscale("log")
        axs[1, col].set_xlim(PT_WINDOWS[0][0], PT_WINDOWS[-1][1])
        axs[1, col].set_xlabel(r"Jet $p_{T}^{\mathrm{calib}}$ [GeV]")
    axs[0, 0].set_ylabel(r"Jet $v_{2}\{\mathrm{SP}\}$")
    axs[1, 0].set_ylabel(r"Stat. error on $v_{2}$")
    axs[0, 2].legend(loc="upper right", fontsize=13, frameon=False)
    axs[1, 2].legend(loc="upper left", fontsize=11, frameon=False)
    c.header(axs[0, 2], r)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.08, top=0.95)
    save_fig(fig, c.out / f"v2/V4_{r}.png", c.save_pdf)
    plt.close(fig)


# N1, C1
# ---------------------------------------------------------------------------------------------------------------------

def plot_n1(c, r):
    sp = c.sp
    hep.style.use("ATLAS")
    m = c.wmask
    j = MAIN
    fig, ax, axr = ratio_fig()
    o = sp.v2(j, r, m, CENT10, sel=c.sel)["avg"]
    s = sp.v2(j, r, m, CENT10, pairing="same", sel=c.sel)["avg"]
    for i, (rows, lab, mfc) in enumerate(((o, r"Opposite side ($\eta \cdot \eta_{\mathrm{arm}} < 0$)", None),
                                          (s, r"Same side ($\eta \cdot \eta_{\mathrm{arm}} > 0$)", "white"))):
        v, e = jk(rows)
        points(ax, CENT10, v, e, off=(i - 0.5) * 1.2, color=JET_COLOR[j], mfc=mfc, label=lab, xerr=i == 0)
    v, e = jk(s - o)
    points(axr, CENT10, v, e, color="black", xerr=True)
    ax.set_ylabel(r"Jet $v_{2}\{\mathrm{SP}\}$")
    headroom(ax, 1.9, bottom=0)
    info(ax, [JET_LABEL[j], *EVENT_LINES, jet_line(r, *c.win), c.tline(r), c.jk_line], fs=14)
    ax.legend(loc="upper right", fontsize=13, frameon=False)
    c.header(ax, r)
    axr.set_ylabel("Same - opposite", fontsize=15)
    finish_cent(ax, axr)
    c.save(fig, f"nonflow/N1_{r}_{c.wtag}.png")


def plot_c1(c, r):
    sp = c.sp
    hep.style.use("ATLAS")
    m = c.wmask
    j = MAIN
    fig, ax, axr = ratio_fig()
    levels = LEVELS if c.sel == "all" else ("rec", "flat")
    rows = {lv: sp.v2(j, r, m, CENT10, level=lv, sel=c.sel)["avg"] for lv in levels}
    for i, lv in enumerate(levels):
        v, e = jk(rows[lv])
        points(ax, CENT10, v, e, off=(i - 1) * 1.0, color=LEVEL_COLOR[lv], label=LEVEL_LABEL[lv], xerr=lv == "flat")
    for lv in levels[:-1]:
        v, e = jk(div(rows[lv], rows["flat"]))
        points(axr, CENT10, v, e, color=LEVEL_COLOR[lv], xerr=True)
    ax.set_ylabel(r"Jet $v_{2}\{\mathrm{SP}\}$")
    headroom(ax, 1.9)
    info(ax, [JET_LABEL[j], *EVENT_LINES, jet_line(r, *c.win), c.tline(r), SP_LINE, c.jk_line], fs=14)
    ax.legend(loc="upper right", fontsize=14, frameon=False)
    c.header(ax, r)
    axr.set_ylabel("Level / Flattened", fontsize=15)
    finish_cent(ax, axr)
    axr.axhline(1, color="gray", linestyle="--")
    axr.set_ylim(0.8, 1.2)
    c.save(fig, f"q_levels/C1_levels_{r}_{c.wtag}.png")


# D1: distributions
# ---------------------------------------------------------------------------------------------------------------------

def plot_d1(c):
    hep.style.use("ATLAS")
    lay, sp = c.inputs["layout"], c.sp
    h = c.inputs["sums"]["qsqn"]                                           # (6, y + 2)
    edges = lay["qsqn_edges"]
    mean = sp.ev_class(EV["pQSQN_re"], CENT10)[0]
    fig, axs = plt.subplots(1, 2, figsize=(20, 8), gridspec_kw={"wspace": 0.2})
    for k, cl in enumerate(CENT10):
        col = plt.cm.viridis(k / 5)
        tot = h[k].sum()
        w = np.diff(edges)
        for ax in axs:
            ax.stairs(h[k, 1:-1] / tot / w, edges, color=col, linewidth=1.8,
                      label=f"{cl[0]}-{cl[1]}%: mean {mean[k] * 1e4:.2f}e-4" + (f", {(h[k, 0] + h[k, -1]) / tot:.1e} outside" if h[k, 0] + h[k, -1] else ""))
            ax.axvline(mean[k], color=col, linestyle="--", linewidth=1.2)
    axs[0].set_yscale("log")
    axs[1].set_xlim(-0.003, 0.003)
    for ax in axs:
        ax.set_xlabel(r"$\mathrm{Re}(Q_{S} Q_{N}^{*})$ per event (flattened)")
        ax.set_ylabel("Probability density")
        c.header(ax)
    axs[0].legend(loc="upper right", fontsize=12, frameon=False)
    axs[1].text(0.04, 0.96, "Dashed: exact mean (profile)", transform=axs[1].transAxes, va="top", fontsize=14)
    save_fig(fig, c.out / "distributions/D1_qsqn.png", c.save_pdf)
    plt.close(fig)

    edges = lay["uq_edges"]
    w = np.diff(edges)
    for j in (MAIN,):
        for r in RADII:
            fig, axs = plt.subplots(2, 4, figsize=(24, 11), gridspec_kw={"hspace": 0.3, "wspace": 0.25})
            for ax, (lo, hi) in zip(axs.flat, DIST_PT):
                hv = c.inputs["uq"][(j, r, lo)].reshape(3, 2, -1).sum(axis=1)  # 10% -> 20% classes
                for k, cl in enumerate(CENT20):
                    col = ("#1b9e77", "#d95f02", "#7570b3")[k]
                    tot = hv[k].sum()
                    if tot <= 0:
                        continue
                    num = sum(sp.jet_sums(j, r, h, f"re_{OPP[h]}", pt_mask(lo, hi))[0][0, cl[0]:cl[1]].sum() for h in HEMIS)
                    n = sum(sp.jet_sums(j, r, h, f"re_{OPP[h]}", pt_mask(lo, hi))[1][0, cl[0]:cl[1]].sum() for h in HEMIS)
                    ax.stairs(hv[k, 1:-1] / tot / w, edges, color=col, linewidth=1.6,
                              label=f"{cl[0]}-{cl[1]}%: {fmt_n(tot)}, mean {num / n * 1e3:.2f}e-3")
                    ax.axvline(num / n, color=col, linestyle="--", linewidth=1.2)
                ax.set_yscale("log")
                ax.set_title(rf"${lo} \leq p_{{T}}^{{\mathrm{{calib}}}} < {hi}$ GeV", fontsize=16)
                ax.set_xlabel(r"$\mathrm{Re}(u\, Q_{\mathrm{opp}}^{*})$ per jet", fontsize=14)
                ax.legend(loc="lower center", fontsize=10, frameon=False)
            axs.flat[-1].axis("off")
            axs.flat[-1].text(0.05, 0.9, "\n".join([JET_LABEL[j] + f", R = {RADII[r]['r']:g}", ALL_JETS_LINE, *EVENT_LINES,
                                                    SP_LINE, "Dashed: exact mean (profile)"]),
                              transform=axs.flat[-1].transAxes, va="top", fontsize=14)
            fig.subplots_adjust(left=0.05, right=0.98, bottom=0.07, top=0.95)
            save_fig(fig, c.out / f"distributions/D1_uq_{r}.png", c.save_pdf)
            plt.close(fig)


D1_MAIN_PT = ((10, 15), (30, 40), (40, 60))


def plot_d1_uq_main(c, r):
    """Re(u Q_opp*) per jet for three pT classes (10-15 GeV for contrast, and 30-40 and 40-60 GeV), per 20% class,
    with the exact mean, the RMS and a Gaussian of the same mean and RMS. All jets: the macro stores these for all jets only."""
    hep.style.use("ATLAS")
    edges = c.inputs["layout"]["uq_edges"]
    yc, w = 0.5 * (edges[1:] + edges[:-1]), np.diff(edges)
    cols = ("#1b9e77", "#d95f02", "#7570b3")
    fig, axs = plt.subplots(1, 3, figsize=(22, 8), gridspec_kw={"wspace": 0.22})
    for ax, (lo, hi) in zip(axs, D1_MAIN_PT):
        hv = c.inputs["uq"][(MAIN, r, lo)].reshape(3, 2, -1).sum(axis=1)                # 10% -> 20% classes
        for k, cl in enumerate(CENT20):
            core = hv[k, 1:-1]
            tot = core.sum()
            if tot <= 0:
                continue
            num = sum(c.sp.jet_sums(MAIN, r, h, f"re_{OPP[h]}", pt_mask(lo, hi))[0][0, cl[0]:cl[1]].sum() for h in HEMIS)
            n = sum(c.sp.jet_sums(MAIN, r, h, f"re_{OPP[h]}", pt_mask(lo, hi))[1][0, cl[0]:cl[1]].sum() for h in HEMIS)
            mean = num / n
            rms = np.sqrt((core * (yc - (core * yc).sum() / tot) ** 2).sum() / tot)
            ax.stairs(core / tot / w, edges, color=cols[k], linewidth=1.8,
                      label=f"{cl[0]}-{cl[1]}%: mean {mean * 1e3:.2f}e-3, RMS {rms:.3f}")
            xx = np.linspace(edges[0], edges[-1], 400)
            ax.plot(xx, np.exp(-0.5 * ((xx - mean) / rms) ** 2) / (rms * np.sqrt(2 * np.pi)), color=cols[k], lw=1, ls=":")
            ax.axvline(mean, color=cols[k], linestyle="--", linewidth=1.2)
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 1e5)
        ax.set_xlim(-0.3, 0.3)
        ax.text(0.03, 0.96, rf"${lo} \leq p_{{T}}^{{\mathrm{{calib}}}} < {hi}$ GeV", transform=ax.transAxes, va="top",
                fontsize=18, weight="bold")
        ax.set_xlabel(r"$\mathrm{Re}(u\, Q_{\mathrm{opp}}^{*})$ per jet", fontsize=16)
        ax.legend(loc="upper right", fontsize=11, frameon=False)
    axs[0].set_ylabel("Probability density")
    axs[0].text(0.03, 0.86, "\n".join([JET_LABEL[MAIN] + f", R = {RADII[r]['r']:g}", ALL_JETS_LINE,
                                       "Dashed: exact mean (profile)", "Dotted: Gaussian, same mean and RMS"]),
                transform=axs[0].transAxes, va="top", fontsize=12)
    c.header(axs[2], r)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.13, top=0.93)
    save_fig(fig, c.out / f"distributions/D1_uq_main_{r}.png", c.save_pdf)
    plt.close(fig)


def plot_v0_terms(c, r):
    """The two terms of the SP per 10% class in the pT window: the jet numerator Re<u Q_opp*> per eta half, and the
    reference flow sqrt(Re<Q_S Q_N*>), jet-weighted over the 1% bins of the class (v2 is their ratio per 1% bin)."""
    sp = c.sp
    hep.style.use("ATLAS")
    m = c.wmask
    fig, axs = plt.subplots(2, 1, figsize=(11, 11), sharex=True, gridspec_kw={"hspace": 0.06})
    res = sp.res()                                                                   # (G+1, 60)
    sq = np.sqrt(np.where(res > 0, res, np.nan))
    ntot, rw = 0, 0
    for i, (h, lab, col, mk) in enumerate((("etapos", r"$\eta > 0$ jets: $\mathrm{Re}\langle u\, Q_{S}^{*} \rangle$", "#4daf4a", "o"),
                                           ("etaneg", r"$\eta < 0$ jets: $\mathrm{Re}\langle u\, Q_{N}^{*} \rangle$", "#984ea3", "s"))):
        s, n = sp.jet_sums(MAIN, r, h, f"re_{OPP[h]}", m, sel=c.sel)
        num = np.stack([div(s[:, idx].sum(-1), n[:, idx].sum(-1)) for idx in cls_idx(CENT10)], axis=-1)
        v, e = jk(num)
        points(axs[0], CENT10, v * 1e3, e * 1e3, off=(i - 0.5) * 1.0, color=col, fmt=mk, label=lab, xerr=i == 0)
        ntot = ntot + n
        rw = rw + np.where(n > 0, n * np.nan_to_num(sq), 0.0)
    ref = np.stack([div(rw[:, idx].sum(-1), ntot[:, idx].sum(-1)) for idx in cls_idx(CENT10)], axis=-1)
    v, e = jk(ref)
    points(axs[1], CENT10, v * 1e2, e * 1e2, color="black", xerr=True,
           label=r"$\sqrt{\mathrm{Re}\langle Q_{S} Q_{N}^{*} \rangle}$, jet-weighted")
    axs[0].set_ylabel(r"Numerator $\times 10^{3}$")
    axs[1].set_ylabel(r"Reference flow $\times 10^{2}$")
    for ax in axs:
        ax.axhline(0, color="gray", linestyle=":")
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(lo, 0), hi + 0.9 * (hi - min(lo, 0)))
        ax.legend(loc="upper right", fontsize=14, frameon=False)
    info(axs[0], ["The two SP terms", JET_LABEL[MAIN], jet_line(r, *c.win), c.tline(r), c.jk_line], fs=13)
    axs[1].text(0.04, 0.95, r"$v_{2} = $ numerator / reference flow, per 1% bin", transform=axs[1].transAxes, va="top", fontsize=14)
    c.header(axs[0], r)
    finish_cent(axs[1], None)
    fig.subplots_adjust(left=0.13, right=0.96, bottom=0.08, top=0.95)
    save_fig(fig, c.out / f"v2/V0_terms_{r}_{c.wtag}.png", c.save_pdf)
    plt.close(fig)


# S: step-by-step walk-through from the inputs to v2 vs centrality (one radius, the pT window, the nominal jets)
# ---------------------------------------------------------------------------------------------------------------------

X1 = np.arange(N_CENT) + 0.5                                # 1% bin centers
HALF_STYLE = {"etapos": (r"$\eta > 0$ jets, with $Q_{S}$", "#4daf4a", "o"), "etaneg": (r"$\eta < 0$ jets, with $Q_{N}$", "#984ea3", "s")}
CLASS_COLOR = "#e41a1c"


WALK_BINS = (5, 20, 40)                                    # the 1% bins (low edge) whose distributions S2d and S3d show
WALK_CACHE_VERSION = 1


def load_walk_dist(task):
    """Per run: the distributions behind the averages, per 1% bin: Re(Q_S Q_N*) per event (60, y + 2) and Re(u Q_opp*) per
    jet of MAIN per radius and DIST_PT class (all jets, both eta halves; 60, y + 2)."""
    run, path, _ = task
    try:
        with uproot.open(path) as f:
            d = {"qsqn": f["h2QSQN_re"].values(flow=True)[1:-1].astype(np.float64)}
            for r in RADII:
                for lo, hi in DIST_PT:
                    d[(r, lo)] = f[f"h2uQ_re_{MAIN}_{r}_pt_{lo}_{hi}"].values(flow=True)[1:-1].astype(np.float64)
    except Exception as e:                                                       # noqa: BLE001
        print(f"Warning: run {run}: {e}")
        return run, None
    return run, d


def load_walk_dists(tasks, n_jobs, cache_dir, refresh):
    """The walk-through distributions summed over all runs, with their own cache (cache_dir None: no cache)."""
    path = None if cache_dir is None else cache_dir / f"walkdist_v{WALK_CACHE_VERSION}_{cache_key(tasks, 0)}.pkl"
    if path is not None and path.exists() and not refresh:
        with path.open("rb") as f:
            return pickle.load(f)
    out = {}
    ex = concurrent.futures.ProcessPoolExecutor(max_workers=n_jobs) if n_jobs > 1 else None
    it = ex.map(load_walk_dist, tasks, chunksize=4) if ex else map(load_walk_dist, tasks)
    for _, d in it:
        if d is not None:
            for k, v in d.items():
                out[k] = out[k] + v if k in out else v
    if ex:
        ex.shutdown()
    with uproot.open(tasks[0][1]) as f:
        out["qsqn_edges"] = f["h2QSQN_re"].axis(1).edges()
        out["uq_edges"] = f[f"h2uQ_re_{MAIN}_r02_pt_10_15"].axis(1).edges()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Saved the walk-through distributions {path}")
    return out


def walk_terms(c, r):
    """Every number of the walk-through, per 1% bin (G+1 rows each): events, reference flow, per eta half the jets, the
    numerator and v2, and v2 of both halves; per 10% class the jets and v2."""
    sp, m = c.sp, c.wmask
    t = {"events": sp.E[0, EV["pQSQN_re"], SW], "ref": sp.res()}
    with np.errstate(invalid="ignore"):
        t["sqrt_ref"] = np.sqrt(np.where(t["ref"] > 0, t["ref"], np.nan))
    o = sp.v2(MAIN, r, m, CENT1, sel=c.sel)
    for h in HEMIS:
        s, n = sp.jet_sums(MAIN, r, h, f"re_{OPP[h]}", m, sel=c.sel)
        t[f"n_{h}"], t[f"num_{h}"], t[f"v2_{h}"] = n[0], np.where(n > 0, div(s, n), np.nan), np.where(n > 0, o[h], np.nan)
    t["n"] = t["n_etapos"] + t["n_etaneg"]
    t["v2"] = np.where(t["n"] > 0, o["avg"], np.nan)
    oc = sp.v2(MAIN, r, m, CENT10, sel=c.sel)
    t["cls_v2"], t["cls_n"] = oc["avg"], oc["n"]
    # the class value is the jet-weighted mean of the 1% values: check it against SP.v2 per class
    for k, (lo, hi) in enumerate(CENT10):
        n, v = t["n"][lo:hi], t["v2"][0, lo:hi]
        ok = n > 0
        assert np.isclose((n[ok] * v[ok]).sum() / n[ok].sum(), t["cls_v2"][0, k]), "walk-through: class average mismatch"
    return t


FS_INFO = 17                                                # walk-through text sizes: single plots
FS_LEG = 16
FS_PANEL = 16                                               # multi-panel figures (22 in wide)


def walk_text(c, r, title, extra=()):
    tl = c.tline(r)
    return [title, f"{JET_LABEL[MAIN]} jets" + (", i" + tl[1:] if tl else ""), jet_line(r, *c.win), *extra]


def fit_y(ax, x, ylo, yhi, top=(), bottom=(), log=False, zero=False, pad=0.03):
    """Set the smallest y range in which every data point (x, [ylo, yhi]) stays inside the axes and clear of the artists
    (text, legends) of top (anchored at the top) and bottom: a point must be below (above) an artist only where it lies
    under (over) it in x. The figure must be drawn first (fig.canvas.draw()) with its final layout; artists in axes
    coordinates keep their place when the range changes. zero: the range starts at 0."""
    r = ax.figure.canvas.get_renderer()
    ab = ax.get_window_extent(r)
    inv = ax.transData.inverted()
    x, ylo, yhi = (np.asarray(a, dtype=float).ravel() for a in np.broadcast_arrays(x, ylo, yhi))
    if log:
        ok = (ylo > 0) & (yhi > 0)
        x, ylo, yhi = x[ok], np.log10(ylo[ok]), np.log10(yhi[ok])
    ok = np.isfinite(x) & np.isfinite(ylo) & np.isfinite(yhi)
    x, ylo, yhi = x[ok], ylo[ok], yhi[ok]
    u = np.full(x.shape, 1 - pad)                     # highest allowed axes fraction of each point
    l = np.full(x.shape, pad)                         # lowest
    for arts, side in ((top, 1), (bottom, -1)):
        for a in arts:
            bb = a.get_window_extent(r)
            x0, x1 = sorted(inv.transform([(bb.x0, 0), (bb.x1, 0)])[:, 0])
            dx = 0.01 * abs(np.diff(ax.get_xlim())[0])
            under = (x >= x0 - dx) & (x <= x1 + dx)
            if side == 1:
                u[under] = np.minimum(u[under], (bb.y0 - ab.y0) / ab.height - pad)
            else:
                l[under] = np.maximum(l[under], (bb.y1 - ab.y0) / ab.height + pad)
    if zero:
        lo_ = 0.0
        span = np.max(yhi / np.maximum(u, 0.05))
    else:
        dd = yhi[:, None] - ylo[None, :]
        den = np.maximum(u[:, None] - l[None, :], 0.05)
        span = max(np.max(dd / den), 1e-12)
        lo_ = np.max(yhi - u * span)
    yl = np.array([lo_, lo_ + span])
    ax.set_ylim(*(10 ** yl if log else yl))


def plot_s1(c, r, t):
    """Step 1: the jets that enter. Left: pT_calib spectrum, all and in-time jets, with the pT window. Right: the in-time
    jets of the window per 1% bin, per eta half."""
    hep.style.use("ATLAS")
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(22, 8.5), gridspec_kw={"wspace": 0.22})
    for sel, ls in (("all", "--"), ("tw", "-")):
        n = jet_counts(c, MAIN, r, sel).sum(0)[:-1]                              # 0-60%, 10-100 GeV (no overflow)
        axl.stairs(n, np.append(PT_LO[:-1], 100), color="black", linestyle=ls, linewidth=1.8, label=SEL_LABEL[sel])
    axl.axvspan(*c.win, color="#fdd0a2", alpha=0.6, lw=0, zorder=0)
    for x in c.win:
        axl.axvline(x, color="#d95f02", lw=2, zorder=1)
    axl.set_yscale("log")
    axl.set_xlim(10, 100)
    axl.set_xlabel(r"$p_{T}^{\mathrm{calib}}$ [GeV]")
    axl.set_ylabel("Jets per GeV, 0-60%")
    ntw = jet_counts(c, MAIN, r, "tw")[:, c.wmask].sum()
    tl = info(axl, ["Step 1: select the jets", JET_LABEL[MAIN], rf"Jets: $|\eta| < {RADII[r]['eta_max']:g}$, $E > 0$",
                    c.tline(r, "tw"), f"Shaded: {win_label(*c.win)}, {fmt_n(ntw)} in-time jets"],
              x=0.97, ha="right", fs=FS_INFO)
    axl.legend(loc="lower left", fontsize=FS_LEG, frameon=False)
    for i, h in enumerate(HEMIS):
        lab, col, _ = HALF_STYLE[h]
        axr.stairs(t[f"n_{h}"], np.arange(N_CENT + 1), color=col, linewidth=2, label=lab)
    axr.set_ylabel("In-time jets per 1% centrality bin")
    finish_cent(axr, None)
    tot = [t["n"][lo:hi].sum() for lo, hi in CENT20]
    tr = info(axr, ["Jets per 1% bin and eta half", jet_line(r, *c.win), c.tline(r),
                    "0-20 / 20-40 / 40-60%: " + " / ".join(fmt_n(x) for x in tot) + " jets",
                    "Centrality 0 (first bin) never occurs"], fs=FS_INFO)
    leg = axr.legend(loc="upper right", fontsize=FS_LEG, frameon=False)
    c.header(axr, r)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.13, top=0.93)
    fig.canvas.draw()
    n_all = jet_counts(c, MAIN, r, "all").sum(0)[:-1]
    xe = np.append(PT_LO[:-1], 100)
    fit_y(axl, np.r_[xe[:-1], xe[1:]], np.r_[n_all, n_all], np.r_[n_all, n_all], top=[tl], log=True)
    nr = np.maximum(t["n_etapos"], t["n_etaneg"])
    fit_y(axr, np.r_[X1 - 0.5, X1 + 0.5], 0, np.r_[nr, nr], top=[tr, leg], zero=True)
    save_fig(fig, c.out / f"walkthrough/S1_jets_{r}_{c.wtag}.png", c.save_pdf)
    plt.close(fig)


def plot_s2(c, t):
    """Step 2: the reference flow per 1% bin, from all selected events (no jets): Re<Q_S Q_N*> and its square root."""
    hep.style.use("ATLAS")
    fig, axs = plt.subplots(2, 1, figsize=(11, 11), sharex=True, gridspec_kw={"hspace": 0.06})
    rng = []
    for ax, key, unit in ((axs[0], "ref", 1e4), (axs[1], "sqrt_ref", 1e2)):
        v, e = jk(t[key])
        ax.errorbar(X1, v * unit, yerr=e * unit, fmt="o", color="black", markersize=5, elinewidth=1.4)
        rng.append((v + e) * unit)
    axs[0].set_ylabel(r"$\mathrm{Re}\langle Q_{S} Q_{N}^{*} \rangle \times 10^{4}$")
    axs[1].set_ylabel(r"$v_{2}^{\mathrm{ref}} = \sqrt{\mathrm{Re}\langle Q_{S} Q_{N}^{*} \rangle} \times 10^{2}$")
    nev = t["events"].sum()
    t0 = info(axs[0], ["Step 2: reference flow per 1% bin", *EVENT_LINES,
                       rf"Mean over all {nev / 1e9:.2f} B selected events (no jets)",
                       "Errors: jackknife (too small to see)"], fs=FS_INFO)
    t1 = axs[1].text(0.04, 0.95, "The denominator of every jet in the bin", transform=axs[1].transAxes, va="top", fontsize=FS_INFO)
    c.header(axs[0])
    finish_cent(axs[1], None)
    fig.subplots_adjust(left=0.13, right=0.96, bottom=0.08, top=0.95)
    fig.canvas.draw()
    fit_y(axs[0], X1, 0, rng[0], top=[t0], zero=True)
    fit_y(axs[1], X1, 0, rng[1], top=[t1], zero=True)
    save_fig(fig, c.out / "walkthrough/S2_reference_flow.png", c.save_pdf)
    plt.close(fig)


def plot_s3(c, r, t):
    """Step 3: the numerator Re<u Q_opp*> per 1% bin, per eta half."""
    hep.style.use("ATLAS")
    fig, ax = plt.subplots(figsize=(11, 8))
    pts = []
    for i, h in enumerate(HEMIS):
        lab, col, mk = HALF_STYLE[h]
        v, e = jk(t[f"num_{h}"])
        ok = np.isfinite(v)
        ax.errorbar(X1[ok] + (i - 0.5) * 0.3, v[ok] * 1e3, yerr=e[ok] * 1e3, fmt=mk, color=col, markersize=5, elinewidth=1.2,
                    label=lab.replace("jets, with", r"jets: $\mathrm{Re}\langle u\, Q^{*} \rangle$ with"))
        pts.append(((v - e) * 1e3, (v + e) * 1e3))
    ax.axhline(0, color="gray", linestyle=":")
    ax.set_ylabel(r"Numerator $\mathrm{Re}\langle u\, Q_{\mathrm{opp}}^{*} \rangle \times 10^{3}$")
    finish_cent(ax, None)
    ti = info(ax, walk_text(c, r, "Step 3: numerator per 1% bin", [c.jk_line]), fs=FS_INFO)
    leg = ax.legend(loc="lower left", fontsize=FS_LEG, frameon=False)
    c.header(ax, r)
    fig.subplots_adjust(left=0.13, right=0.96, bottom=0.11, top=0.93)
    fig.canvas.draw()
    fit_y(ax, np.r_[X1, X1], np.r_[pts[0][0], pts[1][0]], np.r_[pts[0][1], pts[1][1]], top=[ti], bottom=[leg])
    save_fig(fig, c.out / f"walkthrough/S3_numerator_{r}_{c.wtag}.png", c.save_pdf)
    plt.close(fig)


def plot_s4(c, r, t):
    """Step 4: v2 per 1% bin = numerator / reference flow, per eta half (top) and for both halves (bottom)."""
    hep.style.use("ATLAS")
    fig, axs = plt.subplots(2, 1, figsize=(11, 11), sharex=True, gridspec_kw={"hspace": 0.06})
    pts = []
    for i, h in enumerate(HEMIS):
        lab, col, mk = HALF_STYLE[h]
        v, e = jk(t[f"v2_{h}"])
        ok = np.isfinite(v)
        axs[0].errorbar(X1[ok] + (i - 0.5) * 0.3, v[ok], yerr=e[ok], fmt=mk, color=col, markersize=5, elinewidth=1.2, label=lab)
        pts.append((v - e, v + e))
    v, e = jk(t["v2"])
    ok = np.isfinite(v)
    axs[1].errorbar(X1[ok], v[ok], yerr=e[ok], fmt="o", color="0.3", markersize=5, elinewidth=1.2,
                    label=r"Both halves: $(N^{\eta>0} v_{2}^{\eta>0} + N^{\eta<0} v_{2}^{\eta<0}) / N$")
    for ax in axs:
        ax.axhline(0, color="gray", linestyle=":")
        ax.set_ylabel(r"Jet $v_{2}$ per 1% bin")
    ti = info(axs[0], walk_text(c, r, "Step 4: divide, per 1% bin", [c.jk_line]), fs=FS_INFO)
    leg0 = axs[0].legend(loc="lower left", fontsize=FS_LEG, frameon=False, ncol=2)
    leg1 = axs[1].legend(loc="upper right", fontsize=FS_LEG, frameon=False)
    tf = axs[1].text(0.04, 0.06, r"$v_{2}^{\eta>0} = \mathrm{Re}\langle u\, Q_{S}^{*} \rangle / v_{2}^{\mathrm{ref}}$,   "
                     r"$v_{2}^{\eta<0} = \mathrm{Re}\langle u\, Q_{N}^{*} \rangle / v_{2}^{\mathrm{ref}}$",
                     transform=axs[1].transAxes, va="bottom", fontsize=FS_INFO)
    c.header(axs[0], r)
    finish_cent(axs[1], None)
    fig.subplots_adjust(left=0.13, right=0.96, bottom=0.08, top=0.95)
    fig.canvas.draw()
    fit_y(axs[0], np.r_[X1, X1], np.r_[pts[0][0], pts[1][0]], np.r_[pts[0][1], pts[1][1]], top=[ti], bottom=[leg0])
    fit_y(axs[1], X1, v - e, v + e, top=[leg1], bottom=[tf])
    save_fig(fig, c.out / f"walkthrough/S4_ratio_{r}_{c.wtag}.png", c.save_pdf)
    plt.close(fig)


def plot_s5(c, r, t):
    """Step 5: the 10% class value = the jet-weighted mean of its 1% values. Top: the 1% values and the class values;
    bottom: the weight of each 1% bin within its class."""
    hep.style.use("ATLAS")
    fig, axs = plt.subplots(2, 1, figsize=(11, 11), sharex=True, gridspec_kw={"hspace": 0.06, "height_ratios": (3, 1.4)})
    v, e = jk(t["v2"])
    ok = np.isfinite(v)
    axs[0].errorbar(X1[ok], v[ok], yerr=e[ok], fmt="o", color="0.6", markersize=5, elinewidth=1.2, label="1% bins (step 4)")
    cv = t["cls_v2"][0]
    x, w = cent_x(CENT10)
    axs[0].errorbar(x, cv, xerr=w, fmt="o", color=CLASS_COLOR, markersize=9, elinewidth=3, label="10% classes: jet-weighted mean")
    axs[0].axhline(0, color="gray", linestyle=":")
    axs[0].set_ylabel(r"Jet $v_{2}$")
    ti = info(axs[0], walk_text(c, r, "Step 5: average the 1% bins of each class",
                                [r"$v_{2}^{\mathrm{class}} = \sum_{c} N_{c}\, v_{2,c} / \sum_{c} N_{c}$ ($N_{c}$: jets in bin $c$)"]),
              fs=FS_INFO)
    leg = axs[0].legend(loc="lower left", fontsize=FS_LEG, frameon=False, ncol=2)
    frac = np.zeros(N_CENT)
    for lo_, hi_ in CENT10:
        frac[lo_:hi_] = t["n"][lo_:hi_] / max(t["n"][lo_:hi_].sum(), 1)
    axs[1].bar(X1, frac, width=0.9, color=CLASS_COLOR, alpha=0.6)
    for b in range(10, N_CENT, 10):
        for ax in axs:
            ax.axvline(b, color="0.8", lw=1, zorder=0)
    axs[1].set_ylabel(r"$N_{c} / N_{\mathrm{class}}$", fontsize=18)
    tw = axs[1].text(0.02, 0.93, "Weight of each 1% bin in its class (its share of the jets)", transform=axs[1].transAxes,
                     va="top", fontsize=FS_LEG)
    c.header(axs[0], r)
    finish_cent(axs[1], None)
    fig.subplots_adjust(left=0.13, right=0.96, bottom=0.08, top=0.95)
    fig.canvas.draw()
    # the class values: a row under the text, at a fixed height in the axes (x in data)
    r_ = fig.canvas.get_renderer()
    ab = axs[0].get_window_extent(r_)
    yrow = (ti.get_window_extent(r_).y0 - ab.y0) / ab.height - 0.02
    labs = [axs[0].text(xi, yrow, f"{vi:.3f}", ha="center", va="top", fontsize=FS_LEG, color=CLASS_COLOR,
                        transform=axs[0].get_xaxis_transform()) for xi, vi in zip(x, cv)]
    fig.canvas.draw()
    fit_y(axs[0], np.r_[X1, x - w, x, x + w], np.r_[v - e, cv, cv, cv], np.r_[v + e, cv, cv, cv], top=[ti, *labs], bottom=[leg])
    fit_y(axs[1], np.r_[X1 - 0.5, X1 + 0.5], 0, np.r_[frac, frac], top=[tw], zero=True)
    save_fig(fig, c.out / f"walkthrough/S5_average_{r}_{c.wtag}.png", c.save_pdf)
    plt.close(fig)


def plot_s6(c, r, t):
    """Step 6: the jackknife error of each class. Top: v_(-g) - v of the 20 leave-one-out samples per class, colored by
    group; bottom: the jackknife error."""
    hep.style.use("ATLAS")
    rows = t["cls_v2"]
    G = rows.shape[0] - 1
    v, e = jk(rows)
    fig, axs = plt.subplots(2, 1, figsize=(11, 11), sharex=True, gridspec_kw={"hspace": 0.06, "height_ratios": (3, 1.6)})
    x, w = cent_x(CENT10)
    cmap = plt.get_cmap("viridis")
    d = (rows[1:] - v) * 1e3
    for k in range(len(CENT10)):
        xs = x[k] + np.linspace(-3.5, 3.5, G)
        sc = axs[0].scatter(xs, d[:, k], c=np.arange(1, G + 1), cmap=cmap, s=30, vmin=1, vmax=G, zorder=3)
    axs[0].axhline(0, color="gray", linestyle=":")
    axs[0].set_ylabel(r"$(v_{(-g)} - v_{2}) \times 10^{3}$")
    fig.subplots_adjust(left=0.13, right=0.86, bottom=0.08, top=0.95)
    pos = axs[0].get_position()
    cb = fig.colorbar(sc, cax=fig.add_axes([0.875, pos.y0, 0.02, pos.height]), ticks=[1, 5, 10, 15, 20])
    cb.set_label("Run group $g$ (time order)", fontsize=FS_LEG)
    ti = info(axs[0], walk_text(c, r, "Step 6: jackknife error per class",
                                [rf"$v_{{(-g)}}$: steps 1-5 without run group $g$ ({G} groups)",
                                 r"$\sigma^{2} = \frac{G-1}{G} \sum_{g} (v_{(-g)} - \bar{v})^{2} \approx (G-1)\,\mathrm{RMS}^{2}$"]),
              fs=FS_INFO)
    axs[1].errorbar(x, e, xerr=w, fmt="o", color=CLASS_COLOR, markersize=8, elinewidth=2.5)
    axs[1].set_ylabel(r"Jackknife $\sigma(v_{2})$", fontsize=18)
    axs[1].ticklabel_format(axis="y", style="plain", useOffset=False)
    labs = [axs[1].text(xi, 0.95, rf"$v_{{2}}$ = {vi:.3f}" + "\n" + rf"$\pm$ {ei:.3f}", ha="center", va="top",
                        fontsize=FS_LEG - 1, color=CLASS_COLOR, transform=axs[1].get_xaxis_transform())
            for xi, vi, ei in zip(x, v, e)]
    c.header(axs[0], r)
    finish_cent(axs[1], None)
    fig.canvas.draw()
    xs = x[None, :] + np.linspace(-3.5, 3.5, G)[:, None]
    fit_y(axs[0], xs, d, d, top=[ti])
    fit_y(axs[1], np.r_[x - w, x, x + w], 0, np.r_[e, e, e], top=labs, zero=True)
    save_fig(fig, c.out / f"walkthrough/S6_errors_{r}_{c.wtag}.png", c.save_pdf)
    plt.close(fig)


def hist_stats(counts, edges):
    x = 0.5 * (edges[1:] + edges[:-1])
    n = counts.sum()
    m = (counts * x).sum() / n
    return n, m, np.sqrt((counts * (x - m) ** 2).sum() / n)


def rebin(counts, edges, k):
    """Merge k neighboring bins (the axis length must be a multiple of k)."""
    return counts.reshape(-1, k).sum(1), edges[::k]


def rescale_hist(counts, edges, scale, new_edges):
    """Counts of x on edges -> counts of x * scale on new_edges (uniform within each bin; outside new_edges dropped)."""
    cdf = np.concatenate([[0.0], np.cumsum(counts)])
    return np.diff(np.interp(new_edges, edges * scale, cdf))


def draw_dist_pair(ax_log, ax_lin, counts, edges, mean, zoom, unit, col, mean_label):
    """A distribution twice: full range (log, density) and the core (linear, counts) with its mirror image f(-x), and the
    exact mean on both. Returns the (x, y) points of both panels for fit_y."""
    w = np.diff(edges)
    dens = counts / counts.sum() / w
    ax_log.stairs(dens, edges / unit, color=col, linewidth=1.6)
    ax_log.set_yscale("log")
    sel = (edges[:-1] >= -zoom) & (edges[1:] <= zoom)
    e = edges[np.append(sel, False) | np.insert(sel, 0, False)]
    cz = counts[sel]
    ax_lin.stairs(cz, e / unit, color=col, linewidth=1.8, label=r"$f(x)$")
    ax_lin.stairs(cz[::-1], e / unit, color="0.45", linewidth=1.2, linestyle=":", label=r"mirror image $f(-x)$")
    for ax in (ax_log, ax_lin):
        ax.axvline(0, color="0.6", lw=0.8)
        ax.axvline(mean / unit, color=col, linestyle="--", lw=1.8, label=mean_label if ax is ax_lin else None)
    ax_lin.set_xlim(-zoom / unit, zoom / unit)
    xl, xz = 0.5 * (edges[1:] + edges[:-1]) / unit, 0.5 * (e[1:] + e[:-1]) / unit
    return (xl, dens), (xz, cz)                                                 # the points for fit_y


def dist_text(ax, lines):
    return ax.text(0.03, 0.96, "\n".join(lines), transform=ax.transAxes, va="top", fontsize=FS_PANEL)


def plot_s2d(c, t):
    """Step 2, the distributions behind the points: Re(Q_S Q_N*) per event in three 1% bins (WALK_BINS), whose means are
    the S2 points. Top: full range (log); bottom: the core (linear) with the mirror image, whose difference makes the mean."""
    hep.style.use("ATLAS")
    edges = c.dist["qsqn_edges"]
    fig, axs = plt.subplots(2, len(WALK_BINS), figsize=(22, 12), gridspec_kw={"hspace": 0.32, "wspace": 0.2})
    fits = []
    for k, b in enumerate(WALK_BINS):
        core = c.dist["qsqn"][b][1:-1]
        n, _, rms = hist_stats(core, edges)
        mean = t["ref"][0, b]
        rlog, rlin = draw_dist_pair(axs[0, k], axs[1, k], core, edges, mean, 4 * rms, 1e-3, "black", "Mean (the S2 point)")
        axs[0, k].set_xlim(-25 * rms / 1e-3, 25 * rms / 1e-3)
        tt = dist_text(axs[0, k], [rf"$\bf{{Centrality\ {b}{{-}}{b + 1}\%}}$", f"{n / 1e6:.0f} M events",
                                   rf"Mean = {mean * 1e4:.3f} $\times 10^{{-4}}$",
                                   rf"RMS = {rms * 1e4:.1f} $\times 10^{{-4}}$ (mean/RMS = {mean / rms:.2f})"])
        lb = (axs[1, k].legend(loc="upper right", fontsize=FS_PANEL - 2, frameon=False) if k > 0 else
              info(axs[1, 0], ["Step 2: the per-event distribution", "Mean per 1% bin = the S2 point",
                               "Top: full range; bottom: the core"], x=0.03, fs=FS_PANEL - 1))
        fits += [(axs[0, k], rlog, [tt], True), (axs[1, k], rlin, [lb], False)]
        for ax in axs[:, k]:
            ax.set_xlabel(r"$\mathrm{Re}(Q_{S} Q_{N}^{*})$ per event $\times 10^{3}$", fontsize=17)
    axs[0, 0].set_ylabel("Probability density")
    axs[1, 0].set_ylabel("Events per bin")
    c.header(axs[0, 2])
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.08, top=0.95)
    fig.canvas.draw()
    for ax, (xp, yp), arts, log in fits:
        sel = (xp >= ax.get_xlim()[0]) & (xp <= ax.get_xlim()[1])
        fit_y(ax, xp[sel], yp[sel], yp[sel], top=arts, log=log, zero=not log)
    save_fig(fig, c.out / "walkthrough/S2d_qsqn_dist.png", c.save_pdf)
    plt.close(fig)


def walk_uq(c, r, b):
    """Re(u Q_opp*) per jet in 1% bin b, all jets of the stored pT classes that cover the window (dist_cover), both eta
    halves: counts (y)."""
    return sum(c.dist[(r, lo)][b, 1:-1] for lo, _ in dist_cover(*c.win)[0])


def walk_mask(c):
    """pT mask of the jets in the walk-through distributions: the stored pT classes that cover the window."""
    return pt_mask(*dist_cover(*c.win)[1])


def all_jets_line(c):
    return f"All jets, {win_label(*dist_cover(*c.win)[1])}, both " + r"$\eta$ halves"


def plot_s3d(c, r, t):
    """Step 3, the distributions behind the points: Re(u Q_opp*) per jet in three 1% bins. The macro stores them for all
    jets in fixed pT classes (DIST_PT), both eta halves together: the classes that cover the window are shown, and the
    in-time mean of the window (the nominal) is quoted next to them."""
    hep.style.use("ATLAS")
    e0 = c.dist["uq_edges"]
    fig, axs = plt.subplots(2, len(WALK_BINS), figsize=(22, 12), gridspec_kw={"hspace": 0.32, "wspace": 0.2})
    m_all = walk_mask(c)
    fits = []
    for k, b in enumerate(WALK_BINS):
        counts, edges = rebin(walk_uq(c, r, b), e0, 4)
        n, _, rms = hist_stats(counts, edges)
        mean = sum(c.sp.jet_sums(MAIN, r, h, f"re_{OPP[h]}", m_all, sel="all")[0][0, b] for h in HEMIS) / n
        n_tw = t["n"][b]
        mean_tw = sum(t[f"num_{h}"][0, b] * t[f"n_{h}"][b] for h in HEMIS) / n_tw
        rlog, rlin = draw_dist_pair(axs[0, k], axs[1, k], counts, edges, mean, 2.5 * rms, 1e-3, JET_COLOR[MAIN], "Mean")
        nz = np.nonzero(counts)[0]
        half = max(abs(edges[nz[0]]), abs(edges[nz[-1] + 1])) / 1e-3 * 1.1
        axs[0, k].set_xlim(-half, half)
        tt = dist_text(axs[0, k], [rf"$\bf{{Centrality\ {b}{{-}}{b + 1}\%}}$: {n:.0f} jets",
                                   rf"Mean = {mean * 1e3:.2f} $\times 10^{{-3}}$",
                                   rf"RMS = {rms * 1e3:.0f} $\times 10^{{-3}}$ (mean/RMS = {mean / rms:.2f})",
                                   f"In time, {win_label(*c.win)}: {n_tw:.0f} jets, mean {mean_tw * 1e3:.2f}"
                                   + r" $\times 10^{-3}$"])
        lb = (axs[1, k].legend(loc="upper right", fontsize=FS_PANEL - 2, frameon=False) if k > 0 else
              info(axs[1, 0], ["Step 3: the per-jet distribution", JET_LABEL[MAIN], all_jets_line(c),
                               "(stored for all jets only, in fixed pT classes)", "Mean per 1% bin = the S3 point"],
                   x=0.03, fs=FS_PANEL - 1))
        fits += [(axs[0, k], rlog, [tt], True), (axs[1, k], rlin, [lb], False)]
        for ax in axs[:, k]:
            ax.set_xlabel(r"$\mathrm{Re}(u\, Q_{\mathrm{opp}}^{*})$ per jet $\times 10^{3}$", fontsize=17)
    axs[0, 0].set_ylabel("Probability density")
    axs[1, 0].set_ylabel("Jets per bin")
    c.header(axs[0, 2], r)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.08, top=0.95)
    fig.canvas.draw()
    for ax, (xp, yp), arts, log in fits:
        sel = (xp >= ax.get_xlim()[0]) & (xp <= ax.get_xlim()[1])
        fit_y(ax, xp[sel], yp[sel], yp[sel], top=arts, log=log, zero=not log)
    save_fig(fig, c.out / f"walkthrough/S3d_uq_dist_{r}_{c.wtag}.png", c.save_pdf)
    plt.close(fig)


S5D_EDGES = np.linspace(-8, 8, 81)                          # Re(u Q_opp*) / v2^ref per jet


def plot_s5d(c, r, t):
    """Step 5, the distribution behind each class point: per jet x = Re(u Q_opp*) / v2^ref of the jet's own 1% bin. The
    class v2 is the mean of x over the jets of the class (all jets of the stored pT classes that cover the window here; the
    nominal in-time value of the window next to it)."""
    hep.style.use("ATLAS")
    e0 = c.dist["uq_edges"]
    sq = t["sqrt_ref"][0]
    o_all = c.sp.v2(MAIN, r, walk_mask(c), CENT10, sel="all")
    cv, ce = jk(t["cls_v2"])
    fig, axs = plt.subplots(2, 3, figsize=(22, 12), sharex=True, gridspec_kw={"hspace": 0.08, "wspace": 0.2})
    xc = 0.5 * (S5D_EDGES[1:] + S5D_EDGES[:-1])
    fits = []
    for k, (lo, hi) in enumerate(CENT10):
        ax = axs.flat[k]
        hx = sum(rescale_hist(walk_uq(c, r, b), e0, 1 / sq[b], S5D_EDGES) for b in range(lo, hi) if np.isfinite(sq[b]))
        n = o_all["n"][k]
        mean = o_all["avg"][0, k]
        rms = np.sqrt((hx * (xc - (hx * xc).sum() / hx.sum()) ** 2).sum() / hx.sum())
        ax.stairs(hx, S5D_EDGES, color=JET_COLOR[MAIN], linewidth=1.8, label=r"$f(x)$")
        ax.stairs(hx[::-1], S5D_EDGES, color="0.45", linewidth=1.2, linestyle=":", label=r"$f(-x)$")
        ax.axvline(0, color="0.6", lw=0.8)
        ax.axvline(mean, color=JET_COLOR[MAIN], linestyle="--", lw=1.8, label=r"Mean = $v_{2}$")
        ax.set_xlim(-8, 8)
        arts = [dist_text(ax, [rf"$\bf{{{lo}{{-}}{hi}\%}}$: {n:.0f} jets", rf"Mean = {mean:.3f}, RMS = {rms:.2f}",
                               f"In time, {win_label(*c.win)}: {cv[k]:.3f}" + rf" $\pm$ {ce[k]:.3f}"])]
        if k == 2:
            arts.append(ax.legend(loc="upper right", fontsize=FS_PANEL - 1, frameon=False))
        if k == 5:
            arts.append(info(ax, ["Step 5: v2 per jet", JET_LABEL[MAIN], all_jets_line(c),
                                  r"$v_{2}^{\mathrm{ref}}$: of the jet's own 1% bin",
                                  r"Class $v_{2}$ = mean of $x$ over its jets"], x=0.97, y=0.70, ha="right", fs=FS_PANEL - 2))
        fits.append((ax, hx, arts))
        if k >= 3:
            ax.set_xlabel(r"$x = \mathrm{Re}(u\, Q_{\mathrm{opp}}^{*}) / v_{2}^{\mathrm{ref}}$ per jet", fontsize=17)
        if k % 3 == 0:
            ax.set_ylabel("Jets per bin")
    c.header(axs[0, 2], r)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.08, top=0.95)
    fig.canvas.draw()
    for ax, hx, arts in fits:
        fit_y(ax, np.r_[S5D_EDGES[:-1], S5D_EDGES[1:]], 0, np.r_[hx, hx], top=arts, zero=True)
    save_fig(fig, c.out / f"walkthrough/S5d_v2_per_jet_{r}_{c.wtag}.png", c.save_pdf)
    plt.close(fig)


def write_walk_csv(c, r, t):
    """Every number of the walk-through: one row per 1% bin, then one per 10% class."""
    out = c.out / "csv" / f"walkthrough_{r}_{c.wtag}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["ref", "sqrt_ref", *[f"{k}_{h}" for h in HEMIS for k in ("num", "v2")], "v2"]
    jke = {k: jk(t[k]) for k in cols}
    cv, ce = jk(t["cls_v2"])
    with out.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["# jet v2{SP} walk-through: " + f"{JET_LABEL[MAIN]}, {r}, {c.win[0]} <= pT_calib < {c.win[1]} GeV, {SEL_LABEL[c.sel]}; "
                     "per 1% bin v2_<half> = num_<half> / sqrt_ref, v2 = jet-weighted mean of the halves; per 10% class "
                     "the jet-weighted mean of the 1% v2; errors: jackknife"])
        wr.writerow(["kind", "cent_lo", "cent_hi", "n_events", "ref", "ref_err", "sqrt_ref", "sqrt_ref_err",
                     *[f"{k}_{h}{s}" for h in HEMIS for k in ("n", "num", "v2") for s in ([""] if k == "n" else ["", "_err"])],
                     "n_jets", "weight_in_class", "v2", "v2_err"])
        for b in range(N_CENT):
            k = b // 10
            ncl = t["n"][10 * k:10 * k + 10].sum()
            row = ["bin", b, b + 1, f"{t['events'][b]:.0f}"]
            for key in ("ref", "sqrt_ref"):
                row += [f"{jke[key][0][b]:.6g}", f"{jke[key][1][b]:.3g}"]
            for h in HEMIS:
                row.append(f"{t[f'n_{h}'][b]:.0f}")
                for key in (f"num_{h}", f"v2_{h}"):
                    row += [f"{jke[key][0][b]:.6g}", f"{jke[key][1][b]:.3g}"]
            row += [f"{t['n'][b]:.0f}", f"{t['n'][b] / ncl:.4f}" if ncl else "", f"{jke['v2'][0][b]:.6g}",
                    f"{jke['v2'][1][b]:.3g}"]
            wr.writerow(row)
        for k, (lo, hi) in enumerate(CENT10):
            wr.writerow(["class", lo, hi, f"{t['events'][lo:hi].sum():.0f}", *[""] * 4, *[""] * 10, f"{t['cls_n'][k]:.0f}", "",
                         f"{cv[k]:.6g}", f"{ce[k]:.3g}"])
    print(f"Saved: {out}")


def plot_walkthrough(c, r):
    t = walk_terms(c, r)
    plot_s1(c, r, t)
    plot_s3(c, r, t)
    plot_s4(c, r, t)
    plot_s5(c, r, t)
    plot_s6(c, r, t)
    if c.dist is not None:
        plot_s3d(c, r, t)
        plot_s5d(c, r, t)
    write_walk_csv(c, r, t)
    return t


# R: run dependence
# ---------------------------------------------------------------------------------------------------------------------

R_MIN_JETS = 50                                            # runs with fewer jets in the class are left out of the per-run tests
R_CENTRAL = (1, 6)                                         # centrality values of the "central share" of 0-20%


def run_v2(c, ik, it, lo, hi, own=False):
    """Per run: v2 in the centrality range [lo, hi) for JRUN_KEYS[ik] and PT_WINDOWS[it], its naive error and the jets.
    own = False: the reference flow of all runs per 1% bin (as the nominal); True: the run's own reference flow per 1% bin."""
    jr = c.inputs["jrun"]
    s, y2, n, sn = (jr[:, ik, it, k, lo:hi] for k in range(4))
    res = c.sp.res()[0, lo:hi]
    with np.errstate(invalid="ignore", divide="ignore"):
        num = sn.sum(-1) if own else np.nansum(np.where(n > 0, s / np.sqrt(res), 0.0), -1)
        nn = n.sum(-1)
        var = np.maximum(np.where(n > 0, y2 / np.where(n > 0, n, 1) - (s / np.where(n > 0, n, 1)) ** 2, 0.0), 0.0)
        err = np.sqrt(np.nansum(n * var / res, -1)) / nn
        return num / nn, err, nn


def chi2_ndf(v, e, sel):
    sel = sel & np.isfinite(v) & (e > 0)
    if sel.sum() < 2:
        return np.nan, np.nan
    w = 1 / e[sel] ** 2
    mu = (w * v[sel]).sum() / w.sum()
    return mu, (((v[sel] - mu) / e[sel]) ** 2).sum() / (sel.sum() - 1)


def central_share(c):
    """Per run: the share of the 0-20% events at centrality values R_CENTRAL (a flat distribution gives 5/19)."""
    n = c.inputs["per_run"]["ev"][:, EV["pQSQN_re"], SW]
    return div(n[:, R_CENTRAL[0]:R_CENTRAL[1]].sum(-1), n[:, :20].sum(-1))


def plot_r1(c, r):
    """Per-run v2 (10-15 GeV, the first window, 0-20%) with the reference flow of all runs and the run's own, and the central share per run."""
    hep.style.use("ATLAS")
    runs = np.array(c.runs)
    fig, axs = plt.subplots(3, 1, figsize=(14, 14), sharex=True, gridspec_kw={"hspace": 0.06})
    for ax, own, title in ((axs[0], False, "reference flow of all runs per 1% bin (nominal)"),
                           (axs[1], True, "each run's own reference flow per 1% bin")):
        for j in (MAIN,):
            v, e, n = run_v2(c, JRUN_KEYS.index((j, r)), 0, 0, 20, own)
            sel = n >= R_MIN_JETS
            mu, chi = chi2_ndf(v, e, sel)
            ax.errorbar(runs[sel], v[sel], yerr=e[sel], fmt=".", markersize=3, elinewidth=0.5, color=JET_COLOR[j],
                        label=rf"{JET_LABEL[j]}: mean {mu:.3f}, $\chi^{{2}}$/ndf = {chi:.1f}")
        ax.set_ylabel(r"Run $v_{2}\{\mathrm{SP}\}$, 0-20%", fontsize=16)
        ax.legend(loc="upper right", fontsize=13, frameon=False, markerscale=3)
        ax.text(0.02, 0.95, title, transform=ax.transAxes, va="top", fontsize=14)
        ax.set_ylim(0, 0.6)
    fc = central_share(c)
    axs[2].plot(runs, fc, ".", color="black", markersize=3)
    axs[2].axhline(5 / 19, color="gray", linestyle=":", label="flat: 5/19")
    axs[2].set_ylabel(f"Events at cent. {R_CENTRAL[0]}-{R_CENTRAL[1] - 1}\n/ 0-20%", fontsize=15)
    axs[2].legend(loc="upper right", fontsize=13, frameon=False)
    axs[2].set_xlabel("Run")
    axs[0].text(0.02, 0.83, jet_line(r, *PT_WINDOWS[0]) + f", runs with $\\geq {R_MIN_JETS}$ jets\n{c.tline(r)}\nErrors: naive (per jet)",
                transform=axs[0].transAxes, va="top", fontsize=13)
    c.header(axs[0], r)
    fig.subplots_adjust(left=0.1, right=0.97, bottom=0.07, top=0.96)
    save_fig(fig, c.out / f"run_groups/R1_runs_{r}.png", c.save_pdf)
    plt.close(fig)


R_BAND = (0.235, 0.275)                                    # "normal band" of the central share (most runs); outside: other calibration


def plot_r2(c, r):
    """Per-run v2 of the main jets (10-15 GeV, the first window, nominal reference flow): 0-20% against the central share and the run's
    reference flow (all runs); 20-40% against the jets per event, and the jets per event vs run (runs in the normal band
    R_BAND)."""
    hep.style.use("ATLAS")
    runs = np.array(c.runs)
    ik = JRUN_KEYS.index((MAIN, r))
    ev = c.inputs["per_run"]["ev"]
    n_ev = ev[:, EV["pQSQN_re"], SW]
    fc = central_share(c)
    band = (fc >= R_BAND[0]) & (fc < R_BAND[1])
    v, e, n = run_v2(c, ik, 0, 0, 20)
    res_run = div(ev[:, EV["pQSQN_re"], SY, :20].sum(-1), n_ev[:, :20].sum(-1))
    res_all = div(ev[:, EV["pQSQN_re"], SY, :20].sum(), n_ev[:, :20].sum())
    v4, e4, n4 = run_v2(c, ik, 0, 20, 40)
    jpe = div(c.inputs["jrun"][:, ik, 0, 2, 20:40].sum(-1), n_ev[:, 20:40].sum(-1))
    sel = (n >= R_MIN_JETS) & np.isfinite(v)
    sel4 = (n4 >= R_MIN_JETS) & np.isfinite(v4) & band
    lab = f"{JET_LABEL[MAIN]}, " + jet_line(r, *PT_WINDOWS[0]).replace("Jets: ", "") + "\n" + c.tline(r)
    fig, axs = plt.subplots(2, 2, figsize=(20, 16), gridspec_kw={"wspace": 0.22, "hspace": 0.25})
    panels = ((axs[0, 0], fc, v, sel, f"Events at cent. {R_CENTRAL[0]}-{R_CENTRAL[1] - 1} / 0-20%",
               r"Run $v_{2}\{\mathrm{SP}\}$, 0-20%", "0-20%, all runs"),
              (axs[0, 1], res_run / res_all, v, sel, r"Run $\langle Q_{S} Q_{N}^{*} \rangle$ / all runs, 0-20%",
               r"Run $v_{2}\{\mathrm{SP}\}$, 0-20%", "0-20%, all runs"),
              (axs[1, 0], jpe, v4, sel4, "Jets per event, 20-40%", r"Run $v_{2}\{\mathrm{SP}\}$, 20-40%",
               f"20-40%, central share in [{R_BAND[0]}, {R_BAND[1]})"),
              (axs[1, 1], runs.astype(float), jpe, sel4, "Run", "Jets per event, 20-40%",
               f"20-40%, central share in [{R_BAND[0]}, {R_BAND[1]})"))
    for ax, x, y, sl, xl, yl, sub in panels:
        sc = ax.scatter(x[sl], y[sl], c=runs[sl], s=6, cmap="viridis")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.text(0.04, 0.96, f"{lab}\n{sub}, {sl.sum()} runs\ncorrelation {np.corrcoef(x[sl], y[sl])[0, 1]:+.3f}",
                transform=ax.transAxes, va="top", fontsize=13)
        c.header(ax, r)
    fig.colorbar(sc, ax=axs, label="Run", pad=0.01)
    save_fig(fig, c.out / f"run_groups/R2_corr_{r}.png", c.save_pdf)
    plt.close(fig)


def plot_r3(c, r):
    """Per 20% class vs pT window: the jackknife / naive error ratio for the two normalizations, and v2(run norm) /
    v2(nominal) - 1 with the jackknife error of the difference."""
    sp = c.sp
    hep.style.use("ATLAS")
    t, tw = win_x()
    fig, axs = plt.subplots(2, 3, figsize=(22, 11), sharex=True, gridspec_kw={"hspace": 0.06, "wspace": 0.22})
    for col, cl in enumerate(CENT20):
        for i, j in enumerate((MAIN,)):
            rat = {"global": [], "run": []}
            dv, de = [], []
            for lo, hi in PT_WINDOWS:
                o = {nm: sp.v2(j, r, pt_mask(lo, hi), (cl,), norm=nm, sel=c.sel) for nm in ("global", "run")}
                for nm in o:
                    rat[nm].append(jk(o[nm]["avg"][:, 0])[1] / o[nm]["naive"][0])
                vv, ee = jk(div(o["run"]["avg"][:, 0], o["global"]["avg"][:, 0]) - 1)
                dv.append(vv)
                de.append(ee)
            axs[0, col].plot(t, rat["global"], "o-", color=JET_COLOR[j], label=f"{JET_LABEL[j]}: nominal")
            axs[0, col].plot(t, rat["run"], "s--", color=JET_COLOR[j], mfc="white", label=f"{JET_LABEL[j]}: own ref. flow")
            axs[1, col].errorbar(t, dv, yerr=de, xerr=tw, fmt="o", color=JET_COLOR[j], label=JET_LABEL[j])
        axs[0, col].set_yscale("log")
        axs[0, col].axhline(1, color="gray", linestyle=":")
        axs[1, col].axhline(0, color="gray", linestyle=":")
        axs[0, col].text(0.05, 0.94, f"{cl[0]}-{cl[1]}%", transform=axs[0, col].transAxes, fontsize=20, va="top", weight="bold")
        axs[1, col].set_xlabel(r"Jet $p_{T}^{\mathrm{calib}}$ [GeV]")
        axs[1, col].set_xlim(PT_WINDOWS[0][0], PT_WINDOWS[-1][1])
        axs[1, col].set_ylim(-0.1, 0.1)
    axs[0, 0].set_ylabel("Jackknife / naive error")
    axs[1, 0].set_ylabel(r"$v_{2}$(own ref. flow) / $v_{2}$(nominal) - 1")
    axs[0, 2].legend(loc="upper right", fontsize=12, frameon=False)
    axs[1, 0].text(0.04, 0.04, c.tline(r), transform=axs[1, 0].transAxes, fontsize=12, va="bottom")
    c.header(axs[0, 2], r)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.08, top=0.95)
    save_fig(fig, c.out / f"run_groups/R3_jk_{r}.png", c.save_pdf)
    plt.close(fig)


def group_sp(c, g):
    """An SP object for run group g alone (no jackknife rows): every array has a leading axis of 1."""
    sp = SP.__new__(SP)
    sp.G = 1
    sp.E = c.inputs["ev_grp"][g:g + 1]
    sp.J = {k: v[g:g + 1] for k, v in c.inputs["jets"].items() if k[0] == MAIN and k[3] == c.sel}
    sp.F, sp.V = {}, {}
    return sp


R4_WIN = ((10, 15), (20, 25), (30, 35))                  # pT windows of R4 and R5


def plot_r4(c, r):
    """v2 of each run group alone (its own sums and reference flow) vs group, per pT window and 20% class: the values whose
    spread sets the jackknife error. Error bars: naive per jet; line and band: full sample and its jackknife error."""
    hep.style.use("ATLAS")
    G = c.G
    gsp = [group_sp(c, g) for g in range(G)]
    x = np.arange(1, G + 1)
    fig, axs = plt.subplots(len(R4_WIN), 3, figsize=(22, 15), sharex=True, gridspec_kw={"hspace": 0.08, "wspace": 0.22})
    for row, win in enumerate(R4_WIN):
        m = pt_mask(*win)
        full = c.sp.v2(MAIN, r, m, CENT20, sel=c.sel)
        fv, fe = jk(full["avg"])
        for col, cl in enumerate(CENT20):
            ax = axs[row, col]
            v = np.array([gs.v2(MAIN, r, m, (cl,), sel=c.sel)["avg"][0, 0] for gs in gsp])
            e = np.array([gs.v2(MAIN, r, m, (cl,), sel=c.sel)["naive"][0] for gs in gsp])
            ok = np.isfinite(v) & np.isfinite(e) & (e > 0)
            ax.axhspan(fv[col] - fe[col], fv[col] + fe[col], color="#fdd0a2", alpha=0.8, lw=0)
            ax.axhline(fv[col], color="#d95f02", lw=2)
            ax.errorbar(x[ok], v[ok], yerr=e[ok], fmt="o", color=JET_COLOR[MAIN], markersize=6, elinewidth=1.4)
            w = 1 / e[ok] ** 2
            mu = (w * v[ok]).sum() / w.sum()
            chi = (((v[ok] - mu) / e[ok]) ** 2).sum() / max(ok.sum() - 1, 1)
            rms = np.std(v[ok])
            naive_full = full["naive"][col]
            ax.text(0.03, 0.95, f"{win_label(*win)}, {cl[0]}-{cl[1]}%" + "\n"
                    + rf"$\chi^{{2}}$/ndf = {chi:.1f}" + "\n"
                    + rf"RMS / $\sqrt{{G}}$ = {rms / np.sqrt(ok.sum()):.2g}, jackknife = {fe[col]:.2g}, naive = {naive_full:.2g}",
                    transform=ax.transAxes, va="top", fontsize=13)
            lo, hi = np.nanmin(v[ok] - e[ok]), np.nanmax(v[ok] + e[ok])
            pad = 0.15 * (hi - lo)
            ax.set_ylim(lo - pad, hi + 1.5 * (hi - lo))
            ax.set_xlim(0.3, G + 0.7)
            if col == 0:
                ax.set_ylabel(r"Jet $v_{2}\{\mathrm{SP}\}$ of the group")
    for ax in axs[-1]:
        ax.set_xlabel("Run group (time order)")
        ax.set_xticks([1, 5, 10, 15, 20])
    axs[0, 2].text(0.97, 0.76, "\n".join([JET_LABEL[MAIN], c.tline(r), "Points: each run group alone (naive error)",
                                           "Line and band: all runs, jackknife error"]),
                   transform=axs[0, 2].transAxes, ha="right", va="top", fontsize=12)
    c.header(axs[0, 2], r)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.06, top=0.96)
    save_fig(fig, c.out / f"run_groups/R4_groups_{r}.png", c.save_pdf)
    plt.close(fig)


def plot_r5(c, r):
    """The G leave-one-out values that enter the jackknife formula, per pT window and 20% class."""
    hep.style.use("ATLAS")
    fig, axs = plt.subplots(len(R4_WIN), 3, figsize=(22, 12), gridspec_kw={"hspace": 0.45, "wspace": 0.22})
    G = c.G
    rng = np.random.default_rng(1)
    for row, win in enumerate(R4_WIN):
        rows = c.sp.v2(MAIN, r, pt_mask(*win), CENT20, sel=c.sel)["avg"]            # (G+1, 3)
        fv, fe = jk(rows)
        for col, cl in enumerate(CENT20):
            ax = axs[row, col]
            loo = rows[1:, col]
            yj = rng.uniform(-0.3, 0.3, G)
            ax.plot(loo, yj, "o", color=JET_COLOR[MAIN], markersize=6)
            ax.axvline(fv[col], color="black", lw=1.5)
            ax.axvspan(fv[col] - fe[col], fv[col] + fe[col], color="#fdd0a2", alpha=0.8, lw=0)
            ax.set_ylim(-1, 2.4)
            ax.set_yticks([])
            half = max(np.abs(loo - fv[col]).max(), fe[col]) * 1.3
            ax.set_xlim(fv[col] - half, fv[col] + half)
            ax.text(0.02, 0.95, f"{win_label(*win)}, {cl[0]}-{cl[1]}%", transform=ax.transAxes,
                    va="top", fontsize=14)
            ax.text(0.98, 0.95, rf"RMS of $v_{{(-g)}}$ = {np.std(loo):.2g}" + "\n"
                    + rf"$\sqrt{{G-1}}$ RMS = {np.sqrt(G - 1) * np.std(loo):.2g}, jackknife = {fe[col]:.2g}",
                    transform=ax.transAxes, va="top", ha="right", fontsize=13)
            ax.set_xlabel(r"$v_{(-g)}$: all runs except group $g$", fontsize=15)
    axs[0, 0].text(0.02, 0.80, "\n".join([JET_LABEL[MAIN], c.tline(r), "Band: full sample ± jackknife error"]),
                   transform=axs[0, 0].transAxes, va="top", fontsize=11)
    c.header(axs[0, 2], r)
    fig.subplots_adjust(left=0.04, right=0.98, bottom=0.07, top=0.95)
    save_fig(fig, c.out / f"run_groups/R5_loo_{r}.png", c.save_pdf)
    plt.close(fig)


# D2: |Q|-weighted delta phi with a Fourier fit
# ---------------------------------------------------------------------------------------------------------------------

D2_NH = 3                                                  # harmonics of the fit: cos / sin of 2, 4, 6 delta phi
D2_CLASSES = CENT20 + ((0, 60),)
D2_COLORS = ("#1b9e77", "#d95f02", "#7570b3", "black")


def fourier_fit(y, var, x):
    """Weighted linear least squares of y = a0 (1 + 2 Sum_k (c_k cos 2k x + s_k sin 2k x)), k = 1 .. D2_NH.
    Returns ({"c2", "s2", "c4", ...: (value, error)} (the coefficient of cos / sin of 2, 4, 6 delta phi), chi2 / ndf,
    curve), or None if there are too few filled bins."""
    ok = var > 0
    cols = [np.ones_like(x)]
    for k in range(1, D2_NH + 1):
        cols += [np.cos(2 * k * x), np.sin(2 * k * x)]
    a = np.stack(cols, axis=1)
    if ok.sum() < 2 * len(cols):                                # too few filled bins for the fit
        return None
    w = 1 / var[ok]
    try:
        cov = np.linalg.inv(a[ok].T @ (a[ok] * w[:, None]))
    except np.linalg.LinAlgError:
        return None
    p = cov @ (a[ok].T @ (w * y[ok]))
    chi2 = (w * (y[ok] - a[ok] @ p) ** 2).sum()
    ndf = ok.sum() - len(p)
    out = {}
    for i in range(1, len(p)):
        k, kind = (i + 1) // 2, ("c" if i % 2 else "s")
        val = p[i] / (2 * p[0])                               # a_i = 2 a0 coefficient
        r = p[i] / p[0]
        err = np.sqrt(max(cov[i, i] - 2 * r * cov[i, 0] + r ** 2 * cov[0, 0], 0)) / (2 * abs(p[0]))
        out[f"{kind}{2 * k}"] = (val, err)

    def curve(xx):
        aa = [np.ones_like(xx)]
        for k in range(1, D2_NH + 1):
            aa += [np.cos(2 * k * xx), np.sin(2 * k * xx)]
        return np.stack(aa, axis=1) @ p
    return out, chi2 / ndf if ndf > 0 else np.nan, curve


def d2_results(c, j, r):
    """Per pT class of the distributions and class of D2_CLASSES: the fit, the SP coefficient
    c_SP = Sum Re(u Q_opp*) / Sum |Q_opp| (exact, from the profiles and the hist weight) and v2{SP} of the same jets."""
    sp, edges = c.sp, c.inputs["layout"]["dphi_edges"]
    x = 0.5 * (edges[1:] + edges[:-1])
    out = {}
    for lo, hi in DIST_PT:
        vals, vars_ = c.inputs["dphi"][(j, r, lo, c.sel)]                         # (6, y + 2) each, 10% classes
        m = pt_mask(lo, hi)
        for cl in D2_CLASSES:
            sl = slice(cl[0] // 10, cl[1] // 10)
            y, vv = vals[sl].sum(0), vars_[sl].sum(0)
            wsum = y.sum()                                                 # Sum |Q_opp| over the jets (flow included)
            if wsum <= 0:
                continue
            ff = fourier_fit(y[1:-1], vv[1:-1], x)
            if ff is None:
                continue
            fit, chi2, curve = ff
            num = sum(sp.jet_sums(j, r, h, f"re_{OPP[h]}", m, sel=c.sel)[0][0, cl[0]:cl[1]].sum() for h in HEMIS)
            v2v, v2e = jk(sp.v2(j, r, m, (cl,), sel=c.sel)["avg"][:, 0])
            out[(lo, cl)] = {"fit": fit, "chi2": chi2, "curve": curve, "y": y[1:-1], "var": vv[1:-1], "x": x,
                             "c_sp": num / wsum, "v2": v2v, "v2_err": v2e}
    return out


def plot_d2(c, j, r):
    """The D2 plots of the main jets; returns the d2_fits.csv rows of jet type j (any type, plotted or not)."""
    res = d2_results(c, j, r)
    if j == MAIN:
        draw_d2(c, j, r, res)
    return d2_rows(c, j, r, res)


def draw_d2(c, j, r, res):
    hep.style.use("ATLAS")
    edges = c.inputs["layout"]["dphi_edges"]
    xx = np.linspace(edges[0], edges[-1], 300)
    fig, axs = plt.subplots(2, 4, figsize=(26, 12), gridspec_kw={"hspace": 0.32, "wspace": 0.25})
    for ax, (lo, hi) in zip(axs.flat, DIST_PT):
        for k, cl in enumerate(CENT20):
            d = res.get((lo, cl))
            if d is None:
                continue
            mean = d["y"].mean()
            ax.errorbar(d["x"], d["y"] / mean, yerr=np.sqrt(d["var"]) / mean, fmt="o", markersize=3, color=D2_COLORS[k],
                        elinewidth=0.8, label=f"{cl[0]}-{cl[1]}%: $c_{{2}}$ = {d['fit']['c2'][0]:.4f}, SP {d['c_sp']:.4f}")
            ax.plot(xx, d["curve"](xx) / mean, color=D2_COLORS[k], linewidth=1.5)
        ax.set_title(rf"${lo} \leq p_{{T}}^{{\mathrm{{calib}}}} < {hi}$ GeV", fontsize=16)
        ax.set_xlabel(r"$\phi_{\mathrm{jet}} - \Psi_{2}^{\mathrm{opp}}$", fontsize=15)
        ax.set_ylabel(r"$|Q|$-weighted, / mean", fontsize=13)
        ax.set_xlim(edges[0], edges[-1])
        lo_y, hi_y = ax.get_ylim()
        ax.set_ylim(lo_y, hi_y + 0.45 * (hi_y - lo_y))
        ax.legend(loc="upper center", fontsize=10, frameon=False)
    axs.flat[-1].axis("off")
    axs.flat[-1].text(0.02, 0.95, "\n".join([
        JET_LABEL[j] + f", R = {RADII[r]['r']:g}", *EVENT_LINES, c.tline(r), SP_LINE,
        r"Weight $|Q_{\mathrm{opp}}|$, $\Psi_{2}^{\mathrm{opp}}$ of the flattened $Q$",
        r"Fit: $A(1 + 2\sum_{k=1}^{3} c_{2k}\cos 2k\Delta\phi + s_{2k}\sin 2k\Delta\phi)$",
        r"SP: $\sum \mathrm{Re}(u\,Q_{\mathrm{opp}}^{*}) / \sum |Q_{\mathrm{opp}}|$"]),
        transform=axs.flat[-1].transAxes, va="top", fontsize=14, linespacing=1.4)
    fig.subplots_adjust(left=0.05, right=0.98, bottom=0.07, top=0.95)
    save_fig(fig, c.out / f"distributions/D2_dphi_{r}.png", c.save_pdf)
    plt.close(fig)

    # Summary vs pT: c2 fit / SP, the sin 2 term, the 4 and 6 terms, chi2 / ndf
    lo_e = np.array([b[0] for b in DIST_PT], dtype=float)
    hi_e = np.array([b[1] for b in DIST_PT], dtype=float)
    x, xw = 0.5 * (lo_e + hi_e), 0.5 * (hi_e - lo_e)
    fig, axs = plt.subplots(2, 3, figsize=(24, 12), sharex=True, gridspec_kw={"hspace": 0.08, "wspace": 0.28})
    panels = ((axs[0, 0], "c2", r"$c_{2}^{\mathrm{fit}} / c_{2}^{\mathrm{SP}}$", "ratio"),
              (axs[0, 1], "s2", r"$s_{2}$ ($\sin 2\Delta\phi$)", None),
              (axs[0, 2], "c4", r"$c_{4}$ ($\cos 4\Delta\phi$)", None),
              (axs[1, 0], "s4", r"$s_{4}$ ($\sin 4\Delta\phi$)", None),
              (axs[1, 1], "c6", r"$c_{6}$ ($\cos 6\Delta\phi$)", None),
              (axs[1, 2], None, r"$\chi^{2}$ / ndf", "chi2"))
    for k, cl in enumerate(D2_CLASSES):
        off = (k - 1.5) * 0.6
        rows = [res.get((lo, cl)) for lo, _ in DIST_PT]
        for ax, key, lab, kind in panels:
            if kind == "chi2":
                v, e = np.array([d["chi2"] if d else np.nan for d in rows]), None
            elif kind == "ratio":
                v = np.array([d["fit"][key][0] / d["c_sp"] if d else np.nan for d in rows])
                e = np.array([d["fit"][key][1] / abs(d["c_sp"]) if d else np.nan for d in rows])
            else:
                v = np.array([d["fit"][key][0] if d else np.nan for d in rows])
                e = np.array([d["fit"][key][1] if d else np.nan for d in rows])
            ax.errorbar(x + off, v, yerr=e, xerr=xw if k == 3 else None, fmt="o", color=D2_COLORS[k], markersize=6,
                        label=f"{cl[0]}-{cl[1]}%")
            ax.set_ylabel(lab)
    for ax, key, lab, kind in panels:
        ax.axhline(1 if kind in ("ratio", "chi2") else 0, color="gray", linestyle=":")
        ax.set_xlim(10, 100)
    axs[0, 0].set_ylim(0.8, 1.2)
    for ax in axs[1]:
        ax.set_xlabel(r"Jet $p_{T}^{\mathrm{calib}}$ [GeV]")
    axs[0, 0].legend(loc="upper right", fontsize=13, frameon=False)
    axs[0, 1].text(0.04, 0.96, JET_LABEL[j] + f", R = {RADII[r]['r']:g}", transform=axs[0, 1].transAxes, va="top", fontsize=15,
                   weight="bold")
    c.header(axs[0, 2], r)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.08, top=0.95)
    save_fig(fig, c.out / f"distributions/D2_terms_{r}.png", c.save_pdf)
    plt.close(fig)


def d2_rows(c, j, r, res):
    rows = []
    for (lo, cl), d in sorted(res.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        row = {"jet": j, "radius": r, "jets": c.sel, "pt_lo": lo, "pt_hi": dict(DIST_PT)[lo], "cent_lo": cl[0], "cent_hi": cl[1],
               "c_sp": f"{d['c_sp']:.6g}", "chi2_ndf": f"{d['chi2']:.4g}", "v2_sp": f"{d['v2']:.6g}",
               "v2_sp_err": f"{d['v2_err']:.3g}", "v2_fit": f"{d['v2'] * d['fit']['c2'][0] / d['c_sp']:.6g}"}
        for key, (v, e) in d["fit"].items():
            row[key], row[f"{key}_err"] = f"{v:.5g}", f"{e:.3g}"
        rows.append(row)
    return rows


def write_d2_csv(c, rows):
    out = c.out / "csv" / "d2_fits.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"Saved: {out}")


# T: timing cut
# ---------------------------------------------------------------------------------------------------------------------

T4_PT = ((10, 15), (15, 20), (20, 30), (30, 40), (40, 60), (60, np.inf))     # pT classes of the t_corr distributions


def jet_counts(c, j, r, sel, v2cut=False):
    """Jets of the full sample per (1% bin, pT bin), both hemispheres: the selected events, or the calo v2 cut events."""
    if v2cut:
        return sum(c.sp.V[(j, r, h, sel)][0, FR["cnt"]] for h in HEMIS)
    return sum(c.sp.J[(j, r, h, sel)][0, JR["cnt"]] for h in HEMIS)


def binom_err(k, n):
    with np.errstate(invalid="ignore", divide="ignore"):
        f = k / n
        return np.sqrt(np.maximum(f * (1 - f), 0) / n)


def sel_style(sel):
    return {"fmt": "o-" if sel == "all" else "s--", "mfc": None if sel == "all" else "white"}


def plot_t1(c, r):
    """v2 vs centrality in the pT window, all and in-time jets, and in time - all."""
    sp = c.sp
    hep.style.use("ATLAS")
    m = c.wmask
    fig, ax, axr = ratio_fig()
    j = MAIN
    rows = {}
    for k, sel in enumerate(SELS):
        rows[sel] = sp.v2(j, r, m, CENT10, sel=sel)["avg"]
        v, e = jk(rows[sel])
        points(ax, CENT10, v, e, off=(k - 0.5) * 1.2, color=JET_COLOR[j], mfc=sel_style(sel)["mfc"],
               fmt="o" if sel == "all" else "s", label=SEL_LABEL[sel], xerr=k == 0)
    v, e = jk(rows["tw"] - rows["all"])
    points(axr, CENT10, v, e, color="black", xerr=True)
    ax.set_ylabel(r"Jet $v_{2}\{\mathrm{SP}\}$")
    headroom(ax, 2.0, bottom=0)
    info(ax, [f"Timing cut, R = {RADII[r]['r']:g}", JET_LABEL[j], *EVENT_LINES, jet_line(r, *c.win), c.tline(r, "tw"),
              SP_LINE, c.jk_line], fs=13)
    ax.legend(loc="upper right", fontsize=12, frameon=False)
    c.header(ax, r)
    axr.set_ylabel("In time - all", fontsize=15)
    finish_cent(ax, axr)
    c.save(fig, f"timing_cut/T1_{r}_{c.wtag}.png")


def win_rows(c, j, r, cl, sel):
    """v2 rows (jackknife samples, pT windows) of jet type j in the 20% class cl."""
    return np.stack([c.sp.v2(j, r, pt_mask(lo, hi), (cl,), sel=sel)["avg"][:, 0] for lo, hi in PT_WINDOWS], axis=-1)


def plot_t2(c, r):
    """Per 20% class: v2 vs pT window for all and in-time jets, and in time - all."""
    hep.style.use("ATLAS")
    t, tw = win_x()
    j = MAIN
    fig, axs = plt.subplots(2, 3, figsize=(26, 12), sharex=True, gridspec_kw={"hspace": 0.06, "wspace": 0.22})
    for col, cl in enumerate(CENT20):
        rows = {}
        for k, sel in enumerate(SELS):
            rows[sel] = win_rows(c, j, r, cl, sel)
            v, e = jk(rows[sel])
            axs[0, col].errorbar(t + (k - 0.5) * 0.6, v, yerr=e, xerr=tw if k == 0 else None, color=JET_COLOR[j],
                                 markersize=7, label=SEL_LABEL[sel], fmt="o" if sel == "all" else "s", mfc=sel_style(sel)["mfc"])
        v, e = jk(rows["tw"] - rows["all"])
        axs[1, col].errorbar(t, v, yerr=e, xerr=tw, color="black", markersize=7, fmt="o")
        tight_ylim(axs[0, col], top=0.25)
        axs[0, col].text(0.05, 0.94, f"{cl[0]}-{cl[1]}%", transform=axs[0, col].transAxes, fontsize=20, va="top", weight="bold")
        for a in axs[:, col]:
            a.axhline(0, color="gray", linestyle=":")
        axs[1, col].set_xlabel(r"Jet $p_{T}^{\mathrm{calib}}$ [GeV]")
        axs[1, col].set_xlim(PT_WINDOWS[0][0], PT_WINDOWS[-1][1])
    axs[0, 0].set_ylabel(r"Jet $v_{2}\{\mathrm{SP}\}$")
    axs[1, 0].set_ylabel("In time - all")
    axs[0, 2].legend(loc="upper right", fontsize=13, frameon=False)
    fig.text(0.835, 0.08, "\n".join([JET_LABEL[j], *EVENT_LINES, rf"$|\eta| < {RADII[r]['eta_max']:g}$, $E > 0$",
                                          c.tline(r, "tw"), c.jk_line]),
                   fontsize=12, va="bottom", ha="left")                # right-side column: no data under it
    c.header(axs[0, 2], r)
    fig.subplots_adjust(left=0.06, right=0.82, bottom=0.08, top=0.95)
    save_fig(fig, c.out / f"timing_cut/T2_{r}.png", c.save_pdf)
    plt.close(fig)


def plot_x1(c, r):
    """The one flow vs no-flow comparison: per 20% class, v2 vs pT window of both jet types, and flow - no flow."""
    hep.style.use("ATLAS")
    t, tw = win_x()
    fig, axs = plt.subplots(2, 3, figsize=(22, 12), sharex=True, gridspec_kw={"hspace": 0.06, "wspace": 0.22})
    for col, cl in enumerate(CENT20):
        rows = {}
        for i, j in enumerate(JETS):
            rows[j] = win_rows(c, j, r, cl, c.sel)
            v, e = jk(rows[j])
            axs[0, col].errorbar(t + (i - 0.5) * 0.6, v, yerr=e, xerr=tw if i == 0 else None, color=JET_COLOR[j],
                                 markersize=7, fmt="o" if i == 0 else "s", label=JET_LABEL[j])
        v, e = jk(rows["iter"] - rows["iternf"])
        axs[1, col].errorbar(t, v, yerr=e, xerr=tw, color="black", markersize=7, fmt="o")
        tight_ylim(axs[0, col], top=0.25)
        axs[0, col].text(0.05, 0.94, f"{cl[0]}-{cl[1]}%", transform=axs[0, col].transAxes, fontsize=20, va="top", weight="bold")
        for a in axs[:, col]:
            a.axhline(0, color="gray", linestyle=":")
        axs[1, col].set_xlabel(r"Jet $p_{T}^{\mathrm{calib}}$ [GeV]")
        axs[1, col].set_xlim(PT_WINDOWS[0][0], PT_WINDOWS[-1][1])
    axs[0, 0].set_ylabel(r"Jet $v_{2}\{\mathrm{SP}\}$")
    axs[1, 0].set_ylabel("Flow - no flow")
    axs[0, 0].legend(loc="upper right", fontsize=13, frameon=False)
    axs[1, 1].text(0.96, 0.04, "\n".join([*EVENT_LINES, rf"$|\eta| < {RADII[r]['eta_max']:g}$, $E > 0$", c.tline(r), c.jk_line]),
                   transform=axs[1, 1].transAxes, fontsize=11, va="bottom", ha="right")
    c.header(axs[0, 2], r)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.08, top=0.95)
    save_fig(fig, c.out / f"flow_vs_noflow/X1_{r}.png", c.save_pdf)
    plt.close(fig)


def kept_by_bin(c, j, r, cl, v2cut=False):
    """(in-time jets, all jets) per PT_QA bin in the centrality range cl."""
    a = jet_counts(c, j, r, "all", v2cut)[cl[0]:cl[1]].sum(0)
    k = jet_counts(c, j, r, "tw", v2cut)[cl[0]:cl[1]].sum(0)
    return (np.array([k[pt_mask(lo, hi)].sum() for lo, hi in PT_QA]),
            np.array([a[pt_mask(lo, hi)].sum() for lo, hi in PT_QA]))


def plot_t3(c, r):
    """In-time fraction of the jets vs pT_calib per 20% class, selected events and calo v2 cut events."""
    hep.style.use("ATLAS")
    x, xw = win_x(PT_QA)
    fig, axs = plt.subplots(1, 3, figsize=(22, 8), sharey=True, gridspec_kw={"wspace": 0.05})
    j = MAIN
    for ax, cl in zip(axs, CENT20):
        for v2c, lab, mfc in ((False, "Selected events", None), (True, "Calo v2 cut events", "white")):
            k, n = kept_by_bin(c, j, r, cl, v2c)
            ok = n > 0
            if not ok.any():
                continue
            ax.errorbar(x[ok] + (v2c - 0.5) * 0.6, k[ok] / n[ok], yerr=binom_err(k[ok], n[ok]),
                        xerr=xw[ok] if not v2c else None, fmt="o" if not v2c else "s", mfc=mfc,
                        color=JET_COLOR[j], markersize=7, label=lab)
        ax.set_xlim(10, 130)
        ax.set_ylim(0, 1.25)
        ax.axhline(1, color="gray", linestyle=":")
        ax.set_xlabel(r"Jet $p_{T}^{\mathrm{calib}}$ [GeV] (last bin $\geq 100$)")
        ax.text(0.05, 0.96, f"{cl[0]}-{cl[1]}%", transform=ax.transAxes, fontsize=20, va="top", weight="bold")
    axs[0].set_ylabel("In-time fraction of the jets")
    axs[2].legend(loc="upper right", fontsize=12, frameon=False)
    axs[1].text(0.04, 0.04, "\n".join([JET_LABEL[j], rf"$|\eta| < {RADII[r]['eta_max']:g}$, $E > 0$", c.tline(r, "tw")]),
                transform=axs[1].transAxes, fontsize=13, va="bottom")
    c.header(axs[2], r)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.12, top=0.93)
    save_fig(fig, c.out / f"timing_cut/T3_kept_{r}.png", c.save_pdf)
    plt.close(fig)


# T5 spectrum bins: 1 GeV to 40 GeV, 2 GeV to 60 GeV, 5 GeV to 100 GeV (the >= 100 GeV overflow left out)
T5_EDGES = np.r_[np.arange(10, 40), np.arange(40, 60, 2), np.arange(60, 101, 5)].astype(float)


def plot_t5(c, r):
    """Jet pT_calib spectrum (jets per GeV) of all and in-time jets of the selected events at 0-60%, and in time / all."""
    hep.style.use("ATLAS")
    j, e = MAIN, T5_EDGES
    idx = np.searchsorted(PT_LO[:-1], e[:-1])                              # first 1 GeV bin of each T5 bin
    x, xw, dw = 0.5 * (e[1:] + e[:-1]), 0.5 * np.diff(e), np.diff(e)
    cnt = {sel: np.add.reduceat(jet_counts(c, j, r, sel).sum(0)[:-1], idx) for sel in SELS}     # 0-60%, no overflow
    fig, ax, axr = ratio_fig()
    for sel in SELS:
        ok = cnt[sel] > 0
        ax.errorbar(x[ok], cnt[sel][ok] / dw[ok], yerr=np.sqrt(cnt[sel][ok]) / dw[ok], xerr=xw[ok],
                    color="black" if sel == "all" else JET_COLOR[j], markersize=6, capsize=0, elinewidth=1.4,
                    label=SEL_LABEL[sel], fmt="o" if sel == "all" else "s", mfc=sel_style(sel)["mfc"])
    k, n = cnt["tw"], cnt["all"]
    ok = n > 0
    axr.errorbar(x[ok], k[ok] / n[ok], yerr=binom_err(k[ok], n[ok]), xerr=xw[ok], fmt="o", color=JET_COLOR[j],
                 markersize=6, capsize=0, elinewidth=1.4)
    ax.set_yscale("log")
    ax.set_ylabel(r"Jets per GeV")
    ev = "No flow failure" + (f", {V2_CUT['label']}" if V2_CUT["label"] else "")
    tl = info(ax, ["0-60%", JET_LABEL[j], EVENT_LINES[0], ev, rf"$|\eta| < {RADII[r]['eta_max']:g}$, $E > 0$",
                   c.tline(r, "tw")],
              x=0.96, ha="right", fs=19)
    leg = ax.legend(loc="lower left", fontsize=19, frameon=False)
    c.header(ax, r)
    axr.set_ylim(0, 1.15)
    axr.set_yticks([0.25, 0.5, 0.75, 1.0])                                  # no 0 label on the x labels
    axr.axhline(1, color="gray", linestyle=":")
    axr.set_ylabel("In time / all")
    axr.set_xlabel(r"Jet $p_{T}^{\mathrm{calib}}$ [GeV]")
    for a in (ax, axr):
        a.set_xlim(e[0], e[-1])
    fig.subplots_adjust(left=0.13, right=0.96, bottom=0.09, top=0.95)
    fig.canvas.draw()
    ys = np.r_[cnt["all"][cnt["all"] > 0] / dw[cnt["all"] > 0], cnt["tw"][cnt["tw"] > 0] / dw[cnt["tw"] > 0]]
    xs = np.r_[x[cnt["all"] > 0], x[cnt["tw"] > 0]]
    fit_y(ax, xs, ys, ys, top=[tl], bottom=[leg], log=True)
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=30))       # every decade labelled
    ax.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(base=10, subs=np.arange(2, 10), numticks=30))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    save_fig(fig, c.out / f"timing_cut/T5_spectra_{r}.png", c.save_pdf)
    plt.close(fig)


def plot_t4(c, r):
    """t - t0 - f(x) of the main jets of the selected events per pT class and 20% class, with the window."""
    hep.style.use("ATLAS")
    lay = c.inputs["layout"]
    te, pe = lay["time_edges"], lay["pt_edges"]
    w = c.windows.get(r)
    fig, axs = plt.subplots(1, 3, figsize=(22, 8), sharey=True, gridspec_kw={"wspace": 0.05})
    axs = axs[None, :]
    for row, j in enumerate((MAIN,)):
        for col, cl in enumerate(CENT20):
            ax = axs[row, col]
            h = c.inputs["tcorr"][(j, r, col)]                                 # (pT + 2, t + 2), flow included
            for k, (lo, hi) in enumerate(T4_PT):
                ia = int(np.searchsorted(pe, lo)) + 1
                ib = h.shape[0] if not np.isfinite(hi) else int(np.searchsorted(pe, hi)) + 1
                hv = h[ia:ib].sum(0)
                tot = hv.sum()
                if tot <= 0:
                    continue
                name = f"{lo}-{hi:g}" if np.isfinite(hi) else rf"$\geq {lo}$"
                core, edges = hv[1:-1], te
                if tot < 1e5 and core.size % 5 == 0:                       # sparse classes: 0.5 ns bins
                    core, edges = core.reshape(-1, 5).sum(1), te[::5]
                ax.stairs(core / tot / np.diff(edges), edges, color=plt.cm.viridis(k / (len(T4_PT) - 1)), linewidth=1.8,
                          label=f"{name} GeV: {fmt_n(tot)}" + (" (0.5 ns bins)" if edges is not te else ""))
            if w:
                for x in w:
                    ax.axvline(x, color="gray", linestyle="--", linewidth=1.2)
            ax.set_yscale("log")
            ax.set_xlim(-10, 10)
            ax.set_xticks([-8, -4, 0, 4, 8])
            ax.text(0.04, 0.95, f"{JET_LABEL[j]}\n{cl[0]}-{cl[1]}%", transform=ax.transAxes, va="top", fontsize=15)
            ax.legend(loc="upper right", fontsize=10, frameon=False)
    for ax in axs[-1]:
        ax.set_xlabel(rf"{T_CORR} [ns]")
    for ax in axs[:, 0]:
        ax.set_ylabel("Probability density [1/ns]")
    lo_y, hi_y = axs[0, 0].get_ylim()
    axs[0, 0].set_ylim(lo_y, hi_y * 30)
    c.header(axs[0, 2], r)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.11, top=0.93)
    save_fig(fig, c.out / f"timing_cut/T4_tcorr_{r}.png", c.save_pdf)
    plt.close(fig)


# W: calo v2 cut
# ---------------------------------------------------------------------------------------------------------------------

W2_PT = ((0, 10), (10, 15), (15, 20), (20, 30), (30, 40), (40, 60), (60, 100), (100, np.inf))   # leading pT classes


def v2_out(edges):
    """Mask over the calo v2 bins with flow (len(edges) + 1): |v2| >= the cut (bin centres; the flow bins included)."""
    yc = np.concatenate([[-np.inf], 0.5 * (edges[1:] + edges[:-1]), [np.inf]])
    return np.abs(yc) >= (V2_CUT["value"] or 0.48)


def plot_w1(c):
    """Calo v2 before the cut: the cut fraction per 1% bin, the distributions per 10% class and the cut fraction per run."""
    hep.style.use("ATLAS")
    s = c.inputs["sums"]["calov2_1"]                                       # (60, y + 2)
    edges = c.inputs["layout"]["calov2_edges"]
    out = v2_out(edges)
    cut_lab = V2_CUT["cut"] or r"$|v_{2}^{\mathrm{calo}}| \geq 0.48$"
    fig, axs = plt.subplots(3, 1, figsize=(12, 18), gridspec_kw={"hspace": 0.3})
    tot, k = s.sum(1), s[:, out].sum(1)
    x = np.arange(N_CENT) + 0.5
    ok = (tot > 0) & (k > 0)
    axs[0].errorbar(x[ok], k[ok] / tot[ok], yerr=np.sqrt(k[ok]) / tot[ok], fmt="o", color="black", markersize=5)
    axs[0].set_yscale("log")
    axs[0].set_xlim(0, N_CENT)
    axs[0].set_xlabel("Centrality [%]")
    axs[0].set_ylabel("Fraction of events cut")
    info(axs[0], ["Calo v2 cut", f"Events cut, {cut_lab}: {fmt_n(k.sum())} of {fmt_n(tot.sum())}",
                  r"$|z| < 10$ cm & MB, Good Calo-Cent, calibrated sEPD $Q$, no flow failure"], fs=13)
    lo_y, hi_y = axs[0].get_ylim()
    axs[0].set_ylim(lo_y, hi_y * 30)
    c.header(axs[0])
    for kk, cl in enumerate(CENT10):
        hv = s[cl[0]:cl[1]].sum(0)
        if hv.sum() <= 0:
            continue
        axs[1].stairs(hv[1:-1] / hv.sum(), edges, color=plt.cm.viridis(kk / 5), linewidth=1.8,
                      label=f"{cl[0]}-{cl[1]}%: {hv[out].sum() / hv.sum():.1e} cut, {(hv[0] + hv[-1]) / hv.sum():.1e} outside $\\pm 1$")
    for v in (-1, 1):
        axs[1].axvline(v * (V2_CUT["value"] or 0.48), color="gray", linestyle="--")
    axs[1].set_yscale("log")
    axs[1].set_xlabel(r"$v_{2}^{\mathrm{calo}}$ (flow subtraction)")
    axs[1].set_ylabel("Fraction of events")
    axs[1].legend(loc="upper right", fontsize=11, frameon=False)
    lo_y, hi_y = axs[1].get_ylim()
    axs[1].set_ylim(lo_y, hi_y * 100)
    c.header(axs[1])
    pr = c.inputs["per_run"]
    runs = np.array(c.runs)
    rf = div(pr["v2cut"].sum(1), pr["hevent"][:, HEVENT_NOFF])
    axs[2].plot(runs, rf, ".", color="black", markersize=3)
    axs[2].set_yscale("symlog", linthresh=1e-6)
    axs[2].set_xlabel("Run")
    axs[2].ticklabel_format(axis="x", useOffset=False, style="plain")
    axs[2].set_ylabel("Fraction of events cut, 0-60%")
    save_fig(fig, c.out / "calo_v2_cut/W1_calo_v2.png", c.save_pdf)
    plt.close(fig)


def plot_w2(c, r):
    """Calo v2 vs leading-jet pT_calib (before the cut) per jet type and 20% class, and the cut fraction vs leading pT."""
    from matplotlib.colors import LogNorm
    hep.style.use("ATLAS")
    lay = c.inputs["layout"]
    xe, ye = lay["leadpt_edges"], lay["calov2_edges"]
    cut = V2_CUT["value"] or 0.48
    hs = {(j, ic): c.inputs["leadpt"][(j, r, ic)] for j in (MAIN,) for ic in range(len(CENT20))}
    vmax = max(h[1:-1, 1:-1].max() for h in hs.values())
    fig, axs = plt.subplots(1, 3, figsize=(22, 8), sharex=True, sharey=True, gridspec_kw={"wspace": 0.05})
    axs = axs[None, :]
    for row, j in enumerate((MAIN,)):
        for col, cl in enumerate(CENT20):
            ax, h = axs[row, col], hs[(j, col)]
            core = np.where(h[1:-1, 1:-1] > 0, h[1:-1, 1:-1], np.nan)
            pcm = ax.pcolormesh(xe, ye, core.T, norm=LogNorm(vmin=1, vmax=vmax), cmap="viridis", rasterized=True)
            for v in (-cut, cut):
                ax.axhline(v, color="#e41a1c", linestyle="--", linewidth=1.2)
            ax.text(0.96, 0.95, f"{JET_LABEL[j]}\n{cl[0]}-{cl[1]}%\n{fmt_n(h[:, [0, -1]].sum())} outside $\\pm 1$",
                    transform=ax.transAxes, va="top", ha="right", fontsize=14)
            ax.set_xlim(0, 300)
    for ax in axs[-1]:
        ax.set_xlabel(r"Leading-jet $p_{T}^{\mathrm{calib}}$ [GeV] ([0, 10): no jet)")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$v_{2}^{\mathrm{calo}}$ (flow subtraction)")
    fig.colorbar(pcm, ax=axs, label="Events", pad=0.01)
    c.header(axs[0, 2], r)
    save_fig(fig, c.out / f"calo_v2_cut/W2_leadpt_{r}.png", c.save_pdf)
    plt.close(fig)

    out = v2_out(ye)
    fig, axs = plt.subplots(1, 3, figsize=(22, 8), sharey=True, gridspec_kw={"wspace": 0.05})
    xpos = np.arange(len(W2_PT))
    names = ["no jet"] + [f"{lo}-{hi:g}" if np.isfinite(hi) else rf"$\geq {lo}$" for lo, hi in W2_PT[1:]]
    for ax, (col, cl) in zip(axs, enumerate(CENT20)):
        for i, j in enumerate((MAIN,)):
            h = hs[(j, col)]
            k, n = [], []
            for lo, hi in W2_PT:
                ia = int(np.searchsorted(xe, lo)) + 1
                ib = h.shape[0] if not np.isfinite(hi) else int(np.searchsorted(xe, hi)) + 1
                k.append(h[ia:ib][:, out].sum())
                n.append(h[ia:ib].sum())
            k, n = np.array(k), np.array(n)
            ok = (n > 0) & (k > 0)
            ax.errorbar(xpos[ok], k[ok] / n[ok], yerr=binom_err(k[ok], n[ok]), fmt="o", color=JET_COLOR[j],
                        markersize=7, label=f"Leading jet: {JET_LABEL[j]}")
        ax.set_yscale("log")
        ax.set_xticks(xpos)
        ax.set_xticklabels(names, rotation=35, fontsize=13)
        ax.set_xlabel(r"Leading-jet $p_{T}^{\mathrm{calib}}$ [GeV]")
        ax.text(0.05, 0.96, f"{cl[0]}-{cl[1]}%", transform=ax.transAxes, fontsize=20, va="top", weight="bold")
    axs[0].set_ylabel("Fraction of events cut")
    lo_y, hi_y = axs[0].get_ylim()
    axs[0].set_ylim(lo_y, hi_y * 30)
    axs[2].legend(loc="upper right", fontsize=13, frameon=False)
    axs[1].text(0.05, 0.86, f"Cut: {V2_CUT['cut'] or ''}\n" + rf"Jets: $|\eta| < {RADII[r]['eta_max']:g}$, $E > 0$",
                transform=axs[1].transAxes, fontsize=13, va="top")
    c.header(axs[2], r)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.17, top=0.93)
    save_fig(fig, c.out / f"calo_v2_cut/W2_cutfrac_{r}.png", c.save_pdf)
    plt.close(fig)


def cut_jets(c, j, r, cl, sel):
    """(jets of the cut events, jets of the selected events) per pT window, centrality range cl."""
    a = jet_counts(c, j, r, sel, True)[cl[0]:cl[1]].sum(0)
    b = jet_counts(c, j, r, sel)[cl[0]:cl[1]].sum(0)
    return (np.array([a[pt_mask(lo, hi)].sum() for lo, hi in PT_WINDOWS]),
            np.array([b[pt_mask(lo, hi)].sum() for lo, hi in PT_WINDOWS]))


def plot_w3(c, r):
    """Per 20% class: the jets of the calo v2 cut events / the jets of all events (before the cut) vs pT window."""
    hep.style.use("ATLAS")
    t, tw = win_x()
    fig, axs = plt.subplots(1, 3, figsize=(22, 8), sharey=True, gridspec_kw={"wspace": 0.05})
    j = MAIN
    for ax, cl in zip(axs, CENT20):
        a, b = cut_jets(c, j, r, cl, c.sel)
        n = a + b
        ok = (n > 0) & (a > 0)
        if ok.any():
            ax.errorbar(t[ok], a[ok] / n[ok], yerr=binom_err(a[ok], n[ok]), xerr=tw[ok], color=JET_COLOR[j], markersize=7,
                        fmt="o")
        ax.set_yscale("log")
        ax.set_xlim(PT_WINDOWS[0][0], PT_WINDOWS[-1][1])
        ax.set_xlabel(r"Jet $p_{T}^{\mathrm{calib}}$ [GeV]")
        ax.text(0.05, 0.96, f"{cl[0]}-{cl[1]}%", transform=ax.transAxes, fontsize=20, va="top", weight="bold")
    axs[0].set_ylabel("Jets of the cut events / all jets")
    axs[0].set_ylim(1e-8, 1e2)
    axs[0].text(0.05, 0.86, "\n".join([JET_LABEL[j], f"Cut events: {V2_CUT['cut'] or ''}", rf"$|\eta| < {RADII[r]['eta_max']:g}$, $E > 0$",
                                       c.tline(r)]), transform=axs[0].transAxes, fontsize=12, va="top")
    c.header(axs[2], r)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.12, top=0.93)
    save_fig(fig, c.out / f"calo_v2_cut/W3_cutjets_{r}.png", c.save_pdf)
    plt.close(fig)


def plot_w4(c, r):
    """v2 vs centrality in the pT window without (nominal) and with the calo v2 cut events, and with - without."""
    sp = c.sp
    hep.style.use("ATLAS")
    m = c.wmask
    fig, ax, axr = ratio_fig()
    j = MAIN
    a = sp.v2(j, r, m, CENT10, sel=c.sel)["avg"]
    b = sp.v2(j, r, m, CENT10, sel=c.sel, v2cut=True)["avg"]
    for k, (rows, lab, mfc) in enumerate(((a, "Without cut events (nominal)", None), (b, "With cut events", "white"))):
        v, e = jk(rows)
        points(ax, CENT10, v, e, off=(k - 0.5) * 1.2, color=JET_COLOR[j], mfc=mfc, label=lab, xerr=k == 0)
    v, e = jk(b - a)
    points(axr, CENT10, v, e, color="black", xerr=True)
    ax.set_ylabel(r"Jet $v_{2}\{\mathrm{SP}\}$")
    headroom(ax, 2.0, bottom=0)
    info(ax, [f"Calo v2 cut events, R = {RADII[r]['r']:g}", JET_LABEL[j], *EVENT_LINES, jet_line(r, *c.win), c.tline(r),
              SP_LINE, c.jk_line], fs=13)
    ax.legend(loc="upper right", fontsize=12, frameon=False)
    c.header(ax, r)
    axr.set_ylabel("With - without", fontsize=15)
    finish_cent(ax, axr)
    c.save(fig, f"calo_v2_cut/W4_{r}_{c.wtag}.png")


def write_qa_csvs(c):
    """timing_kept.csv and calo_v2_cut_jets.csv."""
    out = c.out / "csv"
    out.mkdir(parents=True, exist_ok=True)
    classes = CENT20 + ((0, 60),)
    with (out / "timing_kept.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["jet", "radius", "events", "cent_lo", "cent_hi", "pt_lo", "pt_hi", "n_all", "n_in_time", "in_time_frac"])
        for j in JETS:
            for r in RADII:
                for v2c in (False, True):
                    for cl in classes:
                        k, n = kept_by_bin(c, j, r, cl, v2c)
                        for (lo, hi), kk, nn in zip(PT_QA, k, n):
                            wr.writerow([j, r, "v2cut" if v2c else "selected", cl[0], cl[1], lo, hi, f"{nn:.0f}", f"{kk:.0f}",
                                         f"{kk / nn:.4f}" if nn else ""])
    with (out / "calo_v2_cut_jets.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["jet", "radius", "jets", "cent_lo", "cent_hi", "pt_lo", "pt_hi", "n_selected_events", "n_cut_events", "cut_frac"])
        for j in JETS:
            for r in RADII:
                for sel in SELS:
                    for cl in classes:
                        a, b = cut_jets(c, j, r, cl, sel)
                        for (lo, hi), aa, bb in zip(PT_WINDOWS, a, b):
                            wr.writerow([j, r, sel, cl[0], cl[1], lo, hi, f"{bb:.0f}", f"{aa:.0f}", f"{aa / (aa + bb):.4g}" if aa + bb else ""])
    print(f"Saved: {out / 'timing_kept.csv'}, {out / 'calo_v2_cut_jets.csv'}")


# CSV
# ---------------------------------------------------------------------------------------------------------------------

def write_csvs(c):
    sp, out = c.sp, c.out / "csv"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    # (level, pairing, flow-failure events, calo v2 cut events, reference-flow normalization) per jet selection
    variants = {"all": [(lv, "opp", False, False, "global") for lv in LEVELS]
                + [("flat", "same", False, False, "global"), ("flat", "opp", False, False, "run"), ("flat", "opp", False, True, "global")],
                "tw": [("rec", "opp", False, False, "global"), ("flat", "opp", False, False, "global"),
                       ("flat", "same", False, False, "global"), ("flat", "opp", False, False, "run"),
                       ("flat", "opp", False, True, "global")]}
    for j in JETS:
        for r in RADII:
            for lo, hi in PT_WINDOWS:
                m = pt_mask(lo, hi)
                for classes, cname in ((CENT10, "10"), (CENT20, "20"), (((0, 60),), "60")):
                    for jsel in SELS:
                        vs = list(variants[jsel]) + ([("flat", "opp", True, False, "global")] if j == "iternf" and jsel == "all" else [])
                        for lv, pair, ffl, v2c, nrm in vs:
                            o = sp.v2(j, r, m, classes, level=lv, pairing=pair, ffail=ffl, norm=nrm, sel=jsel, v2cut=v2c)
                            nominal = (lv, pair, ffl, v2c, nrm) == ("flat", "opp", False, False, "global")
                            im = sp.v2(j, r, m, classes, part="im", sel=jsel) if nominal else None
                            res = {k: jk(o[k]) for k in ("avg", "etapos", "etaneg", "sf")}
                            for ic, cl in enumerate(classes):
                                row = {"jet": j, "radius": r, "jets": jsel, "level": lv, "pairing": pair, "with_ffail": int(ffl),
                                       "with_v2cut": int(v2c), "ref_norm": nrm, "pt_lo": lo, "pt_hi": hi,
                                       "class_width": cname, "cent_lo": cl[0], "cent_hi": cl[1], "n_jets": f"{o['n'][ic]:.0f}"}
                                for k, nm in (("avg", "v2"), ("etapos", "v2_etapos"), ("etaneg", "v2_etaneg"), ("sf", "v2_sf")):
                                    row[nm], row[f"{nm}_err"] = f"{res[k][0][ic]:.6g}", f"{res[k][1][ic]:.3g}"
                                row["v2_err_naive"] = f"{o['naive'][ic]:.3g}" if "naive" in o else ""
                                if im is not None:
                                    v, e = jk(im["avg"])
                                    row["v2_im"], row["v2_im_err"] = f"{v[ic]:.3g}", f"{e[ic]:.3g}"
                                rows.append(row)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (out / "v2.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)
    print(f"Saved: {out / 'v2.csv'} ({len(rows)} rows)")

    rows = []
    for classes, cname in ((CENT1, "1"), (CENT10, "10"), (((0, 60),), "60")):
        terms = {}
        for lv in LEVELS:
            terms[f"re_{lv}"] = jk(sp.ev_class(RES_ROW[("re", lv)], classes))
            terms[f"im_{lv}"] = jk(sp.ev_class(RES_ROW[("im", lv)], classes))
            ph = np.arctan2(sp.ev_class(RES_ROW[("im", lv)], classes), sp.ev_class(RES_ROW[("re", lv)], classes))
            terms[f"phase_{lv}"] = jk(ph)
        for k in ("pQS2", "pQN2", "pQx_S", "pQy_S", "pQx_N", "pQy_N", "pQxRec_S", "pQyRec_S", "pQxRec_N", "pQyRec_N",
                  "pQxRaw_S", "pQyRaw_S", "pQxRaw_N", "pQyRaw_N"):
            terms[k] = jk(sp.ev_class(EV[k], classes))
        n = np.array([sp.E[0, EV["pQSQN_re"], SW][lo:hi].sum() for lo, hi in classes])
        for ic, cl in enumerate(classes):
            row = {"class_width": cname, "cent_lo": cl[0], "cent_hi": cl[1], "n_events": f"{n[ic]:.0f}"}
            for k, (v, e) in terms.items():
                row[k], row[f"{k}_err"] = f"{v[ic]:.6g}", f"{e[ic]:.3g}"
            rows.append(row)
    with (out / "reference_flow.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"Saved: {out / 'reference_flow.csv'}")

    pr, ev = c.inputs["per_run"], c.inputs["per_run"]["ev"]
    fc = central_share(c)
    rv = {(k, own): run_v2(c, ik, 0, 0, 20, own)[0] for ik, k in enumerate(JRUN_KEYS) for own in (False, True)}
    labels = c.inputs["layout"]["hevent_labels"]
    with (out / "runs.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["run", "group", "lumi_ub", "f4a_cent_events", *labels, "ffail_events", "calo_v2_cut_events", "qsqn_re_0_60",
                     "phase_0_60", "qs2_over_qn2", "central_share_1_5_of_0_20",
                     *[f"v2_{j}_{r}_{win_tag(*PT_WINDOWS[0])}_0_20_{nm}" for j, r in JRUN_KEYS for nm in ("nominal", "runres")],
                     *[f"iternf_{r}_jets_{win_tag(lo, hi)}" for r in RADII for lo, hi in PT_WINDOWS],
                     *[f"iternf_{r}_ffail_jets_{win_tag(lo, hi)}" for r in RADII for lo, hi in PT_WINDOWS]])
        for i, run in enumerate(c.runs):
            wr.writerow([run, c.inputs["groups"][i], f"{pr['lumi'][i]:.6g}", f"{pr['f4a_cent'][i]:.0f}",
                         *[f"{x:.0f}" for x in pr["hevent"][i]], f"{pr['ffail'][i].sum():.0f}", f"{pr['v2cut'][i].sum():.0f}",
                         f"{div(ev[i, EV['pQSQN_re'], SY].sum(), ev[i, EV['pQSQN_re'], SW].sum()):.6g}",
                         f"{np.arctan2(ev[i, EV['pQSQN_im'], SY].sum(), ev[i, EV['pQSQN_re'], SY].sum()):.4g}",
                         f"{div(run_means(ev[i:i + 1], EV['pQS2']), run_means(ev[i:i + 1], EV['pQN2']))[0]:.4g}",
                         f"{fc[i]:.4f}", *[f"{rv[(k, own)][i]:.4g}" for k in JRUN_KEYS for own in (False, True)],
                         *[f"{c.inputs['jthr'][r][i, 0, k]:.0f}" for r in RADII for k in range(len(PT_WINDOWS))],
                         *[f"{c.inputs['jthr'][r][i, 1, k]:.0f}" for r in RADII for k in range(len(PT_WINDOWS))]])
    print(f"Saved: {out / 'runs.csv'}")


# Main
# ---------------------------------------------------------------------------------------------------------------------

def summary(inputs):
    pr = inputs["per_run"]
    he = pr["hevent"].sum(0)
    print("Cut flow (all runs):")
    for lab, v in zip(inputs["layout"]["hevent_labels"], he):
        print(f"  {lab:<24} {v:>16,.0f}")
    entries, f4a = pr["hevent"][:, 0], pr["f4a_cent"]
    # the f4a hEvent is a TH1F, summed by hadd: counts above 2^24 are rounded (steps of 2 above 2^24, 4 above 2^25)
    bad = [(run, e, f) for run, e, f in zip(inputs["runs"], entries, f4a)
           if not (np.isfinite(f) and abs(e - f) <= max(1.0, 3e-7 * f))]
    print(f"Completeness: {len(inputs['runs']) - len(bad)} of {len(inputs['runs'])} runs have Jet-V2 entries = f4a hEvent 'Cent'"
          " (within TH1F precision)")
    for run, e, f in bad[:20]:
        print(f"  run {run}: Jet-V2 entries {e:.0f}, f4a Cent {f:.0f} ({e / f:.4f})" if np.isfinite(f) and f else f"  run {run}: no f4a count")
    if inputs["pt_under"]:
        print(f"Warning: {inputs['pt_under']:.0f} jets below pT_calib = 10 GeV in the profiles (expected none)")
    print(f"Calo v2 cut events: {pr['v2cut'].sum():,.0f} (hEvent: {(pr['hevent'][:, HEVENT_NOFF] - pr['hevent'][:, HEVENT_SEL]).sum():,.0f})")
    for (j, r), v in sorted(inputs["tnan"].items()):
        if v.sum():
            print(f"Jets with t, t0 or x not finite (out of time): {j} {r}: {v.sum():,.0f}")
    g = np.bincount(inputs["groups"], weights=pr["hevent"][:, HEVENT_SEL])
    print(f"Jackknife groups: {inputs['n_groups']}, selected events per group {g.min():,.0f}-{g.max():,.0f}")
    lumi = pr["lumi"]
    return float(np.nansum(lumi)) if np.isfinite(lumi).any() else None


def main():
    parser = argparse.ArgumentParser(description="Jet v2{SP} vs centrality from the Jet-V2 production (tasks/jet-v2-sp.md)")
    parser.add_argument("-f", "--file", type=Path, default=Path("/sphenix/user/anarde/sEPD-Study/jetV2/12-07-26/test.list"),
                        help="List of Jet-V2 ROOT files named <run>.root, from jetV2/12-07-26 on (default: %(default)s)")
    parser.add_argument("-l", "--lumi-list", type=Path, default=Path("/sphenix/user/anarde/sEPD-Study/f4a_bkgsub/12-04-26/test.list"),
                        help="List of the f4a hist files <run>.root, for hLuminosity and the event count (default: %(default)s)")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("/sphenix/user/anarde/sEPD-Study/plots/Jet-Ana/jet_v2"),
                        help="Output directory (default: %(default)s)")
    parser.add_argument("-w", "--timing-window-file", type=Path, default=DEFAULT_WINDOW_FILE,
                        help="Timing window CSV of the production, for the labels only (default: %(default)s)")
    parser.add_argument("--runs", nargs="*", type=int, help="Specific run number(s) (default: all runs in the list)")
    parser.add_argument("-b", "--pt-window", type=int, default=30, choices=[lo for lo, _ in PT_WINDOWS],
                        help="Low edge of the pT_calib window of the single-window plots [GeV]; the windows are "
                        + ", ".join(f"{lo}-{hi}" for lo, hi in PT_WINDOWS) + " (default: %(default)s)")
    parser.add_argument("-g", "--groups", type=int, default=20, help="Jackknife run groups (default: %(default)s)")
    parser.add_argument("-j", "--jobs", type=int, default=min(8, os.cpu_count() or 1), help="Parallel workers (default: %(default)s)")
    parser.add_argument("--save-pdf", action="store_true", help="Save PDF versions in addition to PNG")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Input cache directory (default: <output-dir>/cache)")
    parser.add_argument("--no-cache", action="store_true", help="Neither read nor write the input cache")
    parser.add_argument("--refresh-cache", action="store_true", help="Reread the ROOT files and overwrite the cache")
    args = parser.parse_args()

    timer = StageTimer()
    files = parse_list_file(args.file)
    lumi_files = parse_list_file(args.lumi_list) if args.lumi_list and args.lumi_list.exists() else {}
    if args.runs:
        files = {r: p for r, p in files.items() if r in set(args.runs)}
    if not files:
        sys.exit("No runs to process")
    tasks = [(r, files[r], lumi_files.get(r)) for r in sorted(files)]
    missing = [r for r, _, f in tasks if f is None]
    if missing:
        print(f"Warning: no f4a hist file for {len(missing)} run(s) (e.g. {missing[:5]})")
    n_groups = min(args.groups, len(tasks))

    cache_path = None
    if not args.no_cache:
        cache_dir = args.cache_dir if args.cache_dir is not None else args.output_dir / "cache"
        cache_path = cache_dir / f"inputs_{cache_key(tasks, n_groups)}.pkl"
    if cache_path is not None and cache_path.exists() and not args.refresh_cache:
        print(f"Reading the inputs from the cache {cache_path}")
        with cache_path.open("rb") as f:
            inputs = pickle.load(f)
    else:
        inputs = load_inputs(tasks, args.jobs, n_groups, timer)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("wb") as f:
                pickle.dump(inputs, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"Saved the input cache {cache_path}")
    timer("inputs")

    lumi = summary(inputs)
    set_event_lines(inputs["layout"]["hevent_labels"])
    windows = read_windows(args.timing_window_file)
    if not windows:
        print(f"Warning: no single timing windows in {args.timing_window_file}: the in-time labels have no values")
    c = Ctx(SP(inputs), inputs, lumi, args.output_dir, (args.pt_window, dict(PT_WINDOWS)[args.pt_window]), args.save_pdf, windows)
    c.dist = load_walk_dists(tasks, args.jobs, None if cache_path is None else cache_path.parent, args.refresh_cache)
    timer("walk-through distributions")
    plot_q1(c)
    plot_q2_ref_imag(c)
    plot_q2_ep_status(c)
    plot_q2_runs(c)
    plot_f1(c)
    plot_w1(c)
    for r in RADII:
        plot_q2_jet_u(c, r)
        plot_q2_imag_v2(c, r)
        plot_f2(c, r)
        plot_t1(c, r)
        plot_t2(c, r)
        plot_t3(c, r)
        plot_t4(c, r)
        plot_t5(c, r)
        plot_w2(c, r)
        plot_w3(c, r)
        plot_w4(c, r)
        plot_x1(c, r)
    d2_csv = []
    for r in RADII:
        plot_v1(c, r)
        for w in V1_EXTRA_WINDOWS:                                 # V1 also for these pT windows
            if w != c.win:
                c.win, win0 = w, c.win
                plot_v1(c, r)
                c.win = win0
        plot_v1_eta(c, r)
        plot_v2_windows(c, (r,))
        plot_v3(c, (r,))
        plot_v4(c, r)
        plot_n1(c, r)
        plot_c1(c, r)
        for j in JETS:                                             # plots for MAIN only, fits of both in d2_fits.csv
            d2_csv += plot_d2(c, j, r)
    for r in RADII:
        plot_r1(c, r)
        plot_r2(c, r)
        plot_r3(c, r)
        plot_r4(c, r)
        plot_r5(c, r)
        plot_d1_uq_main(c, r)
        plot_v0_terms(c, r)
        walk = plot_walkthrough(c, r)
    plot_v2_windows(c, tuple(RADII))                               # R = 0.2 and 0.3 overlaid
    plot_v3(c, tuple(RADII))
    plot_s2(c, walk)                                               # the reference flow: the same for both radii
    plot_s2d(c, walk)
    plot_d1(c)
    write_d2_csv(c, d2_csv)
    timer("plots")
    write_csvs(c)
    write_qa_csvs(c)
    timer("csv")


if __name__ == "__main__":
    main()
