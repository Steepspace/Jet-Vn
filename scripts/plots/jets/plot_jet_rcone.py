#!/usr/bin/env python3
"""Random cones vs anti-kt jets (tasks/jet-random-cone-fakes.md), from the Jet-RCone production (one merged file per run,
macros/analysis/Jet-RCone.C): the random-cone spectrum over the jet spectrum, at raw pT and at calibrated pT.

Cones and jets: the towers of the iterative UE subtraction with flow modulation (sEPD Psi_2), one random cone per radius
per event; the jets at their raw pT (UE-subtracted, no jet energy scale correction), as the cones; both in |eta| < 0.9
(R = 0.2) or 0.8 (R = 0.3). Events: the Jet-V2 selection (|z| < 10 cm, MB, Good Calo-Cent, calibrated sEPD event plane,
no flow failure, |calo v2| < 0.48); the calo v2 cut events (_v2cut) are not used here. Jets and cones in time (JET_SEL,
CONE_SEL; from 12-16-26): the jets' timing cut, t - t0 - f(x) in the window of the timing files, applied to both (the cone
x = OHCal energy / energy of the subtracted cone; cones without a time are cut). Every cone-vs-jet comparison uses them
(S1, S2, F0-F5, the cone_jet_ratio CSV, the tail v2 and the bias prediction E4-E6); the cone-only description of the UE
(C1-C5, R1, M1, cone_stats.csv, the modulation and resolution E1-E3) uses all cones. 12-14-26 to 12-15-26: all jets vs all
cones; until 12-14-26: in-time jets vs all cones.

Per 20% centrality class, in 1 GeV bins (the class's events cancel in the ratio):
  independent cones   N_ind = available area / cone area = 2 pi (2 eta_max) / (pi R^2) = 4 eta_max / R^2: 90.0 for
                      R = 0.2 (|eta| < 0.9), 35.6 for R = 0.3 (|eta| < 0.8). The vertex shifts the allowed range per event,
                      so the exact mean width (pDetaAcc of Jet-RCone) is 1.3 % smaller; not used.
  ratio               cones x N_ind / jets (one cone per event: as if every independent cone were a jet). It is about
                      0.6 at raw pT above ~8 GeV in every class, peripheral included: the cone tail is mostly the real
                      jets the cones fall on, not fakes.
  mirrored cones      the negative side of the cone pT reflected about 0 (S1, S2): the UE fluctuations alone.

Raw pT completeness: the trees hold jets with calibrated pT >= 10 GeV only. Above the raw pT where every jet has a
calibrated pT >= 10 GeV, the raw jet spectrum is complete; it is taken as the 99.9th percentile of the raw pT of the jets
in the lowest calibrated bin (10-11 GeV), and below it the plots are shaded.

Calibrated pT (S2, F1, F2, F4, F5, M1, the calib rows of the CSV; Jet-RCone from 12-13-26): every cone is calibrated in
Jet-RCone with the jet energy scale of the trees (the legacy JetCalib functions, f(raw pT) per z and eta bin), at its own
eta and the event vertex, as a jet of that raw pT would be; the jets are at their stored calibrated pT (Jet-RCone checks
that f of the raw pT gives it back: hJesClosure, printed). Only cones with raw pT > 0 are calibrated (f has poles at
negative pT); the mirrored cones are calibrated at |raw pT|. The trees keep jets with calibrated pT >= 10 GeV, so the
calibrated jet spectrum is complete from 10 GeV. The R = 0.2 calibrated plots start at 12 GeV (CALIB_START: a jet-side step at
11-12 GeV, likely the 7 GeV seed threshold of the iterative subtraction), R = 0.3 at 10 GeV. Until 12-11-26 the cones were moved to calibrated pT with the
P(pT_calib bin | raw bin) map of the jets, 0-60% (h2JetCalibRawPt); the event-plane section still uses that map, and the
summary prints the calibrated cone/jet ratio with the map over the direct one.

Errors (CSV): Poisson on the cone and jet counts, added in quadrature for the ratio.

Outputs, under --output-dir:
  cones/C1_cone_pt_<r>.png          subtracted cone pT per 20% class (probability per GeV), with a Gaussian of the same mean
                                    and RMS
  cones/C1b_cone_unsub_pt_<r>.png   C1 for the cones before the UE subtraction (unsubtracted cone pT)
  cones/C2_cone_width.png           RMS and mean of the subtracted cone pT, and the subtracted UE in the cone, vs centrality
  cones/C3_cone_position_<r>.png    cone eta-phi map and eta distribution with the acceptance and N_ind
  cones/C4_cone_mirror_mean_<r>.png cone pT mirrored about its mean: right and left side vs |pT - mean| / RMS per
                                    20% class, with (top) and without (bottom) the UE subtraction, unit Gaussian
  cones/C5_cone_mirror_ratio_<r>.png right / left side of C4 per 20% class, with and without the subtraction
  cones/C6_cone_sub_unsub_<r>.png   subtracted and unsubtracted cone pT, each shifted by its own peak, in single 1%
                                    centrality bins (C6_BINS), with subtracted / unsubtracted below: does the UE
                                    subtraction make the high-pT tail? Peak and sigma: Gaussian fit to the core (fit_core,
                                    +-1 sigma, iterated); RMS of the whole distribution next to them
  csv/cone_mirror_mean.csv          the C4 / C5 numbers per radius, subtraction, 20% class and d bin
  spectra/S1_spectra_<r>.png        jets per GeV, the cones and the mirrored cones (x N_ind) vs raw pT, per 20% class
  fakes/F0_cone_jet_ratio_<r>.png   cones x N_ind / jets vs raw pT (1 GeV bins) per 20% class, Poisson errors
                                    (all ratio plots: bins with < 10 cones not drawn)
  calib/M1_calib_map_<r>.png        P(pT_calib bin | raw bin) of the cones, 0-60%: what the calibration does to the cones
  spectra/S2_spectra_calib_<r>.png  S1 vs calibrated pT
  spectra/S3_spectra_timing_<raw|calib>_<r>.png    the timing cut: cone (x N_ind) and jet spectra of all cones and
                                    jets (dashed) and of the in-time ones (solid) per 20% class; lower panels in time /
                                    all (kept fraction) of the cones and of the jets, binomial errors
  fakes/F1_cone_jet_ratio_calib_<r>.png   F0 vs calibrated pT (1 GeV bins)
  fakes/F2_cone_jet_ratio_calib_radii.png F1 per 20% class (three panels), R = 0.2 and 0.3 overlaid
  fakes/F3_mirror_jet_ratio_<r>.png, F4_mirror_jet_ratio_calib_<r>.png, F5_mirror_jet_ratio_calib_radii.png
                                    F0, F1, F2 with the mirrored negative side of the cones (UE only), log y
  fakes/F6_timing_ratio_<raw|calib>_<r>.png        the timing cut: the cone/jet ratio of all cones and jets (no
                                    timing cut) and of the in-time ones per 20% class (top), and in time / all (bottom)
                                    = (cones kept / cones) / (jets kept / jets), binomial errors (subsets)
  fakes/F7_timing_mirror_ratio_<raw|calib>_<r>.png F6 for the mirrored cones
  fakes/F9_cone_jet_ratio_raw_radii_all.png  F0 with both radii (as F2) for all cones and jets (no timing cut);
                                    --raw-ratio-only writes only this (works for one run, e.g. --runs 68144)
  fakes/F8_timing_ratio_calib_radii.png F2 with all (open) and in-time (filled) cones and jets, both radii; lower
                                    panels in time / all per radius
  csv/cone_jet_ratio_timing.csv     the F6 / F7 numbers per radius, pT type, cone type, 20% class and ratio bin
  runs/R1_runs.png                  per run: mean and RMS of the subtracted cone pT (0-20%, 20-40%), both radii
  csv/cone_jet_ratio.csv            cones, mirrored cones, jets and both ratios per 1 GeV bin (radius, raw /
                                    calibrated pT, 20% class)
  csv/cone_stats.csv                cone statistics per radius and 10% / 20% class

Time (Jet-RCone from the 12-14-26-68144 production on; --time-only writes only these): t - t0 of the MBD vs raw pT
per 20% class, t the energy-weighted time of the towers above 0.1 GeV (the same for jets and cones), no OHCal-fraction
correction, no timing cut; the mean t - t0 per pT bin on top (1 GeV bins, wider at high pT as RATIO_BINS["raw"]):
  time/T1_jet_time_pt_<r>.png       jets (all jets passing the cuts)
  time/T2_cone_time_pt_<r>.png      subtracted random cones
  time/T3_time_profile_<r>.png      the means of T1 and T2 overlaid
  time/T4_time_std_<r>.png          the standard deviations of t - t0 of the jets and cones overlaid
  time/T5_jet_time_corr_pt_<r>.png  T1 for the corrected time t - t0 - f(x) of the jets' timing cut, window dashed
  time/T6_cone_time_corr_pt_<r>.png T2 likewise, x = OHCal energy / cone energy of the subtracted cone
  time/T7_time_cut_fraction_<r>.png fraction of jets and of cones cut by the timing cut vs raw pT (Jet-RCone 12-15-26 on)

Cones vs the event plane (tasks/jet-v2-bias.md, Step 1): Delta phi = |phi_cone - Psi_2| folded into [0, pi/2], Psi_2 of
the sEPD North+South (the plane of the flow subtraction), South and North. The modulation a of the mean cone pT,
<pT> = c + 2 a cos 2 Delta phi (least squares over the Delta phi bins, per 1% bin), is diluted by the event-plane
resolution R = <cos 2(Psi_2 - Psi_RP)>: a_true = a / R per 1% bin. R from <cos 2(Psi_S - Psi_N)> of the event QA
(5% bins, --ep-qa-list): R_S = R_N = sqrt(<cos>), R_NS = R(sqrt(2) chi_sub) (Ollitrault, k = 1). Cross-check without the
chi extrapolation: the unsubtracted cones see the same a_true in the three planes, so R_NS = a_NS / sqrt(a_S a_N / <cos>).
The energy-scale bias of real jets in a calibrated window is a_true <n(x) / x>, x the raw pT of the window's jets
(P(raw | calib) of the jets) and n(x) = -dln N / dln x the local slope of the raw jet spectrum. Fakes: the v2 of
the mirrored negative cone side (UE fluctuations only) per raw bin, plus the shift term -2 a_true s(x) (s = dln m / dx of
the mirrored spectrum; assumes a symmetric UE distribution), mapped to calibrated pT, times f = mirrored cones x N_ind /
jets. Outputs:
  event_plane/E1_cone_vs_psi_<r>.png      <cone pT> - c vs Delta phi per 20% class, with and without the subtraction
  event_plane/E2_modulation.png           a_true vs centrality (both radii, three planes) and the leftover fraction
  event_plane/E3_resolution.png           <cos 2(Psi_S - Psi_N)>, R_NS and R_S/R_N, from the event QA and from the cones
  event_plane/E4_tail_v2_<r>.png          v2 of the cone and mirrored-cone yields vs raw pT per 20% class
  event_plane/E5_bias_prediction_<r>.png  jet v2 (JET_SEL jets) vs calibrated pT window with the predicted bias terms
  event_plane/E6_noflow_gap.png           v2 with minus without the flow subtraction: measured and predicted
  csv/cone_ep_modulation.csv              a (measured plane) and a_true per radius, plane, cone type and class
  csv/v2_bias_prediction.csv              the E5 / E6 numbers per radius, class and window
"""

import argparse
import concurrent.futures
import csv
import hashlib
import os
from pathlib import Path
import pickle
import sys

import numpy as np
import uproot
from scipy.optimize import brentq
from scipy.special import i0e, i1e
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mplhep as hep

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_jet_bkgsub_compare import save_fig                      # noqa: E402
from plot_jet_noflow_compare import parse_list_file                # noqa: E402
from plot_jet_iternf_timing import StageTimer, add_header          # noqa: E402
from plot_jet_dijet_control import RADII                           # noqa: E402
from plot_jet_dijet_timing import fmt_n                            # noqa: E402

CACHE_VERSION = 7                                          # 2: no pDetaAcc (geometric N_ind); 3: cones vs Psi_2;
                                                           # 4: calibrated cones and jets; 5: cone and jet time;
                                                           # 6: corrected time, in-time cones;
                                                           # 7: in-time calibrated / mirrored / Delta phi cones
JET_CALIB_MIN = 10.0                                       # the trees keep jets with calibrated pT >= this [GeV]
# Start of the calibrated plots and CSV rows per radius [GeV]. R = 0.2: 12 GeV, not 10: its jets dip at 11-12 GeV
# calibrated and pile up at 12-13 GeV (the cones do not), likely the 7 GeV seed-jet threshold of the iterative
# subtraction (raw 7 GeV = 11.3-11.9 GeV calibrated); R = 0.3 is smooth from 10 GeV
CALIB_START = {"r02": 12.0}

N_CENT = 60                                                # 1% bins, 0-60%
CENT10 = tuple((c, c + 10) for c in range(0, 60, 10))      # cone_stats.csv only
CENT20 = ((0, 20), (20, 40), (40, 60))
COL20 = ("#1b9e77", "#d95f02", "#7570b3")
R_COLOR = {"r02": "#e41a1c", "r03": "#377eb8"}
R_MARKER = {"r02": "o", "r03": "s"}
SELS = ("all", "tw")                                       # both read (cache); only JET_SEL is used
JET_SEL = "tw"                                             # jets vs the cones: in time (the jets' timing cut)
CONE_SEL = "tw"                                            # cones vs the jets: in time, as the jets
SEL_SUFFIX = {"all": "", "tw": "_tw"}
SEL_LABEL = {"all": "All jets (no timing cut)", "tw": "In-time jets"}
SEL_LINE = {"all": "All cones and jets (no timing cut)", "tw": "In-time cones and jets"}[CONE_SEL]
CONE_SEL_LINE = {"all": "All cones (no timing cut)", "tw": "In-time cones"}[CONE_SEL]      # cones vs jets, cones only
ALL_CONES_LINE = "All cones (no timing cut)"                 # the cone-only plots (C1-C5, R1, M1, E1-E3)
JET_SEL_LINE = {"all": "All anti-kt jets (no timing cut)", "tw": "In-time anti-kt jets"}[JET_SEL]
CONE_LEG = {"all": ("Random cones", "Mirrored negative side"),
            "tw": ("In-time random cones", "In-time mirrored negative side")}[CONE_SEL]   # S1, S2 legends
RAW_MAX = 40                                               # upper end of the raw pT axis of F0 [GeV]
CALIB_MAX = 60                                             # upper end of the calibrated pT axis of S2 / CSV [GeV]
RATIO_CALIB_MAX = 50                                       # ... of the calibrated ratio plots (F1, F2, F4, F5)
# Ratio plots (F0-F5): 1 GeV bins at low pT, wider where the 1 GeV errors grow (the CSV keeps 1 GeV bins):
# (edge, width) pairs: from each edge on, bins of that width [GeV]
RATIO_BINS = {"raw": ((15, 2), (25, 5)), "calib": ((20, 2), (30, 5))}
MIRROR_YMIN = 1e-4                                         # lower end of the log y axis of the mirror ratios (F3-F5)
COMPLETE_Q = 0.999                                         # quantile of the raw pT in the lowest calibrated bin
CONE_COLOR = "#e41a1c"
MIRROR_COLOR = "#2166ac"
PLANES = ("NS", "S", "N")                                  # sEPD planes of the cone vs Psi_2 hists
PLANE_LABEL = {"NS": "North+South", "S": "South", "N": "North"}
V2_WINDOWS = ((15, 20), (20, 25), (25, 30), (30, 35), (35, 40), (40, 50))   # calibrated windows of the jet v2 (E5, E6)
TAIL_RAW = (2, 30)                                         # raw pT range of the tail v2 (E4) [GeV]
TAIL_MIN = 2000                                            # tail v2: 1 GeV raw bins with fewer cones not used

EVENT_LINES = [r"$|z| < 10$ cm & MB, Good Calo-Cent", r"Calibrated sEPD $Q$, no flow failure, $|v_{2}^{\mathrm{calo}}| < 0.48$"]
SUB_LINE = "Iterative UE subtraction with flow modulation"


# Input
# ---------------------------------------------------------------------------------------------------------------------

def prof_sums(h):
    """(Sum w y, Sum w y^2, Sum w) per bin of a TProfile, with flow."""
    (arr,) = h.base(uproot.models.TArray.Model_TArray)
    return (np.asarray(arr, dtype=np.float64), np.asarray(h.member("fSumw2"), dtype=np.float64),
            np.asarray(h.member("fBinEntries"), dtype=np.float64))


def prof2_sums(h):
    """(Sum w y, Sum w y^2, Sum w) per bin of a TProfile2D, as (3, x bins, y bins) without flow."""
    nx, ny = h.member("fXaxis").member("fNbins"), h.member("fYaxis").member("fNbins")
    (arr,) = h.base(uproot.models.TArray.Model_TArray)
    return np.stack([np.asarray(a, dtype=np.float64).reshape(ny + 2, nx + 2).T[1:-1, 1:-1]
                     for a in (arr, h.member("fSumw2"), h.member("fBinEntries"))])


def vals(f, name):
    """values(flow=True) of a TH1 / TH2, as float64."""
    return f[name].values(flow=True).astype(np.float64)


def read_layout(path, ep_qa=None):
    with uproot.open(path) as f:
        h = f["h2ConeSubPtCent_r02"]
        m = f["h2JetCalibRawPt_r02_cent0_20"]
        e = f["h2ConeEtaPhi_r02"]
        lay = {"pt_edges": h.axis(1).edges(), "unsub_edges": f["h2ConeUnsubPtCent_r02"].axis(1).edges(),
               "calib_edges": m.axis(0).edges(), "raw_map_edges": m.axis(1).edges(),
               "cal_edges": f["h2JetCalibPtCent_r02"].axis(1).edges(),
               "eta_edges": e.axis(0).edges(), "phi_edges": e.axis(1).edges(),
               "dphi_edges": f["p2ConeSubPtDphi_r02_NS"].axis(1).edges(),
               "dphi_pt_edges": f["h2ConeSubPtDphi_r02_cent0_10"].axis(1).edges(),
               "hevent_labels": list(f["hEvent"].axis().labels())}
        lay["time_edges"] = None
        if "h2ConeTimePt_r02_cent0_20" in f:                                         # Jet-RCone from 12-14-26-68144
            t = f["h2ConeTimePt_r02_cent0_20"]
            lay["time_edges"] = (t.axis(0).edges(), t.axis(1).edges())             # (pT, t - t0)
    lay["res_edges"] = None
    if ep_qa is not None:
        with uproot.open(ep_qa) as g:
            lay["res_edges"] = g["pCos2DeltaPsi2_Cent"].axis().edges()
    return lay


# summed over runs (the big arrays); per cent bin the TH2 x flow bins are dropped ([1:-1]), the pT flow bins kept
SUM_KEYS = ("cent", "cent_v2cut", "ffail", "hevent", "epstatus")


def load_run(task):
    run, path, f4a, ep_qa = task
    d = {}
    try:
        with uproot.open(path) as f:
            d["hevent"] = f["hEvent"].values().astype(np.float64)
            d["cent"] = f["hCentrality"].values().astype(np.float64)
            d["cent_v2cut"] = f["hCentrality_v2cut"].values().astype(np.float64)
            d["ffail"] = f["hFlowFailCent"].values().astype(np.float64)
            d["epstatus"] = f["h2EPStatusCent"].values().astype(np.float64)
            for r in RADII:
                d[f"cone_{r}"] = vals(f, f"h2ConeSubPtCent_{r}")[1:-1]                 # (60, n_pt + 2)
                d[f"unsub_{r}"] = vals(f, f"h2ConeUnsubPtCent_{r}")[1:-1]
                for s in SELS:
                    d[f"jet_{s}_{r}"] = vals(f, f"h2JetRawPtCent_{r}{SEL_SUFFIX[s]}")[1:-1]
                    d[f"jcal_{s}_{r}"] = vals(f, f"h2JetCalibPtCent_{r}{SEL_SUFFIX[s]}")[1:-1]  # (60, n_cal + 2)
                d[f"ccal_{r}"] = vals(f, f"h2ConeSubCalibPtCent_{r}")[1:-1]               # raw <= 0: underflow
                d[f"cmir_{r}"] = vals(f, f"h2ConeMirrorCalibPtCent_{r}")[1:-1]            # raw >= 0: underflow
                d[f"cmap_{r}"] = vals(f, f"h2ConeCalibRawPt_{r}")                         # (calib + 2, raw + 2)
                d[f"jesclos_{r}"] = f[f"hJesClosure_{r}"].values().astype(np.float64)     # checked, disagreeing
                sw, sw2, n = prof_sums(f[f"pConeBkgPt_{r}"])
                d[f"bkg_{r}"] = np.stack([sw[1:-1], sw2[1:-1], n[1:-1]])
                d[f"etacut_{r}"] = f[f"hConeEtaCutCent_{r}"].values().astype(np.float64)
                d[f"outrange_{r}"] = f[f"hConeOutOfRangeCent_{r}"].values().astype(np.float64)
                d[f"etaphi_{r}"] = f[f"h2ConeEtaPhi_{r}"].values().astype(np.float64)
                d[f"map_{r}"] = np.stack([vals(f, f"h2JetCalibRawPt_{r}_cent{lo}_{hi}") for lo, hi in CENT20])
                for pl in PLANES:
                    d[f"psub_{r}_{pl}"] = prof2_sums(f[f"p2ConeSubPtDphi_{r}_{pl}"])         # (3, 60 cent, dphi)
                    d[f"punsub_{r}_{pl}"] = prof2_sums(f[f"p2ConeUnsubPtDphi_{r}_{pl}"])
                d[f"h2dphi_{r}"] = np.stack([vals(f, f"h2ConeSubPtDphi_{r}_cent{lo}_{hi}")[1:-1] for lo, hi in CENT10])
            d["psibad"] = f["hPsiNSBadCent"].values().astype(np.float64)
            if "h2ConeTimePt_r02_cent0_20" in f:                                     # cone and jet time
                for r in RADII:
                    for obj, name in (("cone", "Cone"), ("jet", "Jet")):
                        d[f"time_{obj}_{r}"] = np.stack([vals(f, f"h2{name}TimePt_{r}_cent{lo}_{hi}") for lo, hi in CENT20])
                        d[f"notime_{obj}_{r}"] = vals(f, f"h{name}NoTimePt_{r}")
            if "h2ConeTimeCorrPt_r02_cent0_20" in f:                                 # corrected time, cone timing cut
                for r in RADII:
                    for obj, name in (("cone", "Cone"), ("jet", "Jet")):
                        d[f"tcorr_{obj}_{r}"] = np.stack([vals(f, f"h2{name}TimeCorrPt_{r}_cent{lo}_{hi}") for lo, hi in CENT20])
                    d[f"cone_tw_{r}"] = vals(f, f"h2ConeSubPtCent_{r}_tw")[1:-1]
            if "h2ConeSubCalibPtCent_r02_tw" in f:                                   # in-time cones (12-16-26 on)
                for r in RADII:
                    d[f"ccal_tw_{r}"] = vals(f, f"h2ConeSubCalibPtCent_{r}_tw")[1:-1]
                    d[f"cmir_tw_{r}"] = vals(f, f"h2ConeMirrorCalibPtCent_{r}_tw")[1:-1]
                    d[f"h2dphi_tw_{r}"] = np.stack([vals(f, f"h2ConeSubPtDphi_{r}_cent{lo}_{hi}_tw")[1:-1] for lo, hi in CENT10])
        if ep_qa is not None and ep_qa.exists():
            with uproot.open(ep_qa) as g:
                sw, sw2, n = prof_sums(g["pCos2DeltaPsi2_Cent"])
                d["res_cos"] = np.stack([sw[1:-1], sw2[1:-1], n[1:-1]])                    # (3, 5% bins)
                d["res_runs"] = np.ones(1)
        d["f4a_cent"], d["lumi"] = np.nan, np.nan
        if f4a is not None and f4a.exists():
            with uproot.open(f4a) as g:
                h = g["hEvent"]
                labels = list(h.axis().labels())
                if "Cent" in labels:
                    d["f4a_cent"] = float(h.values()[labels.index("Cent")])
                if "hLuminosity" in g:
                    d["lumi"] = float(g["hLuminosity"].values()[0]) * 1000.0                # nb^-1 -> ub^-1
    except (KeyError, OSError, ValueError) as e:
        print(f"Warning: run {run}: {e}, skipping")
        return run, None
    return run, d


def run_summary(d, centers):
    """Per run: the cone moments (n, Sum x, Sum x^2) per 20% class (bin centres, flow bins excluded) and the events."""
    out = {"events": d["cent"].sum()}
    for r in RADII:
        c = d[f"cone_{r}"][:, 1:-1]
        mom = []
        for lo, hi in CENT20:
            v = c[lo:hi].sum(0)
            mom.append((v.sum(), (v * centers).sum(), (v * centers ** 2).sum()))
        out[f"mom_{r}"] = np.array(mom)
    return out


def cache_key(tasks):
    h = hashlib.sha1(f"v{CACHE_VERSION}".encode())
    for run, *paths in tasks:
        for q in paths:
            if q is not None and q.exists():
                st = q.stat()
                h.update(f"{run}:{q}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


def load_inputs(tasks, n_jobs):
    layout = read_layout(tasks[0][1], next((t[3] for t in tasks if t[3] is not None and t[3].exists()), None))
    pt_edges = layout["pt_edges"]
    centers = 0.5 * (pt_edges[1:] + pt_edges[:-1])
    tot, per_run, runs = {}, [], []
    f4a, lumi = [], []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_jobs) as ex:
        for i, (run, d) in enumerate(ex.map(load_run, tasks, chunksize=8)):
            if (i + 1) % 250 == 0:
                print(f"  read {i + 1}/{len(tasks)} runs")
            if d is None:
                continue
            runs.append(run)
            per_run.append(run_summary(d, centers))
            f4a.append(d.pop("f4a_cent"))
            lumi.append(d.pop("lumi"))
            for k, v in d.items():
                tot[k] = tot[k] + v if k in tot else v.copy()
    pr = {"events": np.array([p["events"] for p in per_run]), "f4a": np.array(f4a), "lumi": np.array(lumi)}
    for r in RADII:
        pr[f"mom_{r}"] = np.stack([p[f"mom_{r}"] for p in per_run])                     # (n_runs, 3, 3)
    return {"layout": layout, "tot": tot, "runs": runs, "per_run": pr}


# Analysis
# ---------------------------------------------------------------------------------------------------------------------

def div(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b != 0, a / np.where(b != 0, b, 1), np.nan)


class Fakes:
    """The cone and jet counts per centrality class (pT axis with its flow bins), and their raw -> calibrated mapping."""

    def __init__(self, inputs):
        self.t = inputs["tot"]
        lay = inputs["layout"]
        self.edges = lay["pt_edges"]
        self.unsub_edges = lay["unsub_edges"]                                         # unsubtracted cones (0.5 GeV)
        self.centers = np.r_[-np.inf, 0.5 * (self.edges[1:] + self.edges[:-1]), np.inf]
        self.calib_edges = lay["calib_edges"]                                         # jet map (1 GeV, 10-110)
        self.raw_map_edges = lay["raw_map_edges"]
        self.cal_edges = lay["cal_edges"]                                             # direct calibrated pT (0.25 GeV)
        if (len(self.cal_edges) - 1) % 4:
            sys.exit("The calibrated pT axis does not rebin to 1 GeV")
        self.complete = {r: self.raw_complete(r) for r in RADII}
        self.calib_complete = {r: JET_CALIB_MIN for r in RADII}                       # direct: complete from the cut
        self.calib_start = {r: max(JET_CALIB_MIN, CALIB_START.get(r, 0.0)) for r in RADII}   # calibrated plots, CSV
        self.map_complete = {r: self.calib_complete_edge(r) for r in RADII}           # with the jet map

    def events(self, lo, hi):
        return self.t["cent"][lo:hi].sum()

    def cones(self, r, lo, hi):
        return self.t[f"cone_{r}"][lo:hi].sum(0)

    def jets(self, r, sel, lo, hi):
        return self.t[f"jet_{sel}_{r}"][lo:hi].sum(0)

    @staticmethod
    def n_ind(r):
        """Independent cones per event: the available area over the cone area, 2 pi (2 eta_max) / (pi R^2)."""
        return 4 * RADII[r]["eta_max"] / RADII[r]["r"] ** 2

    def cone_stats(self, r, lo, hi):
        """Cone moments of the centrality bins lo:hi; NaN for a range without cones (the 0 bin is always empty: the
        tree centrality c is the upper edge of its 1 % bin, 1 = 0-1 %, while the axis is centred on 0 ... 59)."""
        c = self.cones(r, lo, hi)[1:-1]
        x = self.centers[1:-1]
        n = c.sum()
        m = (c * x).sum() / n if n > 0 else np.nan
        rms = np.sqrt((c * (x - m) ** 2).sum() / n) if n > 0 else np.nan
        sw, sw2, nb = self.t[f"bkg_{r}"][:, lo:hi].sum(1)
        return {"cones": self.cones(r, lo, hi).sum(), "mean": m, "rms": rms, "bkg": sw / nb if nb > 0 else np.nan,
                "n_ind": self.n_ind(r), "events": self.events(lo, hi)}

    def mirror(self, c):
        """The negative side of a cone pT distribution (with flow) reflected to positive pT: the bin centred at x gets
        the count of the bin centred at -x (the axis has an edge at 0). The underflow (below the lowest edge) goes to
        the overflow, so beyond |lowest edge| the mirrored tail is the constant P(cone < lowest edge)."""
        out = np.zeros_like(c)
        x = self.centers[1:-1]
        pos = np.flatnonzero(x > 0)
        j = np.clip(np.searchsorted(x, -x[pos]), 0, len(x) - 1)
        ok = np.isclose(x[j], -x[pos])
        out[1:-1][pos[ok]] = c[1:-1][j[ok]]
        out[-1] = c[0]
        return out

    def cones_cmp(self, r, lo, hi):
        """The cones compared with the jets (CONE_SEL: in time or all), raw pT with flow."""
        return self.t[f"cone{SEL_SUFFIX[CONE_SEL]}_{r}"][lo:hi].sum(0)

    def cone_counts(self, r, lo, hi, mirror=False):
        c = self.cones_cmp(r, lo, hi)
        return self.mirror(c) if mirror else c

    # raw -> calibrated
    def raw_complete(self, r):
        """Raw pT above which the stored jet spectrum is complete: the COMPLETE_Q quantile of the raw pT of the jets in
        the lowest calibrated bin, all classes."""
        m = self.t[f"map_{r}"].sum(0)                                                 # (calib + 2, raw + 2)
        row = m[1]                                                                    # first calibrated bin (10-11 GeV)
        cdf = np.cumsum(row) / row.sum()
        k = int(np.searchsorted(cdf, COMPLETE_Q))
        return float(np.r_[-np.inf, self.raw_map_edges][k + 1]) if k + 1 <= len(self.raw_map_edges) else np.inf

    def incomplete_cols(self, r):
        """Raw map bins (with flow) below the completeness edge."""
        return np.r_[-np.inf, self.raw_map_edges] < self.complete[r]

    def calib_complete_edge(self, r):
        """Lowest calibrated pT from which no jet of any calibrated bin comes from a raw bin below the completeness edge,
        all classes."""
        m = self.t[f"map_{r}"].sum(0)[1:-1]                                           # calib bins, raw with flow
        low = m[:, self.incomplete_cols(r)].sum(1)
        bad = np.flatnonzero(low > 0)
        return float(self.calib_edges[bad[-1] + 1 if len(bad) else 0])

    def transfer(self, r, ic=None):
        """P(calib bin | raw map bin) of the jets, 0-60% (ic = None, the mapping used) or of 20% class ic: (calib bins,
        raw map bins with flow); each raw column is normalised over all calibrated pT (calib overflow included); columns
        without jets are 0."""
        m = self.t[f"map_{r}"].sum(0) if ic is None else self.t[f"map_{r}"][ic]
        return np.nan_to_num(div(m[1:-1], m.sum(0)[None, :]))

    def map_index(self):
        """Raw map bin (with flow) holding the centre of each spectra bin (with flow)."""
        return np.searchsorted(self.raw_map_edges, self.centers, side="right")

    def to_calib(self, r, counts, ic=None):
        """Counts on the raw axis of the spectra (with flow) -> calibrated bins (no flow) with the 0-60% map (or the map
        of 20% class ic): (counts, Poisson variance)."""
        T = self.transfer(r, ic)[:, self.map_index()]
        return T @ counts, (T ** 2) @ counts

    def raw_1gev(self, counts):
        """Raw counts (with flow) in 1 GeV bins (no flow): (edges, counts)."""
        k = 4                                                                         # 4 x 0.25 GeV
        e = self.edges[:len(self.edges) - (len(self.edges) - 1) % k][::k]
        n = (len(e) - 1) * k
        return e, counts[1:-1][:n].reshape(-1, k).sum(1)

    def ratio_raw(self, r, lo, hi, mirror=False):
        """1 GeV raw bins: (edges, cones, cone var, jets, jet var); mirror: the mirrored negative side."""
        e, cn = self.raw_1gev(self.cone_counts(r, lo, hi, mirror))
        _, j = self.raw_1gev(self.jets(r, JET_SEL, lo, hi))
        return e, cn, cn, j, j

    def ratio_calib_map(self, r, lo, hi, mirror=False):
        """With the jet map (until 12-11-26; the event-plane section and the map vs direct comparison): 1 GeV calibrated
        bins, (edges, cones, cone var, jets, jet var), all mapped with the 0-60% map; mirror: the mirrored
        negative side."""
        cn, cv = self.to_calib(r, self.cone_counts(r, lo, hi, mirror))
        j, jv = self.to_calib(r, self.jets(r, JET_SEL, lo, hi))
        return self.calib_edges, cn, cv, j, jv

    # direct calibration (Jet-RCone from 12-13-26)
    def cal_1gev(self, counts):
        """Calibrated counts (0.25 GeV bins, with flow) in 1 GeV bins (no flow): (edges, counts)."""
        return self.cal_edges[::4], counts[1:-1].reshape(-1, 4).sum(1)

    def cones_calib(self, r, lo, hi, mirror=False, sel=CONE_SEL):
        """Cones (sel: in time or all) at their calibrated pT (with flow; the cones not calibrated are in the underflow);
        mirror: the negative side at |raw pT|."""
        return self.t[f"{'cmir' if mirror else 'ccal'}{SEL_SUFFIX[sel]}_{r}"][lo:hi].sum(0)

    def jets_calib(self, r, sel, lo, hi):
        return self.t[f"jcal_{sel}_{r}"][lo:hi].sum(0)

    def ratio_calib(self, r, lo, hi, mirror=False):
        """1 GeV calibrated bins: (edges, cones, cone var, jets, jet var); mirror: the mirrored negative side."""
        e, cn = self.cal_1gev(self.cones_calib(r, lo, hi, mirror))
        _, j = self.cal_1gev(self.jets_calib(r, JET_SEL, lo, hi))
        return e, cn, cn, j, j

    def counts_sel(self, r, lo, hi, kind, mirror, sel):
        """1 GeV bins of kind (raw / calib), the cones and the jets of sel (all / in time): (edges, cones, jets)."""
        if kind == "raw":
            c = self.t[f"cone{SEL_SUFFIX[sel]}_{r}"][lo:hi].sum(0)
            e, cn = self.raw_1gev(self.mirror(c) if mirror else c)
            return e, cn, self.raw_1gev(self.jets(r, sel, lo, hi))[1]
        e, cn = self.cal_1gev(self.cones_calib(r, lo, hi, mirror, sel))
        return e, cn, self.cal_1gev(self.jets_calib(r, sel, lo, hi))[1]


def ratio(r, cn, cv, j, jv):
    """cones x N_ind / jets and its Poisson error."""
    v = div(cn * Fakes.n_ind(r), j)
    return v, v * np.sqrt(div(cv, cn ** 2) + div(jv, j ** 2))


# Plot helpers
# ---------------------------------------------------------------------------------------------------------------------

def info(ax, lines, x=0.04, y=0.96, ha="left", fs=15):
    """Text block with a bold first line, in axes coordinates (or figure coordinates when ax is a Figure)."""
    lines = [l for l in lines if l]
    lines[0] = rf"$\bf{{{title_bold(lines[0])}}}$"
    tr = ax.transFigure if isinstance(ax, matplotlib.figure.Figure) else ax.transAxes
    return ax.text(x, y, "\n".join(lines), transform=tr, ha=ha, va="top", fontsize=fs, linespacing=1.35)


def title_bold(s):
    return s.replace("_", r"\_").replace(" ", r"\ ").replace("%", r"\%").replace("-", "{-}")


def cone_lines(r):
    """Title (plain: the first info line is bold) and the acceptance line."""
    return [f"Random cones and anti-kt jets, R = {RADII[r]['r']:g}",
            rf"Cones and jets in $|\eta| < {RADII[r]['eta_max']:g}$"]


class Ctx:
    def __init__(self, fk, inputs, lumi, out, save_pdf):
        self.fk, self.inputs, self.runs, self.lumi, self.out, self.save_pdf = fk, inputs, inputs["runs"], lumi, out, save_pdf

    def header(self, ax, r=None):
        add_header(ax, self.runs, RADII[r]["r"] if r else None, self.lumi)

    def save(self, fig, rel, adjust=True):
        if adjust:
            fig.subplots_adjust(left=0.13, right=0.96, bottom=0.10, top=0.94)
        save_fig(fig, self.out / rel, self.save_pdf)
        plt.close(fig)


RAW_PT = r"$p_{T}$ (UE-subtracted, no JES) [GeV]"


# Cones
# ---------------------------------------------------------------------------------------------------------------------

def plot_c1(c, r, unsub=False):
    """Cone pT per 20% class (probability per GeV, 1 GeV bins), with a Gaussian of the same mean and RMS; the
    description and the legend in a column right of the axes. unsub: the cones before the UE subtraction (C1b; own
    axis, -30-150 GeV from Jet-RCone 12-14-26, 0-150 GeV before; the cones below its lower edge are in the underflow:
    in the normalization, not in the mean and RMS)."""
    fk = c.fk
    hep.style.use("ATLAS")
    fig, ax = plt.subplots(figsize=(17, 9))
    e0 = fk.unsub_edges if unsub else fk.edges
    k = round(1 / (e0[1] - e0[0]))                                                    # 1 GeV bins
    e = e0[:len(e0) - (len(e0) - 1) % k][::k]
    x0 = 0.5 * (e0[1:] + e0[:-1])
    below = []
    for i, (lo, hi) in enumerate(CENT20):
        cnt = fk.t[f"unsub_{r}"][lo:hi].sum(0) if unsub else fk.cones(r, lo, hi)
        n_all = cnt.sum()
        v = cnt[1:-1][:(len(e) - 1) * k].reshape(-1, k).sum(1) / n_all / np.diff(e)
        if unsub:
            w = cnt[1:-1]
            mean = (w * x0).sum() / w.sum()
            rms = np.sqrt((w * (x0 - mean) ** 2).sum() / w.sum())
            sh = 100 * cnt[0] / n_all
            below.append(f"{lo}-{hi}%: " + (f"{sh:.2g}%" if sh >= 0.01 else "< 0.01%"))
        else:
            st = fk.cone_stats(r, lo, hi)
            mean, rms = st["mean"], st["rms"]
        ax.stairs(np.where(v > 0, v, np.nan), e, color=COL20[i], linewidth=2.5,
                  label=rf"{lo}-{hi}%: $\mu$ = {mean:.2f}, RMS = {rms:.2f} GeV")
        x = np.linspace(-30, 100, 1300)
        ax.plot(x, np.exp(-0.5 * ((x - mean) / rms) ** 2) / (np.sqrt(2 * np.pi) * rms), color=COL20[i],
                linestyle=":", linewidth=1.8)
    ax.set_ylim(1e-10, 3)                                      # before the log scale: the Gaussians reach 0
    ax.set_yscale("log")
    ax.set_xlim(*((max(e0[0], -20), 80) if unsub else (-20, 45)))
    ax.set_xlabel(r"Cone $p_{T}$ (no UE subtraction, no JES) [GeV]" if unsub else f"Cone {RAW_PT}")
    ax.set_ylabel("Probability per GeV")
    sub = ["No UE subtraction", "(the towers before the subtraction)"] if unsub else [SUB_LINE]
    extra = []
    if unsub and e0[0] >= 0:                                                          # old axis: negative cones not drawn
        extra = [f"Below {e0[0]:g} GeV (not drawn; in the", "normalization, not in the mean and RMS):", *below]
    info(ax, [f"Random cones, R = {RADII[r]['r']:g}", *sub, ALL_CONES_LINE, rf"$|\eta_{{\mathrm{{cone}}}}| < {RADII[r]['eta_max']:g}$",
              EVENT_LINES[0], r"Calibrated sEPD $Q$, no flow failure", r"$|v_{2}^{\mathrm{calo}}| < 0.48$",
              "Dotted: Gaussian with the same", "mean and RMS", *extra], x=1.03, y=1.0, fs=19)
    ax.legend(loc="lower left", bbox_to_anchor=(1.02, 0.0), fontsize=18, frameon=False, handlelength=1.5)
    c.header(ax, r)
    fig.subplots_adjust(left=0.08, right=0.6, bottom=0.11, top=0.93)
    c.save(fig, f"cones/C1b_cone_unsub_pt_{r}.png" if unsub else f"cones/C1_cone_pt_{r}.png", adjust=False)


def plot_c2(c):
    fk = c.fk
    hep.style.use("ATLAS")
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(22, 8.5), gridspec_kw={"wspace": 0.2})
    x = np.arange(N_CENT)
    top = {}
    for r in RADII:
        st = [fk.cone_stats(r, b, b + 1) for b in x]
        rms = np.array([s["rms"] for s in st])
        mean = np.array([s["mean"] for s in st])
        bkg = np.array([s["bkg"] for s in st])
        top[r] = (np.nanmax(rms), np.nanmax(bkg))
        lab = rf"$R = {RADII[r]['r']:g}$"
        axl.plot(x, rms, R_MARKER[r], color=R_COLOR[r], markersize=7, label=f"{lab}: RMS")
        axl.plot(x, mean, R_MARKER[r], color=R_COLOR[r], markersize=7, mfc="none", label=f"{lab}: mean")
        axr.plot(x, bkg, R_MARKER[r], color=R_COLOR[r], markersize=7, label=lab)
    axl.axhline(0, color="gray", linestyle=":")
    axl.set_ylabel(f"Subtracted cone $p_{{T}}$ [GeV]")
    axr.set_ylabel(r"$\langle p_{T}^{\mathrm{unsub}} - p_{T}^{\mathrm{sub}} \rangle$ in the cone [GeV]")
    for a in (axl, axr):
        a.set_xlim(0, N_CENT)
        a.set_xlabel("Centrality [%]")
    axl.set_ylim(-0.25, 1.35 * max(t[0] for t in top.values()))
    axr.set_ylim(0, 1.12 * max(t[1] for t in top.values()))
    info(axl, ["Random cones: subtracted pT", ALL_CONES_LINE, SUB_LINE, EVENT_LINES[0], r"Calibrated sEPD $Q$, no flow failure, $|v_{2}^{\mathrm{calo}}| < 0.48$",
               "Per 1% centrality bin"], fs=18, x=0.97, ha="right")
    axl.legend(loc="lower left", fontsize=18, frameon=False, ncol=2, bbox_to_anchor=(0.0, 0.12), columnspacing=1.0)
    info(axr, ["Subtracted UE in the cone", "Per 1% centrality bin"], fs=18, x=0.97, ha="right")
    axr.legend(loc="upper right", fontsize=18, frameon=False, bbox_to_anchor=(1.0, 0.8))
    c.header(axr)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.12, top=0.93)
    c.save(fig, "cones/C2_cone_width.png", adjust=False)


def plot_c3(c, r):
    """Cone positions and the number of independent cones per event, N_ind = available area / cone area."""
    fk, t = c.fk, c.fk.t
    lay = c.inputs["layout"]
    hep.style.use("ATLAS")
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(22, 8.5), gridspec_kw={"wspace": 0.1})
    ep = t[f"etaphi_{r}"]
    im = axl.pcolormesh(lay["eta_edges"], lay["phi_edges"], np.where(ep > 0, ep, np.nan).T, cmap="viridis", rasterized=True)
    fig.colorbar(im, ax=axl, pad=0.01).set_label("Cones")
    axl.set_ylim(0, 2 * np.pi)
    axl.set_xlabel(r"$\eta_{\mathrm{cone}}$")
    axl.set_ylabel(r"$\phi_{\mathrm{cone}}$")
    em, R = RADII[r]["eta_max"], RADII[r]["r"]
    for a in (axl, axr):
        for s in (-1, 1):
            a.axvline(s * em, color="black" if a is axr else "white", linestyle="--", linewidth=1.5)
    eta = ep.sum(1)
    axr.stairs(eta, lay["eta_edges"], color="black", linewidth=1.8)
    axr.set_xlabel(r"$\eta_{\mathrm{cone}}$")
    axr.set_ylabel("Cones")
    axr.set_ylim(0, eta.max() * 1.5)                                                  # room for the text above the flat top
    n_in = fk.cones(r, 0, N_CENT).sum()
    n_cut = t[f"etacut_{r}"].sum()
    n_out = t[f"outrange_{r}"].sum()
    info(axr, [f"Random cones, R = {R:g}", ALL_CONES_LINE,
               rf"$|\eta| < {em:g}$ (dashed): {fmt_n(n_in)} kept, {100 * n_cut / (n_in + n_cut):.2f}% cut",
               f"Outside the vertex range: {n_out:.0f}",
               rf"$N_{{\mathrm{{ind}}}} = 2\pi \cdot 2 \cdot {em:g}\,/\,(\pi \cdot {R:g}^{{2}}) = {fk.n_ind(r):.1f}$ per event"],
         fs=20, x=(1 - em) / 2 + 0.04)                                         # just right of the dashed -eta_max line
    c.header(axr, r)
    fig.subplots_adjust(left=0.05, right=0.98, bottom=0.12, top=0.93)
    c.save(fig, f"cones/C3_cone_position_{r}.png", adjust=False)


# Cone pT mirrored about its mean (C4, C5)
# ---------------------------------------------------------------------------------------------------------------------

D_STEP = 0.5                                               # bin width in d = |pT - mean| / RMS
D_MAX = 30.0
UNSUB_COLOR, SUB_COLOR = "0.2", "#e41a1c"


def mirror_about_mean(edges, cnt, d_edges=np.arange(0, D_MAX + D_STEP / 2, D_STEP)):
    """Both sides of a cone pT distribution (counts with flow on the axis edges) mirrored about its mean, vs d = |pT -
    mean| / RMS (mean and RMS of the in-range bins). From the cumulative distribution, linear within each pT bin (flat
    density), so the two sides cover exactly matched pT ranges whatever the binning. Returns a dict: mean, rms, d edges,
    right / left probability per unit d (normalized to all cones, flows included), right / left counts, and ok_r /
    ok_l: the d bins inside the pT axis."""
    w = cnt[1:-1]
    x = 0.5 * (edges[1:] + edges[:-1])
    mean = (w * x).sum() / w.sum()
    rms = np.sqrt((w * (x - mean) ** 2).sum() / w.sum())
    F = np.r_[0, np.cumsum(w)] + cnt[0]                                               # cones below each edge
    cdf = lambda pt: np.interp(pt, edges, F)
    hi, lo = mean + d_edges * rms, mean - d_edges * rms
    n_r, n_l = np.diff(cdf(hi)), -np.diff(cdf(lo))
    dd = np.diff(d_edges)
    n = cnt.sum()
    return {"mean": mean, "rms": rms, "d": d_edges, "right": n_r / n / dd, "left": n_l / n / dd, "n_r": n_r, "n_l": n_l,
            "ok_r": hi[1:] <= edges[-1], "ok_l": lo[1:] >= edges[0]}


def mirror_data(fk, r, lo, hi, unsub):
    cnt = fk.t[f"unsub_{r}"][lo:hi].sum(0) if unsub else fk.cones(r, lo, hi)
    return mirror_about_mean(fk.unsub_edges if unsub else fk.edges, cnt)


def mirror_ratio(m):
    """Right / left per d bin with Poisson errors, where both sides are inside the axis and have >= MIN_CONES cones."""
    ok = m["ok_r"] & m["ok_l"] & (m["n_r"] >= MIN_CONES) & (m["n_l"] >= MIN_CONES)
    v = div(m["n_r"], m["n_l"])
    return ok, v, v * np.sqrt(div(1, m["n_r"]) + div(1, m["n_l"]))


SUB_LABEL = {False: "With UE subtraction", True: "Without UE subtraction"}


def plot_c4(c, r):
    """Cone pT mirrored about the mean, per unit d = |pT - mean| / RMS: right side solid, left side dashed, one panel per
    20% class (columns), with (top row) and without (bottom row) the UE subtraction; unit Gaussian dotted."""
    fk = c.fk
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(2, 3, figsize=(30, 17), sharex=True, sharey=True, gridspec_kw={"wspace": 0.05, "hspace": 0.06})
    g = np.linspace(0, D_MAX, 600)
    xmax = 0
    for row, unsub in enumerate((False, True)):
        for col, (lo, hi) in enumerate(CENT20):
            ax = axes[row, col]
            m = mirror_data(fk, r, lo, hi, unsub)
            for side, ls, lab in (("right", "-", r"Right: $p_{T} > \mu$"), ("left", "--", r"Left: $p_{T} < \mu$ (mirrored)")):
                ok = m[f"ok_{side[0]}"] & (m[f"n_{side[0]}"] > 0)
                v = np.where(ok, m[side], np.nan)
                ax.stairs(v, m["d"], color=COL20[col], linewidth=2.5, linestyle=ls, label=lab)
                if ok.any():
                    xmax = max(xmax, m["d"][1:][ok].max())
            ax.plot(g, 2 * np.exp(-0.5 * g ** 2) / np.sqrt(2 * np.pi), color="0.4", linestyle=":", linewidth=2,
                    label="Gaussian")
            ax.set_yscale("log")
            ax.text(0.96, 0.95, f"{lo}-{hi}%", transform=ax.transAxes, ha="right", va="top", fontsize=32, fontweight="bold")
            ax.text(0.96, 0.85, rf"$\mu$ = {m['mean']:.2f} GeV" + "\n" + rf"RMS = {m['rms']:.2f} GeV", transform=ax.transAxes,
                    ha="right", va="top", fontsize=26, linespacing=1.3)
            ax.tick_params(labelsize=26)
            if row == 1:
                ax.set_xlabel(r"$|p_{T} - \mu|$ / RMS", fontsize=30)
        axes[row, 0].set_ylabel(f"{SUB_LABEL[unsub].split(' UE')[0]} UE sub.\nProbability per unit", fontsize=28)
    axes[0, 0].set_xlim(0, 5 * np.ceil(xmax / 5))
    axes[0, 0].set_ylim(1e-10, 3)
    info(axes[0, 2], [f"Random cones, R = {RADII[r]['r']:g}", ALL_CONES_LINE, rf"$|\eta_{{\mathrm{{cone}}}}| < {RADII[r]['eta_max']:g}$",
                      "Top: with UE subtraction", "(iterative, flow modulation)", "Bottom: without UE subtraction",
                      EVENT_LINES[0], r"Calibrated sEPD $Q$, no flow failure", r"$|v_{2}^{\mathrm{calo}}| < 0.48$",
                      r"Cone $p_{T}$ mirrored about its mean $\mu$", "Normalized to all cones of the class"],
         x=1.04, y=1.0, fs=26)
    axes[1, 2].legend(loc="lower left", bbox_to_anchor=(1.03, -0.02), fontsize=26, frameon=False, handlelength=2.2)
    c.header(axes[0, 2], r)
    fig.subplots_adjust(left=0.07, right=0.72, bottom=0.08, top=0.95)
    c.save(fig, f"cones/C4_cone_mirror_mean_{r}.png", adjust=False)


def plot_c5(c, r):
    """Right / left of C4 per 20% class, with and without the UE subtraction overlaid."""
    fk = c.fk
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(1, 3, figsize=(30, 10), sharex=True, sharey=True, gridspec_kw={"wspace": 0.05})
    xmax, ys = 0, []
    for (lo, hi), ax in zip(CENT20, axes):
        for k, unsub in enumerate((True, False)):
            m = mirror_data(fk, r, lo, hi, unsub)
            ok, v, ve = mirror_ratio(m)
            x = 0.5 * (m["d"][1:] + m["d"][:-1])
            ax.errorbar(x[ok] + (k - 0.5) * 0.1, v[ok], yerr=ve[ok], fmt="s" if unsub else "o", markersize=9,
                        mfc="none" if unsub else None, mew=2, elinewidth=1.6, capsize=0,
                        color=UNSUB_COLOR if unsub else SUB_COLOR, label=SUB_LABEL[unsub])
            if ok.any():
                xmax = max(xmax, m["d"][1:][ok].max())
                ys.append(np.r_[v[ok] - ve[ok], v[ok] + ve[ok]])
        ax.axhline(1, color="gray", linestyle=":")
        ax.set_yscale("log")
        ax.text(0.04, 0.95, f"{lo}-{hi}%", transform=ax.transAxes, ha="left", va="top", fontsize=26, fontweight="bold")
        ax.set_xlabel(r"$|p_{T} - \mu|$ / RMS", fontsize=24)
        ax.tick_params(labelsize=20)
    y = np.concatenate(ys)
    y = y[np.isfinite(y) & (y > 0)]
    axes[0].set_xlim(0, 5 * np.ceil(xmax / 5))
    axes[0].set_ylim(10 ** np.floor(np.log10(y.min())), 10 ** np.ceil(np.log10(y.max())))
    axes[0].set_ylabel(r"$P(\mu + d)\ /\ P(\mu - d)$", fontsize=24)
    info(axes[2], [f"Random cones, R = {RADII[r]['r']:g}", ALL_CONES_LINE, rf"$|\eta_{{\mathrm{{cone}}}}| < {RADII[r]['eta_max']:g}$",
                   "Right over left side of the cone", r"$p_{T}$ about its mean $\mu$", EVENT_LINES[0],
                   r"Calibrated sEPD $Q$, no flow failure", r"$|v_{2}^{\mathrm{calo}}| < 0.48$",
                   f"Bins of {D_STEP:g} RMS; Poisson errors;", "bins with < 10 cones on a side", "not drawn"],
         x=1.04, y=1.0, fs=20)
    axes[2].legend(loc="lower left", bbox_to_anchor=(1.03, -0.02), fontsize=20, frameon=False)
    c.header(axes[2], r)
    fig.subplots_adjust(left=0.06, right=0.76, bottom=0.11, top=0.93)
    c.save(fig, f"cones/C5_cone_mirror_ratio_{r}.png", adjust=False)


C6_BINS = (1, 10, 30, 50)                                    # 1 % centrality bins (axis index) of C6
C6_X = (-20, 30)                                            # pT - peak [GeV]
C6_STEP = 1.0                                               # bin width after the shift [GeV]
C6_RATIO_YLIM = (0, 2.5)


C6_FIT_ITER = 5                                             # core fit: refits of the +-1 sigma window


def fit_core(edges, counts):
    """Gaussian fit to the core of a distribution (counts without flow bins): a parabola in ln N, weighted by the Poisson
    error of ln N (1 / sqrt(N)), first over the 5 bins around the highest bin, then over the bins within +-1 sigma of
    the fitted peak, refitted C6_FIT_ITER times. Returns (peak, sigma)."""
    x = 0.5 * (edges[1:] + edges[:-1])
    i = int(np.argmax(counts))
    sel = np.zeros(len(counts), bool)
    sel[max(i - 2, 0):i + 3] = True
    for _ in range(C6_FIT_ITER + 1):
        sel &= counts > 0
        a, b, _ = np.polyfit(x[sel], np.log(counts[sel]), 2, w=np.sqrt(counts[sel]))
        mu, sigma = -b / (2 * a), np.sqrt(-1 / (2 * a))
        sel = np.abs(x - mu) < sigma
    return mu, sigma


def full_rms(edges, counts):
    """RMS of a whole distribution (counts without flow bins), tails included."""
    x = 0.5 * (edges[1:] + edges[:-1])
    m = (counts * x).sum() / counts.sum()
    return np.sqrt((counts * (x - m) ** 2).sum() / counts.sum())


def shifted_counts(edges, counts, peak, grid):
    """Counts (with flow bins) moved to pT - peak and redistributed onto grid (linear in the cumulative count)."""
    cum = np.r_[0, np.cumsum(counts[1:-1])]
    return np.diff(np.interp(grid, edges - peak, cum))


def plot_c6(c, r):
    """C6: subtracted and unsubtracted cone pT, each shifted by its own peak, in 1 % centrality bins (C6_BINS): does the
    UE subtraction make the high-pT tail? Probability per GeV (each normalised to all cones of the bin) on top, subtracted
    / unsubtracted below (Poisson errors, bins with >= 10 cones in both)."""
    fk = c.fk
    hep.style.use("ATLAS")
    nb = len(C6_BINS)
    fig, axes = plt.subplots(2, nb, figsize=(10 * nb, 14), sharex=True, sharey="row",
                             gridspec_kw={"wspace": 0.05, "hspace": 0.1, "height_ratios": (2, 1)})
    grid = np.arange(C6_X[0], C6_X[1] + C6_STEP / 2, C6_STEP)
    x = 0.5 * (grid[1:] + grid[:-1])
    ymin, ymax = np.inf, 0.0
    for b, ax, axq in zip(C6_BINS, axes[0], axes[1]):
        sets = {}
        for key, cnt, e, col, lab in (("sub", fk.cones(r, b, b + 1), fk.edges, CONE_COLOR, "With UE subtraction"),
                                      ("unsub", fk.t[f"unsub_{r}"][b:b + 1].sum(0), fk.unsub_edges, "black",
                                       "Without UE subtraction")):
            pk, sg = fit_core(e, cnt[1:-1])
            n = shifted_counts(e, cnt, pk, grid)
            y = n / cnt.sum() / C6_STEP
            ax.stairs(np.where(n > 0, y, np.nan), grid, color=col, linewidth=2.5, label=lab)
            sets[key] = (n, pk, sg, full_rms(e, cnt[1:-1]))
            pos = y[n >= 10]
            if len(pos):
                ymin, ymax = min(ymin, pos.min()), max(ymax, pos.max())
        ns, nu = sets["sub"][0], sets["unsub"][0]
        q = div(ns / fk.cones(r, b, b + 1).sum(), nu / fk.t[f"unsub_{r}"][b:b + 1].sum())
        qe = q * np.sqrt(div(1, ns) + div(1, nu))
        ok = (ns >= 10) & (nu >= 10) & np.isfinite(q)
        axq.errorbar(x[ok], q[ok], yerr=qe[ok], fmt="o", color=CONE_COLOR, markersize=6, elinewidth=1.5, capsize=0)
        axq.axhline(1, color="0.4", linestyle="--", linewidth=1.5)
        ax.text(0.96, 0.95, f"{b}-{b + 1}%", transform=ax.transAxes, ha="right", va="top", fontsize=26, fontweight="bold")
        for k, (lab, col, yt) in {"sub": ("With", CONE_COLOR, 0.96), "unsub": ("Without", "black", 0.90)}.items():
            ax.text(0.03, yt, rf"{lab}: peak {sets[k][1]:.2f}, $\sigma$ {sets[k][2]:.2f}, RMS {sets[k][3]:.2f} GeV",
                    transform=ax.transAxes, ha="left", va="top", fontsize=17, color=col)   # in the extra top decade
        ax.set_yscale("log")
        axq.set_xlabel(r"Cone $p_{T}$ $-$ peak [GeV]", fontsize=24)
        for a in (ax, axq):
            a.tick_params(labelsize=22)
        axq.tick_params(axis="x", pad=12)
    axes[0, 0].set_xlim(C6_X[0], C6_X[1] - 1e-3)               # no label at the right edge (touches the next panel's)
    axes[0, 0].set_ylim(10 ** np.floor(np.log10(ymin)), 10 ** (np.ceil(np.log10(ymax)) + 1))   # a decade for the text
    axes[0, 0].yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=20))
    axes[0, 0].yaxis.set_minor_locator(matplotlib.ticker.LogLocator(base=10, subs=np.arange(2, 10), numticks=20))
    axes[0, 0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[1, 0].set_ylim(*C6_RATIO_YLIM)
    axes[0, 0].set_ylabel("Probability per GeV", fontsize=24)
    axes[1, 0].set_ylabel("Subtracted / unsubtracted", fontsize=22)
    info(axes[0, -1], [f"Random cones, R = {RADII[r]['r']:g}", ALL_CONES_LINE,
                       rf"$|\eta_{{\mathrm{{cone}}}}| < {RADII[r]['eta_max']:g}$", SUB_LINE, EVENT_LINES[0],
                       r"Calibrated sEPD $Q$, no flow failure", r"$|v_{2}^{\mathrm{calo}}| < 0.48$",
                       "Each in one 1% centrality bin,", "shifted so its peak is at 0,", "normalized to all cones of the bin",
                       f"{C6_STEP:g} GeV bins", r"Peak, $\sigma$: Gaussian fit to the core", "RMS: whole distribution",
                       "Lower: subtracted / unsubtracted,", "Poisson errors; bins with < 10", "cones not drawn"],
         x=1.04, y=1.0, fs=21)
    axes[1, -1].legend(*axes[0, -1].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(1.03, -0.02),
                       fontsize=21, frameon=False, handlelength=2.0)
    add_header(axes[0, -1], c.runs, RADII[r]["r"], c.lumi, fontsize=TIME_HEADER_FS)
    fig.subplots_adjust(left=0.05, right=0.78, bottom=0.08, top=0.95)
    c.save(fig, f"cones/C6_cone_sub_unsub_{r}.png", adjust=False)


def write_mirror_csv(c):
    """cone_mirror_mean.csv: per radius, subtraction, 20% class and d bin: both sides and their ratio; and a summary
    print: the ratio at d = 2, 3, 4 RMS and the first d where it passes 10."""
    fk, rows = c.fk, []
    print("Cone pT mirrored about the mean (right / left at d = 2, 3, 4 RMS; first d with ratio > 10):")
    for r in RADII:
        for unsub in (False, True):
            for lo, hi in CENT20:
                m = mirror_data(fk, r, lo, hi, unsub)
                ok, v, ve = mirror_ratio(m)
                for b in range(len(m["d"]) - 1):
                    if m["n_r"][b] > 0 or m["n_l"][b] > 0:
                        rows.append({"radius": r, "ue_sub": int(not unsub), "cent_lo": lo, "cent_hi": hi,
                                     "d_lo": m["d"][b], "d_hi": m["d"][b + 1], "mean": m["mean"], "rms": m["rms"],
                                     "right": m["right"][b], "left": m["left"][b], "n_right": m["n_r"][b],
                                     "n_left": m["n_l"][b], "ratio": v[b] if ok[b] else np.nan,
                                     "ratio_err": ve[b] if ok[b] else np.nan})
                at = {dv: (v[i] if ok[i] else np.nan) for dv in (2, 3, 4) for i in [int(np.searchsorted(m["d"], dv)) - 1]}
                big = np.flatnonzero(ok & (v > 10))
                print(f"  {r} {'unsub' if unsub else 'sub  '} {lo:2d}-{hi}%: mean {m['mean']:6.2f} RMS {m['rms']:5.2f} GeV; "
                      + ", ".join(f"d={dv}: {x:.3g}" for dv, x in at.items())
                      + (f"; > 10 from d = {m['d'][big[0]]:g}" if len(big) else "; never > 10"))
    out = c.out / "csv" / "cone_mirror_mean.csv"
    with out.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"Saved: {out}")


# Time vs pT (T1, T2, T3)
# ---------------------------------------------------------------------------------------------------------------------

TIME_OBJ = {"jet": ("Jet", "T1_jet_time_pt", "Anti-kt jets"), "cone": ("Cone", "T2_cone_time_pt", "Random cones")}
TIME_STYLE = {"jet": dict(color="#e41a1c", fmt="o"), "cone": dict(color="#377eb8", fmt="s")}   # T3
TIME_PT_STEP = 1.0                                          # pT bin width of the 2D display [GeV]
TIME_DT_STEP = 0.5                                          # t - t0 bin width of the 2D display [ns]
TIME_YLIM = (-10, 10)                                       # [ns] (T1, T2)
TIME_MEAN_YLIM = (-3, 1)                                    # [ns] (T3)
TIME_MIN = 20                                               # profile: bins with fewer entries not drawn
TIME_XLIM = {"jet": (0, None), "cone": (-15, None)}         # [GeV]; upper end from the last drawn profile bin
TIME_HEADER_FS = 20
TIME_INFO_FS = 22                                           # text column right of the panels


def time_data(c, r, obj, key="time"):
    """The t - t0 vs pT hists of one radius in 1 GeV pT bins (class, pT, t - t0; t - t0 in range only), their pT edges,
    the t - t0 edges and the profile edges (1 GeV, wider at high pT as RATIO_BINS["raw"])."""
    pt_e, dt_e = c.inputs["layout"]["time_edges"]
    kx = round(TIME_PT_STEP / (pt_e[1] - pt_e[0]))
    nx = (len(pt_e) - 1) // kx
    ex = pt_e[:nx * kx + 1][::kx]
    h1 = c.fk.t[f"{key}_{obj}_{r}"][:, 1:-1, 1:-1][:, :nx * kx].reshape(3, nx, kx, -1).sum(2)
    edges = ratio_edges("raw", TIME_XLIM[obj][0], min(ex[-1], 60))
    return ex, h1, dt_e, edges


def time_profile(e, dt_e, h, edges):
    """Per bin of edges (a subset of e), from the in-range t - t0 bins of h: number, mean, its error, standard deviation
    and its error (sigma / sqrt(2 (n - 1)), Gaussian approximation)."""
    dt_c = 0.5 * (dt_e[1:] + dt_e[:-1])
    n = rebin(e, h.sum(1), edges)
    s1 = rebin(e, h @ dt_c, edges)
    s2 = rebin(e, h @ dt_c ** 2, edges)
    mean = div(s1, n)
    rms = np.sqrt(np.maximum(div(s2, n) - mean ** 2, 0))
    return (n, mean, rms / np.sqrt(np.where(n > 0, n, 1)), rms, rms / np.sqrt(2 * np.where(n > 1, n - 1, 1)))


def draw_time_profile(ax, e, dt_e, h, edges, stat="mean", **kw):
    """The mean (stat "mean") or standard deviation ("rms") of t - t0 per bin of edges with >= TIME_MIN entries
    (horizontal bars for bins wider than 1 GeV); returns (bin centres, values, errors, entries, upper edges) of the
    drawn bins."""
    n, mean, err, rms, rms_err = time_profile(e, dt_e, h, edges)
    if stat == "rms":
        mean, err = rms, rms_err
    ok = n >= TIME_MIN
    x, hw = 0.5 * (edges[1:] + edges[:-1]), 0.5 * np.diff(edges)
    ax.errorbar(x[ok], mean[ok], xerr=np.where(hw[ok] > 0.5, hw[ok], 0), yerr=err[ok], mec="black", markersize=8,
                elinewidth=1.8, capsize=0, **kw)
    return x[ok], mean[ok], err[ok], n[ok], edges[1:][ok]


def time_shares(c, r, obj, dt_cut, key="time"):
    """Shares [%] of the objects with |t - t0| (key "time") or |t_corr| ("tcorr") > dt_cut (flow bins included) and
    without a time."""
    h = c.fk.t[f"{key}_{obj}_{r}"]
    _, dt_e = c.inputs["layout"]["time_edges"]
    dt_c = np.r_[-np.inf, 0.5 * (dt_e[1:] + dt_e[:-1]), np.inf]
    n_tot, n_no = h.sum(), c.fk.t[f"notime_{obj}_{r}"].sum()
    return 100 * h[:, :, np.abs(dt_c) > dt_cut].sum() / n_tot, 100 * n_no / (n_tot + n_no), n_tot, n_no


def time_common_lines(dt_e, markers="Markers", word="mean", cap="Mean", corr=False):
    tsym = r"t_{\mathrm{corr}}" if corr else r"t - t_{0}"
    return ["Time: energy-weighted over the", "towers above 0.1 GeV", *([] if corr else ["No OHCal-fraction correction"]),
            f"{markers}: {word} per pT bin,", rf"bins with $\geq$ {TIME_MIN} entries",
            rf"{cap} from $|{tsym}| < {dt_e[-1]:g}$ ns"]


def class_label(ax, lo, hi):
    ax.text(0.04, 0.96, f"{lo}-{hi}%", transform=ax.transAxes, ha="left", va="top", fontsize=28, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))


TIME_CORR_STEM = {"jet": "T5_jet_time_corr_pt", "cone": "T6_cone_time_corr_pt"}


def plot_time(c, r, obj, corr=False):
    """T1 (jets) / T2 (cones): t - t0 vs raw pT per 20% class, log colour scale shared by the three panels, with the
    mean t - t0 per pT bin (error of the mean; bins with < TIME_MIN entries not drawn). Jets: raw pT below the
    completeness edge shaded. Text in a column right of the panels. corr: T5 / T6, the corrected time
    t - t0 - f(x) of the jets' timing cut, with its window (dashed)."""
    fk = c.fk
    name, stem, title = TIME_OBJ[obj]
    key = "tcorr" if corr else "time"
    if corr:
        stem = TIME_CORR_STEM[obj]
    ex, h1, dt_e, edges = time_data(c, r, obj, key)
    ky = round(TIME_DT_STEP / (dt_e[1] - dt_e[0]))
    ny = (len(dt_e) - 1) // ky
    ey = dt_e[:ny * ky + 1][::ky]
    disp = h1[:, :, :ny * ky].reshape(3, len(ex) - 1, ny, ky).sum(3)
    vmax = disp.max()
    x_lo = TIME_XLIM[obj][0]
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(1, 3, figsize=(28, 9), sharey=True, gridspec_kw={"wspace": 0.13})
    x_hi = x_lo + 5
    lines_out = []
    for i, (ax, (lo, hi)) in enumerate(zip(axes, CENT20)):
        mesh = ax.pcolormesh(ex, ey, np.where(disp[i] > 0, disp[i], np.nan).T, cmap="viridis",
                             norm=matplotlib.colors.LogNorm(vmin=1, vmax=vmax), rasterized=True)
        x, m, e, n, up = draw_time_profile(ax, ex, dt_e, h1[i], edges, fmt="o", color="#e41a1c")
        if corr:
            for tw in c.window[r]:
                ax.axhline(tw, color="black", linewidth=2, linestyle="--")
        else:
            ax.axhline(0, color="black", linewidth=1, linestyle="--")
        if len(up):
            x_hi = max(x_hi, 5 * np.ceil(up.max() / 5))
        if obj == "jet" and np.isfinite(fk.complete[r]):
            ax.axvspan(-100, fk.complete[r], color="0.6", alpha=0.35, hatch="//", linewidth=0)
        class_label(ax, lo, hi)
        ax.set_xlabel(f"{name} {RAW_PT}", fontsize=22)
        ax.tick_params(labelsize=20)
        lines_out.append((lo, hi, x, m, e, n))
    for ax in axes:
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(*TIME_YLIM)
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5 if x_hi - x_lo <= 40 else 10))
    axes[0].set_ylabel(rf"$t_{{\mathrm{{{obj}}}}} - t_{{0}}^{{\mathrm{{MBD}}}}$" + (r" $- f(x)$" if corr else "") + " [ns]",
                       fontsize=24)
    fig.subplots_adjust(left=0.05, right=0.66, bottom=0.12, top=0.91)
    cax = fig.add_axes([0.665, 0.12, 0.01, 0.79])
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_label(rf"{'Jets' if obj == 'jet' else 'Cones'} per ({TIME_PT_STEP:g} GeV $\times$ {TIME_DT_STEP:g} ns)", fontsize=20)
    cb.ax.tick_params(labelsize=18)
    out_plot, no_time, n_tot, n_no = time_shares(c, r, obj, TIME_YLIM[1], key)
    tsym = r"t_{\mathrm{corr}}" if corr else r"t - t_{0}"
    lines = [f"{title}, R = {RADII[r]['r']:g}", "Iterative UE subtraction", "with flow modulation",
             rf"$|\eta_{{\mathrm{{{obj}}}}}| < {RADII[r]['eta_max']:g}$",
             EVENT_LINES[0], r"Calibrated sEPD $Q$, no flow failure", r"$|v_{2}^{\mathrm{calo}}| < 0.48$"]
    if obj == "jet":
        lines += ["All jets (no timing cut)", "Shaded: raw jet spectrum incomplete", rf"(calibrated $p_{{T}} \geq$ {JET_CALIB_MIN:g} GeV in the trees)"]
    if corr:
        xdef = "OHCal energy / cone energy" if obj == "cone" else "OHCal energy fraction"
        lines += ["", r"Corrected: $t_{\mathrm{corr}} = t - t_{0} - f(x)$,", f"x = {xdef}",
                  rf"Dashed: timing window, {c.window[r][0]:.2f} to {c.window[r][1]:+.2f} ns"]
    lines += ["", *time_common_lines(dt_e, "Red markers", corr=corr),
              rf"Outside the plot, $|{tsym}| > {TIME_YLIM[1]:g}$ ns: {out_plot:.2g}%",
              f"No time (no tower above 0.1 GeV): {no_time:.2g}%"]
    info(fig, lines, x=0.725, y=0.92, fs=TIME_INFO_FS)
    add_header(axes[0], c.runs, RADII[r]["r"], c.lumi, x=0.0, fontsize=TIME_HEADER_FS)
    axes[0].texts[-1].set_ha("left")
    c.save(fig, f"time/{stem}_{r}.png", adjust=False)
    print(f"{title}, {r}{' corrected' if corr else ''}: mean time [ns] per pT bin ({n_no:,.0f} without a time of {n_tot + n_no:,.0f}; "
          f"|{'t_corr' if corr else 't - t0'}| > {TIME_YLIM[1]:g} ns: {out_plot:.2g}%)")
    for lo, hi, x, m, e, n in lines_out:
        sel = [k for k, xv in enumerate(x) if xv in (2.5, 5.5, 7.5, 10.5, 14.5, 19.0, 27.5, 37.5)]
        print(f"  {lo}-{hi}%: " + ", ".join(f"{x[k]:g} GeV {m[k]:+.2f}+-{e[k]:.2f} (n={n[k]:.0f})" for k in sel))


TIME_STAT = {"mean": ("T3_time_profile", r"Mean $t - t_{0}^{\mathrm{MBD}}$ [ns]", "mean", "Mean"),
             "rms": ("T4_time_std", r"Standard deviation of $t - t_{0}^{\mathrm{MBD}}$ [ns]", "standard deviation",
                     "Standard deviation")}


def plot_time_overlay(c, r, stat="mean"):
    """T3 (stat "mean") / T4 ("rms"): the mean / standard deviation of t - t0 per pT bin of the jets and the cones
    overlaid, per 20% class. T3: y range TIME_MEAN_YLIM; T4: from the drawn points."""
    stem, ylab, word, cap = TIME_STAT[stat]
    fk = c.fk
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(1, 3, figsize=(28, 9), sharey=True, gridspec_kw={"wspace": 0.13})
    x_hi, y_lo, y_hi = 10, np.inf, -np.inf
    for ax, ic in zip(axes, range(len(CENT20))):
        for obj in ("cone", "jet"):
            ex, h1, dt_e, edges = time_data(c, r, obj)
            x, m, e, n, up = draw_time_profile(ax, ex, dt_e, h1[ic], edges, stat, label=f"{TIME_OBJ[obj][2]}",
                                               **TIME_STYLE[obj])
            if len(up):
                x_hi = max(x_hi, 5 * np.ceil(up.max() / 5))
                y_lo, y_hi = min(y_lo, (m - e).min()), max(y_hi, (m + e).max())
            sel = [k for k, xv in enumerate(x) if xv in (-2.5, 0.5, 5.5, 7.5, 10.5, 14.5, 19.0)]
            print(f"{stem} {r} {CENT20[ic][0]}-{CENT20[ic][1]}% {obj}: "
                  + ", ".join(f"{x[k]:g} GeV {m[k]:.2f}+-{e[k]:.2f}" for k in sel))
        if stat == "mean":
            ax.axhline(0, color="black", linewidth=1, linestyle="--")
        if np.isfinite(fk.complete[r]):
            ax.axvspan(-100, fk.complete[r], color="0.6", alpha=0.25, hatch="//", linewidth=0)
        class_label(ax, *CENT20[ic])
        ax.set_xlabel(RAW_PT, fontsize=22)
        ax.tick_params(labelsize=20)
    for ax in axes:
        ax.set_xlim(TIME_XLIM["cone"][0], x_hi)
        ax.set_ylim(*(TIME_MEAN_YLIM if stat == "mean" else (np.floor(2 * y_lo) / 2 - 0.5, np.ceil(2 * y_hi) / 2)))
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    axes[0].set_ylabel(ylab, fontsize=24)
    axes[0].legend(loc="lower left", fontsize=20, frameon=True, framealpha=0.85, edgecolor="none")
    fig.subplots_adjust(left=0.05, right=0.69, bottom=0.12, top=0.91)
    _, dt_e = c.inputs["layout"]["time_edges"]
    lines = [f"Jets and random cones, R = {RADII[r]['r']:g}", "Iterative UE subtraction", "with flow modulation",
             rf"Jets and cones in $|\eta| < {RADII[r]['eta_max']:g}$", EVENT_LINES[0],
             r"Calibrated sEPD $Q$, no flow failure", r"$|v_{2}^{\mathrm{calo}}| < 0.48$",
             "All jets (no timing cut)", "Shaded: raw jet spectrum incomplete",
             rf"(calibrated $p_{{T}} \geq$ {JET_CALIB_MIN:g} GeV in the trees)", "",
             *time_common_lines(dt_e, word=word, cap=cap)]
    info(fig, lines, x=0.71, y=0.92, fs=TIME_INFO_FS)
    add_header(axes[0], c.runs, RADII[r]["r"], c.lumi, x=0.0, fontsize=TIME_HEADER_FS)
    axes[0].texts[-1].set_ha("left")
    c.save(fig, f"time/{stem}_{r}.png", adjust=False)
    if stat == "mean" and (y_lo < TIME_MEAN_YLIM[0] or y_hi > TIME_MEAN_YLIM[1]):
        print(f"T3 {r}: mean +- error spans {y_lo:.2f} to {y_hi:.2f} ns, outside the y range {TIME_MEAN_YLIM}")


def plot_time_cut(c, r):
    """T7: the fraction of jets and of cones cut by the jets' timing cut, 1 - in time / all, vs raw pT per 20% class
    (binomial errors; bins with < TIME_MIN objects not drawn). Cones without a time are cut."""
    fk = c.fk
    edges = ratio_edges("raw", TIME_XLIM["cone"][0], 40)
    x, hw = 0.5 * (edges[1:] + edges[:-1]), 0.5 * np.diff(edges)
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(1, 3, figsize=(28, 9), sharey=True, gridspec_kw={"wspace": 0.13})
    x_hi = 10
    for ax, (lo, hi) in zip(axes, CENT20):
        counts = {"cone": (fk.cones(r, lo, hi), fk.t[f"cone_tw_{r}"][lo:hi].sum(0)),
                  "jet": (fk.jets(r, "all", lo, hi), fk.jets(r, "tw", lo, hi))}
        out = []
        for obj in ("cone", "jet"):
            n_all, n_tw = (rebin(fk.edges, a[1:-1], edges) for a in counts[obj])
            f = 1 - div(n_tw, n_all)
            err = np.sqrt(np.maximum(f * (1 - f), 0) / np.where(n_all > 0, n_all, 1))
            ok = (n_all >= TIME_MIN) & np.isfinite(f)
            ax.errorbar(x[ok], f[ok], xerr=np.where(hw[ok] > 0.5, hw[ok], 0), yerr=err[ok], mec="black", markersize=8,
                        elinewidth=1.8, capsize=0, label=TIME_OBJ[obj][2], **TIME_STYLE[obj])
            if ok.any():
                x_hi = max(x_hi, 5 * np.ceil(edges[1:][ok].max() / 5))
            out.append(f"{obj}: " + ", ".join(f"{x[k]:g} GeV {f[k]:.3f}" for k in range(len(x))
                                              if ok[k] and x[k] in (-2.5, 0.5, 5.5, 7.5, 10.5, 14.5, 19.0)))
        print(f"T7 {r} {lo}-{hi}% fraction cut: " + "; ".join(out))
        if np.isfinite(fk.complete[r]):
            ax.axvspan(-100, fk.complete[r], color="0.6", alpha=0.25, hatch="//", linewidth=0)
        class_label(ax, lo, hi)
        ax.set_xlabel(RAW_PT, fontsize=22)
        ax.tick_params(labelsize=20)
    for ax in axes:
        ax.set_xlim(TIME_XLIM["cone"][0], x_hi)
        ax.set_ylim(0, 1)
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    axes[0].set_ylabel("Fraction cut by the timing cut", fontsize=24)
    axes[0].legend(loc="upper right", fontsize=20, frameon=True, framealpha=0.85, edgecolor="none")
    fig.subplots_adjust(left=0.05, right=0.69, bottom=0.12, top=0.91)
    lines = [f"Jets and random cones, R = {RADII[r]['r']:g}", "Iterative UE subtraction", "with flow modulation",
             rf"Jets and cones in $|\eta| < {RADII[r]['eta_max']:g}$", EVENT_LINES[0],
             r"Calibrated sEPD $Q$, no flow failure", r"$|v_{2}^{\mathrm{calo}}| < 0.48$",
             "Shaded: raw jet spectrum incomplete", rf"(calibrated $p_{{T}} \geq$ {JET_CALIB_MIN:g} GeV in the trees)", "",
             "Cut: in time if", rf"${c.window[r][0]:.2f} \leq t - t_{{0}} - f(x) \leq {c.window[r][1]:.2f}$ ns",
             "x = OHCal energy fraction", "(cones: OHCal energy / cone energy)", "Cones without a time are cut",
             "Fraction cut = 1 - in time / all", rf"Binomial errors, bins with $\geq$ {TIME_MIN} entries"]
    info(fig, lines, x=0.71, y=0.92, fs=TIME_INFO_FS)
    add_header(axes[0], c.runs, RADII[r]["r"], c.lumi, x=0.0, fontsize=TIME_HEADER_FS)
    axes[0].texts[-1].set_ha("left")
    c.save(fig, f"time/T7_time_cut_fraction_{r}.png", adjust=False)


def read_window(path):
    """The single timing window per radius (pt_lo = pt_hi = -1 rows of the window CSV): {r: (t_lo, t_hi)}."""
    out = {}
    with open(path) as f:
        for row in csv.DictReader(l for l in f if not l.startswith("#")):
            if float(row["pt_lo"]) == -1 and float(row["pt_hi"]) == -1:
                out[row["radius"]] = (float(row["t_lo"]), float(row["t_hi"]))
    return out


def plot_times(c):
    if c.inputs["layout"].get("time_edges") is None or "time_cone_r02" not in c.fk.t:
        print("No cone and jet time hists in the inputs (Jet-RCone before 12-14-26-68144): no T1-T4")
        return False
    for r in RADII:
        for obj in TIME_OBJ:
            plot_time(c, r, obj)
        plot_time_overlay(c, r)
        plot_time_overlay(c, r, "rms")
    if "tcorr_cone_r02" not in c.fk.t:
        print("No corrected time hists in the inputs (Jet-RCone before 12-15-26): no T5-T7")
        return True
    for r in RADII:
        for obj in TIME_OBJ:
            plot_time(c, r, obj, corr=True)
        plot_time_cut(c, r)
    return True


# Spectra and fakes
# ---------------------------------------------------------------------------------------------------------------------

def log_spectra_axis(ax, vmax):
    """Log y from 1 to the power of 10 above vmax (the highest drawn bin), a label at every power of 10, minor ticks."""
    ax.set_ylim(1, 10 ** np.ceil(np.log10(vmax)))
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=20))
    ax.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(base=10, subs=np.arange(2, 10), numticks=20))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def in_range_max(y, e, x0, x1):
    """Highest finite y of the bins (edges e) inside [x0, x1]."""
    return float(np.nanmax(np.where((e[:-1] >= x0) & (e[1:] <= x1), y, np.nan)))


S1_XLIM = (-5, 60)


def plot_s1(c, r):
    """Jets and cones per GeV per 20% class (counts, not per event: the class's events cancel in the comparison); the
    description and the legend in a column right of the row."""
    fk = c.fk
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(1, 3, figsize=(30, 10), sharex=True, sharey=True, gridspec_kw={"wspace": 0.05})
    k = 4
    e = fk.edges[::k]
    w = np.diff(e)
    vmax = 0.0
    for (lo, hi), ax in zip(CENT20, axes.flat):
        sc = fk.n_ind(r)                                            # one cone per event: cones x N_ind
        for mirror, col, lab in ((False, CONE_COLOR, f"{CONE_LEG[0]}\n(UE fluctuations + real jets)"),
                                 (True, MIRROR_COLOR, f"{CONE_LEG[1]}\n(UE fluctuations only)")):
            cn = fk.cone_counts(r, lo, hi, mirror)[1:-1].reshape(-1, k).sum(1)
            y = np.where(cn > 0, cn * sc / w, np.nan)
            ax.stairs(y, e, color=col, linewidth=2, label=lab)
            vmax = max(vmax, in_range_max(y, e, *S1_XLIM))
        j = fk.jets(r, JET_SEL, lo, hi)[1:-1].reshape(-1, k).sum(1)
        y = np.where(j > 0, j / w, np.nan)
        ax.stairs(y, e, color="black", linewidth=2, label=SEL_LABEL[JET_SEL])
        vmax = max(vmax, in_range_max(y, e, *S1_XLIM))
        ax.axvspan(-30, fk.complete[r], color="0.85", lw=0, zorder=0)
        ax.set_yscale("log")
        ax.text(0.96, 0.95, f"{lo}-{hi}%", transform=ax.transAxes, ha="right", va="top", fontsize=26, fontweight="bold")
    ax0 = axes.flat[0]
    ax0.set_xlim(*S1_XLIM)
    log_spectra_axis(ax0, vmax)
    em = RADII[r]["eta_max"]
    info(axes.flat[2], [f"Random cones and anti-kt jets, R = {RADII[r]['r']:g}", rf"Cones and jets in $|\eta| < {em:g}$",
                        "Iterative UE subtraction", "with flow modulation", EVENT_LINES[0], r"Calibrated sEPD $Q$, no flow failure",
                        r"$|v_{2}^{\mathrm{calo}}| < 0.48$", SEL_LINE, r"Cones $\times\ N_{\mathrm{ind}}$ (one cone per event)",
                        rf"$N_{{\mathrm{{ind}}}} = 2\pi \cdot 2 \cdot {em:g}\,/\,(\pi \cdot {RADII[r]['r']:g}^{{2}}) = {fk.n_ind(r):.1f}$",
                        f"Grey: jet sample incomplete", rf"(raw $p_{{T}} < {fk.complete[r]:g}$ GeV)"],
         x=1.04, y=1.0, fs=21)
    axes[2].legend(loc="lower left", bbox_to_anchor=(1.03, -0.02), fontsize=21, frameon=False, handlelength=1.8,
                   labelspacing=0.3)
    for ax in axes:
        ax.set_xlabel(RAW_PT)
    axes[0].set_ylabel("Jets (or cones) per GeV")
    c.header(axes[2], r)
    fig.subplots_adjust(left=0.05, right=0.74, bottom=0.11, top=0.93)
    c.save(fig, f"spectra/S1_spectra_{r}.png", adjust=False)


SPEC_TCUT_X = {"raw": (-20, 60)}                            # [GeV]; calib: calib_start to CALIB_MAX
SPEC_TCUT_YLIM = (0.0, 1.0)                                 # lower panels (in time / all)
SPEC_TCUT_LS = {"all": dict(linestyle="--", linewidth=2), "tw": dict(linestyle="-", linewidth=2.5)}
SPEC_TCUT_XSTEP = {"raw": 20, "calib": 10}                  # x tick spacing [GeV]
SPEC_TCUT_LAB = {"all": "all (no timing cut)", "tw": "in time"}


def plot_spectra_timing(c, r, kind):
    """S3: the cone (x N_ind) and jet spectra per GeV of all cones and jets (dashed) and of the in-time ones (solid) per
    20% class, raw or calibrated pT, 1 GeV bins (top); in time / all of the cones and of the jets (bottom), in the ratio
    bins of kind (RATIO_BINS), binomial errors (subsets), drawn where all has >= MIN_CONES cones (jets)."""
    fk = c.fk
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(2, 3, figsize=(30, 14), sharex=True, sharey="row",
                             gridspec_kw={"wspace": 0.05, "hspace": 0.1, "height_ratios": (2, 1)})
    x0, x1 = SPEC_TCUT_X.get(kind, (fk.calib_start[r], CALIB_MAX))
    vmax = 0.0
    redges = ratio_edges(kind, x0, x1)
    xr, hw = 0.5 * (redges[1:] + redges[:-1]), 0.5 * np.diff(redges)
    for (lo, hi), ax, axq in zip(CENT20, axes[0], axes[1]):
        n = {}
        for sel in SELS:
            e, cn, j = fk.counts_sel(r, lo, hi, kind, False, sel)
            w = np.diff(e)
            for obj, v, col, sc in (("Cones", cn, CONE_COLOR, fk.n_ind(r)), ("Jets", j, "black", 1.0)):
                y = np.where(v > 0, v * sc / w, np.nan)
                ax.stairs(y, e, color=col, label=f"{obj}, {SPEC_TCUT_LAB[sel]}", **SPEC_TCUT_LS[sel])
                vmax = max(vmax, in_range_max(y, e, x0, x1))
                n[obj, sel] = rebin(e, v, redges)
        for k, (obj, col, fmt) in enumerate((("Cones", CONE_COLOR, "s"), ("Jets", "black", "o"))):
            na, nt = n[obj, "all"], n[obj, "tw"]
            f = div(nt, na)
            fe = np.sqrt(div(f * (1 - f), na))
            ok = (na >= MIN_CONES) & np.isfinite(f)
            axq.errorbar(xr[ok] + (k - 0.5) * 0.3, f[ok], xerr=np.where(hw[ok] > 0.5, hw[ok], 0), yerr=fe[ok], fmt=fmt,
                         color=col, markersize=8, elinewidth=1.6, capsize=0)
        axq.axhline(1, color="0.4", linestyle="--", linewidth=1.5)
        if kind == "raw":
            for a in (ax, axq):
                a.axvspan(x0, fk.complete[r], color="0.85", lw=0, zorder=0)
        ax.set_yscale("log")
        ax.text(0.96, 0.95, f"{lo}-{hi}%", transform=ax.transAxes, ha="right", va="top", fontsize=26, fontweight="bold")
        axq.set_xlabel(RAW_PT if kind == "raw" else f"Jet {CALIB_PT}", fontsize=24)
        for a in (ax, axq):
            a.tick_params(labelsize=22)
        axq.tick_params(axis="x", pad=12)                     # the x labels clear of the 0 of the ratio axis
    # x ticks: the start of the axis, then every SPEC_TCUT_XSTEP; none at the right edge (touches the next panel's)
    step = SPEC_TCUT_XSTEP[kind]
    axes[0, 0].set_xlim(x0, x1)
    axes[0, 0].xaxis.set_major_locator(matplotlib.ticker.FixedLocator(
        [x0, *np.arange(step * (np.floor(x0 / step) + 1), x1 - 1e-6, step)]))
    axes[0, 0].xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(step / 5))   # not from the start tick's gap
    log_spectra_axis(axes[0, 0], vmax)
    axes[1, 0].set_ylim(*SPEC_TCUT_YLIM)
    axes[0, 0].set_ylabel("Jets (or cones) per GeV", fontsize=24)
    axes[1, 0].set_ylabel("In time / all", fontsize=24)
    em = RADII[r]["eta_max"]
    info(axes[0, 2], ["Timing cut: cone and jet spectra", *cone_lines(r)[1:], *STATUS_LINES,
                      r"Cones $\times\ N_{\mathrm{ind}}$ (one cone per event)",
                      rf"$N_{{\mathrm{{ind}}}} = 2\pi \cdot 2 \cdot {em:g}\,/\,(\pi \cdot {RADII[r]['r']:g}^{{2}}) = {fk.n_ind(r):.1f}$",
                      *(CALIB_LINES[1:] if kind == "calib" else
                        ["Grey: jet sample incomplete", rf"(raw $p_{{T}} < {fk.complete[r]:g}$ GeV)"]),
                      "Lower: in time / all (kept fraction),", "cones (squares) and jets (circles),",
                      "binomial errors; " + bins_lines(kind)[0], bins_lines(kind)[1]], x=1.04, y=1.0, fs=21)
    axes[1, 2].legend(*axes[0, 2].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(1.03, -0.02),
                      fontsize=21, frameon=False, handlelength=2.2, labelspacing=0.3)
    add_header(axes[0, 2], c.runs, RADII[r]["r"], c.lumi, fontsize=TIME_HEADER_FS)
    fig.subplots_adjust(left=0.05, right=0.74, bottom=0.08, top=0.95)
    c.save(fig, f"spectra/S3_spectra_timing_{kind}_{r}.png", adjust=False)


STATUS_LINES = ["Iterative UE subtraction", "with flow modulation", EVENT_LINES[0], r"Calibrated sEPD $Q$, no flow failure",
                r"$|v_{2}^{\mathrm{calo}}| < 0.48$"]


MIN_CONES = 10                                             # ratio plots: bins with fewer (effective) cones not drawn
RATIO_LAB = {False: r"(Cones $\times\ N_{\mathrm{ind}}$) / jets", True: r"(Mirrored cones $\times\ N_{\mathrm{ind}}$) / jets"}
RATIO_TITLE = {False: "Random-cone spectrum over the jets", True: "Mirrored-cone spectrum over the jets"}
MIRROR_LINES = ["Mirrored cones: cone $p_{T} \\leq -x$", "counted at $+x$ (UE fluctuations only)", "Ratio above 1: not drawn"]
ERR_LINES = ["Poisson errors; bins with < 10 cones", "not drawn"]


def ratio_edges(kind, start, stop):
    """Bin edges of the ratio plots from start to stop: 1 GeV, then the widths of RATIO_BINS[kind]."""
    steps = ((start, 1), *((a, w) for a, w in RATIO_BINS[kind] if a > start), (stop, 0))
    return np.concatenate([np.arange(a, b, w) for (a, w), (b, _) in zip(steps[:-1], steps[1:])] + [[stop]]).astype(float)


def rebin(e, counts, edges):
    """Counts (or variances) in the bins of e summed into the bins of edges (a subset of e)."""
    idx = np.searchsorted(e, edges)
    if not np.allclose(e[np.clip(idx, 0, len(e) - 1)], edges):
        sys.exit(f"Ratio bin edges {edges} are not edges of the 1 GeV bins")
    cs = np.r_[0, np.cumsum(counts)]
    return cs[idx[1:]] - cs[idx[:-1]]


def bins_lines(kind):
    """Text lines with the ratio binning, e.g. ['1 GeV bins; 2 GeV from 20 GeV,', '5 GeV from 30 GeV']."""
    wide = [f"{w:g} GeV from {a:g} GeV" for a, w in RATIO_BINS[kind]]
    return [f"1 GeV bins; {wide[0]},", ", ".join(wide[1:])]


def draw_ratio(ax, r, e, cn, cv, j, jv, edges, offset, mirror=False, **kw):
    """(Cones x N_ind) / jets with Poisson errors, the 1 GeV bins e rebinned to edges (RATIO_BINS), at the bin centre +
    offset; bins wider than 1 GeV get a horizontal bar of their width. Drawn where the bin has >= MIN_CONES
    (effective) cones: n_eff = count^2 / variance (the count itself for raw bins). Mirrored cones: ratios above 1 are
    not drawn. Returns the upper bin edges and the lower ends of the error bars of the drawn points (axis ranges)."""
    cn, cv, j, jv = (rebin(e, a, edges) for a in (cn, cv, j, jv))
    x, hw = 0.5 * (edges[1:] + edges[:-1]), 0.5 * np.diff(edges)
    v, ve = ratio(r, cn, cv, j, jv)
    ok = (div(cn ** 2, cv) >= MIN_CONES) & np.isfinite(v)
    if mirror:
        ok &= v <= 1
    ax.errorbar(x[ok] + offset, v[ok], xerr=np.where(hw[ok] > 0.5, hw[ok], 0), yerr=ve[ok], fmt=kw.pop("fmt", "o"),
                markersize=kw.pop("markersize", 9), elinewidth=1.6, capsize=0, **kw)
    return edges[1:][ok], np.where(v[ok] - ve[ok] > 0, v[ok] - ve[ok], v[ok])


def ratio_axes(ax, mirror, pts=None, x0=None):
    """Axes of the ratio plots. x (all): from x0 to the upper edge of the last drawn bin rounded up to 5 GeV, ticks every
    5 GeV. y: 0-1 linear (cones); mirrored cones: log from MIRROR_YMIN to 1. pts: the (upper edges, lower ends) of
    draw_ratio."""
    xs = np.concatenate([p[0] for p in pts])
    ax.set_xlim(x0, 5 * np.ceil(xs.max() / 5))
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    if not mirror:
        ax.set_ylim(0, 1)
        return
    ax.set_yscale("log")
    ax.set_ylim(MIRROR_YMIN, 1)


def plot_ratio_raw(c, r, mirror=False):
    """F0 (cones) / F3 (mirrored cones): x N_ind / jets (JET_SEL) vs raw pT per 20% class (1 GeV bins, wider at high
    pT: RATIO_BINS); bins independent, classes offset by 0.2 GeV. Text and legend in a column right of the axes."""
    fk = c.fk
    hep.style.use("ATLAS")
    fig, ax = plt.subplots(figsize=(20, 10))
    pts = []
    for i, (lo, hi) in enumerate(CENT20):
        e, cn, cv, j, jv = fk.ratio_raw(r, lo, hi, mirror)
        edges = ratio_edges("raw", fk.complete[r], RAW_MAX)                             # complete jet sample
        pts.append(draw_ratio(ax, r, e, cn, cv, j, jv, edges, (i - 1) * 0.2, mirror, color=COL20[i], label=f"{lo}-{hi}%"))
    ax.set_xlim(fk.complete[r], RAW_MAX)
    ratio_axes(ax, mirror, pts, fk.complete[r])
    ax.set_xlabel(RAW_PT, fontsize=24)
    ax.set_ylabel(RATIO_LAB[mirror], fontsize=24)
    ax.tick_params(labelsize=22)
    info(ax, [RATIO_TITLE[mirror], *cone_lines(r)[1:], *STATUS_LINES, SEL_LINE, *bins_lines("raw"),
              *(MIRROR_LINES if mirror else []), *ERR_LINES], x=1.03, y=1.0, fs=21)
    ax.legend(loc="lower left", bbox_to_anchor=(1.02, -0.02), fontsize=21, frameon=False, handletextpad=0.3,
              labelspacing=0.25)
    c.header(ax, r)
    fig.subplots_adjust(left=0.08, right=0.68, bottom=0.12, top=0.94)
    name = f"F3_mirror_jet_ratio_{r}" if mirror else f"F0_cone_jet_ratio_{r}"
    c.save(fig, f"fakes/{name}.png", adjust=False)


# Calibrated pT
# ---------------------------------------------------------------------------------------------------------------------

CALIB_PT = r"$p_{T}^{\mathrm{calib}}$ [GeV]"


def plot_m1(c, r):
    """P(pT_calib bin | raw bin) of the cones, 0-60% (h2ConeCalibRawPt: cones with raw pT > 0, calibrated pT 10-110 GeV):
    what the jet energy scale does to the cones of S2 / F1. Raw on x (input), calibrated on y (output); raw columns below
    the raw completeness edge of the jets are not drawn (part of their cones fall below the 10 GeV axis, so their
    normalization would be off). Colour bar, then the text in a column right of the axes."""
    fk = c.fk
    hep.style.use("ATLAS")
    fig, ax = plt.subplots(figsize=(20, 11))
    m = fk.t[f"cmap_{r}"]                                                             # (calib + 2, raw + 2)
    T = np.nan_to_num(div(m[1:-1], m.sum(0)[None, :]))[:, 1:-1]                       # raw bins without flow
    T[:, fk.raw_map_edges[:-1] < fk.complete[r]] = 0
    im = ax.pcolormesh(fk.raw_map_edges, fk.calib_edges, np.where(T > 0, T, np.nan), cmap="viridis",
                       norm=matplotlib.colors.LogNorm(1e-3, 1), rasterized=True)
    ax.plot([0, CALIB_MAX], [0, CALIB_MAX], color="0.4", linestyle=":", linewidth=2)
    ax.set_xlim(0, 45)
    ax.set_ylim(fk.calib_edges[0], CALIB_MAX)
    ax.set_xlabel(f"Cone {RAW_PT}", fontsize=24)
    ax.set_ylabel(f"Cone {CALIB_PT}", fontsize=24)
    ax.tick_params(labelsize=22)
    cb = fig.colorbar(im, ax=ax, pad=0.015)
    cb.set_label(r"$P(p_{T}^{\mathrm{calib}}\ \mathrm{bin}\ |\ \mathrm{raw}\ p_{T}\ \mathrm{bin})$", fontsize=24)
    cb.ax.tick_params(labelsize=20)
    info(fig, [f"Raw to calibrated cone pT, R = {RADII[r]['r']:g}", rf"Cones in $|\eta| < {RADII[r]['eta_max']:g}$, 0-60%",
               ALL_CONES_LINE, *STATUS_LINES, "Each cone calibrated as a jet of", r"its raw $p_{T}$ at its $\eta$ and the vertex",
               r"(jet energy scale: 4 $\eta$ bins)", "Each raw bin normalized to 1", "Dotted: raw = calibrated",
               rf"Raw $p_{{T}} < {fk.complete[r]:g}$ GeV not drawn", r"(some cones below 10 GeV calibrated)"],
         x=0.66, y=0.93, fs=21)
    c.header(ax, r)
    fig.subplots_adjust(left=0.08, right=0.64, bottom=0.11, top=0.93)
    c.save(fig, f"calib/M1_calib_map_{r}.png", adjust=False)


def plot_s2(c, r):
    """S1 vs calibrated pT: jets, cones and mirrored cones (x N_ind) per GeV, 1 GeV bins; the cones at their own
    calibrated pT, the jets at their stored one (complete from 10 GeV)."""
    fk = c.fk
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(1, 3, figsize=(30, 10), sharex=True, sharey=True, gridspec_kw={"wspace": 0.05})
    xr = (fk.calib_start[r], CALIB_MAX)
    vmax = 0.0
    for (lo, hi), ax in zip(CENT20, axes.flat):
        for mirror, col, lab in ((False, CONE_COLOR, f"{CONE_LEG[0]}\n(UE fluctuations + real jets)"),
                                 (True, MIRROR_COLOR, f"{CONE_LEG[1]}\n(UE fluctuations only)")):
            e, cn = fk.cal_1gev(fk.cones_calib(r, lo, hi, mirror))
            y = np.where(cn > 0, cn * fk.n_ind(r) / np.diff(e), np.nan)
            ax.stairs(y, e, color=col, linewidth=2, label=lab)
            vmax = max(vmax, in_range_max(y, e, *xr))
        e, j = fk.cal_1gev(fk.jets_calib(r, JET_SEL, lo, hi))
        y = np.where(j > 0, j / np.diff(e), np.nan)
        ax.stairs(y, e, color="black", linewidth=2, label=SEL_LABEL[JET_SEL])
        vmax = max(vmax, in_range_max(y, e, *xr))
        ax.set_yscale("log")
        ax.text(0.96, 0.95, f"{lo}-{hi}%", transform=ax.transAxes, ha="right", va="top", fontsize=26, fontweight="bold")
        ax.set_xlabel(f"Jet {CALIB_PT}")
    axes[0].set_xlim(xr[0], xr[1] - 1e-3)                    # no label at the right edge (touches the next panel's)
    axes[0].xaxis.set_major_locator(matplotlib.ticker.FixedLocator(   # a label at the start, then every 10 GeV
        [xr[0], *np.arange(10 * (np.floor(xr[0] / 10) + 1), xr[1] - 1e-6, 10)]))
    axes[0].xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(2))   # not from the start tick's gap
    log_spectra_axis(axes[0], vmax)
    for ax in axes:
        ax.tick_params(axis="x", pad=12)                     # the x labels clear of the 10^0 label
    em = RADII[r]["eta_max"]
    info(axes[2], [f"Random cones and anti-kt jets, R = {RADII[r]['r']:g}", rf"Cones and jets in $|\eta| < {em:g}$",
                   *STATUS_LINES, r"Cones $\times\ N_{\mathrm{ind}}$ (one cone per event)",
                   rf"$N_{{\mathrm{{ind}}}} = 2\pi \cdot 2 \cdot {em:g}\,/\,(\pi \cdot {RADII[r]['r']:g}^{{2}}) = {fk.n_ind(r):.1f}$",
                   *CALIB_LINES], x=1.04, y=1.0, fs=21)
    axes[2].legend(loc="lower left", bbox_to_anchor=(1.03, -0.02), fontsize=21, frameon=False, handlelength=1.8,
                   labelspacing=0.3)
    axes[0].set_ylabel("Jets (or cones) per GeV")
    c.header(axes[2], r)
    fig.subplots_adjust(left=0.05, right=0.74, bottom=0.11, top=0.93)
    c.save(fig, f"spectra/S2_spectra_calib_{r}.png", adjust=False)


CALIB_LINES = [SEL_LINE, "Cones calibrated as jets of the same",
               r"raw $p_{T}$, $\eta$ and vertex"]


def plot_ratio_calib(c, r, mirror=False):
    """F1 (cones) / F4 (mirrored cones): F0 / F3 vs calibrated pT, x N_ind / jets in calibrated bins (RATIO_BINS) per
    20% class, cones and jets at their calibrated pT; classes offset by 0.2 GeV."""
    fk = c.fk
    hep.style.use("ATLAS")
    fig, ax = plt.subplots(figsize=(20, 10))
    pts = []
    for i, (lo, hi) in enumerate(CENT20):
        e, cn, cv, j, jv = fk.ratio_calib(r, lo, hi, mirror)
        edges = ratio_edges("calib", fk.calib_start[r], CALIB_MAX)
        pts.append(draw_ratio(ax, r, e, cn, cv, j, jv, edges, (i - 1) * 0.2, mirror, color=COL20[i], label=f"{lo}-{hi}%"))
    ax.set_xlim(fk.calib_start[r], RATIO_CALIB_MAX)
    ratio_axes(ax, mirror, pts, fk.calib_start[r])
    ax.set_xlabel(f"Jet {CALIB_PT}", fontsize=24)
    ax.set_ylabel(RATIO_LAB[mirror], fontsize=24)
    ax.tick_params(labelsize=22)
    info(ax, [RATIO_TITLE[mirror], *cone_lines(r)[1:], *STATUS_LINES, *CALIB_LINES, *bins_lines("calib"), *(MIRROR_LINES if mirror else []),
              *ERR_LINES], x=1.03, y=1.0, fs=21)
    ax.legend(loc="lower left", bbox_to_anchor=(1.02, -0.02), fontsize=21, frameon=False, handletextpad=0.3,
              labelspacing=0.25)
    c.header(ax, r)
    fig.subplots_adjust(left=0.08, right=0.68, bottom=0.12, top=0.94)
    name = f"F4_mirror_jet_ratio_calib_{r}" if mirror else f"F1_cone_jet_ratio_calib_{r}"
    c.save(fig, f"fakes/{name}.png", adjust=False)


def plot_ratio_radii(c, mirror=False):
    """F2 (cones) / F5 (mirrored cones): F1 / F4 per 20% class, one panel each, with R = 0.2 and R = 0.3 overlaid (offset
    by -0.15 / +0.15 GeV) vs calibrated pT (RATIO_BINS). Text and legend in a column right of the row."""
    fk = c.fk
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(1, 3, figsize=(30, 10), sharex=True, sharey=True, gridspec_kw={"wspace": 0.05})
    start = min(fk.calib_start.values())
    pts = []
    for (lo, hi), ax in zip(CENT20, axes):
        for k, r in enumerate(RADII):
            e, cn, cv, j, jv = fk.ratio_calib(r, lo, hi, mirror)
            edges = ratio_edges("calib", fk.calib_start[r], CALIB_MAX)
            pts.append(draw_ratio(ax, r, e, cn, cv, j, jv, edges, (k - 0.5) * 0.3, mirror,
                                  color=R_COLOR[r], fmt=R_MARKER[r], markersize=8,
                                  label=rf"$R = {RADII[r]['r']:g}$, $|\eta| < {RADII[r]['eta_max']:g}$"))
        # class label: top right; mirrored cones: bottom right (the 0-20% points reach the top right)
        ax.text(0.96, 0.05 if mirror else 0.95, f"{lo}-{hi}%", transform=ax.transAxes, ha="right",
                va="bottom" if mirror else "top", fontsize=26, fontweight="bold")
        ax.set_xlabel(f"Jet {CALIB_PT}", fontsize=24)
        ax.tick_params(labelsize=22)
    axes[0].set_xlim(start, RATIO_CALIB_MAX)
    ratio_axes(axes[0], mirror, pts, start)
    axes[0].set_ylabel(RATIO_LAB[mirror], fontsize=24)
    info(axes[2], [RATIO_TITLE[mirror], "Random cones and anti-kt jets", *STATUS_LINES, *CALIB_LINES, *bins_lines("calib"),
                   r"$N_{\mathrm{ind}} = 2\pi \cdot 2\eta_{\mathrm{max}}\,/\,\pi R^{2}$", *(MIRROR_LINES if mirror else []),
                   *ERR_LINES], x=1.04, y=1.0, fs=21)
    axes[2].legend(loc="lower left", bbox_to_anchor=(1.03, -0.02), fontsize=21, frameon=False, handletextpad=0.3,
                   labelspacing=0.3)
    c.header(axes[2])
    fig.subplots_adjust(left=0.05, right=0.74, bottom=0.12, top=0.93)
    name = "F5_mirror_jet_ratio_calib_radii" if mirror else "F2_cone_jet_ratio_calib_radii"
    c.save(fig, f"fakes/{name}.png", adjust=False)


def plot_ratio_radii_raw(c, sel="all"):
    """F9: F2 at raw pT (F0 with both radii): cones x N_ind / jets per 20% class, one panel each, R = 0.2 and 0.3
    overlaid (offset -0.15 / +0.15 GeV), raw ratio bins (RATIO_BINS["raw"]) from each radius's raw completeness edge;
    cones and jets of sel (default all: no timing cut on either)."""
    fk = c.fk
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(1, 3, figsize=(30, 10), sharex=True, sharey=True, gridspec_kw={"wspace": 0.05})
    start = min(fk.complete.values())
    pts = []
    for (lo, hi), ax in zip(CENT20, axes):
        for k, r in enumerate(RADII):
            e, cn, j = fk.counts_sel(r, lo, hi, "raw", False, sel)
            edges = ratio_edges("raw", fk.complete[r], RAW_MAX)
            pts.append(draw_ratio(ax, r, e, cn, cn, j, j, edges, (k - 0.5) * 0.3, color=R_COLOR[r], fmt=R_MARKER[r],
                                  markersize=8, label=rf"$R = {RADII[r]['r']:g}$, $|\eta| < {RADII[r]['eta_max']:g}$"))
        ax.text(0.96, 0.95, f"{lo}-{hi}%", transform=ax.transAxes, ha="right", va="top", fontsize=26, fontweight="bold")
        ax.set_xlabel(RAW_PT, fontsize=24)
        ax.tick_params(labelsize=22)
        ax.tick_params(axis="x", pad=12)                     # the x labels clear of the 0 of the y axis
    ratio_axes(axes[0], False, pts, start)
    x0, x1 = axes[0].get_xlim()
    axes[0].set_xlim(x0, x1 - 1e-3)                          # no label at the right edge (touches the next panel's)
    axes[0].xaxis.set_major_locator(matplotlib.ticker.FixedLocator(   # a label at the start, then every 5 GeV
        [x0, *np.arange(5 * (np.floor(x0 / 5) + 1), x1 - 1e-6, 5)]))
    axes[0].xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(1))   # not from the start tick's gap
    axes[0].set_ylabel(RATIO_LAB[False], fontsize=24)
    sel_line = {"all": "All cones and jets (no timing cut)", "tw": "In-time cones and jets"}[sel]
    info(axes[2], [RATIO_TITLE[False], "Random cones and anti-kt jets", *STATUS_LINES, sel_line, *bins_lines("raw"),
                   r"$N_{\mathrm{ind}} = 2\pi \cdot 2\eta_{\mathrm{max}}\,/\,\pi R^{2}$",
                   r"Each radius from the raw $p_{T}$ where", "its jet sample is complete: " + ", ".join(
                       f"{fk.complete[r]:g}" for r in RADII) + " GeV", *ERR_LINES],
         x=1.04, y=1.0, fs=21)
    axes[2].legend(loc="lower left", bbox_to_anchor=(1.03, -0.02), fontsize=21, frameon=False, handletextpad=0.3,
                   labelspacing=0.3)
    add_header(axes[2], c.runs, None, c.lumi, fontsize=TIME_HEADER_FS)
    fig.subplots_adjust(left=0.05, right=0.74, bottom=0.12, top=0.93)
    c.save(fig, f"fakes/F9_cone_jet_ratio_raw_radii_{sel}.png", adjust=False)


# Timing cut: all vs in time
# ---------------------------------------------------------------------------------------------------------------------

TCUT_STYLE = {"all": dict(color="0.25", fmt="o", mfc="white", mew=2, label="All cones and jets (no timing cut)"),
              "tw": dict(fmt="s", label="In-time cones and jets")}
TCUT_YLIM = {False: (0.7, 1.3), True: (0.01, 1.2)}            # lower panels (in time / all; no 0 label at the x labels)
TCUT_STEM = {False: "F6_timing_ratio", True: "F7_timing_mirror_ratio"}


def timing_ratio(fk, r, lo, hi, kind, mirror):
    """The cone/jet ratio of all and of the in-time cones and jets in the ratio bins (RATIO_BINS) of kind, and their
    quotient q = in time / all = (cones kept / cones) / (jets kept / jets). The in-time cones and jets are subsets of all:
    binomial errors on the kept fractions, added in quadrature for q. ok_<sel>: the ratio drawn (as in draw_ratio: >=
    MIN_CONES cones, mirrored cones <= 1); ok: q drawn (>= MIN_CONES in-time cones; no <= 1 condition)."""
    start, stop = (fk.complete[r], RAW_MAX) if kind == "raw" else (fk.calib_start[r], CALIB_MAX)
    edges = ratio_edges(kind, start, stop)
    d = {"edges": edges}
    for sel in SELS:
        e, cn, j = fk.counts_sel(r, lo, hi, kind, mirror, sel)
        cn, j = rebin(e, cn, edges), rebin(e, j, edges)
        d[f"cones_{sel}"], d[f"jets_{sel}"] = cn, j
        d[f"ratio_{sel}"], d[f"ratio_err_{sel}"] = ratio(r, cn, cn, j, j)
    fc, fj = div(d["cones_tw"], d["cones_all"]), div(d["jets_tw"], d["jets_all"])
    rel2 = div(1 - fc, fc * d["cones_all"]) + div(1 - fj, fj * d["jets_all"])        # binomial var / f^2
    d["cone_kept"], d["jet_kept"] = fc, fj
    d["q"] = div(fc, fj)
    d["q_err"] = d["q"] * np.sqrt(rel2)
    for sel in SELS:
        d[f"ok_{sel}"] = (d[f"cones_{sel}"] >= MIN_CONES) & np.isfinite(d[f"ratio_{sel}"])
        if mirror:
            d[f"ok_{sel}"] &= d[f"ratio_{sel}"] <= 1
    d["ok"] = (d["cones_tw"] >= MIN_CONES) & np.isfinite(d["q"])
    return d


def plot_ratio_timing(c, r, kind, mirror=False):
    """F6 (cones) / F7 (mirrored cones): the cone/jet ratio of F0 / F1 (F3 / F4) with all cones and jets (no timing cut)
    and with the in-time ones overlaid, per 20% class (top; offset by -0.15 / +0.15 GeV), and in time / all (bottom)."""
    fk = c.fk
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(2, 3, figsize=(30, 14), sharex=True, sharey="row",
                             gridspec_kw={"wspace": 0.05, "hspace": 0.05, "height_ratios": (2, 1)})
    col = MIRROR_COLOR if mirror else CONE_COLOR
    pts = []
    for (lo, hi), ax, axq in zip(CENT20, axes[0], axes[1]):
        d = timing_ratio(fk, r, lo, hi, kind, mirror)
        edges = d["edges"]
        x, hw = 0.5 * (edges[1:] + edges[:-1]), 0.5 * np.diff(edges)
        for k, sel in enumerate(SELS):
            sty = {"color": col, **TCUT_STYLE[sel]}
            ok = d[f"ok_{sel}"]
            v, ve = d[f"ratio_{sel}"], d[f"ratio_err_{sel}"]
            ax.errorbar(x[ok] + (k - 0.5) * 0.3, v[ok], xerr=np.where(hw[ok] > 0.5, hw[ok], 0), yerr=ve[ok],
                        markersize=9, elinewidth=1.6, capsize=0, **sty)
            pts.append((edges[1:][ok], v[ok]))
        ok = d["ok"]
        axq.errorbar(x[ok], d["q"][ok], xerr=np.where(hw[ok] > 0.5, hw[ok], 0), yerr=d["q_err"][ok], fmt="s",
                     color=col, markersize=8, elinewidth=1.6, capsize=0)
        axq.axhline(1, color="0.4", linestyle="--", linewidth=1.5)
        ax.text(0.96, 0.05 if mirror else 0.95, f"{lo}-{hi}%", transform=ax.transAxes, ha="right",
                va="bottom" if mirror else "top", fontsize=26, fontweight="bold")
        axq.set_xlabel(RAW_PT if kind == "raw" else f"Jet {CALIB_PT}", fontsize=24)
        for a in (ax, axq):
            a.tick_params(labelsize=22)
    start = fk.complete[r] if kind == "raw" else fk.calib_start[r]
    ratio_axes(axes[0, 0], mirror, pts, start)
    x0, x1 = axes[0, 0].get_xlim()
    if x0 % 5 == 0:                                            # both ends on a tick: the labels of adjacent panels touch
        axes[0, 0].set_xlim(x0, x1 - 1e-3)
    axes[1, 0].set_ylim(*TCUT_YLIM[mirror])
    axes[0, 0].set_ylabel(RATIO_LAB[mirror], fontsize=24)
    axes[1, 0].set_ylabel("In time / all", fontsize=24)
    info(axes[0, 2], [f"Timing cut: {RATIO_TITLE[mirror][0].lower()}{RATIO_TITLE[mirror][1:]}", *cone_lines(r)[1:],
                      *STATUS_LINES, *(CALIB_LINES[1:] if kind == "calib" else []), *bins_lines(kind),
                      *(MIRROR_LINES if mirror else []), *ERR_LINES, "Lower: in time / all =",
                      "(cones kept / cones) / (jets kept / jets),", "binomial errors"], x=1.04, y=1.0, fs=21)
    axes[1, 2].legend(*axes[0, 2].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(1.03, -0.02),
                      fontsize=21, frameon=False, handletextpad=0.3, labelspacing=0.3)
    add_header(axes[0, 2], c.runs, RADII[r]["r"], c.lumi, fontsize=TIME_HEADER_FS)
    fig.subplots_adjust(left=0.05, right=0.74, bottom=0.08, top=0.95)
    c.save(fig, f"fakes/{TCUT_STEM[mirror]}_{kind}_{r}.png", adjust=False)


def plot_ratio_radii_timing(c):
    """F8: F2 with all cones and jets (open) and the in-time ones (filled), R = 0.2 and 0.3, per 20% class (top; the
    four sets offset by -0.3 / -0.1 / +0.1 / +0.3 GeV); in time / all per radius (bottom, offset -0.15 / +0.15 GeV),
    binomial errors (timing_ratio)."""
    fk = c.fk
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(2, 3, figsize=(30, 14), sharex=True, sharey="row",
                             gridspec_kw={"wspace": 0.05, "hspace": 0.1, "height_ratios": (2, 1)})
    start = min(fk.calib_start.values())
    pts = []
    for (lo, hi), ax, axq in zip(CENT20, axes[0], axes[1]):
        for k, r in enumerate(RADII):
            d = timing_ratio(fk, r, lo, hi, "calib", False)
            edges = d["edges"]
            x, hw = 0.5 * (edges[1:] + edges[:-1]), 0.5 * np.diff(edges)
            rlab = rf"$R = {RADII[r]['r']:g}$"
            for m, sel in enumerate(SELS):
                ok = d[f"ok_{sel}"]
                v, ve = d[f"ratio_{sel}"], d[f"ratio_err_{sel}"]
                ax.errorbar(x[ok] + (2 * k + m - 1.5) * 0.2, v[ok], xerr=np.where(hw[ok] > 0.5, hw[ok], 0), yerr=ve[ok],
                            fmt=R_MARKER[r], color=R_COLOR[r], mfc="white" if sel == "all" else R_COLOR[r], mew=2,
                            markersize=8, elinewidth=1.6, capsize=0,
                            label=f"{rlab}, {'all (no timing cut)' if sel == 'all' else 'in time'}")
                pts.append((edges[1:][ok], v[ok]))
            ok = d["ok"]
            axq.errorbar(x[ok] + (k - 0.5) * 0.3, d["q"][ok], xerr=np.where(hw[ok] > 0.5, hw[ok], 0),
                         yerr=d["q_err"][ok], fmt=R_MARKER[r], color=R_COLOR[r], markersize=8, elinewidth=1.6, capsize=0)
        axq.axhline(1, color="0.4", linestyle="--", linewidth=1.5)
        ax.text(0.96, 0.95, f"{lo}-{hi}%", transform=ax.transAxes, ha="right", va="top", fontsize=26, fontweight="bold")
        axq.set_xlabel(f"Jet {CALIB_PT}", fontsize=24)
        for a in (ax, axq):
            a.tick_params(labelsize=22)
        axq.tick_params(axis="x", pad=12)                     # the x labels clear of the lowest ratio label
    ratio_axes(axes[0, 0], False, pts, start)
    x0, x1 = axes[0, 0].get_xlim()
    if x0 % 5 == 0:                                            # both ends on a tick: the labels of adjacent panels touch
        axes[0, 0].set_xlim(x0, x1 - 1e-3)
    axes[1, 0].set_ylim(*TCUT_YLIM[False])
    axes[0, 0].set_ylabel(RATIO_LAB[False], fontsize=24)
    axes[1, 0].set_ylabel("In time / all", fontsize=24)
    info(axes[0, 2], [f"Timing cut: {RATIO_TITLE[False][0].lower()}{RATIO_TITLE[False][1:]}", "Random cones and anti-kt jets",
                      *STATUS_LINES, *CALIB_LINES[1:], *bins_lines("calib"),
                      r"$N_{\mathrm{ind}} = 2\pi \cdot 2\eta_{\mathrm{max}}\,/\,\pi R^{2}$", *ERR_LINES,
                      "Lower: in time / all =", "(cones kept / cones) / (jets kept / jets),", "binomial errors"],
         x=1.04, y=1.0, fs=21)
    axes[1, 2].legend(*axes[0, 2].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(1.03, -0.02),
                      fontsize=21, frameon=False, handletextpad=0.3, labelspacing=0.3)
    add_header(axes[0, 2], c.runs, None, c.lumi, fontsize=TIME_HEADER_FS)
    fig.subplots_adjust(left=0.05, right=0.74, bottom=0.08, top=0.95)
    c.save(fig, "fakes/F8_timing_ratio_calib_radii.png", adjust=False)


def write_timing_csv(c):
    """csv/cone_jet_ratio_timing.csv: the F6 / F7 numbers per radius, pT type, cone type, 20% class and ratio bin."""
    fk, out = c.fk, c.out / "csv"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in RADII:
        for kind in ("raw", "calib"):
            for mirror in (False, True):
                for lo, hi in CENT20:
                    d = timing_ratio(fk, r, lo, hi, kind, mirror)
                    for b in range(len(d["edges"]) - 1):
                        rows.append({"radius": r, "pt_type": kind, "cones": "mirror" if mirror else "cone",
                                     "cent_lo": lo, "cent_hi": hi, "pt_lo": d["edges"][b], "pt_hi": d["edges"][b + 1],
                                     **{k: d[k][b] for k in ("cones_all", "jets_all", "ratio_all", "ratio_err_all",
                                                             "cones_tw", "jets_tw", "ratio_tw", "ratio_err_tw",
                                                             "cone_kept", "jet_kept", "q", "q_err")},
                                     "drawn_all": int(d["ok_all"][b]), "drawn_tw": int(d["ok_tw"][b]),
                                     "drawn_q": int(d["ok"][b])})
    path = out / "cone_jet_ratio_timing.csv"
    with path.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"Saved: {path}")


# Runs
# ---------------------------------------------------------------------------------------------------------------------

R1_STYLE = {("r02", 0): "#e41a1c", ("r02", 1): "#ff7f00", ("r03", 0): "#377eb8", ("r03", 1): "#4daf4a"}   # (radius, 20% class)


def plot_r1(c):
    """Mean and RMS of the subtracted cone pT per run, 0-20% and 20-40%, both radii; text and legend right of the axes."""
    pr = c.inputs["per_run"]
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(2, 1, figsize=(20, 11), sharex=True, gridspec_kw={"hspace": 0.06})
    x = np.arange(len(c.runs))
    vals = ([], [])
    for r in RADII:
        mom = pr[f"mom_{r}"]                                                          # (runs, 3 classes, 3)
        for ic in (0, 1):
            n, s1, s2 = mom[:, ic, 0], mom[:, ic, 1], mom[:, ic, 2]
            mean = div(s1, n)
            rms = np.sqrt(np.maximum(div(s2, n) - mean ** 2, 0))
            lab = rf"$R = {RADII[r]['r']:g}$, {CENT20[ic][0]}-{CENT20[ic][1]}%"
            kw = dict(color=R1_STYLE[(r, ic)], markersize=3.5, linestyle="none")
            axes[0].plot(x, mean, R_MARKER[r], **kw, label=lab)
            axes[1].plot(x, rms, R_MARKER[r], **kw)
            vals[0].append(mean)
            vals[1].append(rms)
    for ax, v in zip(axes, vals):
        v = np.concatenate(v)
        v = v[np.isfinite(v)]
        pad = 0.05 * (v.max() - v.min())
        ax.set_ylim(v.min() - pad, v.max() + pad)
    axes[0].axhline(0, color="gray", linestyle=":")
    axes[0].set_xlim(-0.5, len(x) - 0.5)
    axes[0].set_ylabel("Mean subtracted cone $p_{T}$ [GeV]")
    axes[1].set_ylabel("RMS [GeV]")
    axes[1].set_xlabel("Run index (run order)")
    info(axes[0], ["Random cones per run", ALL_CONES_LINE, "Iterative UE subtraction", "with flow modulation", EVENT_LINES[0],
                   r"Calibrated sEPD $Q$, no flow failure",
                   r"$|v_{2}^{\mathrm{calo}}| < 0.48$"], x=1.02, y=1.0, fs=18)
    axes[1].legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=18,
                   frameon=False, markerscale=3, handletextpad=0.3)
    c.header(axes[0])
    fig.subplots_adjust(left=0.07, right=0.74, bottom=0.08, top=0.95)
    c.save(fig, "runs/R1_runs.png", adjust=False)


# Cones vs the event plane (tasks/jet-v2-bias.md, Step 1)
# ---------------------------------------------------------------------------------------------------------------------

def res_k1(chi):
    """Event-plane resolution <cos 2(Psi_2 - Psi_RP)> vs chi (Ollitrault, k = 1)."""
    x = chi ** 2 / 2
    return np.sqrt(np.pi) / 2 * chi * (i0e(x) + i1e(x))


def chi_of(res):
    return brentq(lambda c: res_k1(c) - res, 0.0, 20.0) if 0 < res < res_k1(20.0) else np.nan


def lsq(y, err, X):
    """Weighted least squares y = X p over the finite points with err > 0: (p, cov, chi2, ndf)."""
    ok = np.isfinite(y) & np.isfinite(err) & (err > 0)
    npar = X.shape[1]
    if ok.sum() <= npar:
        return np.full(npar, np.nan), np.full((npar, npar), np.nan), np.nan, 0
    Xo, w = X[ok], 1 / err[ok] ** 2
    cov = np.linalg.inv(Xo.T @ (w[:, None] * Xo))
    p = cov @ Xo.T @ (w * y[ok])
    return p, cov, float((w * (y[ok] - Xo @ p) ** 2).sum()), int(ok.sum() - npar)


def ratio_err(p, cov):
    """B / A and its error for p = (A, B)."""
    v = p[1] / p[0]
    J = np.array([-p[1] / p[0] ** 2, 1 / p[0]])
    return v, float(np.sqrt(J @ cov @ J))


class EPMod:
    """The cone pT vs Delta phi = |phi_cone - Psi_2|: the modulation a of the mean (per 1% bin and plane), the
    event-plane resolution, the v2 of the cone yields per raw bin, and the predicted bias of the jet v2 (JET_SEL jets)."""

    def __init__(self, inputs, fk):
        self.t, self.fk = inputs["tot"], fk
        lay = inputs["layout"]
        e = lay["dphi_edges"]
        self.dphi_edges = e
        self.c2 = (np.sin(2 * e[1:]) - np.sin(2 * e[:-1])) / (2 * np.diff(e))      # bin average of cos 2 Delta phi
        self.X = np.stack([np.ones_like(self.c2), 2 * self.c2], 1)
        if not np.allclose(lay["dphi_pt_edges"], fk.edges):
            sys.exit("h2ConeSubPtDphi and h2ConeSubPtCent have different pT axes")
        if "res_cos" not in self.t:
            sys.exit("No pCos2DeltaPsi2_Cent found in the event QA list (--ep-qa-list): no resolution")
        self.res_edges = lay["res_edges"]
        sy, sy2, n = self.t["res_cos"]
        self.cos5 = div(sy, n)
        self.cos5_err = np.sqrt(np.maximum(div(sy2, n) - self.cos5 ** 2, 0) / np.where(n > 0, n, np.nan))
        k5 = np.searchsorted(self.res_edges, np.arange(N_CENT), side="right") - 1    # 1% bin (integer cent) -> 5% bin
        self.cos = self.cos5[k5]
        self.r_sub = np.sqrt(np.where(self.cos > 0, self.cos, np.nan))
        self.r_ns = np.array([res_k1(np.sqrt(2) * chi_of(r)) for r in self.r_sub])
        self.res = {"NS": self.r_ns, "S": self.r_sub, "N": self.r_sub}
        self.mod = {(k, r, pl): np.array([self.fit(self.t[f"p{k}_{r}_{pl}"][:, b]) for b in range(N_CENT)])
                    for k in ("sub", "unsub") for r in RADII for pl in PLANES}         # (60, [c, a, a_err, chi2/ndf])

    # modulation of the mean
    @staticmethod
    def profile(s):
        """Mean and its error per Delta phi bin from (Sum y, Sum y^2, n)."""
        sy, sy2, n = s
        m = div(sy, n)
        return m, np.sqrt(np.maximum(div(sy2, n) - m ** 2, 0) / np.where(n > 0, n, np.nan))

    def fit(self, s):
        """<pT> = c + 2 a cos 2 Delta phi over the Delta phi bins: (c, a, a_err, chi2 / ndf)."""
        m, me = self.profile(s)
        p, cov, chi2, ndf = lsq(m, me, self.X)
        return p[0], p[1], np.sqrt(cov[1, 1]), chi2 / ndf if ndf else np.nan

    def fit_class(self, kind, r, pl, lo, hi):
        """Fit of the class's summed profile, in the measured plane (no resolution correction)."""
        return self.fit(self.t[f"p{kind}_{r}_{pl}"][:, lo:hi].sum(1))

    def fit_a4(self, kind, r, pl, lo, hi):
        """<pT> = c + 2 a cos 2 Delta phi + 2 a4 cos 4 Delta phi for the class (measured plane): (a4, a4_err)."""
        e = self.dphi_edges
        c4 = (np.sin(4 * e[1:]) - np.sin(4 * e[:-1])) / (4 * np.diff(e))
        m, me = self.profile(self.t[f"p{kind}_{r}_{pl}"][:, lo:hi].sum(1))
        p, cov, _, _ = lsq(m, me, np.column_stack([self.X, 2 * c4]))
        return p[2], np.sqrt(cov[2, 2])

    def cones(self, kind, r, pl):
        """Cones with a Psi_2 per 1% bin."""
        return self.t[f"p{kind}_{r}_{pl}"][2].sum(-1)

    def jet_weights(self, r):
        """Jets (JET_SEL) above the raw completeness edge per 1% bin (the weights of a in the jet bias)."""
        return self.fk.t[f"jet_{JET_SEL}_{r}"][:, self.fk.centers >= self.fk.complete[r]].sum(1)

    def a_true(self, kind, r, pl, lo, hi, w=None, res=None):
        """a / R per 1% bin, averaged over [lo, hi) with weights w (default: the cones): (a_true, error)."""
        R = self.res[pl] if res is None else res
        a, ae = self.mod[(kind, r, pl)][lo:hi, 1] / R[lo:hi], self.mod[(kind, r, pl)][lo:hi, 2] / R[lo:hi]
        w = (self.cones(kind, r, pl) if w is None else w)[lo:hi]
        ok = np.isfinite(a) & (w > 0)
        W = w[ok].sum()
        return (w[ok] * a[ok]).sum() / W, np.sqrt((w[ok] ** 2 * ae[ok] ** 2).sum()) / W

    def r_class(self, lo, hi, r="r02", pl="NS"):
        """Cone-weighted mean resolution of a class."""
        w = self.cones("sub", r, pl)[lo:hi]
        R = self.res[pl][lo:hi]
        ok = np.isfinite(R)
        return (w[ok] * R[ok]).sum() / w[ok].sum()

    def res_cones(self, r):
        """Resolution from the unsubtracted cones per 1% bin (same a_true in the three planes, no chi extrapolation):
        a_RP = sqrt(a_S a_N / <cos 2(Psi_S - Psi_N)>), R_pl = a_pl / a_RP."""
        a = {pl: self.mod[("unsub", r, pl)][:, 1] for pl in PLANES}
        with np.errstate(invalid="ignore"):
            a_rp = np.sqrt(a["S"] * a["N"] / self.cos)
        return {pl: div(a[pl], a_rp) for pl in PLANES}

    # yields per raw bin
    def tail(self, r, lo, hi):
        """Per 1 GeV raw bin: v2 in the measured NS plane (value, error) of the cone yield (positive side) and of the
        mirrored negative side, the mirrored counts m and s = dln m / dx; the summed (dphi, pT) hist H."""
        fk = self.fk
        H = self.t[f"h2dphi{SEL_SUFFIX[CONE_SEL]}_{r}"][lo // 10:hi // 10].sum(0)        # (dphi, pT with flow), CONE_SEL
        e = fk.raw_1gev(H[0])[0]
        pos = np.stack([fk.raw_1gev(row)[1] for row in H])
        mir = np.stack([fk.raw_1gev(fk.mirror(row))[1] for row in H])
        x = 0.5 * (e[1:] + e[:-1])

        def v2(cnt):
            out = np.full((cnt.shape[1], 2), np.nan)
            for k in np.flatnonzero(cnt.sum(0) >= TAIL_MIN):
                N = cnt[:, k]
                p, cov, _, _ = lsq(N, np.sqrt(np.maximum(N, 1)), self.X)
                out[k] = ratio_err(p, cov)
            return out

        m = mir.sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.gradient(np.log(np.where(m > 0, m, np.nan)), x)
        return {"x": x, "edges": e, "pos": v2(pos), "mir": v2(mir), "m": m, "s": s, "H": H}

    def width_mod(self, r, lo, hi):
        """RMS of the subtracted cone pT per Delta phi bin and its relative modulation b / RMS_0 (measured plane):
        RMS = RMS_0 (1 + 2 b cos 2 Delta phi)."""
        H = self.t[f"h2dphi_{r}"][lo // 10:hi // 10].sum(0)[:, 1:-1]
        x = self.fk.centers[1:-1]
        n = H.sum(1)
        mean = (H * x).sum(1) / n
        rms = np.sqrt((H * (x - mean[:, None]) ** 2).sum(1) / n)
        p, cov, _, _ = lsq(rms, rms / np.sqrt(2 * n), self.X)
        return rms, ratio_err(p, cov)

    def var_mod(self, r, lo, hi, left=False):
        """Variance of the subtracted cone pT, V = V0 (1 + 2 beta cos 2 Delta phi): (V0, beta_true, error), beta
        corrected for the resolution. left: the UE part only, 2 x the variance of the side below the median (the
        right side holds the real jets)."""
        H = self.t[f"h2dphi_{r}"][lo // 10:hi // 10].sum(0)[:, 1:-1]
        x = self.fk.centers[1:-1]
        tot = H.sum(0)
        med = x[np.searchsorted(np.cumsum(tot), 0.5 * tot.sum())]
        n = H.sum(1)
        if left:
            V = 2 * (H[:, x < med] * (x[x < med] - med) ** 2).sum(1) / n
        else:
            mean = (H * x).sum(1) / n
            V = (H * (x - mean[:, None]) ** 2).sum(1) / n
        p, cov, _, _ = lsq(V, V * np.sqrt(2 / n), self.X)
        beta, be = ratio_err(p, cov)
        R = self.r_class(lo, hi, r)
        return p[0], beta / R, be / R

    # bias prediction
    def slope_n(self, r, lo, hi):
        """Local shape of the raw jet spectrum (JET_SEL) N(x) (1 GeV bins), from a quadratic in x fitted to ln N over 7
        bins, all inside the complete range with >= 20 jets each: n(x) = -x dln N / dx, and N''/N = (ln N)'' +
        ((ln N)')^2 (the second derivative that a change of the smearing variance acts on)."""
        e, N = self.fk.raw_1gev(self.fk.jets(r, JET_SEL, lo, hi))
        x = 0.5 * (e[1:] + e[:-1])
        n, q = np.full(len(x), np.nan), np.full(len(x), np.nan)
        for k in range(3, len(x) - 3):
            sl = slice(k - 3, k + 4)
            if e[k - 3] < self.fk.complete[r] or (N[sl] < 20).any():
                continue
            u = x[sl] - x[k]
            p, _, _, _ = lsq(np.log(N[sl]), 1 / np.sqrt(N[sl]), np.stack([np.ones(7), u, u ** 2], 1))
            n[k] = -x[k] * p[1]
            q[k] = 2 * p[2] + p[1] ** 2
        return x, n, q

    def n_over_x(self, r, ic, w_lo, w_hi):
        """<n(x) / x> and <N''/N> over the raw pT x of the jets in a calibrated window (all jets of the 20% class,
        P(raw | calib) of the map); both held constant outside the range where they are measured. Also: the share of
        the window's jets below the raw completeness edge, the mean raw pT, and n at it."""
        lo, hi = CENT20[ic]
        x, n, q = self.slope_n(r, lo, hi)
        ok = np.isfinite(n)
        m = self.t[f"map_{r}"][ic]
        ce = self.fk.calib_edges
        W = m[1 + np.searchsorted(ce, w_lo):1 + np.searchsorted(ce, w_hi)].sum(0)[1:-1]
        xr = 0.5 * (self.fk.raw_map_edges[1:] + self.fk.raw_map_edges[:-1])
        W = np.where(xr > 1, W, 0)
        nr = np.interp(xr, x[ok], n[ok])
        qr = np.interp(xr, x[ok], q[ok])
        mean_raw = (W * xr).sum() / W.sum()
        return ((W * nr / np.where(xr > 1, xr, 1)).sum() / W.sum(), (W * qr).sum() / W.sum(),
                W[xr < self.fk.complete[r]].sum() / W.sum(), mean_raw, float(np.interp(mean_raw, x[ok], n[ok])))

    def fake_calib(self, r, ic, a_sub):
        """Per calibrated 1 GeV bin: v2 of the fakes (true plane) = mirrored-cone v2 / R - 2 a_sub s(x), averaged over
        the mirrored cones mapped from the raw bins with a v2; (v2 x mapped cones, mapped cones with a v2, all mapped
        mirrored cones)."""
        lo, hi = CENT20[ic]
        fk = self.fk
        tl = self.tail(r, lo, hi)
        vf = tl["mir"][:, 0] / self.r_class(lo, hi, r) - 2 * a_sub * tl["s"]
        mfine = fk.mirror(tl["H"].sum(0))
        k = (np.arange(len(mfine)) - 1) // 4                                               # fine bin (with flow) -> 1 GeV bin
        inside = (k >= 0) & (k < len(vf))
        vfine = np.where(inside, vf[np.clip(k, 0, len(vf) - 1)], np.nan)
        use = np.isfinite(vfine)
        T = fk.transfer(r)[:, fk.map_index()]
        return T @ np.where(use, mfine * vfine, 0), T @ np.where(use, mfine, 0), T @ mfine

    def predict(self, r, ic, v2meas):
        """Rows per calibrated window of the 20% class: the bias terms and the measured v2 of the JET_SEL jets (flow, no flow)."""
        lo, hi = CENT20[ic]
        wj = self.jet_weights(r)
        a_sub, a_sub_e = self.a_true("sub", r, "NS", lo, hi, w=wj)
        a_uns, a_uns_e = self.a_true("unsub", r, "NS", lo, hi, w=wj)
        num, den, den_all = self.fake_calib(r, ic, a_sub)
        e, cn, cv, j, jv = self.fk.ratio_calib_map(r, lo, hi, True)
        V0, beta, beta_e = self.var_mod(r, lo, hi)
        V0l, betal, betal_e = self.var_mod(r, lo, hi, left=True)
        rows = []
        for w_lo, w_hi in V2_WINDOWS:
            sel = (e[:-1] >= w_lo) & (e[1:] <= w_hi)
            nx, npp, below, mean_raw, n_mean = self.n_over_x(r, ic, w_lo, w_hi)
            f = Fakes.n_ind(r) * cn[sel].sum() / j[sel].sum()
            v_fake = num[sel].sum() / den[sel].sum() if den[sel].sum() > 0 else np.nan
            mapped = den[sel].sum() / den_all[sel].sum() if den_all[sel].sum() > 0 else np.nan   # no mirrored cones: NaN
            v_shift = a_sub * nx
            v_width = 0.5 * beta * V0 * npp
            it = v2meas.get(("iter", r, lo, w_lo), (np.nan, np.nan))
            nf = v2meas.get(("iternf", r, lo, w_lo), (np.nan, np.nan))
            rows.append({"radius": r, "cent_lo": lo, "cent_hi": hi, "pt_lo": w_lo, "pt_hi": w_hi,
                         "a_sub_true": a_sub, "a_sub_true_err": a_sub_e, "a_unsub_true": a_uns, "a_unsub_true_err": a_uns_e,
                         "var0": V0, "beta_true": beta, "beta_true_err": beta_e, "var0_left": V0l, "beta_true_left": betal,
                         "mean_raw_pt": mean_raw, "n_at_mean_raw": n_mean, "n_over_x": nx, "npp_over_n": npp,
                         "share_below_complete": below,
                         "f_mirror": f, "v2_fake_mirror": v_fake, "fake_mapped_with_v2": mapped,
                         "term_shift": v_shift, "term_width": v_width, "term_width_left": 0.5 * betal * V0l * npp,
                         "v2_pred": v_shift + v_width, "v2_iter": it[0], "v2_iter_err": it[1],
                         "v2_noflow": nf[0], "v2_noflow_err": nf[1], "v2_noflow_pred_shift": a_uns * nx,
                         "gap_meas": it[0] - nf[0], "gap_meas_err": np.hypot(it[1], nf[1]), "gap_pred": -(a_uns - a_sub) * nx})
        return rows


def read_v2(path):
    """Jet v2 of the JET_SEL jets (flattened Q, opposite side, global reference flow, 20% classes) of plot_jet_v2.py's v2.csv:
    {(jet, radius, cent_lo, pt_lo): (v2, err)}."""
    out = {}
    if path is None or not path.exists():
        print(f"Warning: no jet v2 CSV ({path}): E5 / E6 without the measured v2")
        return out
    with path.open() as fh:
        for row in csv.DictReader(fh):
            if (row["jets"], row["level"], row["pairing"], row["with_ffail"], row["with_v2cut"], row["ref_norm"],
                    row["class_width"]) == (JET_SEL, "flat", "opp", "0", "0", "global", "20"):
                out[(row["jet"], row["radius"], int(row["cent_lo"]), int(float(row["pt_lo"])))] = \
                    (float(row["v2"]), float(row["v2_err"]))
    return out


EP_LINES = [r"$\Delta\phi = |\phi_{\mathrm{cone}} - \Psi_{2}|$, folded into $[0, \pi/2]$"]
RES_LINE = r"Corrected for the $\Psi_{2}$ resolution"
CENT5 = tuple((c, c + 5) for c in range(0, N_CENT, 5))
PLANE_STYLE = {"NS": dict(mfc=None), "S": dict(mfc="none"), "N": dict(mfc="white", alpha=0.6)}


def plot_e1(c, ep, r):
    """<cone pT> - c vs Delta phi (sEPD NS plane, measured plane) per 20% class, without and with the subtraction."""
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(1, 2, figsize=(26, 9.5), gridspec_kw={"wspace": 0.22})
    x = 0.5 * (ep.dphi_edges[1:] + ep.dphi_edges[:-1])
    xf = np.linspace(0, np.pi / 2, 200)
    for ax, kind, title in ((axes[0], "unsub", "No UE subtraction"), (axes[1], "sub", "After the UE subtraction")):
        ys = []
        for i, (lo, hi) in enumerate(CENT20):
            s = ep.t[f"p{kind}_{r}_NS"][:, lo:hi].sum(1)
            m, me = ep.profile(s)
            c0, a, ae, chi = ep.fit(s)
            ax.errorbar(x + (i - 1) * 0.01, m - c0, yerr=me, fmt="o", color=COL20[i], markersize=8, elinewidth=1.6,
                        label=rf"{lo}-{hi}%: $a$ = {1000 * a:.2f} $\pm$ {1000 * ae:.2f} MeV")
            ax.plot(xf, 2 * a * np.cos(2 * xf), color=COL20[i], linewidth=1.8)
            ys.append(np.r_[m - c0 + me, m - c0 - me, 2 * a, -2 * a])
        ax.axhline(0, color="gray", linestyle=":")
        y = np.concatenate(ys)
        pad = 0.08 * (y.max() - y.min())
        ax.set_ylim(y.min() - pad, y.max() + 0.75 * (y.max() - y.min()))
        ax.set_xlim(0, np.pi / 2)
        ax.set_xlabel(r"$\Delta\phi = |\phi_{\mathrm{cone}} - \Psi_{2}|$ [rad]", fontsize=24)
        ax.set_ylabel(r"$\langle p_{T}^{\mathrm{cone}} \rangle - c$ [GeV]", fontsize=24)
        ax.tick_params(labelsize=20)
        ax.text(0.97, 0.95, title, transform=ax.transAxes, ha="right", va="top", fontsize=24, fontweight="bold")
        ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.88), fontsize=19, frameon=False)
    info(axes[0], [f"Random cones, R = {RADII[r]['r']:g}", ALL_CONES_LINE, rf"$|\eta_{{\mathrm{{cone}}}}| < {RADII[r]['eta_max']:g}$",
                   r"$\Psi_{2}$ of the sEPD North+South", "(measured plane, no resolution correction)",
                   r"Fit: $\langle p_{T} \rangle = c + 2a\cos 2\Delta\phi$"], fs=19)
    c.header(axes[1], r)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.12, top=0.93)
    c.save(fig, f"event_plane/E1_cone_vs_psi_{r}.png", adjust=False)


def plot_e2(c, ep):
    """a_true vs centrality (5% bins from the 1% fits): unsubtracted, subtracted, and their ratio; both radii, three planes."""
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(1, 3, figsize=(32, 9.5), gridspec_kw={"wspace": 0.25})
    xc = np.array([lo + 2.5 for lo, _ in CENT5])
    mk = {"NS": "o", "S": "^", "N": "v"}
    for r in RADII:
        for ip, pl in enumerate(PLANES):
            off = (ip - 1) * 0.5 + (0.25 if r == "r03" else -0.25)
            vals_ = {}
            for kind in ("unsub", "sub"):
                vals_[kind] = np.array([ep.a_true(kind, r, pl, lo, hi) for lo, hi in CENT5])
            lab = rf"$R = {RADII[r]['r']:g}$, {PLANE_LABEL[pl]}"
            kw = dict(fmt=mk[pl], color=R_COLOR[r], markersize=8 if pl == "NS" else 7, elinewidth=1.4,
                      mfc=R_COLOR[r] if pl == "NS" else "none")
            for ax, kind in zip(axes[:2], ("unsub", "sub")):
                ax.errorbar(xc + off, vals_[kind][:, 0], yerr=vals_[kind][:, 1], label=lab, **kw)
            q = vals_["sub"][:, 0] / vals_["unsub"][:, 0]
            qe = np.abs(q) * np.hypot(vals_["sub"][:, 1] / vals_["sub"][:, 0], vals_["unsub"][:, 1] / vals_["unsub"][:, 0])
            axes[2].errorbar(xc + off, 100 * q, yerr=100 * qe, label=lab, **kw)
    for ax in axes:
        ax.axhline(0, color="gray", linestyle=":")
        ax.set_xlim(0, N_CENT)
        ax.set_xlabel("Centrality [%]", fontsize=24)
        ax.tick_params(labelsize=20)
    axes[0].set_ylabel(r"$a_{\mathrm{true}}$, no UE subtraction [GeV]", fontsize=24)
    axes[1].set_ylabel(r"$a_{\mathrm{true}}$, after the UE subtraction [GeV]", fontsize=24)
    axes[2].set_ylabel(r"Left after the subtraction: $a_{\mathrm{sub}} / a_{\mathrm{unsub}}$ [%]", fontsize=24)
    for ax in axes:
        lo_, hi_ = ax.get_ylim()
        ax.set_ylim(min(lo_, 0), hi_ + 0.55 * (hi_ - min(lo_, 0)))
    info(axes[0], ["UE modulation in random cones", ALL_CONES_LINE, r"$\langle p_{T}^{\mathrm{cone}} \rangle = c + 2a\cos 2(\phi - \Psi_{2})$",
                   RES_LINE, r"($R$ from $\langle\cos 2(\Psi_{S} - \Psi_{N})\rangle$, $\chi$ method)",
                   "5% bins (cone-weighted 1% fits)"], fs=19)
    axes[1].legend(loc="upper right", fontsize=17, frameon=False, ncol=2, columnspacing=0.8, handletextpad=0.2)
    c.header(axes[2])
    fig.subplots_adjust(left=0.05, right=0.99, bottom=0.12, top=0.93)
    c.save(fig, "event_plane/E2_modulation.png", adjust=False)


def plot_e3(c, ep):
    """<cos 2(Psi_S - Psi_N)>, the chi-method resolutions, and the resolutions from the unsubtracted cones."""
    hep.style.use("ATLAS")
    fig, ax = plt.subplots(figsize=(20, 10))
    xc5 = 0.5 * (ep.res_edges[1:] + ep.res_edges[:-1])
    sel5 = xc5 < N_CENT
    ax.errorbar(xc5[sel5], ep.cos5[sel5], yerr=ep.cos5_err[sel5], fmt="s", color="0.3", markersize=9,
                label=r"$\langle\cos 2(\Psi_{S} - \Psi_{N})\rangle$ (event QA)")
    xc = np.array([lo + 2.5 for lo, _ in CENT5])
    rsub = np.array([np.nanmean(ep.r_sub[lo:hi]) for lo, hi in CENT5])
    rns = np.array([np.nanmean(ep.r_ns[lo:hi]) for lo, hi in CENT5])
    ax.plot(xc, rsub, "-", color="#4daf4a", linewidth=2.5, label=r"$R_{S} = R_{N} = \sqrt{\langle\cos\rangle}$")
    ax.plot(xc, rns, "-", color="#984ea3", linewidth=2.5, label=r"$R_{NS}$ ($\chi$ method)")
    for r in RADII:
        rc = ep.res_cones(r)
        w = ep.cones("unsub", r, "NS")
        for pl, col, m in (("NS", "#984ea3", "o"), ("S", "#4daf4a", "^"), ("N", "#4daf4a", "v")):
            v = np.array([np.nansum(w[lo:hi] * rc[pl][lo:hi]) / w[lo:hi].sum() for lo, hi in CENT5])
            ax.plot(xc + (0.4 if r == "r03" else -0.4), v, R_MARKER[r] if pl == "NS" else m, color=col, markersize=9,
                    mfc=col if r == "r02" else "none", linestyle="none",
                    label=rf"$R_{{{pl}}}$ from cones, $R = {RADII[r]['r']:g}$")
    ax.set_xlim(0, N_CENT)
    ax.set_ylim(0, 0.75)
    ax.set_xlabel("Centrality [%]", fontsize=24)
    ax.set_ylabel(r"Resolution $\langle\cos 2(\Psi_{2} - \Psi_{RP})\rangle$", fontsize=24)
    ax.tick_params(labelsize=20)
    info(ax, ["sEPD event-plane resolution", "Lines: from the South-North correlation",
              r"Points: all unsubtracted cones, $a_{\mathrm{pl}} / \sqrt{a_{S} a_{N} / \langle\cos\rangle}$",
              "(same UE modulation in each plane)", "Event QA: all calibrated events per 5%"], x=1.03, y=1.0, fs=20)
    ax.legend(loc="lower left", bbox_to_anchor=(1.02, -0.02), fontsize=19, frameon=False)
    c.header(ax)
    fig.subplots_adjust(left=0.08, right=0.64, bottom=0.11, top=0.94)
    c.save(fig, "event_plane/E3_resolution.png", adjust=False)


def plot_e4(c, ep, r):
    """v2 (true plane) of the cone yield per raw bin, of the mirrored negative side, and the fake estimate."""
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(1, 3, figsize=(30, 10), sharex=True, sharey=True, gridspec_kw={"wspace": 0.05})
    ys = []
    wj = ep.jet_weights(r)
    for (lo, hi), ax in zip(CENT20, axes):
        tl = ep.tail(r, lo, hi)
        R = ep.r_class(lo, hi, r)
        a_sub = ep.a_true("sub", r, "NS", lo, hi, w=wj)[0]
        sel = (tl["x"] >= TAIL_RAW[0]) & (tl["x"] <= TAIL_RAW[1])
        x = tl["x"]
        for key, col, lab, off in (("pos", CONE_COLOR, f"{CONE_LEG[0]} (UE fluctuations + real jets)", -0.15),
                                   ("mir", MIRROR_COLOR, f"{CONE_LEG[1]} (UE only)", 0.15)):
            v, ve = tl[key][:, 0] / R, tl[key][:, 1] / R
            ok = sel & np.isfinite(v)
            ax.errorbar(x[ok] + off, v[ok], yerr=ve[ok], fmt="o", color=col, markersize=8, elinewidth=1.5, label=lab)
            ys.append(np.r_[v[ok] - ve[ok], v[ok] + ve[ok]])
        vf = tl["mir"][:, 0] / R - 2 * a_sub * tl["s"]
        ok = sel & np.isfinite(vf)
        ax.plot(x[ok], vf[ok], "-", color="black", linewidth=2.2,
                label=r"Fakes: mirrored $-\,2 a_{\mathrm{sub}}\, d\ln m / dx$")
        rms, (b, be) = ep.width_mod(r, lo, hi)
        ax.axhline(0, color="gray", linestyle=":")
        ax.text(0.04, 0.95, f"{lo}-{hi}%", transform=ax.transAxes, ha="left", va="top", fontsize=26, fontweight="bold")
        ax.text(0.96, 0.06, rf"RMS modulation $b / \mathrm{{RMS}}_0$ = {b / R:.3f} $\pm$ {be / R:.3f}" + "\n"
                rf"$a_{{\mathrm{{sub}}}}$ = {1000 * a_sub:.0f} MeV, $R_{{NS}}$ = {R:.2f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=19)
        ax.set_xlabel(f"Cone {RAW_PT}", fontsize=22)
        ax.tick_params(labelsize=20)
    y = np.concatenate(ys)
    y = y[np.isfinite(y)]
    lo_, hi_ = np.percentile(y, [1, 99])
    axes[0].set_ylim(min(lo_, -0.05), hi_ + 0.35 * (hi_ - lo_))
    axes[0].set_xlim(*TAIL_RAW)
    axes[0].set_ylabel(r"$v_{2}$ of the cone yield", fontsize=24)
    info(axes[2], [f"Random cones, R = {RADII[r]['r']:g}", rf"$|\eta_{{\mathrm{{cone}}}}| < {RADII[r]['eta_max']:g}$", SUB_LINE,
                   CONE_SEL_LINE, r"Yield vs $\Delta\phi$ to $\Psi_{2}$ (sEPD North+South)", r"per 1 GeV bin: $A(1 + 2v_{2}\cos 2\Delta\phi)$",
                   RES_LINE, "Mirrored: cone $p_{T} \\leq -x$ at $+x$", f"Bins with < {TAIL_MIN} cones not drawn"],
         x=1.04, y=1.0, fs=20)
    axes[2].legend(loc="lower left", bbox_to_anchor=(1.03, -0.02), fontsize=19, frameon=False)
    c.header(axes[2], r)
    fig.subplots_adjust(left=0.05, right=0.74, bottom=0.11, top=0.93)
    c.save(fig, f"event_plane/E4_tail_v2_{r}.png", adjust=False)


def plot_e5(c, rows, r):
    """Measured jet v2 (JET_SEL jets) vs calibrated window with the predicted bias terms, per 20% class."""
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(1, 3, figsize=(30, 10), sharex=True, sharey=True, gridspec_kw={"wspace": 0.05})
    ys = []
    for (lo, hi), ax in zip(CENT20, axes):
        rs = [q for q in rows if q["radius"] == r and q["cent_lo"] == lo]
        x = np.array([0.5 * (q["pt_lo"] + q["pt_hi"]) for q in rs])
        xe = np.array([0.5 * (q["pt_hi"] - q["pt_lo"]) for q in rs])
        g = lambda k: np.array([q[k] for q in rs])
        ax.errorbar(x, g("v2_iter"), xerr=xe, yerr=g("v2_iter_err"), fmt="o", color="black", markersize=10,
                    elinewidth=1.6, label="Measured, all jets")
        for k, col, m, lab, off in (("v2_pred", "#984ea3", "D", "Predicted bias: sum", 0.0),
                                    ("term_shift", CONE_COLOR, "s", r"Mean shift: $a_{\mathrm{sub}} \langle n / p_{T}^{\mathrm{raw}} \rangle$", -0.6),
                                    ("term_width", MIRROR_COLOR, "^", r"Width: $\frac{1}{2} \beta\, \sigma^{2} \langle N'' / N \rangle$", 0.6)):
            ax.plot(x + off, g(k), m, color=col, markersize=10, mfc=col if k == "v2_pred" else "none", mew=2, label=lab)
        ys.append(np.r_[g("v2_iter") - g("v2_iter_err"), g("v2_iter") + g("v2_iter_err"), g("v2_pred")])
        ax.axhline(0, color="gray", linestyle=":")
        ax.text(0.96, 0.95, f"{lo}-{hi}%", transform=ax.transAxes, ha="right", va="top", fontsize=26, fontweight="bold")
        ax.set_xlabel(f"Jet {CALIB_PT}", fontsize=24)
        ax.tick_params(labelsize=20)
    y = np.concatenate(ys)
    y = y[np.isfinite(y)]
    axes[0].set_ylim(min(y.min(), 0) - 0.03, y.max() + 0.06)
    axes[0].set_xlim(V2_WINDOWS[0][0], V2_WINDOWS[-1][1])
    axes[0].set_ylabel(r"Jet $v_{2}$", fontsize=24)
    info(axes[2], [f"Anti-kt jets, R = {RADII[r]['r']:g}", rf"$|\eta| < {RADII[r]['eta_max']:g}$", *STATUS_LINES,
                   rf"Measured: $v_{{2}}\{{\mathrm{{SP}}\}}$, {SEL_LABEL[JET_SEL].lower()}", r"Bias from random cones vs $\Psi_{2}$:",
                   r"$a_{\mathrm{sub}}$: leftover modulation of the mean", r"$\sigma^{2}(1 + 2\beta\cos 2\Delta\phi)$: cone variance",
                   rf"$N(p_{{T}}^{{\mathrm{{raw}}}})$: jet spectrum ({SEL_LABEL[JET_SEL].lower()})", SEL_LINE], x=1.04, y=1.0, fs=20)
    axes[2].legend(loc="lower left", bbox_to_anchor=(1.03, -0.02), fontsize=19, frameon=False)
    c.header(axes[2], r)
    fig.subplots_adjust(left=0.05, right=0.74, bottom=0.11, top=0.93)
    c.save(fig, f"event_plane/E5_bias_prediction_{r}.png", adjust=False)


def plot_e6(c, rows):
    """v2 with minus without the flow subtraction: measured (all jets) and the energy-scale prediction."""
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(1, 3, figsize=(30, 10), sharex=True, sharey=True, gridspec_kw={"wspace": 0.05})
    ys = []
    for (lo, hi), ax in zip(CENT20, axes):
        for k, r in enumerate(RADII):
            rs = [q for q in rows if q["radius"] == r and q["cent_lo"] == lo]
            x = np.array([0.5 * (q["pt_lo"] + q["pt_hi"]) for q in rs]) + (k - 0.5) * 0.6
            g = lambda kk: np.array([q[kk] for q in rs])
            lab = rf"$R = {RADII[r]['r']:g}$"
            ax.errorbar(x, g("gap_meas"), yerr=g("gap_meas_err"), fmt=R_MARKER[r], color=R_COLOR[r], markersize=10,
                        elinewidth=1.6, label=f"{lab}: measured")
            ax.plot(x, g("gap_pred"), "-", color=R_COLOR[r], linewidth=2.5,
                    label=rf"{lab}: $-(a_{{\mathrm{{unsub}}}} - a_{{\mathrm{{sub}}}}) \langle n / p_{{T}}^{{\mathrm{{raw}}}} \rangle$")
            ys.append(np.r_[g("gap_meas") - g("gap_meas_err"), g("gap_meas") + g("gap_meas_err"), g("gap_pred")])
        ax.axhline(0, color="gray", linestyle=":")
        ax.text(0.96, 0.05, f"{lo}-{hi}%", transform=ax.transAxes, ha="right", va="bottom", fontsize=26, fontweight="bold")
        ax.set_xlabel(f"Jet {CALIB_PT}", fontsize=24)
        ax.tick_params(labelsize=20)
    y = np.concatenate(ys)
    y = y[np.isfinite(y)]
    axes[0].set_ylim(y.min() - 0.05, max(y.max(), 0) + 0.05)
    axes[0].set_xlim(V2_WINDOWS[0][0], V2_WINDOWS[-1][1])
    axes[0].set_ylabel(r"$v_{2}$(with flow subtraction) $-$ $v_{2}$(without)", fontsize=24)
    info(axes[2], ["Flow vs no-flow UE subtraction", JET_SEL_LINE, r"Measured: $v_{2}\{\mathrm{SP}\}$ difference",
                   "Line: energy-scale shift only,", "slope n of the flow-subtracted jets", *STATUS_LINES[2:]],
         x=1.04, y=1.0, fs=20)
    axes[2].legend(loc="lower left", bbox_to_anchor=(1.03, -0.02), fontsize=19, frameon=False)
    c.header(axes[2])
    fig.subplots_adjust(left=0.05, right=0.74, bottom=0.11, top=0.93)
    c.save(fig, "event_plane/E6_noflow_gap.png", adjust=False)


def write_ep_csvs(c, ep, rows):
    out = c.out / "csv"
    out.mkdir(parents=True, exist_ok=True)
    mod = []
    wj = {r: ep.jet_weights(r) for r in RADII}
    for r in RADII:
        for pl in PLANES:
            for kind in ("unsub", "sub"):
                for lo, hi in CENT10 + CENT20:
                    c0, a, ae, chi = ep.fit_class(kind, r, pl, lo, hi)
                    at, ate = ep.a_true(kind, r, pl, lo, hi)
                    aj, aje = ep.a_true(kind, r, pl, lo, hi, w=wj[r])
                    a4, a4e = ep.fit_a4(kind, r, pl, lo, hi)
                    mod.append({"radius": r, "plane": pl, "cone": kind, "cent_lo": lo, "cent_hi": hi, "c": c0,
                                "a_measured_plane": a, "a_measured_plane_err": ae, "chi2_ndf": chi,
                                "a4_measured_plane": a4, "a4_measured_plane_err": a4e,
                                "resolution": ep.r_class(lo, hi, r, pl), "a_true": at, "a_true_err": ate,
                                "a_true_jet_weighted": aj, "a_true_jet_weighted_err": aje})
    for name, data in (("cone_ep_modulation.csv", mod), ("v2_bias_prediction.csv", rows)):
        with (out / name).open("w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(data[0]))
            wr.writeheader()
            wr.writerows(data)
        print(f"Saved: {out / name}")


def ep_summary(ep, rows):
    t = ep.t
    print(f"Cones vs Psi_2: selected events without a finite NS Q: {t['psibad'].sum():,.0f}; event QA resolution from "
          f"{t.get('res_runs', np.zeros(1))[0]:.0f} runs")
    for lo, hi in CENT20:
        print(f"  {lo}-{hi}%: <cos 2(Psi_S - Psi_N)> {np.mean(ep.cos[lo:hi]):.4f}, R_sub {ep.r_class(lo, hi, pl='S'):.3f}, "
              f"R_NS {ep.r_class(lo, hi):.3f}; from the cones R_NS "
              + ", ".join(f"{r} {np.nanmean(ep.res_cones(r)['NS'][lo:hi]):.3f}" for r in RADII))
        for r in RADII:
            u = ep.a_true("unsub", r, "NS", lo, hi)
            s = ep.a_true("sub", r, "NS", lo, hi)
            sS, sN = ep.a_true("sub", r, "S", lo, hi), ep.a_true("sub", r, "N", lo, hi)
            a4 = ep.fit_a4("sub", r, "NS", lo, hi)
            chi = ep.fit_class("sub", r, "NS", lo, hi)[3]
            print(f"    {r}: a_true unsub {u[0]:.4f} +- {u[1]:.4f}, sub NS {s[0]:.4f} +- {s[1]:.4f} (S {sS[0]:.4f}, "
                  f"N {sN[0]:.4f}) GeV, left {100 * s[0] / u[0]:.1f}%; sub cos 2 fit chi2/ndf {chi:.1f}, "
                  f"a4 (measured plane) {1000 * a4[0]:.2f} +- {1000 * a4[1]:.2f} MeV")
    for r in RADII:
        for lo, hi in CENT20:
            V0, b, be = ep.var_mod(r, lo, hi)
            V0l, bl, ble = ep.var_mod(r, lo, hi, left=True)
            print(f"  {r} {lo}-{hi}%: variance V0 {V0:.2f} GeV^2, beta_true {b:.4f} +- {be:.4f}; UE side only V0 {V0l:.2f}, "
                  f"beta_true {bl:.4f} +- {ble:.4f}")
    print("  Bias prediction (r, class, window: <n/x>, <N''/N>, shift, width (UE side), sum | measured; mirror f, v2; "
          "gap meas / pred):")
    for q in rows:
        print(f"    {q['radius']} {q['cent_lo']:>2}-{q['cent_hi']:<2} {q['pt_lo']:>2}-{q['pt_hi']:<2}: "
              f"<n/x> {q['n_over_x']:.3f} <N''/N> {q['npp_over_n']:.3f} (raw {q['mean_raw_pt']:.1f}, n {q['n_at_mean_raw']:.1f}, "
              f"below {q['share_below_complete']:.2f}) shift {q['term_shift']:.3f} width {q['term_width']:.3f} "
              f"({q['term_width_left']:.3f}) sum {q['v2_pred']:.3f} | meas {q['v2_iter']:.3f}; f {q['f_mirror']:.3f} "
              f"v2 {q['v2_fake_mirror']:.3f}; gap {q['gap_meas']:.3f} / {q['gap_pred']:.3f}")


# CSV and summary
# ---------------------------------------------------------------------------------------------------------------------

def write_csvs(c):
    fk, out = c.fk, c.out / "csv"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in RADII:
        for ic, (lo, hi) in enumerate(CENT20):
            for kind, (e, cn, cv, j, jv), start, stop in (
                    ("raw", fk.ratio_raw(r, lo, hi), fk.complete[r], RAW_MAX),
                    ("calib", fk.ratio_calib(r, lo, hi), fk.calib_start[r], CALIB_MAX)):
                v, ve = ratio(r, cn, cv, j, jv)
                _, mn, mv, _, _ = fk.ratio_raw(r, lo, hi, True) if kind == "raw" else fk.ratio_calib(r, lo, hi, True)
                mr, mre = ratio(r, mn, mv, j, jv)
                for b in np.flatnonzero((e[:-1] >= start) & (e[1:] <= stop)):
                    rows.append({"radius": r, "pt_type": kind, "pt_lo": e[b], "pt_hi": e[b + 1], "cent_lo": lo,
                                 "cent_hi": hi, "cones": cn[b], "cones_err": np.sqrt(cv[b]), "n_ind": fk.n_ind(r),
                                 "jets": j[b], "jets_err": np.sqrt(jv[b]), "ratio": v[b], "ratio_err": ve[b],
                                 "mirror_cones": mn[b], "mirror_cones_err": np.sqrt(mv[b]), "mirror_ratio": mr[b],
                                 "mirror_ratio_err": mre[b]})
    with (out / "cone_jet_ratio.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"Saved: {out / 'cone_jet_ratio.csv'}")
    rows = []
    for r in RADII:
        for lo, hi in CENT10 + CENT20 + ((0, 60),):
            st = fk.cone_stats(r, lo, hi)
            rows.append({"radius": r, "cent_lo": lo, "cent_hi": hi, **st, "raw_complete": fk.complete[r],
                         "calib_complete": fk.calib_complete[r], "calib_start": fk.calib_start[r]})
    with (out / "cone_stats.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"Saved: {out / 'cone_stats.csv'}")


def summary(c):
    t, fk, pr = c.fk.t, c.fk, c.inputs["per_run"]
    labels = c.inputs["layout"]["hevent_labels"]
    print("Cut flow (all runs):")
    for lab, v in zip(labels, t["hevent"]):
        print(f"  {lab:<24} {v:>16,.0f}")
    print(f"Calo v2 cut events (not used): {t['cent_v2cut'].sum():,.0f}; flow-failure events: {t['ffail'].sum():,.0f}")
    f4a = pr["f4a"]
    ok = np.isfinite(f4a)
    print(f"f4a event counts found for {ok.sum()} of {len(f4a)} runs")
    for r in RADII:
        n_cones = fk.cones(r, 0, N_CENT).sum()
        print(f"{r}: cones kept {n_cones:,.0f}, cut by |eta| {t[f'etacut_{r}'].sum():,.0f}, "
              f"outside the vertex range {t[f'outrange_{r}'].sum():,.0f}; raw pT complete above {fk.complete[r]:g} GeV, "
              f"calibrated above {fk.calib_complete[r]:g} GeV, plotted from {fk.calib_start[r]:g} GeV (with the jet map: {fk.map_complete[r]:g} GeV)")
        # direct calibration: the JES closure of Jet-RCone, every cone in both calibrated hists, no jet below the cut
        checked, bad = t[f"jesclos_{r}"]
        n_cal = fk.cones_calib(r, 0, N_CENT, sel="all").sum()
        n_mir = fk.cones_calib(r, 0, N_CENT, True, sel="all").sum()
        jall = fk.jets_calib(r, "all", 0, N_CENT)
        j_below = jall[:1 + np.searchsorted(fk.cal_edges, JET_CALIB_MIN)].sum()
        print(f"  JES closure: {checked:,.0f} jets checked, {bad:,.0f} disagree; cones in the calibrated / mirrored hists "
              f"{n_cal:,.0f} / {n_mir:,.0f} (all cones {n_cones:,.0f}); jets below {JET_CALIB_MIN:g} GeV calibrated: "
              f"{j_below:,.0f}")
        # the jets' calibrated spectrum, direct vs the jet map's own projection (1 GeV bins of the map)
        e1, j1 = fk.cal_1gev(jall)
        i0 = int(np.searchsorted(e1, fk.calib_edges[0]))
        nb = len(fk.calib_edges) - 1
        direct = j1[i0:i0 + nb]
        proj = t[f"map_{r}"].sum(0)[1:-1].sum(1)
        print(f"  jets {fk.calib_edges[0]:g}-{fk.calib_edges[-1]:g} GeV calibrated, direct vs map projection: "
              f"max |diff| {np.abs(direct - proj).max():.0f} of {proj.sum():,.0f}")
        m = t[f"map_{r}"].sum(0)[1:-1, 1:-1]
        cc = 0.5 * (fk.calib_edges[1:] + fk.calib_edges[:-1])
        rc = 0.5 * (fk.raw_map_edges[1:] + fk.raw_map_edges[:-1])
        print(f"  jets with pT_calib < raw pT - 1 GeV: {m[cc[:, None] < rc[None, :] - 1.0].sum():,.0f} of {m.sum():,.0f}")
        # the calibrated cone/jet ratio with the jet map (until 12-11-26) over the direct one, 1 GeV bins from the map's
        # complete edge to 40 GeV with > 100 cones
        for lo, hi in CENT20:
            e, cn, cv, j, jv = fk.ratio_calib(r, lo, hi)
            em, cm, cmv, jm, jmv = fk.ratio_calib_map(r, lo, hi)
            v = ratio(r, cn, cv, j, jv)[0]
            vm = ratio(r, cm, cmv, jm, jmv)[0]
            k0 = int(np.searchsorted(e, em[0]))
            v, cn, eb = v[k0:k0 + len(em) - 1], cn[k0:k0 + len(em) - 1], em[:-1]
            sel = (eb >= fk.map_complete[r]) & (eb < 40) & (cn > 100)
            q = vm[sel] / v[sel]
            if not len(q):
                print(f"  {lo}-{hi}%: cone/jet ratio map / direct: no bin with > 100 cones")
                continue
            at = ", ".join(f"{x:g}: {vm[eb == x][0] / v[eb == x][0]:.3f}" for x in (12, 15, 20, 25, 30) if (sel & (eb == x)).any())
            print(f"  {lo}-{hi}%: cone/jet ratio map / direct, {fk.map_complete[r]:g}-40 GeV: median {np.median(q):.3f}, "
                  f"range {q.min():.3f}-{q.max():.3f} ({at})")
    lumi = pr["lumi"]
    return float(np.nansum(lumi)) if np.isfinite(lumi).any() else None


def main():
    parser = argparse.ArgumentParser(description="Random cones vs jets at raw and calibrated pT (tasks/jet-random-cone-fakes.md)")
    parser.add_argument("-f", "--file", type=Path, default=Path("/sphenix/user/anarde/sEPD-Study/jetRCone/12-16-26-v2/test.list"),
                        help="List of Jet-RCone ROOT files named <run>.root (default: %(default)s)")
    parser.add_argument("-l", "--lumi-list", type=Path, default=Path("/sphenix/user/anarde/sEPD-Study/f4a_bkgsub/12-15-26/test.list"),
                        help="List of the f4a hist files <run>.root, for hLuminosity and the event count (default: %(default)s)")
    parser.add_argument("--ep-qa-list", type=Path, default=Path("/sphenix/user/anarde/sEPD-Study/event_qa/12-10-26/test.list"),
                        help="List of the event QA files <run>.root, for <cos 2(Psi_S - Psi_N)> (default: %(default)s)")
    parser.add_argument("--v2-csv", type=Path, default=Path("/sphenix/user/anarde/sEPD-Study/plots/Jet-Ana/jet_v2/csv/v2.csv"),
                        help="Jet v2 CSV of plot_jet_v2.py, compared with the predicted bias (default: %(default)s)")
    parser.add_argument("--ep-only", action="store_true", help="Only the cones vs the event plane (E1-E6 and their CSVs)")
    parser.add_argument("--timing-window-file", type=Path, default=Path(__file__).resolve().parents[3] / "files/calib/timing_window_dijet_iter.csv",
                        help="Timing window CSV of Jet-RCone, for T5-T7 (default: %(default)s)")
    parser.add_argument("--time-only", action="store_true", help="Only the time vs pT plots of the jets and cones (T1-T7)")
    parser.add_argument("--raw-ratio-only", action="store_true",
                        help="Only F9, the raw cone/jet ratio of both radii with all cones and jets (works for one run)")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("/sphenix/user/anarde/sEPD-Study/plots/Jet-Ana/jet_rcone"),
                        help="Output directory (default: %(default)s)")
    parser.add_argument("--runs", nargs="*", type=int, help="Specific run number(s) (default: all runs in the list)")
    parser.add_argument("-j", "--jobs", type=int, default=min(8, os.cpu_count() or 1), help="Parallel workers (default: %(default)s)")
    parser.add_argument("--save-pdf", action="store_true", help="Save PDF versions in addition to PNG")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Input cache directory (default: <output-dir>/cache)")
    parser.add_argument("--no-cache", action="store_true", help="Neither read nor write the input cache")
    parser.add_argument("--refresh-cache", action="store_true", help="Reread the ROOT files and overwrite the cache")
    args = parser.parse_args()

    timer = StageTimer()
    files = parse_list_file(args.file)
    lumi_files = parse_list_file(args.lumi_list) if args.lumi_list and args.lumi_list.exists() else {}
    ep_files = parse_list_file(args.ep_qa_list) if args.ep_qa_list and args.ep_qa_list.exists() else {}
    if args.runs:
        files = {r: p for r, p in files.items() if r in set(args.runs)}
    if not files:
        sys.exit("No runs to process")
    tasks = [(r, files[r], lumi_files.get(r), ep_files.get(r)) for r in sorted(files)]

    cache_path = None
    if not args.no_cache:
        cache_dir = args.cache_dir if args.cache_dir is not None else args.output_dir / "cache"
        cache_path = cache_dir / f"inputs_{cache_key(tasks)}.pkl"
    if cache_path is not None and cache_path.exists() and not args.refresh_cache:
        print(f"Reading the inputs from the cache {cache_path}")
        with cache_path.open("rb") as f:
            inputs = pickle.load(f)
    else:
        inputs = load_inputs(tasks, args.jobs)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("wb") as f:
                pickle.dump(inputs, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"Saved the input cache {cache_path}")
    timer("inputs")

    if not (args.time_only or args.raw_ratio_only) and CONE_SEL == "tw" and "ccal_tw_r02" not in inputs["tot"]:
        sys.exit("The inputs have no in-time calibrated cones (h2ConeSubCalibPtCent_r0X_tw: Jet-RCone from 12-16-26 with "
                 "the timing files and trees with the cone time); rerun Jet-RCone, or use --time-only")
    fk = Fakes(inputs)
    c = Ctx(fk, inputs, None, args.output_dir, args.save_pdf)
    c.window = read_window(args.timing_window_file)
    if args.raw_ratio_only:
        lumi = inputs["per_run"]["lumi"]
        c.lumi = float(np.nansum(lumi)) if np.isfinite(lumi).any() and np.nansum(lumi) > 0 else None
        plot_ratio_radii_raw(c)
        timer("raw ratio plot")
        return
    if args.time_only:
        lumi = inputs["per_run"]["lumi"]
        c.lumi = float(np.nansum(lumi)) if np.isfinite(lumi).any() and np.nansum(lumi) > 0 else None
        if not plot_times(c):
            sys.exit(1)
        timer("time plots")
        return
    c.lumi = summary(c)
    ep = EPMod(inputs, fk)
    v2meas = read_v2(args.v2_csv)
    rows = [q for r in RADII for ic in range(len(CENT20)) for q in ep.predict(r, ic, v2meas)]
    ep_summary(ep, rows)
    plot_e2(c, ep)
    plot_e3(c, ep)
    plot_e6(c, rows)
    for r in RADII:
        plot_e1(c, ep, r)
        plot_e4(c, ep, r)
        plot_e5(c, rows, r)
    write_ep_csvs(c, ep, rows)
    timer("event plane")
    if args.ep_only:
        return
    plot_c2(c)
    plot_r1(c)
    for mirror in (False, True):
        plot_ratio_radii(c, mirror)
    plot_ratio_radii_timing(c)
    plot_ratio_radii_raw(c)
    for r in RADII:
        plot_c1(c, r)
        plot_c1(c, r, unsub=True)
        plot_c4(c, r)
        plot_c5(c, r)
        plot_c6(c, r)
        plot_c3(c, r)
        plot_s1(c, r)
        for mirror in (False, True):
            plot_ratio_raw(c, r, mirror)
        plot_m1(c, r)
        plot_s2(c, r)
        for kind in ("raw", "calib"):
            plot_spectra_timing(c, r, kind)
        for mirror in (False, True):
            plot_ratio_calib(c, r, mirror)
            for kind in ("raw", "calib"):
                plot_ratio_timing(c, r, kind, mirror)
    plot_times(c)
    timer("plots")
    write_csvs(c)
    write_timing_csv(c)
    write_mirror_csv(c)
    timer("csv")


if __name__ == "__main__":
    main()
