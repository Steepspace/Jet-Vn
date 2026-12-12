#!/usr/bin/env python3
"""Random cones vs anti-kt jets (tasks/jet-random-cone-fakes.md), from the Jet-RCone production (one merged file per run,
macros/analysis/Jet-RCone.C): the random-cone spectrum over the jet spectrum, at raw pT and at calibrated pT.

Cones and jets: the towers of the iterative UE subtraction with flow modulation (sEPD Psi_2), one random cone per radius
per event; the jets at their raw pT (UE-subtracted, no jet energy scale correction), as the cones; both in |eta| < 0.9
(R = 0.2) or 0.8 (R = 0.3). Events: the Jet-V2 selection (|z| < 10 cm, MB, Good Calo-Cent, calibrated sEPD event plane,
no flow failure, |calo v2| < 0.48); the calo v2 cut events (_v2cut) are not used here. Jets: the in-time jets (nominal).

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

Calibrated pT: the cones have no calibrated pT, so every raw bin of the cones is moved to the calibrated bins with
P(pT_calib bin | raw bin) of the jets, 0-60% (the three h2JetCalibRawPt 20% maps summed; spectra bin -> map bin containing
its centre). One map for every class: the per-class maps change the calibrated cone/jet ratio by <= 0.1% (median; 1.3%
at most in a bin with > 100 cones, below its statistical error). The in-time jets are mapped the same way (the map holds
all jets; for all jets 0-60% the mapping gives back the map's own calibrated spectrum, checked in the summary, with the
per-class difference). Raw bins without jets move nothing (their cone share is printed). A
calibrated bin is complete when none of its jets come from raw bins below the completeness edge (12 GeV for both radii):
below it P(pT_calib | raw) is conditional on pT_calib >= 10 GeV. Assumes a cone of raw pT x would get the jet
calibration of a jet of raw pT x (the map averages over the jet eta distribution; the cones are uniform in eta).

Errors (CSV): Poisson on the cone and jet counts (mapped: Sum count P^2), added in quadrature for the ratio.

Outputs, under --output-dir:
  cones/C1_cone_pt_<r>.png          subtracted cone pT per 20% class (probability per GeV), with a Gaussian of the same mean
                                    and RMS
  cones/C2_cone_width.png           RMS and mean of the subtracted cone pT, and the subtracted UE in the cone, vs centrality
  cones/C3_cone_position_<r>.png    cone eta-phi map and eta distribution with the acceptance and N_ind
  spectra/S1_spectra_<r>.png        in-time jets per GeV, the cones and the mirrored cones (x N_ind) vs raw pT, per 20% class
  fakes/F0_cone_jet_ratio_<r>.png   cones x N_ind / in-time jets vs raw pT (1 GeV bins) per 20% class, Poisson errors
                                    (all ratio plots: bins with < 10 cones, effective after the mapping, not drawn)
  calib/M1_calib_map_<r>.png        P(pT_calib bin | raw bin) of the jets, 0-60%: the mapping of S2 / F1
  spectra/S2_spectra_calib_<r>.png  S1 vs calibrated pT (cones and jets mapped)
  fakes/F1_cone_jet_ratio_calib_<r>.png   F0 vs calibrated pT (1 GeV bins)
  fakes/F2_cone_jet_ratio_calib_radii.png F1 per 20% class (three panels), R = 0.2 and 0.3 overlaid
  fakes/F3_mirror_jet_ratio_<r>.png, F4_mirror_jet_ratio_calib_<r>.png, F5_mirror_jet_ratio_calib_radii.png
                                    F0, F1, F2 with the mirrored negative side of the cones (UE only), log y
  runs/R1_runs.png                  per run: mean and RMS of the subtracted cone pT (0-20%, 20-40%), both radii
  csv/cone_jet_ratio.csv            cones, mirrored cones, jets and both ratios per 1 GeV bin (radius, raw /
                                    calibrated pT, 20% class)
  csv/cone_stats.csv                cone statistics per radius and 10% / 20% class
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

CACHE_VERSION = 2                                          # 2: no pDetaAcc (geometric N_ind)

N_CENT = 60                                                # 1% bins, 0-60%
CENT10 = tuple((c, c + 10) for c in range(0, 60, 10))      # cone_stats.csv only
CENT20 = ((0, 20), (20, 40), (40, 60))
COL20 = ("#1b9e77", "#d95f02", "#7570b3")
R_COLOR = {"r02": "#e41a1c", "r03": "#377eb8"}
R_MARKER = {"r02": "o", "r03": "s"}
SELS = ("all", "tw")                                       # read both: all jets for the mapping closure, in-time nominal
SEL_SUFFIX = {"all": "", "tw": "_tw"}
SEL_LABEL = {"all": "All jets", "tw": "In-time jets"}
RAW_MAX = 40                                               # upper end of the raw pT axis of F0 [GeV]
CALIB_MAX = 60                                             # upper end of the calibrated pT axis of S2 / CSV [GeV]
RATIO_CALIB_MAX = 50                                       # ... of the calibrated ratio plots (F1, F2, F4, F5)
COMPLETE_Q = 0.999                                         # quantile of the raw pT in the lowest calibrated bin
CONE_COLOR = "#e41a1c"
MIRROR_COLOR = "#2166ac"

EVENT_LINES = [r"$|z| < 10$ cm & MB, Good Calo-Cent", r"Calibrated sEPD $Q$, no flow failure, $|v_{2}^{\mathrm{calo}}| < 0.48$"]
SUB_LINE = "Iterative UE subtraction with flow modulation"


# Input
# ---------------------------------------------------------------------------------------------------------------------

def prof_sums(h):
    """(Sum w y, Sum w y^2, Sum w) per bin of a TProfile, with flow."""
    (arr,) = h.base(uproot.models.TArray.Model_TArray)
    return (np.asarray(arr, dtype=np.float64), np.asarray(h.member("fSumw2"), dtype=np.float64),
            np.asarray(h.member("fBinEntries"), dtype=np.float64))


def vals(f, name):
    """values(flow=True) of a TH1 / TH2, as float64."""
    return f[name].values(flow=True).astype(np.float64)


def read_layout(path):
    with uproot.open(path) as f:
        h = f["h2ConeSubPtCent_r02"]
        m = f["h2JetCalibRawPt_r02_cent0_20"]
        e = f["h2ConeEtaPhi_r02"]
        return {"pt_edges": h.axis(1).edges(), "unsub_edges": f["h2ConeUnsubPtCent_r02"].axis(1).edges(),
                "calib_edges": m.axis(0).edges(), "raw_map_edges": m.axis(1).edges(),
                "eta_edges": e.axis(0).edges(), "phi_edges": e.axis(1).edges(),
                "hevent_labels": list(f["hEvent"].axis().labels())}


# summed over runs (the big arrays); per cent bin the TH2 x flow bins are dropped ([1:-1]), the pT flow bins kept
SUM_KEYS = ("cent", "cent_v2cut", "ffail", "hevent", "epstatus")


def load_run(task):
    run, path, f4a = task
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
                sw, sw2, n = prof_sums(f[f"pConeBkgPt_{r}"])
                d[f"bkg_{r}"] = np.stack([sw[1:-1], sw2[1:-1], n[1:-1]])
                d[f"etacut_{r}"] = f[f"hConeEtaCutCent_{r}"].values().astype(np.float64)
                d[f"outrange_{r}"] = f[f"hConeOutOfRangeCent_{r}"].values().astype(np.float64)
                d[f"etaphi_{r}"] = f[f"h2ConeEtaPhi_{r}"].values().astype(np.float64)
                d[f"map_{r}"] = np.stack([vals(f, f"h2JetCalibRawPt_{r}_cent{lo}_{hi}") for lo, hi in CENT20])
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
    for run, p, f4a in tasks:
        for q in (p, f4a):
            if q is not None and q.exists():
                st = q.stat()
                h.update(f"{run}:{q}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


def load_inputs(tasks, n_jobs):
    layout = read_layout(tasks[0][1])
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
        self.centers = np.r_[-np.inf, 0.5 * (self.edges[1:] + self.edges[:-1]), np.inf]
        self.calib_edges = lay["calib_edges"]
        self.raw_map_edges = lay["raw_map_edges"]
        self.complete = {r: self.raw_complete(r) for r in RADII}
        self.calib_complete = {r: self.calib_complete_edge(r) for r in RADII}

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
        c = self.cones(r, lo, hi)[1:-1]
        x = self.centers[1:-1]
        n = c.sum()
        m = (c * x).sum() / n
        rms = np.sqrt((c * (x - m) ** 2).sum() / n)
        sw, sw2, nb = self.t[f"bkg_{r}"][:, lo:hi].sum(1)
        return {"cones": self.cones(r, lo, hi).sum(), "mean": m, "rms": rms, "bkg": sw / nb,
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

    def cone_counts(self, r, lo, hi, mirror=False):
        c = self.cones(r, lo, hi)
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
        """1 GeV raw bins: (edges, cones, cone var, in-time jets, jet var); mirror: the mirrored negative side."""
        e, cn = self.raw_1gev(self.cone_counts(r, lo, hi, mirror))
        _, j = self.raw_1gev(self.jets(r, "tw", lo, hi))
        return e, cn, cn, j, j

    def ratio_calib(self, r, lo, hi, mirror=False):
        """1 GeV calibrated bins: (edges, cones, cone var, in-time jets, jet var), all mapped with the 0-60% map;
        mirror: the mirrored negative side."""
        cn, cv = self.to_calib(r, self.cone_counts(r, lo, hi, mirror))
        j, jv = self.to_calib(r, self.jets(r, "tw", lo, hi))
        return self.calib_edges, cn, cv, j, jv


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

def plot_c1(c, r):
    """Subtracted cone pT per 20% class; the description and the legend in a column right of the axes."""
    fk = c.fk
    hep.style.use("ATLAS")
    fig, ax = plt.subplots(figsize=(17, 9))
    k = 4                                                                             # 1 GeV bins
    e = fk.edges[::k]
    for i, (lo, hi) in enumerate(CENT20):
        cnt = fk.cones(r, lo, hi)
        n_all = cnt.sum()
        v = cnt[1:-1].reshape(-1, k).sum(1) / n_all / np.diff(e)
        st = fk.cone_stats(r, lo, hi)
        ax.stairs(np.where(v > 0, v, np.nan), e, color=COL20[i], linewidth=2.5,
                  label=rf"{lo}-{hi}%: $\mu$ = {st['mean']:.2f}, RMS = {st['rms']:.2f} GeV")
        x = np.linspace(-30, 60, 600)
        ax.plot(x, np.exp(-0.5 * ((x - st["mean"]) / st["rms"]) ** 2) / (np.sqrt(2 * np.pi) * st["rms"]), color=COL20[i],
                linestyle=":", linewidth=1.8)
    ax.set_yscale("log")
    ax.set_xlim(-20, 45)
    ax.set_ylim(1e-10, 3)
    ax.set_xlabel(f"Cone {RAW_PT}")
    ax.set_ylabel("Probability per GeV")
    info(ax, [f"Random cones, R = {RADII[r]['r']:g}", SUB_LINE, rf"$|\eta_{{\mathrm{{cone}}}}| < {RADII[r]['eta_max']:g}$",
              EVENT_LINES[0], r"Calibrated sEPD $Q$, no flow failure", r"$|v_{2}^{\mathrm{calo}}| < 0.48$",
              "Dotted: Gaussian with the same", "mean and RMS"], x=1.03, y=1.0, fs=19)
    ax.legend(loc="lower left", bbox_to_anchor=(1.02, 0.0), fontsize=18, frameon=False, handlelength=1.5)
    c.header(ax, r)
    fig.subplots_adjust(left=0.08, right=0.6, bottom=0.11, top=0.93)
    c.save(fig, f"cones/C1_cone_pt_{r}.png", adjust=False)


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
    info(axl, ["Random cones: subtracted pT", SUB_LINE, EVENT_LINES[0], r"Calibrated sEPD $Q$, no flow failure, $|v_{2}^{\mathrm{calo}}| < 0.48$",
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
    info(axr, [f"Random cones, R = {R:g}",
               rf"$|\eta| < {em:g}$ (dashed): {fmt_n(n_in)} kept, {100 * n_cut / (n_in + n_cut):.2f}% cut",
               f"Outside the vertex range: {n_out:.0f}",
               rf"$N_{{\mathrm{{ind}}}} = 2\pi \cdot 2 \cdot {em:g}\,/\,(\pi \cdot {R:g}^{{2}}) = {fk.n_ind(r):.1f}$ per event"],
         fs=20, x=(1 - em) / 2 + 0.04)                                         # just right of the dashed -eta_max line
    c.header(axr, r)
    fig.subplots_adjust(left=0.05, right=0.98, bottom=0.12, top=0.93)
    c.save(fig, f"cones/C3_cone_position_{r}.png", adjust=False)


# Spectra and fakes
# ---------------------------------------------------------------------------------------------------------------------

def plot_s1(c, r):
    """Jets and cones per GeV per 20% class (counts, not per event: the class's events cancel in the comparison); the
    description and the legend in a column right of the row."""
    fk = c.fk
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(1, 3, figsize=(30, 10), sharex=True, sharey=True, gridspec_kw={"wspace": 0.05})
    k = 4
    e = fk.edges[::k]
    w = np.diff(e)
    for (lo, hi), ax in zip(CENT20, axes.flat):
        sc = fk.n_ind(r)                                            # one cone per event: cones x N_ind
        for mirror, col, lab in ((False, CONE_COLOR, "Random cones\n(UE fluctuations + real jets)"),
                                 (True, MIRROR_COLOR, "Mirrored negative side\n(UE fluctuations only)")):
            cn = fk.cone_counts(r, lo, hi, mirror)[1:-1].reshape(-1, k).sum(1)
            ax.stairs(np.where(cn > 0, cn * sc / w, np.nan), e, color=col, linewidth=2, label=lab)
        j = fk.jets(r, "tw", lo, hi)[1:-1].reshape(-1, k).sum(1)                 # in-time jets (nominal)
        ax.stairs(np.where(j > 0, j / w, np.nan), e, color="black", linewidth=2, label=SEL_LABEL["tw"])
        ax.axvspan(-30, fk.complete[r], color="0.85", lw=0, zorder=0)
        ax.set_yscale("log")
        ax.text(0.96, 0.95, f"{lo}-{hi}%", transform=ax.transAxes, ha="right", va="top", fontsize=26, fontweight="bold")
    ax0 = axes.flat[0]
    ax0.set_xlim(-5, 60)
    ax0.set_ylim(1, 1e12)
    em = RADII[r]["eta_max"]
    info(axes.flat[2], [f"Random cones and anti-kt jets, R = {RADII[r]['r']:g}", rf"Cones and jets in $|\eta| < {em:g}$",
                        "Iterative UE subtraction", "with flow modulation", EVENT_LINES[0], r"Calibrated sEPD $Q$, no flow failure",
                        r"$|v_{2}^{\mathrm{calo}}| < 0.48$", r"Cones $\times\ N_{\mathrm{ind}}$ (one cone per event)",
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


STATUS_LINES = ["Iterative UE subtraction", "with flow modulation", EVENT_LINES[0], r"Calibrated sEPD $Q$, no flow failure",
                r"$|v_{2}^{\mathrm{calo}}| < 0.48$"]


MIN_CONES = 10                                             # ratio plots: bins with fewer (effective) cones not drawn
RATIO_LAB = {False: r"(Cones $\times\ N_{\mathrm{ind}}$) / jets", True: r"(Mirrored cones $\times\ N_{\mathrm{ind}}$) / jets"}
RATIO_TITLE = {False: "Random-cone spectrum over the jets", True: "Mirrored-cone spectrum over the jets"}
MIRROR_LINES = ["Mirrored cones: cone $p_{T} \\leq -x$", "counted at $+x$ (UE fluctuations only)", "Ratio above 1: not drawn"]
ERR_LINES = ["Poisson errors; bins with < 10 cones", "not drawn"]


def draw_ratio(ax, r, x, cn, cv, j, jv, sel, offset, mirror=False, **kw):
    """(Cones x N_ind) / jets with Poisson errors at x + offset, where sel and the bin has >= MIN_CONES (effective)
    cones: n_eff = count^2 / variance (the count itself for raw bins). Mirrored cones: ratios above 1 are not drawn.
    Returns the bin centres and the lower ends of the error bars of the drawn points (for the axis ranges)."""
    v, ve = ratio(r, cn, cv, j, jv)
    ok = sel & (div(cn ** 2, cv) >= MIN_CONES) & np.isfinite(v)
    if mirror:
        ok &= v <= 1
    ax.errorbar(x[ok] + offset, v[ok], yerr=ve[ok], fmt=kw.pop("fmt", "o"), markersize=kw.pop("markersize", 9),
                elinewidth=1.6, capsize=0, **kw)
    return x[ok], np.where(v[ok] - ve[ok] > 0, v[ok] - ve[ok], v[ok])


def ratio_axes(ax, mirror, pts=None, x0=None):
    """Axes of the ratio plots. x (all): from x0 to the upper edge of the last drawn bin rounded up to 5 GeV, ticks every
    5 GeV. y: 0-1 linear (cones); mirrored cones: log from the power of 10 below the lowest drawn point (error bar
    included) to 1. pts: the (bin centres, lower ends) of draw_ratio."""
    xs = np.concatenate([p[0] for p in pts])
    ax.set_xlim(x0, 5 * np.ceil((xs.max() + 0.5) / 5))
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    if not mirror:
        ax.set_ylim(0, 1)
        return
    lows = np.concatenate([p[1] for p in pts])
    ax.set_yscale("log")
    ax.set_ylim(10.0 ** np.floor(np.log10(lows.min())), 1)


def plot_ratio_raw(c, r, mirror=False):
    """F0 (cones) / F3 (mirrored cones): x N_ind / in-time jets (the nominal selection) vs raw pT in 1 GeV bins per 20%
    class; bins independent, classes offset by 0.2 GeV. Text and legend in a column right of the axes."""
    fk = c.fk
    hep.style.use("ATLAS")
    fig, ax = plt.subplots(figsize=(20, 10))
    pts = []
    for i, (lo, hi) in enumerate(CENT20):
        e, cn, cv, j, jv = fk.ratio_raw(r, lo, hi, mirror)
        sel = (e[:-1] >= fk.complete[r]) & (e[1:] <= RAW_MAX)                          # complete jet sample
        pts.append(draw_ratio(ax, r, 0.5 * (e[1:] + e[:-1]), cn, cv, j, jv, sel, (i - 1) * 0.2, mirror,
                              color=COL20[i], label=f"{lo}-{hi}%"))
    ax.set_xlim(fk.complete[r], RAW_MAX)
    ratio_axes(ax, mirror, pts, fk.complete[r])
    ax.set_xlabel(RAW_PT, fontsize=24)
    ax.set_ylabel(RATIO_LAB[mirror], fontsize=24)
    ax.tick_params(labelsize=22)
    info(ax, [RATIO_TITLE[mirror], *cone_lines(r)[1:], *STATUS_LINES, r"In-time jets, 1 GeV $p_{T}$ bins",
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
    """P(pT_calib bin | raw bin) of the jets, 0-60%, as applied to the cones and the jets of S2 / F1; raw on x (input),
    calibrated on y (output). Colour bar, then the text in a column right of the axes."""
    fk = c.fk
    hep.style.use("ATLAS")
    fig, ax = plt.subplots(figsize=(20, 11))
    T = fk.transfer(r)[:, 1:-1]                                                       # raw bins without flow
    im = ax.pcolormesh(fk.raw_map_edges, fk.calib_edges, np.where(T > 0, T, np.nan), cmap="viridis",
                       norm=matplotlib.colors.LogNorm(1e-3, 1), rasterized=True)
    ax.axvspan(-10, fk.complete[r], color="0.6", alpha=0.35, lw=0, zorder=3)
    ax.axhline(fk.calib_complete[r], color="red", linestyle="--", linewidth=2)
    ax.plot([0, CALIB_MAX], [0, CALIB_MAX], color="0.4", linestyle=":", linewidth=2)
    ax.set_xlim(0, 45)
    ax.set_ylim(fk.calib_edges[0], CALIB_MAX)
    ax.set_xlabel(f"Jet {RAW_PT}", fontsize=24)
    ax.set_ylabel(f"Jet {CALIB_PT}", fontsize=24)
    ax.tick_params(labelsize=22)
    cb = fig.colorbar(im, ax=ax, pad=0.015)
    cb.set_label(r"$P(p_{T}^{\mathrm{calib}}\ \mathrm{bin}\ |\ \mathrm{raw}\ p_{T}\ \mathrm{bin})$", fontsize=24)
    cb.ax.tick_params(labelsize=20)
    info(fig, [f"Raw to calibrated jet pT, R = {RADII[r]['r']:g}", rf"Jets in $|\eta| < {RADII[r]['eta_max']:g}$, 0-60%",
               *STATUS_LINES, "Each raw bin normalized to 1", "Dotted: raw = calibrated",
               f"Grey: jet sample incomplete", rf"(raw $p_{{T}} < {fk.complete[r]:g}$ GeV; only", r"$p_{T}^{\mathrm{calib}} \geq 10$ GeV stored)",
               rf"Dashed: $p_{{T}}^{{\mathrm{{calib}}}} = {fk.calib_complete[r]:g}$ GeV, above it", "only complete raw bins"],
         x=0.66, y=0.93, fs=21)
    c.header(ax, r)
    fig.subplots_adjust(left=0.08, right=0.64, bottom=0.11, top=0.93)
    c.save(fig, f"calib/M1_calib_map_{r}.png", adjust=False)


def plot_s2(c, r):
    """S1 vs calibrated pT: in-time jets, cones and mirrored cones (x N_ind) per GeV, all mapped with M1 (0-60%)."""
    fk = c.fk
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(1, 3, figsize=(30, 10), sharex=True, sharey=True, gridspec_kw={"wspace": 0.05})
    e = fk.calib_edges
    w = np.diff(e)
    for (lo, hi), ax in zip(CENT20, axes.flat):
        for mirror, col, lab in ((False, CONE_COLOR, "Random cones\n(UE fluctuations + real jets)"),
                                 (True, MIRROR_COLOR, "Mirrored negative side\n(UE fluctuations only)")):
            cn = fk.to_calib(r, fk.cone_counts(r, lo, hi, mirror))[0]
            ax.stairs(np.where(cn > 0, cn * fk.n_ind(r) / w, np.nan), e, color=col, linewidth=2, label=lab)
        j = fk.to_calib(r, fk.jets(r, "tw", lo, hi))[0]
        ax.stairs(np.where(j > 0, j / w, np.nan), e, color="black", linewidth=2, label=SEL_LABEL["tw"])
        ax.axvspan(e[0], fk.calib_complete[r], color="0.85", lw=0, zorder=0)
        ax.set_yscale("log")
        ax.text(0.96, 0.95, f"{lo}-{hi}%", transform=ax.transAxes, ha="right", va="top", fontsize=26, fontweight="bold")
        ax.set_xlabel(f"Jet {CALIB_PT}")
    axes[0].set_xlim(e[0], CALIB_MAX)
    axes[0].set_ylim(1, 1e11)
    em = RADII[r]["eta_max"]
    info(axes[2], [f"Random cones and anti-kt jets, R = {RADII[r]['r']:g}", rf"Cones and jets in $|\eta| < {em:g}$",
                   *STATUS_LINES, r"Cones $\times\ N_{\mathrm{ind}}$ (one cone per event)",
                   rf"$N_{{\mathrm{{ind}}}} = 2\pi \cdot 2 \cdot {em:g}\,/\,(\pi \cdot {RADII[r]['r']:g}^{{2}}) = {fk.n_ind(r):.1f}$",
                   r"Cones and jets: raw $p_{T}$ mapped with", r"$P(p_{T}^{\mathrm{calib}}\,|\,\mathrm{raw}\ p_{T})$ of the jets",
                   "Grey: from incomplete raw bins"], x=1.04, y=1.0, fs=21)
    axes[2].legend(loc="lower left", bbox_to_anchor=(1.03, -0.02), fontsize=21, frameon=False, handlelength=1.8,
                   labelspacing=0.3)
    axes[0].set_ylabel("Jets (or cones) per GeV")
    c.header(axes[2], r)
    fig.subplots_adjust(left=0.05, right=0.74, bottom=0.11, top=0.93)
    c.save(fig, f"spectra/S2_spectra_calib_{r}.png", adjust=False)


CALIB_LINES = [r"In-time jets, 1 GeV $p_{T}^{\mathrm{calib}}$ bins", r"Cones and jets: raw $p_{T}$ mapped with",
               r"$P(p_{T}^{\mathrm{calib}}\,|\,\mathrm{raw}\ p_{T})$ of the jets, 0-60%"]


def plot_ratio_calib(c, r, mirror=False):
    """F1 (cones) / F4 (mirrored cones): F0 / F3 vs calibrated pT, x N_ind / in-time jets in 1 GeV calibrated bins per
    20% class, both mapped with M1; classes offset by 0.2 GeV."""
    fk = c.fk
    hep.style.use("ATLAS")
    fig, ax = plt.subplots(figsize=(20, 10))
    pts = []
    for i, (lo, hi) in enumerate(CENT20):
        e, cn, cv, j, jv = fk.ratio_calib(r, lo, hi, mirror)
        sel = (e[:-1] >= fk.calib_complete[r]) & (e[1:] <= CALIB_MAX)
        pts.append(draw_ratio(ax, r, 0.5 * (e[1:] + e[:-1]), cn, cv, j, jv, sel, (i - 1) * 0.2, mirror,
                              color=COL20[i], label=f"{lo}-{hi}%"))
    ax.set_xlim(fk.calib_complete[r], RATIO_CALIB_MAX)
    ratio_axes(ax, mirror, pts, fk.calib_complete[r])
    ax.set_xlabel(f"Jet {CALIB_PT}", fontsize=24)
    ax.set_ylabel(RATIO_LAB[mirror], fontsize=24)
    ax.tick_params(labelsize=22)
    info(ax, [RATIO_TITLE[mirror], *cone_lines(r)[1:], *STATUS_LINES, *CALIB_LINES, *(MIRROR_LINES if mirror else []),
              "Poisson errors; bins with < 10 cones", "(effective, after the mapping) not drawn"], x=1.03, y=1.0, fs=21)
    ax.legend(loc="lower left", bbox_to_anchor=(1.02, -0.02), fontsize=21, frameon=False, handletextpad=0.3,
              labelspacing=0.25)
    c.header(ax, r)
    fig.subplots_adjust(left=0.08, right=0.68, bottom=0.12, top=0.94)
    name = f"F4_mirror_jet_ratio_calib_{r}" if mirror else f"F1_cone_jet_ratio_calib_{r}"
    c.save(fig, f"fakes/{name}.png", adjust=False)


def plot_ratio_radii(c, mirror=False):
    """F2 (cones) / F5 (mirrored cones): F1 / F4 per 20% class, one panel each, with R = 0.2 and R = 0.3 overlaid (offset
    by -0.15 / +0.15 GeV) vs calibrated pT in 1 GeV bins. Text and legend in a column right of the row."""
    fk = c.fk
    hep.style.use("ATLAS")
    fig, axes = plt.subplots(1, 3, figsize=(30, 10), sharex=True, sharey=True, gridspec_kw={"wspace": 0.05})
    start = max(fk.calib_complete.values())
    pts = []
    for (lo, hi), ax in zip(CENT20, axes):
        for k, r in enumerate(RADII):
            e, cn, cv, j, jv = fk.ratio_calib(r, lo, hi, mirror)
            sel = (e[:-1] >= fk.calib_complete[r]) & (e[1:] <= CALIB_MAX)
            pts.append(draw_ratio(ax, r, 0.5 * (e[1:] + e[:-1]), cn, cv, j, jv, sel, (k - 0.5) * 0.3, mirror,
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
    info(axes[2], [RATIO_TITLE[mirror], "Random cones and anti-kt jets", *STATUS_LINES, *CALIB_LINES,
                   r"$N_{\mathrm{ind}} = 2\pi \cdot 2\eta_{\mathrm{max}}\,/\,\pi R^{2}$", *(MIRROR_LINES if mirror else []),
                   "Poisson errors; bins with < 10 cones", "(effective, after the mapping) not drawn"], x=1.04, y=1.0, fs=21)
    axes[2].legend(loc="lower left", bbox_to_anchor=(1.03, -0.02), fontsize=21, frameon=False, handletextpad=0.3,
                   labelspacing=0.3)
    c.header(axes[2])
    fig.subplots_adjust(left=0.05, right=0.74, bottom=0.12, top=0.93)
    name = "F5_mirror_jet_ratio_calib_radii" if mirror else "F2_cone_jet_ratio_calib_radii"
    c.save(fig, f"fakes/{name}.png", adjust=False)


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
    info(axes[0], ["Random cones per run", "Iterative UE subtraction", "with flow modulation", EVENT_LINES[0],
                   r"Calibrated sEPD $Q$, no flow failure",
                   r"$|v_{2}^{\mathrm{calo}}| < 0.48$"], x=1.02, y=1.0, fs=18)
    axes[1].legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=18,
                   frameon=False, markerscale=3, handletextpad=0.3)
    c.header(axes[0])
    fig.subplots_adjust(left=0.07, right=0.74, bottom=0.08, top=0.95)
    c.save(fig, "runs/R1_runs.png", adjust=False)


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
                    ("calib", fk.ratio_calib(r, lo, hi), fk.calib_complete[r], CALIB_MAX)):
                v, ve = ratio(r, cn, cv, j, jv)
                _, mn, mv, _, _ = fk.ratio_raw(r, lo, hi, True) if kind == "raw" else fk.ratio_calib(r, lo, hi, True)
                mr, mre = ratio(r, mn, mv, j, jv)
                for b in np.flatnonzero((e[:-1] >= start) & (e[1:] <= stop)):
                    rows.append({"radius": r, "pt_type": kind, "pt_lo": e[b], "pt_hi": e[b + 1], "cent_lo": lo,
                                 "cent_hi": hi, "cones": cn[b], "cones_err": np.sqrt(cv[b]), "n_ind": fk.n_ind(r),
                                 "jets_in_time": j[b], "jets_err": np.sqrt(jv[b]), "ratio": v[b], "ratio_err": ve[b],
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
                         "calib_complete": fk.calib_complete[r]})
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
    idx = fk.map_index()
    for r in RADII:
        print(f"{r}: cones kept {fk.cones(r, 0, N_CENT).sum():,.0f}, cut by |eta| {t[f'etacut_{r}'].sum():,.0f}, "
              f"outside the vertex range {t[f'outrange_{r}'].sum():,.0f}; raw pT complete above {fk.complete[r]:g} GeV, "
              f"calibrated above {fk.calib_complete[r]:g} GeV")
        m = t[f"map_{r}"].sum(0)[1:-1, 1:-1]
        cc = 0.5 * (fk.calib_edges[1:] + fk.calib_edges[:-1])
        rc = 0.5 * (fk.raw_map_edges[1:] + fk.raw_map_edges[:-1])
        below = m[cc[:, None] < rc[None, :] - 1.0].sum()
        print(f"  jets with pT_calib < raw pT - 1 GeV: {below:,.0f} of {m.sum():,.0f}")
        empty = fk.transfer(r).sum(0)[idx] == 0
        above = fk.centers >= fk.complete[r]
        for ic, (lo, hi) in [(None, (0, N_CENT))] + list(enumerate(CENT20)):
            # all jets mapped with the 0-60% map vs the direct calibrated spectrum, complete calibrated bins with > 100
            # jets: closure for 0-60%, the per-class map difference for the 20% classes
            mapped = fk.to_calib(r, fk.jets(r, "all", lo, hi))[0]
            m_c = t[f"map_{r}"].sum(0) if ic is None else t[f"map_{r}"][ic]
            direct = m_c[1:-1].sum(1)
            sel = (fk.calib_edges[:-1] >= fk.calib_complete[r]) & (direct > 100)
            q = mapped[sel] / direct[sel]
            # cones above the raw edge in raw bins without jets: not mapped
            cn = fk.cones(r, lo, hi)
            print(f"  {lo}-{hi}%: all jets mapped / direct {q.min():.4f}-{q.max():.4f}; cones above raw "
                  f"{fk.complete[r]:g} GeV in raw bins without jets: {cn[empty & above].sum():.0f} of {cn[above].sum():,.0f}")
    lumi = pr["lumi"]
    return float(np.nansum(lumi)) if np.isfinite(lumi).any() else None


def main():
    parser = argparse.ArgumentParser(description="Random cones vs jets at raw and calibrated pT (tasks/jet-random-cone-fakes.md)")
    parser.add_argument("-f", "--file", type=Path, default=Path("/sphenix/user/anarde/sEPD-Study/jetRCone/12-10-26/test.list"),
                        help="List of Jet-RCone ROOT files named <run>.root (default: %(default)s)")
    parser.add_argument("-l", "--lumi-list", type=Path, default=Path("/sphenix/user/anarde/sEPD-Study/f4a_bkgsub/12-08-26/test.list"),
                        help="List of the f4a hist files <run>.root, for hLuminosity and the event count (default: %(default)s)")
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
    if args.runs:
        files = {r: p for r, p in files.items() if r in set(args.runs)}
    if not files:
        sys.exit("No runs to process")
    tasks = [(r, files[r], lumi_files.get(r)) for r in sorted(files)]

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

    fk = Fakes(inputs)
    c = Ctx(fk, inputs, None, args.output_dir, args.save_pdf)
    c.lumi = summary(c)
    plot_c2(c)
    plot_r1(c)
    for mirror in (False, True):
        plot_ratio_radii(c, mirror)
    for r in RADII:
        plot_c1(c, r)
        plot_c3(c, r)
        plot_s1(c, r)
        for mirror in (False, True):
            plot_ratio_raw(c, r, mirror)
        plot_m1(c, r)
        plot_s2(c, r)
        for mirror in (False, True):
            plot_ratio_calib(c, r, mirror)
    timer("plots")
    write_csvs(c)
    timer("csv")


if __name__ == "__main__":
    main()
