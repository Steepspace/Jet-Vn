#!/usr/bin/env python3
"""Random cones vs anti-kt jets for a rough fake jet fraction (tasks/jet-random-cone-fakes.md), from the Jet-RCone
production (one merged file per run, macros/analysis/Jet-RCone.C).

Cones and jets: the towers of the iterative UE subtraction with flow modulation (sEPD Psi_2), one random cone per radius
per event; the jets at their raw pT (UE-subtracted, no jet energy scale correction), as the cones; both in |eta| < 0.9
(R = 0.2) or 0.8 (R = 0.3). Events: the Jet-V2 selection (|z| < 10 cm, MB, Good Calo-Cent, calibrated sEPD event plane,
no flow failure, |calo v2| < 0.48); the calo v2 cut events (_v2cut) are not used here.

Per centrality class:
  jets per event         J(pT) = jets / events
  cone probability       P(pT) = cones / all cones (with under- and overflow)
  independent cones      N_ind = available area / cone area = 2 pi (2 eta_max) / (pi R^2) = 4 eta_max / R^2: 90.0 for
                         R = 0.2 (|eta| < 0.9), 35.6 for R = 0.3 (|eta| < 0.8). The vertex shifts the allowed range per
                         event, so the exact mean width (pDetaAcc of Jet-RCone) is 1.3 % smaller; not used.
  cone estimate          F(>= x) = N_ind P(>= x): cones per event above x, as if every independent cone were a jet

F / J is not a fake fraction: it is about 0.6 above ~8 GeV raw in every class, peripheral included (F0), because the
cone tail is the real jets the cones fall on (with N_ind, a cone tail of real jets gives back the jet spectrum times the
share of the jet pT a random cone captures). Two estimates of the fakes (tasks/jet-random-cone-fakes.md):
  1 mirror      F_mirror(>= x) = N_ind P(cone <= -x), the negative side reflected about 0 (cone mean <= 0.1 GeV): the UE
                fluctuations alone, no real jets. Low, as the UE fluctuations are skewed to positive pT.
  2 peripheral  rho = F / J in the class and c = F / J in a reference class with negligible fakes (default 40-60%,
                where the mirror is ~0 above 8 GeV): the capture factor. With F = fakes + c (J - fakes), the fake fraction
                is (rho - c) / (1 - c). Assumes c is the same in every class. At calibrated thresholds it is dropped
                when more than MAX_INCOMPLETE of the cone estimate (class or reference) comes from raw bins below the
                completeness edge (T = 10 GeV).
The mirror has its own limit: the negative side has a far tail (0-10%: a flat tail beyond -10 GeV, past -30 GeV) that
is not UE fluctuations, so where the mirror rises with the threshold it follows that tail.

Raw pT completeness: the trees hold jets with calibrated pT >= 10 GeV only. Above the raw pT where every jet has a
calibrated pT >= 10 GeV, the raw jet spectrum is complete; it is taken as the 99.9th percentile of the raw pT of the jets
in the lowest calibrated bin (10-11 GeV), and below it the plots are shaded.

Calibrated thresholds (as the v2 analysis, pT_calib >= T): the cones have no calibrated pT, so each raw bin is mapped
with P(pT_calib >= T | raw) from the jets of the same 20% class (h2JetCalibRawPt), and F(pT_calib >= T) =
Sum_raw F(raw) P(pT_calib >= T | raw). Raw bins without jets count as 1 above T and 0 below (pT_calib >= raw pT). For
all jets the denominator comes straight from the map; for the in-time jets it is mapped as the cones (the map holds all
jets). The share of the fake estimate from raw bins below the completeness edge is written to the CSV (there P is
conditional on pT_calib >= 10 GeV, which overestimates the cones' P).

Errors: Poisson on the cone counts and on the jet counts, added in quadrature for the ratios; the peripheral method
propagates the class ratio and the reference ratio as independent.

Outputs, under --output-dir:
  cones/C1_cone_pt_<r>.png          subtracted cone pT per 20% class (probability per GeV), with a Gaussian of the same mean
                                    and RMS
  cones/C2_cone_width.png           RMS and mean of the subtracted cone pT, and the subtracted UE in the cone, vs centrality
  cones/C3_cone_position_<r>.png    cone eta-phi map and eta distribution with the acceptance and N_ind
  spectra/S1_spectra_<r>.png        in-time jets per GeV, the cones and the mirrored cones (x N_ind),
                                    per 20% class
  fakes/F0_cone_jet_ratio_<r>.png   cones / in-time jets vs raw pT (1 GeV bins) per 20% class
  fakes/F1_fake_frac_raw_<r>_<sel>.png    fake fraction vs raw threshold per 10% class: mirror and peripheral-calibrated;
                                          <sel> = all, tw (in-time jets)
  fakes/F2_fake_frac_calib_<r>_<sel>.png  the same vs calibrated threshold per 20% class
  fakes/F3_calib_map_<r>.png        raw vs calibrated jet pT (0-20%) with the completeness edge, and P(pT_calib >= T | raw)
  runs/R1_runs.png                  per run: mean and RMS of the subtracted cone pT (0-20%, 20-40%), both radii
  csv/fake_fraction.csv             both methods, cones / jets and the capture factor (radius, jets, threshold type,
                                    threshold, class)
  csv/cone_stats.csv                cone statistics per radius and 10% class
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
CENT10 = tuple((c, c + 10) for c in range(0, 60, 10))
CENT20 = ((0, 20), (20, 40), (40, 60))
COL10 = ("#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#a6761d")
COL20 = ("#1b9e77", "#d95f02", "#7570b3")
R_COLOR = {"r02": "#e41a1c", "r03": "#377eb8"}
R_MARKER = {"r02": "o", "r03": "s"}
SELS = ("all", "tw")
SEL_SUFFIX = {"all": "", "tw": "_tw"}
SEL_LABEL = {"all": "All jets", "tw": "In-time jets"}
CALIB_THR = (10, 15, 20, 25, 30, 40)
RAW_THR_MAX = 40                                           # raw thresholds of F1 [GeV]
COMPLETE_Q = 0.999                                         # quantile of the raw pT in the lowest calibrated bin
MAX_INCOMPLETE = 0.05                                      # calibrated thresholds: largest share of the cone estimate
                                                           # from raw bins below the completeness edge (peripheral method)
CONE_COLOR = "#e41a1c"
MIRROR_COLOR = "#2166ac"
MIRROR_CLIP = 30                                           # mirror fractions above this are not drawn (meaningless)
MIRROR_YMAX = 1e8                                          # headroom of the log mirror panels for the text
REF_DEFAULT = (40, 60)                                     # reference class of the peripheral-calibrated method (fakes ~0)

EVENT_LINES = [r"$|z| < 10$ cm & MB, Good Calo-Cent", r"Calibrated sEPD $Q$, no flow failure, $|v_{2}^{\mathrm{calo}}| < 0.48$"]
SUB_LINE = "Iterative UE subtraction with flow modulation"
NORM_LINE = r"Cones per event: P(cone) $\times\ N_{\mathrm{ind}}$, $N_{\mathrm{ind}} = 2\pi \cdot 2\eta_{\mathrm{max}} / \pi R^{2}$"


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
    """The cone fake estimate and the jet counts per centrality class (pT axis with its flow bins)."""

    def __init__(self, inputs, ref=REF_DEFAULT):
        self.t = inputs["tot"]
        self.ref = tuple(ref)                                                         # reference class (capture factor)
        lay = inputs["layout"]
        self.edges = lay["pt_edges"]
        self.lo_edge = np.r_[-np.inf, self.edges]                                     # low edge of each bin with flow
        self.width = np.r_[np.nan, np.diff(self.edges), np.nan]
        self.centers = np.r_[-np.inf, 0.5 * (self.edges[1:] + self.edges[:-1]), np.inf]
        self.calib_edges = lay["calib_edges"]
        self.raw_map_edges = lay["raw_map_edges"]
        self.complete = {r: self.raw_complete(r) for r in RADII}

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

    def scale(self, r, lo, hi):
        """Fake jets per event per cone count: N_ind / all cones."""
        return self.n_ind(r) / self.cones(r, lo, hi).sum()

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

    # raw thresholds: from the bin whose low edge is >= x
    def raw_cum(self, r, sel, lo, hi, x, mirror=False):
        """(F, F err, J, J err) per event above raw x: F from the cones (mirror: the reflected negative side)."""
        k = np.searchsorted(self.lo_edge, x - 1e-9)
        nc = self.cone_counts(r, lo, hi, mirror)[k:].sum()
        nj = self.jets(r, sel, lo, hi)[k:].sum()
        ev = self.events(lo, hi)
        sc = self.scale(r, lo, hi)
        f, fe = nc * sc, np.sqrt(nc) * sc
        j, je = nj / ev, np.sqrt(nj) / ev
        return f, fe, j, je

    def raw_methods(self, r, sel, lo, hi, x):
        """Both methods at raw threshold x for class [lo, hi): {"mirror": (fake fraction, err), "periph": (...),
        "rho": cones / jets of the class, "c": cones / jets of the reference class}."""
        return methods(self.raw_cum(r, sel, lo, hi, x), self.raw_cum(r, sel, *self.ref, x),
                       self.raw_cum(r, sel, lo, hi, x, mirror=True))

    def calib_methods(self, r, sel, lo, hi, T):
        """Both methods at calibrated threshold T for class [lo, hi), and the share of the cone estimate from raw bins
        below the completeness edge. The peripheral method is dropped (NaN) when that share is above MAX_INCOMPLETE in
        the class or in the reference: there P(pT_calib >= T | raw) is conditional on pT_calib >= 10 GeV and
        overestimates the cones (T = 10 GeV: cones / jets > 1)."""
        cls = self.calib_cum(r, sel, lo, hi, T)
        ref = self.calib_cum(r, sel, *self.ref, T)
        out = methods(cls[:4], ref[:4], self.calib_cum(r, sel, lo, hi, T, mirror=True)[:4])
        if not (cls[4] <= MAX_INCOMPLETE and ref[4] <= MAX_INCOMPLETE):
            out["periph"] = (np.nan, np.nan)
        out["incomplete_share"] = cls[4]
        out["jets"] = cls[2:4]
        return out

    # calibrated thresholds
    def raw_complete(self, r):
        """Raw pT above which the stored jet spectrum is complete: the COMPLETE_Q quantile of the raw pT of the jets in
        the lowest calibrated bin, all classes."""
        m = self.t[f"map_{r}"].sum(0)                                                 # (calib + 2, raw + 2)
        row = m[1]                                                                    # first calibrated bin (10-11 GeV)
        cdf = np.cumsum(row) / row.sum()
        k = int(np.searchsorted(cdf, COMPLETE_Q))
        return float(np.r_[-np.inf, self.raw_map_edges][k + 1]) if k + 1 <= len(self.raw_map_edges) else np.inf

    @staticmethod
    def map_class(lo, hi):
        """Index of the 20% class (of the raw vs calibrated map) that contains [lo, hi)."""
        for ic, (a, b) in enumerate(CENT20):
            if a <= lo and hi <= b:
                return ic
        raise ValueError(f"Class {lo}-{hi}% is not inside one 20% class of the raw vs calibrated map")

    def p_above(self, r, ic, T):
        """P(pT_calib >= T | raw) on the raw axis of the spectra (with flow), from the map of 20% class ic."""
        m = self.t[f"map_{r}"][ic]                                                    # (calib + 2, raw + 2)
        kc = np.searchsorted(np.r_[-np.inf, self.calib_edges], T - 1e-9)              # first calib bin with low edge >= T
        above, total = m[kc:].sum(0), m.sum(0)
        p_map = div(above, total)
        mc = np.r_[-np.inf, 0.5 * (self.raw_map_edges[1:] + self.raw_map_edges[:-1]), np.inf]
        p_map = np.where(total > 0, p_map, (mc >= T).astype(float))
        # spectra bin -> map bin containing its centre (outside the map axis: the flow bins)
        idx = np.searchsorted(self.raw_map_edges, self.centers, side="right")
        return p_map[np.clip(idx, 0, len(p_map) - 1)]

    def calib_cum(self, r, sel, lo, hi, T, mirror=False):
        """(F, F err, J, J err, incomplete share) per event above calibrated T: every raw bin of the cones and of the
        jets is weighted with P(pT_calib >= T | raw) of the map of the 20% class containing [lo, hi). For all jets
        this reproduces the direct count of the map (checked in summary)."""
        p = self.p_above(r, self.map_class(lo, hi), T)
        c = self.cone_counts(r, lo, hi, mirror)
        sc = self.scale(r, lo, hi)
        f = (c * p).sum() * sc
        fe = np.sqrt((c * p ** 2).sum()) * sc
        ev = self.events(lo, hi)
        jt = self.jets(r, sel, lo, hi)
        j, je = (jt * p).sum() / ev, np.sqrt((jt * p ** 2).sum()) / ev
        low = self.centers < self.complete[r]
        share = (c * p)[low].sum() * sc / f if f > 0 else np.nan
        return f, fe, j, je, share

    def mapped_all_check(self, r, ic, T):
        """Mapped vs direct all-jet count above T (the mapping check)."""
        lo, hi = CENT20[ic]
        p = self.p_above(r, ic, T)
        mapped = (self.jets(r, "all", lo, hi) * p).sum()
        m = self.t[f"map_{r}"][ic]
        kc = np.searchsorted(np.r_[-np.inf, self.calib_edges], T - 1e-9)
        return mapped, m[kc:].sum()


def frac(f, fe, j, je):
    v = div(f, j)
    e = v * np.sqrt(div(fe, f) ** 2 + div(je, j) ** 2) if f > 0 and j > 0 else np.nan
    return v, e


def methods(cls, ref, mir):
    """The two fake estimates from (F, F err, J, J err) of the class (cones), of the reference class (cones) and of the
    class (mirrored cones):
      mirror  F_mirror / J;
      periph  (rho - c) / (1 - c), rho = F / J of the class, c = F / J of the reference (the capture factor), rho and c
              independent: err^2 = (rho err / (1 - c))^2 + ((1 - rho) c err / (1 - c)^2)^2."""
    rho, c = frac(*cls), frac(*ref)
    out = {"mirror": frac(*mir), "rho": rho, "c": c, "periph": (np.nan, np.nan), "mirror_n": mir[0] / mir[1] ** 2 * mir[0]
           if mir[1] > 0 else 0.0}
    if np.isfinite(rho[0]) and np.isfinite(c[0]) and c[0] < 1:
        f = (rho[0] - c[0]) / (1 - c[0])
        out["periph"] = (f, np.sqrt((rho[1] / (1 - c[0])) ** 2 + ((1 - rho[0]) * c[1] / (1 - c[0]) ** 2) ** 2))
    return out


# Plot helpers
# ---------------------------------------------------------------------------------------------------------------------

def info(ax, lines, x=0.04, y=0.96, ha="left", fs=15):
    lines = [l for l in lines if l]
    lines[0] = rf"$\bf{{{title_bold(lines[0])}}}$"
    return ax.text(x, y, "\n".join(lines), transform=ax.transAxes, ha=ha, va="top", fontsize=fs, linespacing=1.35)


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

    def complete_line(self, r):
        return rf"Jet sample complete above raw $p_{{T}} = {self.fk.complete[r]:g}$ GeV (shaded below)"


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


def raw_thresholds(fk, r):
    """The raw thresholds of F0 / F1: every bin edge from the completeness edge to RAW_THR_MAX."""
    return fk.edges[(fk.edges >= np.floor(fk.complete[r])) & (fk.edges <= RAW_THR_MAX)]


def band(ax, x, v, e, col, lab, lw=1.8, **kw):
    ok = np.isfinite(v)
    ax.plot(x[ok], v[ok], color=col, linewidth=lw, label=lab, **kw)
    okb = ok & np.isfinite(e)
    ax.fill_between(x[okb], (v - e)[okb], (v + e)[okb], color=col, alpha=0.22, lw=0)


def plot_f0(c, r):
    """Cones x N_ind / in-time jets (the nominal selection) vs raw pT in 1 GeV bins per 20% class; bins independent.
    Standalone: no reference / capture-factor wording. Text and legend in a column right of the axes."""
    fk = c.fk
    hep.style.use("ATLAS")
    fig, ax = plt.subplots(figsize=(20, 10))
    k = 4                                                                             # 4 x 0.25 GeV = 1 GeV bins
    e = fk.edges[:len(fk.edges) - (len(fk.edges) - 1) % k][::k]
    xc = 0.5 * (e[1:] + e[:-1])
    sel = (e[:-1] >= fk.complete[r]) & (e[1:] <= RAW_THR_MAX)                         # complete jet sample
    s = "tw"

    def ratio(lo, hi):
        n = (len(e) - 1) * k
        cn = fk.cone_counts(r, lo, hi)[1:-1][:n].reshape(-1, k).sum(1)
        j = fk.jets(r, s, lo, hi)[1:-1][:n].reshape(-1, k).sum(1)
        v = div(cn * fk.n_ind(r), j)                                                  # one cone per event
        return np.where((cn > 0) & sel, v, np.nan)                                    # no cone in the bin: not drawn

    for i, (lo, hi) in enumerate(CENT20):
        ax.plot(xc, ratio(lo, hi), "o", color=COL20[i], markersize=11, label=f"{lo}-{hi}%")
    ax.set_xlim(fk.complete[r], RAW_THR_MAX)
    ax.set_ylim(0, 1)
    ax.set_xlabel(RAW_PT, fontsize=24)
    ax.set_ylabel(r"(Cones $\times\ N_{\mathrm{ind}}$) / jets", fontsize=24)
    ax.tick_params(labelsize=22)
    info(ax, ["Random-cone spectrum over the jets", *cone_lines(r)[1:], "Iterative UE subtraction", "with flow modulation",
              EVENT_LINES[0], r"Calibrated sEPD $Q$, no flow failure", r"$|v_{2}^{\mathrm{calo}}| < 0.48$",
              r"In-time jets, 1 GeV $p_{T}$ bins", "No cone in the bin: not drawn"], x=1.03, y=1.0, fs=21)
    ax.legend(loc="lower left", bbox_to_anchor=(1.02, -0.02), fontsize=21, frameon=False, handletextpad=0.3,
              labelspacing=0.25)
    c.header(ax, r)
    fig.subplots_adjust(left=0.08, right=0.68, bottom=0.12, top=0.94)
    c.save(fig, f"fakes/F0_cone_jet_ratio_{r}.png", adjust=False)


def method_lines(fk):
    return [r"Mirror: $N_{\mathrm{ind}}\,P(\mathrm{cone} \leq -x)\,/\,J(\geq x)$ (UE only, low: the UE is skewed up)",
            "Mirror rising with the threshold: the far negative tail, not UE fluctuations",
            rf"Peripheral: $(\rho - c)/(1 - c)$, $\rho$ = cones/jets, $c$ = cones/jets in {fk.ref[0]}-{fk.ref[1]}%"]


def plot_f1(c, r, s):
    """Fake fraction vs raw threshold per 10% class: mirror (left, log) and peripheral-calibrated (right, linear)."""
    fk = c.fk
    hep.style.use("ATLAS")
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(22, 9), gridspec_kw={"wspace": 0.2})
    xs = raw_thresholds(fk, r)
    for i, (lo, hi) in enumerate(CENT10):
        res = [fk.raw_methods(r, s, lo, hi, x) for x in xs]
        mv, me = (np.array([m["mirror"][k] for m in res]) for k in (0, 1))
        pv, pe = (np.array([m["periph"][k] for m in res]) for k in (0, 1))
        band(axl, xs, np.where((mv > 0) & (mv <= MIRROR_CLIP), mv, np.nan), me, COL10[i], f"{lo}-{hi}%")
        ref_part = fk.ref[0] <= lo and hi <= fk.ref[1]
        band(axr, xs, pv, pe, COL10[i], f"{lo}-{hi}%" + (" (in the reference)" if ref_part else ""),
             linestyle=":" if ref_part else "-")
    axl.set_yscale("log")
    axl.set_ylim(1e-7, MIRROR_YMAX)
    axr.set_ylim(-0.6, 1.6)
    for ax, title in ((axl, "Mirror"), (axr, "Peripheral-calibrated")):
        ax.axhline(1, color="gray", linestyle="--")
        ax.axhline(0, color="gray", linestyle=":")
        ax.set_xlim(xs[0], RAW_THR_MAX)
        ax.set_xlabel(r"Raw threshold $x$: " + RAW_PT)
        ax.set_ylabel("Fake fraction above $x$")
        ax.text(0.96, 0.95, title, transform=ax.transAxes, ha="right", va="top", fontsize=20, fontweight="bold")
    info(axl, [f"Fake fraction, {SEL_LABEL[s].lower()}", *cone_lines(r)[1:], SUB_LINE, *EVENT_LINES, *method_lines(fk),
               "Band: Poisson errors"], fs=12, y=0.86)
    axl.legend(loc="lower left", fontsize=13, frameon=False, ncol=3)
    axr.legend(loc="lower right", fontsize=13, frameon=False, ncol=2)
    c.header(axr, r)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.12, top=0.94)
    c.save(fig, f"fakes/F1_fake_frac_raw_{r}_{s}.png", adjust=False)


def plot_f2(c, r, s):
    """Fake fraction vs calibrated threshold per 20% class: mirror (left, log) and peripheral-calibrated (right)."""
    fk = c.fk
    hep.style.use("ATLAS")
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(22, 9), gridspec_kw={"wspace": 0.2})
    T = np.array(CALIB_THR, dtype=float)
    for i, (lo, hi) in enumerate(CENT20):
        res = [fk.calib_methods(r, s, lo, hi, t) for t in CALIB_THR]
        off = (i - 1) * 0.5
        mv, me = (np.array([m["mirror"][k] for m in res]) for k in (0, 1))
        ok = np.isfinite(mv) & (mv > 0) & (mv <= MIRROR_CLIP)
        axl.errorbar(T[ok] + off, mv[ok], yerr=me[ok], fmt="o", color=COL20[i], markersize=8, capsize=0, elinewidth=1.6,
                     label=f"{lo}-{hi}%")
        # no mirrored cone above T: one cone as the limit
        lim = np.array([fk.scale(r, lo, hi) / m["jets"][0] if m["jets"][0] > 0 else np.nan for m in res])
        up = ~ok & np.isfinite(lim)
        axl.plot(T[up] + off, lim[up], "v", color=COL20[i], markersize=8, mfc="none")
        for t_, m, vv in zip(T, res, mv):
            if np.isfinite(m["incomplete_share"]) and m["incomplete_share"] > 0.05 and np.isfinite(vv) and vv > 0:
                axl.annotate("*", (t_ + off, vv), textcoords="offset points", xytext=(6, 2), fontsize=16, color=COL20[i])
        if fk.ref[0] <= lo and hi <= fk.ref[1]:
            continue                                                                  # 0 by construction
        pv, pe = (np.array([m["periph"][k] for m in res]) for k in (0, 1))
        okp = np.isfinite(pv)
        axr.errorbar(T[okp] + off, pv[okp], yerr=pe[okp], fmt="o", color=COL20[i], markersize=8, capsize=0, elinewidth=1.6,
                     label=f"{lo}-{hi}%")
    axl.set_yscale("log")
    axl.set_ylim(1e-7, MIRROR_YMAX)
    axr.set_ylim(-0.6, 1.6)
    for ax, title in ((axl, "Mirror"), (axr, "Peripheral-calibrated")):
        ax.axhline(1, color="gray", linestyle="--")
        ax.axhline(0, color="gray", linestyle=":")
        ax.set_xlim(7, 43)
        ax.set_xlabel(r"Calibrated threshold $T$: $p_{T}^{\mathrm{calib}} \geq T$ [GeV]")
        ax.set_ylabel("Fake fraction above $T$")
        ax.text(0.96, 0.95, title, transform=ax.transAxes, ha="right", va="top", fontsize=20, fontweight="bold")
    info(axl, [f"Fake fraction, {SEL_LABEL[s].lower()}", *cone_lines(r)[1:], SUB_LINE, *EVENT_LINES, *method_lines(fk),
               r"Cones mapped with $P(p_{T}^{\mathrm{calib}} \geq T\,|\,p_{T}^{\mathrm{raw}})$ of the jets",
               "Open triangles: one cone (none above T); *: > 5% from incomplete raw bins; > 30 not drawn",
               "Peripheral: shown only with < 5% from incomplete raw bins"], fs=12, y=0.86)
    axl.legend(loc="lower left", fontsize=14, frameon=False, ncol=3)
    axr.legend(loc="lower right", fontsize=14, frameon=False)
    c.header(axr, r)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.12, top=0.94)
    c.save(fig, f"fakes/F2_fake_frac_calib_{r}_{s}.png", adjust=False)


def plot_f3(c, r):
    fk = c.fk
    hep.style.use("ATLAS")
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(22, 9), gridspec_kw={"wspace": 0.25})
    m = fk.t[f"map_{r}"][0][1:-1, 1:-1]
    im = axl.pcolormesh(fk.calib_edges, fk.raw_map_edges, np.where(m > 0, m, np.nan).T, cmap="viridis",
                        norm=matplotlib.colors.LogNorm(), rasterized=True)
    fig.colorbar(im, ax=axl, pad=0.01).set_label("Jets")
    axl.axhline(fk.complete[r], color="red", linestyle="--", linewidth=1.8)
    axl.plot([10, 110], [10, 110], color="0.4", linestyle=":", linewidth=1.5)
    axl.set_xlabel(r"$p_{T}^{\mathrm{calib}}$ [GeV]")
    axl.set_ylabel(f"Jet {RAW_PT}")
    axl.set_xlim(10, 60)
    axl.set_ylim(0, 50)
    info(axl, ["Jets, 0-20%", f"Dashed: complete above raw {fk.complete[r]:g} GeV", "Dotted: raw = calibrated"], fs=14)
    for i, T in enumerate(CALIB_THR):
        p = fk.p_above(r, 0, T)
        ok = (fk.centers > -5) & (fk.centers < 60)
        axr.plot(fk.centers[ok], p[ok], color=plt.cm.viridis(i / (len(CALIB_THR) - 1)), linewidth=1.8, label=rf"$T$ = {T} GeV")
    axr.axvspan(-5, fk.complete[r], color="0.85", lw=0, zorder=0)
    axr.set_xlim(-5, 60)
    axr.set_ylim(0, 1.45)
    axr.set_xlabel(RAW_PT)
    axr.set_ylabel(r"$P(p_{T}^{\mathrm{calib}} \geq T\,|\,p_{T}^{\mathrm{raw}})$")
    info(axr, ["Raw to calibrated mapping, 0-20%", "From the jets (shaded: conditional on", r"$p_{T}^{\mathrm{calib}} \geq 10$ GeV)"], fs=14)
    axr.legend(loc="upper right", fontsize=14, frameon=False, ncol=2)
    c.header(axr, r)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.12, top=0.94)
    c.save(fig, f"fakes/F3_calib_map_{r}.png", adjust=False)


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

    def row(r, s, kind, thr, lo, hi, m, f, j):
        return {"radius": r, "jets": s, "threshold_type": kind, "threshold": thr, "cent_lo": lo, "cent_hi": hi,
                "jets_per_event": j[0], "jets_err": j[1], "cones_per_event": f[0], "cones_err": f[1],
                "cones_over_jets": m["rho"][0], "cones_over_jets_err": m["rho"][1],
                "capture_factor_ref": m["c"][0], "capture_factor_ref_err": m["c"][1],
                "fake_frac_periph": m["periph"][0], "fake_frac_periph_err": m["periph"][1],
                "fake_frac_mirror": m["mirror"][0], "fake_frac_mirror_err": m["mirror"][1],
                "ref_cent_lo": fk.ref[0], "ref_cent_hi": fk.ref[1]}

    for r in RADII:
        for s in SELS:
            for lo, hi in CENT10 + CENT20:
                for x in (7, 8, 10, 12, 14, 16, 18, 20, 25, 30, 35, 40):
                    f = fk.raw_cum(r, s, lo, hi, x)
                    rw = row(r, s, "raw", x, lo, hi, fk.raw_methods(r, s, lo, hi, x), f[:2], f[2:4])
                    rw.update({"complete": x >= fk.complete[r], "incomplete_share": ""})
                    rows.append(rw)
            for lo, hi in CENT20:
                for T in CALIB_THR:
                    f = fk.calib_cum(r, s, lo, hi, T)
                    m = fk.calib_methods(r, s, lo, hi, T)
                    rw = row(r, s, "calib", T, lo, hi, m, f[:2], f[2:4])
                    rw.update({"complete": "", "incomplete_share": m["incomplete_share"]})
                    rows.append(rw)
    with (out / "fake_fraction.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"Saved: {out / 'fake_fraction.csv'}")
    rows = []
    for r in RADII:
        for lo, hi in CENT10 + CENT20 + ((0, 60),):
            st = fk.cone_stats(r, lo, hi)
            rows.append({"radius": r, "cent_lo": lo, "cent_hi": hi, **st, "raw_complete": fk.complete[r]})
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
        print(f"{r}: cones kept {fk.cones(r, 0, N_CENT).sum():,.0f}, cut by |eta| {t[f'etacut_{r}'].sum():,.0f}, "
              f"outside the vertex range {t[f'outrange_{r}'].sum():,.0f}; raw pT complete above {fk.complete[r]:g} GeV")
        m = t[f"map_{r}"].sum(0)[1:-1, 1:-1]
        cc = 0.5 * (fk.calib_edges[1:] + fk.calib_edges[:-1])
        rc = 0.5 * (fk.raw_map_edges[1:] + fk.raw_map_edges[:-1])
        below = m[cc[:, None] < rc[None, :] - 1.0].sum()
        print(f"  jets with pT_calib < raw pT - 1 GeV: {below:,.0f} of {m.sum():,.0f}")
        for ic in range(3):
            for T in (15, 30):
                mp, d = fk.mapped_all_check(r, ic, T)
                print(f"  mapping check {CENT20[ic][0]}-{CENT20[ic][1]}%, T = {T}: mapped {mp:,.0f}, direct {d:,.0f} ({mp / d:.4f})")
    for r in RADII:
        print(f"{r}: fake fraction above raw 10 / 15 GeV (all jets): mirror | peripheral-calibrated (ref {fk.ref[0]}-{fk.ref[1]}%)")
        for lo, hi in CENT10:
            cols = []
            for x in (10, 15):
                m = fk.raw_methods(r, "all", lo, hi, x)
                cols.append(f"{m['mirror'][0]:.1e} | {m['periph'][0]:+.3f} +- {m['periph'][1]:.3f}")
            print(f"  {lo:2d}-{hi:2d}%  " + "    ".join(cols))
    lumi = pr["lumi"]
    return float(np.nansum(lumi)) if np.isfinite(lumi).any() else None


def main():
    parser = argparse.ArgumentParser(description="Random cones vs jets: rough fake jet fraction (tasks/jet-random-cone-fakes.md)")
    parser.add_argument("-f", "--file", type=Path, default=Path("/sphenix/user/anarde/sEPD-Study/jetRCone/12-10-26/test.list"),
                        help="List of Jet-RCone ROOT files named <run>.root (default: %(default)s)")
    parser.add_argument("-l", "--lumi-list", type=Path, default=Path("/sphenix/user/anarde/sEPD-Study/f4a_bkgsub/12-08-26/test.list"),
                        help="List of the f4a hist files <run>.root, for hLuminosity and the event count (default: %(default)s)")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("/sphenix/user/anarde/sEPD-Study/plots/Jet-Ana/jet_rcone"),
                        help="Output directory (default: %(default)s)")
    parser.add_argument("--runs", nargs="*", type=int, help="Specific run number(s) (default: all runs in the list)")
    parser.add_argument("--ref-cent", nargs=2, type=int, default=list(REF_DEFAULT), metavar=("LO", "HI"),
                        help="Reference class of the peripheral-calibrated method, fakes assumed 0 there; must lie in one "
                             "20%% class (default: %(default)s)")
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

    Fakes.map_class(*args.ref_cent)                                                   # the reference must lie in one 20% class
    fk = Fakes(inputs, args.ref_cent)
    c = Ctx(fk, inputs, None, args.output_dir, args.save_pdf)
    c.lumi = summary(c)
    plot_c2(c)
    plot_r1(c)
    for r in RADII:
        plot_c1(c, r)
        plot_c3(c, r)
        plot_s1(c, r)
        plot_f0(c, r)
        plot_f3(c, r)
        for s in SELS:
            plot_f1(c, r, s)
            plot_f2(c, r, s)
    timer("plots")
    write_csvs(c)
    timer("csv")


if __name__ == "__main__":
    main()
