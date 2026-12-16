// Random cones vs anti-kt jets on the iter flow-subtracted towers, for a rough fake jet fraction
// (tasks/jet-random-cone-fakes.md)
//
// Reads the f4a_bkgsub trees made with --do-rcone (12-08-26 on): one random cone per radius per event
// (rcone_r0X_*: RandomConeValidation, the TOWERINFO_CALIB_*_SUB1 towers of the iter chain, flow modulated with the sEPD
// Psi_2) and the iter jets, R = 0.2 and 0.3.
//
// Event selection, as the iter jets of Jet-V2 (so the cone events are the v2 events): |z| < 10 cm, centrality 0-60 %,
// Good Calo-Cent (the Calo-MBD cut, JetEventSel::CaloMBDCut), calibrated sEPD event plane (ep_status 0, finite n = 2 Q of
// both arms: the iter subtraction takes Psi_2 from the sEPD without checking its calibration), no flow failure of the iter
// subtraction, and |calo_v2_iter| < calo_v2_max (default 0.48). The calo v2 cut events fill separate hists (_v2cut), so
// "without the cut" is the sum and needs no rerun.
//
// Cones and jets share the acceptance |eta| < 0.9 (R = 0.2) or 0.8 (R = 0.3), as Jet-V2; both are already inside the
// vertex-dependent range where the cone or jet fits in all three calorimeters (JetUtils::get_valid_eta_range: the cones
// are thrown in it, the tree jets are cut on it). Jets: E > 0 and finite raw pT, calibrated pT and eta.
//
// pT: the cone pT is UE-subtracted but has no jet energy scale correction, so the jets are compared at their raw pT
// (pt_iter_r0X, UE-subtracted, no JES). Cone and jet raw pT share one axis (0.25 GeV bins, -30 - 120 GeV). The tree holds
// jets with calibrated pT >= 10 GeV only, so the raw jet spectrum is complete only above the raw pT where that cut is
// fully efficient (about 7 GeV, Jet-Dijet --jet-pt-raw-min); h2JetCalibRawPt maps raw to calibrated pT.
//
// Calibrated pT (with the JES file; "none": no cone calibrated hists): the legacy JES of JetCalib (coresoftware
// offline/packages/jetbase/JetCalib.cc, z- and eta-dependent as in HIJetReco.C), calibrated pT = f_{z bin, eta bin}(raw
// pT), the TF1s JES_Calib_Func_R0X_Z<iz>[_Eta<ie>] of the CDB file JES_Calib_Default the trees were made with. Each cone
// is calibrated like a jet of its raw pT at its own eta and the event vertex. The jets fill their stored pt_calib (that
// is f of their raw pT: hJesClosure counts the jets where recomputing it disagrees, must be 0); the tree keeps jets with
// pt_calib >= 10 GeV, so the calibrated jet spectrum is complete from 10 GeV. f has poles at negative pT (R = 0.2: -11.6
// to -19 GeV), so only cones with raw pT > 0 are calibrated; the mirrored cones (raw pT < 0) are calibrated at |raw pT|.
// The cones not calibrated go to the underflow, so both cone hists hold every cone.
//
// Normalization (in the plot script): the selected events of a centrality bin (hCentrality) give jets per event; the
// cones are one per event inside the acceptance, so the cone pT distribution divided by its number of cones is a
// probability per cone. The number of independent cones per event is about 2 pi Delta_eta / (pi R^2), with Delta_eta the
// width of the allowed cone-centre range (the vertex range intersected with |eta| < eta_max), whose mean per centrality
// bin is pDetaAcc. Fake jets per event ~ P(cone pT) x 2 Delta_eta / R^2.
//
// Jet timing (with both timing files, as Jet-V2, tasks/jet-dijet-timing-iter.md): t_corr = t - t0 - f(clamp(x)); the
// in-time jets fill copies of the jet hists (_tw). The cones have no timing cut.
//
// Cone time (trees from 12-14-26 on, rcone_r0X_sub1_t; older trees: no cone time hists): the energy-weighted time of the
// subtracted cone towers above 0.1 GeV, as the jet time (RandomConeMaker). Selected events, cones in the acceptance: cone
// time - MBD t0 vs subtracted cone pT per 20 % class (no f(x) correction); cones without a time (no tower above
// 0.1 GeV) fill hConeNoTimePt instead. The jets passing the cuts get the same (h2JetTimePt: t_iter - t0 vs raw pT, all
// jets, no f(x); hJetNoTimePt), for comparing the distributions.
//
// Corrected cone time (cone time and both timing files): the cones get the jets' timing cut. t_corr = t - t0 -
// f(clamp(x)) with x = OHCal energy / energy of the subtracted cone (rcone_r0X_sub1_ohcal_energy / _sub1_energy, as the
// jet ohcal_frac of FastJetAlgoSub: the OHCal constituents' energy over the jet energy, subtracted towers). Selected
// events: corrected time vs raw pT per 20 % class for the cones and the jets (h2ConeTimeCorrPt, h2JetTimeCorrPt; no
// time or no finite x: not filled), and the in-time cones per event class (h2ConeSubPtCent_tw, as h2JetRawPtCent_tw;
// cones without a time or a finite x are not in time), so 1 - in time / all is the fraction cut for both. The in-time
// cones also fill copies of the calibrated and mirrored calibrated cone hists (h2ConeSubCalibPtCent_tw,
// h2ConeMirrorCalibPtCent_tw; JES file) and of the cone pT vs Delta phi per 10 % class (h2ConeSubPtDphi_..._tw), for
// comparing in-time cones with in-time jets everywhere (from 12-16-26).
//
// Vector-sum cone pT (trees with rcone_r0X_sub1_pt_vec; older trees: no such hists): rcone_r0X_sub1_pt is the signed
// scalar sum of the tower ET, the jet pT the magnitude of the summed momentum vector. pt_vec = |sum of the tower ET
// vectors| is the cone pT as a jet's (never negative). h2ConeSubPtVecCent (and _tw with the cone timing cut) as
// h2ConeSubPtCent, and with the JES file h2ConeSubVecCalibPtCent (calibrated at pt_vec). As the jets (pass_jet), only
// cones with energy > 0: a cone of negative energy sum has pt_vec ~ |scalar pT|, so without the cut the negative side
// would fold onto the positive one. Cones with energy <= 0 (and pt_vec = 0 in the calibrated hist) go to the
// underflow, so every hist still holds every cone.
//
// Cones vs the event plane (tasks/jet-v2-bias.md, Step 1; selected events only): Delta phi = |phi_cone - Psi_2| folded
// into [0, pi/2], with Psi_2 = atan2(qy, qx) / 2 of the flattened n = 2 Q of the sEPD North+South (qx_NS: the plane of
// the iter flow subtraction), and of each arm (qx_S, qx_N) as a cross-check. <cone pT> vs (centrality, Delta phi) for
// the subtracted cone (the modulation left after the flow subtraction) and the unsubtracted cone (the full UE
// modulation), and the subtracted cone pT vs Delta phi per 10 % class (the width and the tails in- vs out-of-plane).
// Events whose NS Q is missing or not finite fill none of these (hPsiNSBadCent); the selection is unchanged.
//
// One output file per input (a job chunk of one run): all hists merge with hadd.

// -- utils
#include "myUtils.C"
#include "JetEventSel.h"  // Calo-MBD cut, jet timing (shared with Jet-V2)

// ====================================================================
// Standard C++ Includes
// ====================================================================
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// ====================================================================
// ROOT Includes
// ====================================================================
#include <TChain.h>
#include <TF1.h>
#include <TFile.h>
#include <TH1.h>
#include <TH2.h>
#include <TProfile.h>
#include <TProfile2D.h>
#include <TROOT.h>

// ====================================================================
// The Analysis Class
// ====================================================================
class JetRCone
{
 public:
  JetRCone(std::string input_file, std::string calo_mbd_file, long long events, std::string output_dir)
    : m_input_file(std::move(input_file))
    , m_calo_mbd_file(std::move(calo_mbd_file))
    , m_events_to_process(events)
    , m_output_dir(std::move(output_dir))
  {
  }

  void run()
  {
    m_calo_mbd.load(m_calo_mbd_file, m_sigma_cut);
    setup_timing();
    setup_jes();
    setup_chain();
    init_hists();
    process_events();
    save_results();
  }

  void set_sigma_cut(double sigma) { m_sigma_cut = sigma; }
  // Skip events with |calo_v2_iter| >= v2_max into the _v2cut hists; <= 0: no cut
  void set_calo_v2_max(double v2_max) { m_calo_v2_max = v2_max; }
  // Timing correction f(x) and window CSVs (as Jet-V2); both "none" (or empty): no timing hists
  void set_timing_files(std::string corr_file, std::string window_file)
  {
    m_timing_corr_file = std::move(corr_file);
    m_timing_window_file = std::move(window_file);
  }
  // JES file of the legacy JetCalib method; "none" (or empty): no cone calibrated hists
  void set_jes_file(std::string jes_file) { m_jes_file = std::move(jes_file); }

  // The JES of the f4a_bkgsub trees (calo003, every Run 3 Au+Au run; from the 12-08-26 production log)
  static constexpr const char *m_jes_default =
      "/cvmfs/sphenix.sdcc.bnl.gov/calibrations/sphnxpro/cdb/JES_Calib_Default/0b/08/0b0822d756de4bfc5c3793e6db0716c4_JES_Calib_Default_47289-53864_v6.root";

 private:
  // Event selection
  static constexpr double m_zvtx_max = 10;  /*cm*/
  static constexpr double m_cent_max = 60;  /*%, centrality in [0, m_cent_max)*/

  // Centrality axis: 1 % bins centred on the integer percentiles 0 ... 59
  static constexpr int m_bins_cent = 60;
  static constexpr double m_cent_low = -0.5;
  static constexpr double m_cent_high = 59.5;

  // Raw pT axis shared by the subtracted cones and the jets: 0.25 GeV bins, -30 - 120 GeV
  static constexpr int m_bins_pt = 600;
  static constexpr double m_pt_low = -30;
  static constexpr double m_pt_high = 120;
  // Unsubtracted cone pT: 0.5 GeV bins, -30 - 150 GeV (negative tower sums in peripheral events; 0 - 150 until 12-14-26)
  static constexpr int m_bins_pt_unsub = 360;
  static constexpr double m_pt_unsub_low = -30;
  static constexpr double m_pt_unsub_high = 150;
  // Raw vs calibrated jet pT: calibrated 1 GeV bins 10 - 110 GeV, raw 0.5 GeV bins -10 - 110 GeV
  static constexpr int m_bins_pt_calib = 100;
  static constexpr double m_pt_calib_low = 10;
  static constexpr double m_pt_calib_high = 110;
  static constexpr int m_bins_pt_raw_map = 240;
  static constexpr double m_pt_raw_map_low = -10;
  static constexpr double m_pt_raw_map_high = 110;
  // Calibrated pT of the cones and jets: 0.25 GeV bins, 0 - 200 GeV (raw 120 GeV ~ calibrated 165 GeV); the cones that
  // are not calibrated are filled at m_pt_not_calib (underflow)
  static constexpr int m_bins_pt_cal = 800;
  static constexpr double m_pt_cal_high = 200;
  static constexpr double m_pt_not_calib = -1;
  // vector-sum cone pT of the cones with energy <= 0 (cut as the jets): the underflow of the raw pT axis
  static constexpr double m_pt_vec_cut = m_pt_low - 1;
  // Cone time - MBD t0: 0.25 ns bins, -20 - 20 ns
  static constexpr int m_bins_dt = 160;
  static constexpr double m_dt_low = -20;
  static constexpr double m_dt_high = 20;

  // Legacy JES of JetCalib: 5 z bins (|z| < 30, -60 - -30, 30 - 60, |z| > 60 cm, no vertex) x 4 eta bins (z bins 0-2
  // only, R <= 0.4); calibrated pT recomputed for the tree jets must agree with pt_calib to this relative tolerance
  static constexpr size_t m_jes_n_z = 5;
  static constexpr size_t m_jes_n_eta = 4;
  static constexpr size_t m_jes_n_z_eta = 3;
  static constexpr double m_jes_r_eta_max = 0.4;
  static constexpr double m_jes_closure_tol = 1e-5;
  using JesFuncs = std::array<std::array<TF1 *, m_jes_n_eta>, m_jes_n_z>;
  // Cone position QA
  static constexpr int m_bins_eta = 100;
  static constexpr double m_eta_axis = 1;
  static constexpr int m_bins_phi = 64;

  // Cones vs the event plane: Delta phi = |phi_cone - Psi_2| folded into [0, pi/2]
  static constexpr int m_bins_dphi = 16;
  static constexpr double m_dphi_high = std::numbers::pi / 2;
  // 10 % centrality classes of the cone pT vs Delta phi distributions
  static constexpr size_t m_n_cent10 = 6;
  static constexpr double m_cent10_width = 10;

  // 20 % centrality classes of the raw vs calibrated pT map
  static constexpr std::array<double, 4> m_qa_cent_edges = {0, 20, 40, 60};
  static constexpr size_t m_n_qa_cent = m_qa_cent_edges.size() - 1;

  // Radii with the jet |eta| cut of Jet-V2 / Jet-Anav3 / Jet-Dijet
  static constexpr size_t m_n_radii = 2;
  static constexpr std::array<const char *, m_n_radii> m_radius_tag = {"r02", "r03"};
  static constexpr std::array<double, m_n_radii> m_radius = {0.2, 0.3};
  static constexpr std::array<double, m_n_radii> m_jet_eta_max = {0.9, 0.8};

  // sEPD arms (the order of the Q branches); index 0 of each Q vector is n = 2
  static constexpr size_t N_ARMS = 2;
  static constexpr std::array<const char *, N_ARMS> m_arm_tag = {"S", "N"};
  static constexpr size_t m_q_index_n2 = 0;

  // Event planes of the cone vs Psi_2 hists: North+South (the plane of the iter subtraction), South, North
  enum Plane : std::uint8_t
  {
    PLANE_NS,
    PLANE_S,
    PLANE_N,
    N_PLANES
  };
  static constexpr std::array<const char *, N_PLANES> m_plane_tag = {"NS", "S", "N"};

  // ep_status of GlobalQA
  static constexpr int m_ep_calibrated = 0;

  // Calorimeter geometry of JetUtils (packages/sepdvalidation/JetUtils.h): effective radius and z of the edges [cm]
  struct CaloEdge
  {
    double r;
    double z_max;
  };
  static constexpr std::array<CaloEdge, 3> m_calo_edges = {{{93.5, 130.23}, {127.503, 170.299}, {225.87, 301.683}}};
  // Tolerance of the cone eta range check
  static constexpr double m_eta_range_tol = 1e-6;

  // Event classes after the flow-failure cut: selected, cut by calo v2
  enum EvClass : std::uint8_t
  {
    SEL,
    V2CUT,
    N_EV_CLASSES
  };
  static constexpr std::array<const char *, N_EV_CLASSES> m_class_suffix = {"", "_v2cut"};

  struct JetData
  {
    std::vector<double> *pt{nullptr};          // NOLINT(misc-non-private-member-variables-in-classes) raw (UE-subtracted, no JES)
    std::vector<double> *pt_calib{nullptr};    // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<double> *e{nullptr};           // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<double> *eta{nullptr};         // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<double> *t{nullptr};           // NOLINT(misc-non-private-member-variables-in-classes) jet time (timing only)
    std::vector<double> *ohcal_frac{nullptr};  // NOLINT(misc-non-private-member-variables-in-classes) (timing only)
  };

  struct ConeData
  {
    double eta{0};      // NOLINT(misc-non-private-member-variables-in-classes)
    double phi{0};      // NOLINT(misc-non-private-member-variables-in-classes)
    double pt{0};       // NOLINT(misc-non-private-member-variables-in-classes) unsubtracted towers
    double pt_sub{0};   // NOLINT(misc-non-private-member-variables-in-classes) iter flow-subtracted towers
    double t_sub{0};    // NOLINT(misc-non-private-member-variables-in-classes) time of the subtracted cone [ns], NaN if none
    double e_sub{0};        // NOLINT(misc-non-private-member-variables-in-classes) energy of the subtracted cone (timing)
    double ohcal_e_sub{0};  // NOLINT(misc-non-private-member-variables-in-classes) its OHCal part (timing)
    double pt_vec_sub{0};   // NOLINT(misc-non-private-member-variables-in-classes) vector-sum pT of the subtracted cone
  };

  struct EventData
  {
    int run{0};
    int event{0};
    double zvtx{0};
    double centrality{0};
    double emcal_energy{0};
    double ihcal_energy{0};
    double ohcal_energy{0};
    double mbd_charge_south{0};
    double mbd_charge_north{0};
    int ep_status{-1};
    bool is_flow_failure{false};
    float calo_v2{0};
    float t0{0};  // MBD t0 (jet timing or cone time only)
    std::array<std::vector<float> *, N_ARMS> qx{};
    std::array<std::vector<float> *, N_ARMS> qy{};
    std::array<std::vector<float> *, N_ARMS> qx_rec{};
    std::array<std::vector<float> *, N_ARMS> qy_rec{};
    std::array<std::vector<float> *, N_ARMS> qx_raw{};
    std::array<std::vector<float> *, N_ARMS> qy_raw{};
    std::vector<float> *qx_NS{nullptr};  // flattened North+South Q (the plane of the iter subtraction)
    std::vector<float> *qy_NS{nullptr};
    std::array<JetData, m_n_radii> jets{};
    std::array<ConeData, m_n_radii> cones{};
  };

  // Per radius
  struct RadiusHists
  {
    // [event class]: cones inside the acceptance and jets passing the cuts, vs centrality
    std::array<TH2 *, N_EV_CLASSES> h2ConeSubPtCent{};    // subtracted cone pT (the fake jet candidate)
    std::array<TH2 *, N_EV_CLASSES> h2ConeSubPtCent_tw{};  // in-time cones (cone time and timing files)
    // vector-sum cone pT (trees with pt_vec): all cones, in-time cones (cone timing cut), calibrated (JES file)
    std::array<TH2 *, N_EV_CLASSES> h2ConeSubPtVecCent{};
    std::array<TH2 *, N_EV_CLASSES> h2ConeSubPtVecCent_tw{};
    std::array<TH2 *, N_EV_CLASSES> h2ConeSubVecCalibPtCent{};
    std::array<TH2 *, N_EV_CLASSES> h2ConeUnsubPtCent{};  // unsubtracted cone pT
    std::array<TH2 *, N_EV_CLASSES> h2JetRawPtCent{};     // jet raw pT
    std::array<TH2 *, N_EV_CLASSES> h2JetRawPtCent_tw{};  // in-time jets (timing only)
    std::array<TProfile *, N_EV_CLASSES> pDetaAcc{};      // width of the allowed cone-centre eta range per event
    // Selected events: subtracted background in the cone, <unsub - sub pT>; cones outside |eta| < eta_max; cones outside
    // the vertex eta range (should be 0); cone position
    TProfile *pConeBkgPt{nullptr};
    TH1 *hConeEtaCutCent{nullptr};
    TH1 *hConeOutOfRangeCent{nullptr};
    TH2 *h2ConeEtaPhi{nullptr};
    // Selected events: raw vs calibrated jet pT per 20 % class
    std::array<TH2 *, m_n_qa_cent> h2JetCalibRawPt{};
    // Selected events, cones in the acceptance vs Psi_2 [plane]: <cone pT> vs (centrality, Delta phi), subtracted and
    // unsubtracted; subtracted cone pT vs Delta phi (NS plane) per 10 % class
    std::array<TProfile2D *, N_PLANES> p2ConeSubPtDphi{};
    std::array<TProfile2D *, N_PLANES> p2ConeUnsubPtDphi{};
    std::array<TH2 *, m_n_cent10> h2ConeSubPtDphi{};
    std::array<TH2 *, m_n_cent10> h2ConeSubPtDphi_tw{};  // in-time cones (cone time and timing files)
    // Calibrated pT [event class] vs centrality: jets (stored pt_calib, all and in time); with the JES file, the
    // subtracted cones (raw pT > 0) and the mirrored cones (raw pT < 0, calibrated at |raw pT|), the others in the
    // underflow
    std::array<TH2 *, N_EV_CLASSES> h2JetCalibPtCent{};
    std::array<TH2 *, N_EV_CLASSES> h2JetCalibPtCent_tw{};
    std::array<TH2 *, N_EV_CLASSES> h2ConeSubCalibPtCent{};
    std::array<TH2 *, N_EV_CLASSES> h2ConeMirrorCalibPtCent{};
    std::array<TH2 *, N_EV_CLASSES> h2ConeSubCalibPtCent_tw{};     // in-time cones (cone time and timing files)
    std::array<TH2 *, N_EV_CLASSES> h2ConeMirrorCalibPtCent_tw{};
    // With the JES file, selected events: raw vs calibrated cone pT (0-60 %, the cone version of h2JetCalibRawPt);
    // the JES closure on the jets (checked, disagreeing)
    TH2 *h2ConeCalibRawPt{nullptr};
    TH1 *hJesClosure{nullptr};
    // With the cone time, selected events, cones in the acceptance: cone time - t0 vs subtracted cone pT per 20 % class;
    // subtracted pT of the cones without a time (0-60 %)
    std::array<TH2 *, m_n_qa_cent> h2ConeTimePt{};
    TH1 *hConeNoTimePt{nullptr};
    // The same for the jets passing the cuts (raw pT, all jets)
    std::array<TH2 *, m_n_qa_cent> h2JetTimePt{};
    TH1 *hJetNoTimePt{nullptr};
    // With the cone time and the timing files, selected events: corrected time t - t0 - f(x) vs raw pT per 20 % class
    std::array<TH2 *, m_n_qa_cent> h2ConeTimeCorrPt{};
    std::array<TH2 *, m_n_qa_cent> h2JetTimeCorrPt{};
  };

  enum EventBin : std::uint8_t
  {
    ENTRIES,
    ZVTX,
    CENT,
    CALOMBD,
    EP,
    NO_FLOW_FAIL,
    CALO_V2,  // the selected events
    N_EVENT_BINS
  };

  // --- Configuration ---
  std::string m_input_file;
  std::string m_calo_mbd_file;
  long long m_events_to_process;
  std::string m_output_dir;
  double m_sigma_cut{3.5};
  double m_calo_v2_max{0.48};
  std::string m_timing_corr_file{"none"};
  std::string m_timing_window_file{"none"};
  std::vector<JetEventSel::Timing> m_timing;  // per radius, empty without timing files
  bool m_has_timing{false};
  std::string m_jes_file{m_jes_default};
  std::array<JesFuncs, m_n_radii> m_jes{};                // per radius, null without the JES file
  std::map<std::string, std::unique_ptr<TF1>> m_jes_funcs;  // owns the JES functions, by name
  bool m_has_jes{false};
  bool m_has_cone_time{false};  // trees with rcone_r0X_sub1_t
  bool m_has_cone_tcorr{false};  // cone time and the timing files: corrected cone time and the cone timing cut
  bool m_has_cone_ptvec{false};  // trees with rcone_r0X_sub1_pt_vec

  // --- State ---
  EventData m_event_data;
  std::unique_ptr<TChain> m_chain;
  JetEventSel::CaloMBDCut m_calo_mbd;

  // Event hists
  TH1 *m_hEvent{nullptr};
  std::array<TH1 *, N_EV_CLASSES> m_hCentrality{};  // selected events, calo v2 cut events
  TH2 *m_h2EPStatusCent{nullptr};
  TH1 *m_hFlowFailCent{nullptr};
  TH2 *m_h2CaloV2Cent{nullptr};  // no flow failure, before the calo v2 cut
  TH1 *m_hPsiNSBadCent{nullptr};  // selected events without a finite NS Q: no cone vs Psi_2 entries

  std::array<RadiusHists, m_n_radii> m_hists{};

  std::map<std::string, std::unique_ptr<TH1>> m_hists_all;  // owns every hist, saved by name

  // --- Helpers ---
  void setup_timing();
  void setup_jes();
  static size_t jes_z_bin(float zvtx);
  static size_t jes_eta_bin(size_t z_bin, float eta, float radius);
  float jes_calib(size_t ir, float pt, float zvtx, float eta) const;
  void setup_chain();
  void init_hists();
  bool check_CaloMBD() const;
  bool q_finite() const;
  std::array<double, N_PLANES> event_planes(bool &ok) const;
  static double fold_dphi(double phi, double psi);
  void check_run() const;
  void fill_cone(size_t ir, EvClass cls, const std::array<double, N_PLANES> *psi);
  void fill_jets(size_t ir, EvClass cls);
  bool pass_jet(const JetData &jd, size_t j, size_t ir) const;
  void process_events();
  void save_results() const;
  static std::pair<double, double> vertex_eta_range(double zvtx, double radius);
  static int qa_cent_class(double cent);

  template <typename T, typename... Args>
  T *book(const std::string &name, Args &&...args)
  {
    if (m_hists_all.contains(name))
    {
      throw std::runtime_error(std::format("Histogram booked twice: {}", name));
    }
    auto h = std::make_unique<T>(name.c_str(), std::forward<Args>(args)...);
    T *ptr = h.get();
    m_hists_all[name] = std::move(h);
    return ptr;
  }
};

// ====================================================================
// Implementation
// ====================================================================

// Both timing files or none (JetEventSel::read_timing: one 0-60 % f(x) and one single window per radius)
void JetRCone::setup_timing()
{
  if (JetEventSel::is_none(m_timing_corr_file) && JetEventSel::is_none(m_timing_window_file))
  {
    std::cout << "No timing files: no timing hists" << std::endl;
    return;
  }
  std::cout << "Processing... setup_timing" << std::endl;
  m_timing = JetEventSel::read_timing(m_timing_corr_file, m_timing_window_file,
                                      std::vector<std::string>(m_radius_tag.begin(), m_radius_tag.end()), m_cent_max);
  m_has_timing = true;
}

// The legacy JES functions per radius, z bin and eta bin, as JetCalib::initLegacyCalib with the z- and eta-dependent
// calibration: Z<iz>_Eta<ie> for z bins 0-2 (R <= 0.4), Z<iz> for the others (JetCalib uses eta bin 0 there; the same
// function is put in every eta bin)
void JetRCone::setup_jes()
{
  if (JetEventSel::is_none(m_jes_file))
  {
    std::cout << "No JES file: no cone calibrated pT hists" << std::endl;
    return;
  }
  std::cout << "Processing... setup_jes" << std::endl;
  std::unique_ptr<TFile> file(TFile::Open(m_jes_file.c_str(), "READ"));
  if (!file || file->IsZombie())
  {
    throw std::runtime_error(std::format("Could not open the JES file {}", m_jes_file));
  }
  for (size_t ir = 0; ir < m_n_radii; ++ir)
  {
    const std::string base = std::format("JES_Calib_Func_R0{}", std::lround(m_radius[ir] * 10));
    for (size_t iz = 0; iz < m_jes_n_z; ++iz)
    {
      for (size_t ie = 0; ie < m_jes_n_eta; ++ie)
      {
        const std::string name = (iz < m_jes_n_z_eta && m_radius[ir] <= m_jes_r_eta_max) ? std::format("{}_Z{}_Eta{}", base, iz, ie) : std::format("{}_Z{}", base, iz);
        if (!m_jes_funcs.contains(name))
        {
          auto *func = file->Get<TF1>(name.c_str());
          if (func == nullptr)
          {
            throw std::runtime_error(std::format("Could not find the JES function {} in {}", name, m_jes_file));
          }
          m_jes_funcs[name].reset(func);
        }
        m_jes[ir][iz][ie] = m_jes_funcs.at(name).get();
      }
    }
  }
  m_has_jes = true;
}

// JetCalib.cc getZvrtxBin (z < -900: no vertex)
size_t JetRCone::jes_z_bin(float zvtx)
{
  if (zvtx >= -60.0 && zvtx < -30.0)
  {
    return 1;
  }
  if (zvtx >= -30.0 && zvtx < 30.0)
  {
    return 0;
  }
  if (zvtx >= 30.0 && zvtx < 60)
  {
    return 2;
  }
  if ((zvtx < -60.0 && zvtx >= -900) || (zvtx >= 60.0 && zvtx < 900))
  {
    return 3;
  }
  if (zvtx < -900)
  {
    return 4;
  }
  return 0;
}

// JetCalib.cc getEtaBin: quarters of the z-bin eta range. JetCalib evaluates each expression in double and stores it in
// float; the explicit casts keep exactly that rounding
size_t JetRCone::jes_eta_bin(size_t z_bin, float eta, float radius)
{
  float eta_low = 0;
  float eta_high = 0;
  if (z_bin == 0)
  {
    eta_low = static_cast<float>(-1.2 + radius);
    eta_high = static_cast<float>(1.2 - radius);
  }
  else if (z_bin == 1)
  {
    eta_low = static_cast<float>(-0.95 + radius);
    eta_high = static_cast<float>(1.25 - radius);
  }
  else if (z_bin == 2)
  {
    eta_low = static_cast<float>(-1.25 + radius);
    eta_high = static_cast<float>(0.95 - radius);
  }
  else
  {
    return 0;
  }
  const auto threshold1 = static_cast<float>(eta_low + ((eta_high - eta_low) / 4.0));
  const auto threshold2 = static_cast<float>(eta_low + ((eta_high - eta_low) / 2.0));
  const auto threshold3 = static_cast<float>(eta_low + (3.0 * (eta_high - eta_low) / 4.0));
  if (eta < threshold1)
  {
    return 0;
  }
  if (eta < threshold2)
  {
    return 1;
  }
  if (eta < threshold3)
  {
    return 2;
  }
  return 3;
}

// Calibrated pT of a jet (or cone) of raw pT pt at eta and the event vertex, as JetCalib::doCalibration (in float: Jet
// holds float pT and eta)
float JetRCone::jes_calib(size_t ir, float pt, float zvtx, float eta) const
{
  const size_t iz = jes_z_bin(zvtx);
  const size_t ie = iz < m_jes_n_z_eta ? jes_eta_bin(iz, eta, static_cast<float>(m_radius[ir])) : 0;
  return static_cast<float>(m_jes[ir][iz][ie]->Eval(pt));
}

void JetRCone::setup_chain()
{
  std::cout << "Processing... setup_chain" << std::endl;

  m_chain = myUtils::setupTChain(m_input_file, "T");
  if (m_chain == nullptr)
  {
    throw std::runtime_error(std::format("Error in TChain Setup from file: {}", m_input_file));
  }

  m_chain->SetBranchStatus("*", false);

  auto enable = [this](const std::string &name, void *address)
  {
    if (!m_chain->GetBranch(name.c_str()))
    {
      throw std::runtime_error(std::format("Could not find Branch '{}' in file '{}' (the random cones need trees made with --do-rcone)", name, m_input_file));
    }
    m_chain->SetBranchStatus(name.c_str(), true);
    m_chain->SetBranchAddress(name.c_str(), address);
  };

  auto &ed = m_event_data;
  enable("run", &ed.run);
  enable("event", &ed.event);
  enable("zvtx", &ed.zvtx);
  enable("centrality", &ed.centrality);
  enable("emcal_energy", &ed.emcal_energy);
  enable("ihcal_energy", &ed.ihcal_energy);
  enable("ohcal_energy", &ed.ohcal_energy);
  enable("mbd_charge_south", &ed.mbd_charge_south);
  enable("mbd_charge_north", &ed.mbd_charge_north);
  enable("ep_status", &ed.ep_status);
  enable("is_flow_failure_iter", &ed.is_flow_failure);
  enable("calo_v2_iter", &ed.calo_v2);
  m_has_cone_time = std::ranges::all_of(m_radius_tag, [this](const char *r)
                                       { return m_chain->GetBranch(std::format("rcone_{}_sub1_t", r).c_str()) != nullptr; });
  std::cout << std::format("Cone time: {}\n", m_has_cone_time ? "yes" : "no (trees before 12-14-26)");
  m_has_cone_tcorr = m_has_cone_time && m_has_timing;
  m_has_cone_ptvec = std::ranges::all_of(m_radius_tag, [this](const char *r)
                                        { return m_chain->GetBranch(std::format("rcone_{}_sub1_pt_vec", r).c_str()) != nullptr; });
  std::cout << std::format("Cone vector-sum pT: {}\n", m_has_cone_ptvec ? "yes" : "no (trees without rcone_r0X_sub1_pt_vec)");
  if (m_has_timing || m_has_cone_time)
  {
    enable("t0", &ed.t0);
  }

  for (size_t ia = 0; ia < N_ARMS; ++ia)
  {
    const char *a = m_arm_tag[ia];
    enable(std::format("qx_{}", a), &ed.qx[ia]);
    enable(std::format("qy_{}", a), &ed.qy[ia]);
    enable(std::format("qx_rec_{}", a), &ed.qx_rec[ia]);
    enable(std::format("qy_rec_{}", a), &ed.qy_rec[ia]);
    enable(std::format("qx_raw_{}", a), &ed.qx_raw[ia]);
    enable(std::format("qy_raw_{}", a), &ed.qy_raw[ia]);
  }

  enable("qx_NS", &ed.qx_NS);
  enable("qy_NS", &ed.qy_NS);

  for (size_t ir = 0; ir < m_n_radii; ++ir)
  {
    const char *r = m_radius_tag[ir];
    JetData &jd = ed.jets[ir];
    enable(std::format("pt_iter_{}", r), &jd.pt);
    enable(std::format("pt_calib_iter_{}", r), &jd.pt_calib);
    enable(std::format("e_iter_{}", r), &jd.e);
    enable(std::format("eta_iter_{}", r), &jd.eta);
    if (m_has_timing || m_has_cone_time)
    {
      enable(std::format("t_iter_{}", r), &jd.t);
    }
    if (m_has_timing)
    {
      enable(std::format("ohcal_frac_iter_{}", r), &jd.ohcal_frac);
    }

    ConeData &cd = ed.cones[ir];
    enable(std::format("rcone_{}_eta", r), &cd.eta);
    enable(std::format("rcone_{}_phi", r), &cd.phi);
    enable(std::format("rcone_{}_pt", r), &cd.pt);
    enable(std::format("rcone_{}_sub1_pt", r), &cd.pt_sub);
    if (m_has_cone_time)
    {
      enable(std::format("rcone_{}_sub1_t", r), &cd.t_sub);
    }
    if (m_has_cone_ptvec)
    {
      enable(std::format("rcone_{}_sub1_pt_vec", r), &cd.pt_vec_sub);
    }
    if (m_has_cone_ptvec || m_has_cone_tcorr)
    {
      enable(std::format("rcone_{}_sub1_energy", r), &cd.e_sub);
    }
    if (m_has_cone_tcorr)
    {
      enable(std::format("rcone_{}_sub1_ohcal_energy", r), &cd.ohcal_e_sub);
    }
  }
}

// The 20 % class of the raw vs calibrated pT map; -1 outside 0-60 %
int JetRCone::qa_cent_class(double cent)
{
  if (!(cent >= m_qa_cent_edges.front()) || !(cent < m_qa_cent_edges.back()))
  {
    return -1;
  }
  const auto it = std::upper_bound(m_qa_cent_edges.begin(), m_qa_cent_edges.end(), cent);
  return static_cast<int>(std::distance(m_qa_cent_edges.begin(), it)) - 1;
}

// The eta range of a cone (or jet axis) of this radius that fits in all three calorimeters at the vertex, as
// JetUtils::get_valid_eta_range (packages/sepdvalidation/JetUtils.cc), where RandomConeValidation throws the cones
std::pair<double, double> JetRCone::vertex_eta_range(double zvtx, double radius)
{
  double lo = -std::numeric_limits<double>::infinity();
  double hi = std::numeric_limits<double>::infinity();
  for (const auto &[r, z_max] : m_calo_edges)
  {
    lo = std::max(lo, std::asinh((-z_max - zvtx) / r));
    hi = std::min(hi, std::asinh((z_max - zvtx) / r));
  }
  return {lo + radius, hi - radius};
}

void JetRCone::init_hists()
{
  std::cout << "Processing... init_hists" << std::endl;

  const std::string cent_axis = "Centrality [%]";
  const std::string pt_axis = "p_{T} (UE-subtracted, no JES) [GeV]";
  const std::string pt_cal_axis = "Calibrated p_{T} [GeV]";
  const std::string v2_label = m_calo_v2_max > 0 ? std::format("|v_{{2}}^{{calo}}| < {:g}", m_calo_v2_max) : std::string("No v_{2}^{calo} Cut");
  const std::array<std::string, N_EV_CLASSES> class_label = {"Selected Events", std::format("Events Cut by {}", v2_label)};

  // --- Event hists ---
  m_hEvent = book<TH1D>("hEvent", "Events; ; Events", N_EVENT_BINS, 0, N_EVENT_BINS);
  const std::array<std::string, N_EVENT_BINS> labels = {
      "Entries (MB skim)", "|z| < 10 cm", "Centrality 0-60%", "Good Calo-Cent", "ep_status 0, Q finite", "No Flow Failure", v2_label};
  for (size_t i = 0; i < labels.size(); ++i)
  {
    m_hEvent->GetXaxis()->SetBinLabel(static_cast<int>(i) + 1, labels[i].c_str());
  }

  for (size_t k = 0; k < N_EV_CLASSES; ++k)
  {
    m_hCentrality[k] = book<TH1D>(std::format("hCentrality{}", m_class_suffix[k]), std::format("{}; {}; Events", class_label[k], cent_axis).c_str(),
                                  m_bins_cent, m_cent_low, m_cent_high);
  }

  m_h2EPStatusCent = book<TH2D>("h2EPStatusCent", std::format("ep_status (|z| < 10 cm, Good Calo-Cent); {}; ep_status", cent_axis).c_str(),
                                m_bins_cent, m_cent_low, m_cent_high, 5, -0.5, 4.5);
  const std::array<const char *, 5> status_labels = {"Calibrated", "Zero Charge", "Cent Out of Range", "No Calib", "Non-finite Q"};
  for (size_t i = 0; i < status_labels.size(); ++i)
  {
    m_h2EPStatusCent->GetYaxis()->SetBinLabel(static_cast<int>(i) + 1, status_labels[i]);
  }
  m_hFlowFailCent = book<TH1D>("hFlowFailCent", std::format("Flow-Failure Events; {}; Events", cent_axis).c_str(), m_bins_cent, m_cent_low, m_cent_high);
  m_hPsiNSBadCent = book<TH1D>("hPsiNSBadCent", std::format("Selected Events Without a Finite NS Q (No Cone vs #Psi_{{2}} Entries); {}; Events", cent_axis).c_str(),
                               m_bins_cent, m_cent_low, m_cent_high);
  m_h2CaloV2Cent = book<TH2D>("h2CaloV2Cent", std::format("No Flow Failure, Before the Calo v_{{2}} Cut; {}; Calo v_{{2}} (iter)", cent_axis).c_str(),
                              m_bins_cent, m_cent_low, m_cent_high, 200, -1, 1);

  // --- Per radius ---
  for (size_t ir = 0; ir < m_n_radii; ++ir)
  {
    const char *r = m_radius_tag[ir];
    const std::string rlabel = std::format("R = {:.1f}, |#eta| < {:.1f}", m_radius[ir], m_jet_eta_max[ir]);
    RadiusHists &h = m_hists[ir];

    for (size_t k = 0; k < N_EV_CLASSES; ++k)
    {
      const char *sfx = m_class_suffix[k];
      const std::string lab = std::format("{}, {}", class_label[k], rlabel);
      h.h2ConeSubPtCent[k] = book<TH2D>(std::format("h2ConeSubPtCent_{}{}", r, sfx),
                                        std::format("Random Cones (Subtracted), {}; {}; Cone {}", lab, cent_axis, pt_axis).c_str(),
                                        m_bins_cent, m_cent_low, m_cent_high, m_bins_pt, m_pt_low, m_pt_high);
      if (m_has_cone_tcorr)
      {
        h.h2ConeSubPtCent_tw[k] = book<TH2D>(std::format("h2ConeSubPtCent_{}{}_tw", r, sfx),
                                             std::format("In-Time Random Cones (Subtracted), {}; {}; Cone {}", lab, cent_axis, pt_axis).c_str(),
                                             m_bins_cent, m_cent_low, m_cent_high, m_bins_pt, m_pt_low, m_pt_high);
      }
      if (m_has_cone_ptvec)
      {
        const std::string vec_axis = "Cone p_{T} (Vector Sum, UE-Subtracted, No JES) [GeV]";
        h.h2ConeSubPtVecCent[k] = book<TH2D>(std::format("h2ConeSubPtVecCent_{}{}", r, sfx),
                                             std::format("Random Cones (Subtracted, Vector-Sum p_{{T}}), {}; {}; {}", lab, cent_axis, vec_axis).c_str(),
                                             m_bins_cent, m_cent_low, m_cent_high, m_bins_pt, m_pt_low, m_pt_high);
        if (m_has_cone_tcorr)
        {
          h.h2ConeSubPtVecCent_tw[k] = book<TH2D>(std::format("h2ConeSubPtVecCent_{}{}_tw", r, sfx),
                                                  std::format("In-Time Random Cones (Subtracted, Vector-Sum p_{{T}}), {}; {}; {}", lab, cent_axis, vec_axis).c_str(),
                                                  m_bins_cent, m_cent_low, m_cent_high, m_bins_pt, m_pt_low, m_pt_high);
        }
        if (m_has_jes)
        {
          h.h2ConeSubVecCalibPtCent[k] = book<TH2D>(std::format("h2ConeSubVecCalibPtCent_{}{}", r, sfx),
                                                    std::format("Random Cones (Subtracted, Vector-Sum p_{{T}} > 0; Others in the Underflow), {}; {}; Cone {}", lab, cent_axis, pt_cal_axis).c_str(),
                                                    m_bins_cent, m_cent_low, m_cent_high, m_bins_pt_cal, 0, m_pt_cal_high);
        }
      }
      h.h2ConeUnsubPtCent[k] = book<TH2D>(std::format("h2ConeUnsubPtCent_{}{}", r, sfx),
                                          std::format("Random Cones (Unsubtracted), {}; {}; Cone p_{{T}} (no UE subtraction) [GeV]", lab, cent_axis).c_str(),
                                          m_bins_cent, m_cent_low, m_cent_high, m_bins_pt_unsub, m_pt_unsub_low, m_pt_unsub_high);
      h.h2JetRawPtCent[k] = book<TH2D>(std::format("h2JetRawPtCent_{}{}", r, sfx),
                                       std::format("Jets, {}; {}; Jet {}", lab, cent_axis, pt_axis).c_str(),
                                       m_bins_cent, m_cent_low, m_cent_high, m_bins_pt, m_pt_low, m_pt_high);
      if (m_has_timing)
      {
        h.h2JetRawPtCent_tw[k] = book<TH2D>(std::format("h2JetRawPtCent_{}{}_tw", r, sfx),
                                            std::format("In-Time Jets, {}; {}; Jet {}", lab, cent_axis, pt_axis).c_str(),
                                            m_bins_cent, m_cent_low, m_cent_high, m_bins_pt, m_pt_low, m_pt_high);
      }
      h.pDetaAcc[k] = book<TProfile>(std::format("pDetaAcc_{}{}", r, sfx),
                                     std::format("{}; {}; #LT#Delta#eta#GT of the Cone-Centre Range", lab, cent_axis).c_str(),
                                     m_bins_cent, m_cent_low, m_cent_high);

      h.h2JetCalibPtCent[k] = book<TH2D>(std::format("h2JetCalibPtCent_{}{}", r, sfx),
                                         std::format("Jets, {}; {}; Jet {}", lab, cent_axis, pt_cal_axis).c_str(),
                                         m_bins_cent, m_cent_low, m_cent_high, m_bins_pt_cal, 0, m_pt_cal_high);
      if (m_has_timing)
      {
        h.h2JetCalibPtCent_tw[k] = book<TH2D>(std::format("h2JetCalibPtCent_{}{}_tw", r, sfx),
                                              std::format("In-Time Jets, {}; {}; Jet {}", lab, cent_axis, pt_cal_axis).c_str(),
                                              m_bins_cent, m_cent_low, m_cent_high, m_bins_pt_cal, 0, m_pt_cal_high);
      }
      if (m_has_jes)
      {
        h.h2ConeSubCalibPtCent[k] = book<TH2D>(std::format("h2ConeSubCalibPtCent_{}{}", r, sfx),
                                               std::format("Random Cones (Subtracted, Raw p_{{T}} > 0; Others in the Underflow), {}; {}; Cone {}", lab, cent_axis, pt_cal_axis).c_str(),
                                               m_bins_cent, m_cent_low, m_cent_high, m_bins_pt_cal, 0, m_pt_cal_high);
        h.h2ConeMirrorCalibPtCent[k] = book<TH2D>(std::format("h2ConeMirrorCalibPtCent_{}{}", r, sfx),
                                                  std::format("Mirrored Random Cones (Subtracted, Raw p_{{T}} < 0 at |p_{{T}}|; Others in the Underflow), {}; {}; Cone {}", lab, cent_axis, pt_cal_axis).c_str(),
                                                  m_bins_cent, m_cent_low, m_cent_high, m_bins_pt_cal, 0, m_pt_cal_high);
        if (m_has_cone_tcorr)
        {
          h.h2ConeSubCalibPtCent_tw[k] = book<TH2D>(std::format("h2ConeSubCalibPtCent_{}{}_tw", r, sfx),
                                                    std::format("In-Time Random Cones (Subtracted, Raw p_{{T}} > 0; Others in the Underflow), {}; {}; Cone {}", lab, cent_axis, pt_cal_axis).c_str(),
                                                    m_bins_cent, m_cent_low, m_cent_high, m_bins_pt_cal, 0, m_pt_cal_high);
          h.h2ConeMirrorCalibPtCent_tw[k] = book<TH2D>(std::format("h2ConeMirrorCalibPtCent_{}{}_tw", r, sfx),
                                                       std::format("In-Time Mirrored Random Cones (Subtracted, Raw p_{{T}} < 0 at |p_{{T}}|; Others in the Underflow), {}; {}; Cone {}", lab, cent_axis, pt_cal_axis).c_str(),
                                                       m_bins_cent, m_cent_low, m_cent_high, m_bins_pt_cal, 0, m_pt_cal_high);
        }
      }
    }

    const std::string sel = std::format("Selected Events, {}", rlabel);
    h.pConeBkgPt = book<TProfile>(std::format("pConeBkgPt_{}", r),
                                  std::format("{}; {}; #LTCone p_{{T}}^{{unsub}} - p_{{T}}^{{sub}}#GT [GeV]", sel, cent_axis).c_str(),
                                  m_bins_cent, m_cent_low, m_cent_high);
    h.hConeEtaCutCent = book<TH1D>(std::format("hConeEtaCutCent_{}", r),
                                   std::format("Cones Outside |#eta| < {:.1f} (Selected Events); {}; Cones", m_jet_eta_max[ir], cent_axis).c_str(),
                                   m_bins_cent, m_cent_low, m_cent_high);
    h.hConeOutOfRangeCent = book<TH1D>(std::format("hConeOutOfRangeCent_{}", r),
                                       std::format("Cones Outside the Vertex #eta Range (Selected Events, Should Be 0); {}; Cones", cent_axis).c_str(),
                                       m_bins_cent, m_cent_low, m_cent_high);
    h.h2ConeEtaPhi = book<TH2D>(std::format("h2ConeEtaPhi_{}", r), std::format("Random Cones, {}; #eta; #phi", sel).c_str(),
                                m_bins_eta, -m_eta_axis, m_eta_axis, m_bins_phi, 0, 2 * std::numbers::pi);
    for (size_t ic = 0; ic < m_n_qa_cent; ++ic)
    {
      const double lo = m_qa_cent_edges[ic];
      const double hi = m_qa_cent_edges[ic + 1];
      h.h2JetCalibRawPt[ic] = book<TH2D>(std::format("h2JetCalibRawPt_{}_cent{:.0f}_{:.0f}", r, lo, hi),
                                         std::format("Jets, {}, {:.0f}-{:.0f}%; Calibrated Jet p_{{T}} [GeV]; Jet {}", sel, lo, hi, pt_axis).c_str(),
                                         m_bins_pt_calib, m_pt_calib_low, m_pt_calib_high, m_bins_pt_raw_map, m_pt_raw_map_low, m_pt_raw_map_high);
    }
    if (m_has_jes)
    {
      h.h2ConeCalibRawPt = book<TH2D>(std::format("h2ConeCalibRawPt_{}", r),
                                      std::format("Random Cones (Subtracted, Raw p_{{T}} > 0), {}, 0-60%; Calibrated Cone p_{{T}} [GeV]; Cone {}", sel, pt_axis).c_str(),
                                      m_bins_pt_calib, m_pt_calib_low, m_pt_calib_high, m_bins_pt_raw_map, m_pt_raw_map_low, m_pt_raw_map_high);
      h.hJesClosure = book<TH1D>(std::format("hJesClosure_{}", r),
                                 "JES Closure (Jets of the Selected Events); ; Jets", 2, 0, 2);
      h.hJesClosure->GetXaxis()->SetBinLabel(1, "Checked");
      h.hJesClosure->GetXaxis()->SetBinLabel(2, std::format("|f(p_{{T}}^{{raw}}) - p_{{T}}^{{calib}}| > {:g} p_{{T}}^{{calib}}", m_jes_closure_tol).c_str());
    }

    if (m_has_cone_time)
    {
      for (size_t ic = 0; ic < m_n_qa_cent; ++ic)
      {
        const double lo = m_qa_cent_edges[ic];
        const double hi = m_qa_cent_edges[ic + 1];
        h.h2ConeTimePt[ic] = book<TH2D>(std::format("h2ConeTimePt_{}_cent{:.0f}_{:.0f}", r, lo, hi),
                                        std::format("Random Cones (Subtracted), {}, {:.0f}-{:.0f}%; Cone {}; t_{{cone}} - t_{{0}}^{{MBD}} [ns]", sel, lo, hi, pt_axis).c_str(),
                                        m_bins_pt, m_pt_low, m_pt_high, m_bins_dt, m_dt_low, m_dt_high);
      }
      h.hConeNoTimePt = book<TH1D>(std::format("hConeNoTimePt_{}", r),
                                   std::format("Random Cones without a Time (No Tower above 0.1 GeV), {}; Cone {}; Cones", sel, pt_axis).c_str(),
                                   m_bins_pt, m_pt_low, m_pt_high);
      for (size_t ic = 0; ic < m_n_qa_cent; ++ic)
      {
        const double lo = m_qa_cent_edges[ic];
        const double hi = m_qa_cent_edges[ic + 1];
        h.h2JetTimePt[ic] = book<TH2D>(std::format("h2JetTimePt_{}_cent{:.0f}_{:.0f}", r, lo, hi),
                                       std::format("Jets (All), {}, {:.0f}-{:.0f}%; Jet {}; t_{{jet}} - t_{{0}}^{{MBD}} [ns]", sel, lo, hi, pt_axis).c_str(),
                                       m_bins_pt, m_pt_low, m_pt_high, m_bins_dt, m_dt_low, m_dt_high);
      }
      h.hJetNoTimePt = book<TH1D>(std::format("hJetNoTimePt_{}", r),
                                  std::format("Jets without a Time (No Tower above 0.1 GeV), {}; Jet {}; Jets", sel, pt_axis).c_str(),
                                  m_bins_pt, m_pt_low, m_pt_high);
    }
    if (m_has_cone_tcorr)
    {
      for (size_t ic = 0; ic < m_n_qa_cent; ++ic)
      {
        const double lo = m_qa_cent_edges[ic];
        const double hi = m_qa_cent_edges[ic + 1];
        h.h2ConeTimeCorrPt[ic] = book<TH2D>(std::format("h2ConeTimeCorrPt_{}_cent{:.0f}_{:.0f}", r, lo, hi),
                                            std::format("Random Cones (Subtracted), {}, {:.0f}-{:.0f}%; Cone {}; t_{{cone}} - t_{{0}}^{{MBD}} - f(x) [ns]", sel, lo, hi, pt_axis).c_str(),
                                            m_bins_pt, m_pt_low, m_pt_high, m_bins_dt, m_dt_low, m_dt_high);
        h.h2JetTimeCorrPt[ic] = book<TH2D>(std::format("h2JetTimeCorrPt_{}_cent{:.0f}_{:.0f}", r, lo, hi),
                                           std::format("Jets (All), {}, {:.0f}-{:.0f}%; Jet {}; t_{{jet}} - t_{{0}}^{{MBD}} - f(x) [ns]", sel, lo, hi, pt_axis).c_str(),
                                           m_bins_pt, m_pt_low, m_pt_high, m_bins_dt, m_dt_low, m_dt_high);
      }
    }

    const std::string dphi_axis = "|#phi_{cone} - #Psi_{2}| (folded) [rad]";
    for (size_t ip = 0; ip < N_PLANES; ++ip)
    {
      const char *pl = m_plane_tag[ip];
      const std::string plab = std::format("{}, #Psi_{{2}} of sEPD {}", sel, pl);
      h.p2ConeSubPtDphi[ip] = book<TProfile2D>(std::format("p2ConeSubPtDphi_{}_{}", r, pl),
                                               std::format("{}; {}; {}; #LTCone {}#GT", plab, cent_axis, dphi_axis, pt_axis).c_str(),
                                               m_bins_cent, m_cent_low, m_cent_high, m_bins_dphi, 0, m_dphi_high);
      h.p2ConeUnsubPtDphi[ip] = book<TProfile2D>(std::format("p2ConeUnsubPtDphi_{}_{}", r, pl),
                                                 std::format("{}; {}; {}; #LTCone p_{{T}} (no UE subtraction)#GT [GeV]", plab, cent_axis, dphi_axis).c_str(),
                                                 m_bins_cent, m_cent_low, m_cent_high, m_bins_dphi, 0, m_dphi_high);
    }
    for (size_t ic = 0; ic < m_n_cent10; ++ic)
    {
      const double lo = m_cent10_width * static_cast<double>(ic);
      const double hi = lo + m_cent10_width;
      h.h2ConeSubPtDphi[ic] = book<TH2D>(std::format("h2ConeSubPtDphi_{}_cent{:.0f}_{:.0f}", r, lo, hi),
                                         std::format("{}, #Psi_{{2}} of sEPD NS, {:.0f}-{:.0f}%; {}; Cone {}", sel, lo, hi, dphi_axis, pt_axis).c_str(),
                                         m_bins_dphi, 0, m_dphi_high, m_bins_pt, m_pt_low, m_pt_high);
      if (m_has_cone_tcorr)
      {
        h.h2ConeSubPtDphi_tw[ic] = book<TH2D>(std::format("h2ConeSubPtDphi_{}_cent{:.0f}_{:.0f}_tw", r, lo, hi),
                                              std::format("In-Time Cones, {}, #Psi_{{2}} of sEPD NS, {:.0f}-{:.0f}%; {}; Cone {}", sel, lo, hi, dphi_axis, pt_axis).c_str(),
                                              m_bins_dphi, 0, m_dphi_high, m_bins_pt, m_pt_low, m_pt_high);
      }
    }
  }

  std::cout << std::format("Booked {} histograms\n", m_hists_all.size());
}

bool JetRCone::check_CaloMBD() const
{
  const auto &ed = m_event_data;
  const double total_energy = ed.emcal_energy + ed.ihcal_energy + ed.ohcal_energy;
  const double mbd_total = ed.mbd_charge_south + ed.mbd_charge_north;
  return m_calo_mbd.pass(total_energy, mbd_total);
}

// The n = 2 Q vectors of both arms (flattened, recentered, raw) are present and finite, as Jet-V2 requires
bool JetRCone::q_finite() const
{
  const auto &ed = m_event_data;
  for (size_t ia = 0; ia < N_ARMS; ++ia)
  {
    for (const auto *v : {ed.qx[ia], ed.qy[ia], ed.qx_rec[ia], ed.qy_rec[ia], ed.qx_raw[ia], ed.qy_raw[ia]})
    {
      if (v == nullptr || v->size() <= m_q_index_n2 || !std::isfinite((*v)[m_q_index_n2]))
      {
        return false;
      }
    }
  }
  return true;
}

// Psi_2 of the NS, S and N planes (flattened n = 2 Q); ok = false when the NS Q is missing or not finite (the arms are
// checked by q_finite before)
std::array<double, JetRCone::N_PLANES> JetRCone::event_planes(bool &ok) const
{
  const auto &ed = m_event_data;
  std::array<double, N_PLANES> psi{};
  ok = ed.qx_NS != nullptr && ed.qy_NS != nullptr && ed.qx_NS->size() > m_q_index_n2 && ed.qy_NS->size() > m_q_index_n2 &&
       std::isfinite((*ed.qx_NS)[m_q_index_n2]) && std::isfinite((*ed.qy_NS)[m_q_index_n2]);
  if (!ok)
  {
    return psi;
  }
  psi[PLANE_NS] = std::atan2((*ed.qy_NS)[m_q_index_n2], (*ed.qx_NS)[m_q_index_n2]) / 2;
  psi[PLANE_S] = std::atan2((*ed.qy[0])[m_q_index_n2], (*ed.qx[0])[m_q_index_n2]) / 2;
  psi[PLANE_N] = std::atan2((*ed.qy[1])[m_q_index_n2], (*ed.qx[1])[m_q_index_n2]) / 2;
  return psi;
}

// |phi - psi| folded into [0, pi/2] (the n = 2 symmetry)
double JetRCone::fold_dphi(double phi, double psi)
{
  return std::abs(std::remainder(phi - psi, std::numbers::pi));
}

// The Calo-MBD file must belong to the run of the trees (checked when its name is <run>.root, as the event_qa files are)
void JetRCone::check_run() const
{
  const std::string stem = std::filesystem::path(m_calo_mbd_file).stem().string();
  if (stem.empty() || !std::ranges::all_of(stem, [](char c) noexcept { return std::isdigit(static_cast<unsigned char>(c)) != 0; }))
  {
    return;
  }
  if (std::stoi(stem) != m_event_data.run)
  {
    throw std::runtime_error(std::format("Calo-MBD file {} is not for run {} of the trees", m_calo_mbd_file, m_event_data.run));
  }
}

// The cone of one radius, and the width of the allowed cone-centre range of the event
void JetRCone::fill_cone(size_t ir, EvClass cls, const std::array<double, N_PLANES> *psi)
{
  const auto &ed = m_event_data;
  const ConeData &cd = ed.cones[ir];
  RadiusHists &h = m_hists[ir];
  const double cent = ed.centrality;
  const double eta_max = m_jet_eta_max[ir];

  // allowed cone-centre range: the vertex range (where the cones are thrown) inside |eta| < eta_max
  const auto [v_lo, v_hi] = vertex_eta_range(ed.zvtx, m_radius[ir]);
  const double deta = std::max(0.0, std::min(v_hi, eta_max) - std::max(v_lo, -eta_max));
  h.pDetaAcc[cls]->Fill(cent, deta);

  if (!std::isfinite(cd.eta) || !std::isfinite(cd.pt) || !std::isfinite(cd.pt_sub))
  {
    throw std::runtime_error(std::format("Random cone {} not finite (run {} event {})", m_radius_tag[ir], ed.run, ed.event));
  }

  if (cls == SEL && (cd.eta < v_lo - m_eta_range_tol || cd.eta > v_hi + m_eta_range_tol))
  {
    h.hConeOutOfRangeCent->Fill(cent);
  }
  if (!(std::abs(cd.eta) < eta_max))
  {
    if (cls == SEL)
    {
      h.hConeEtaCutCent->Fill(cent);
    }
    return;
  }

  h.h2ConeSubPtCent[cls]->Fill(cent, cd.pt_sub);
  h.h2ConeUnsubPtCent[cls]->Fill(cent, cd.pt);
  // vector-sum pT, energy > 0 as the jets; the others in the underflow
  const double pt_vec = (m_has_cone_ptvec && cd.e_sub > 0) ? cd.pt_vec_sub : m_pt_vec_cut;
  if (m_has_cone_ptvec)
  {
    if (!std::isfinite(cd.pt_vec_sub) || !std::isfinite(cd.e_sub))
    {
      throw std::runtime_error(std::format("Random cone {} vector-sum pT or energy not finite (run {} event {})", m_radius_tag[ir], ed.run, ed.event));
    }
    h.h2ConeSubPtVecCent[cls]->Fill(cent, pt_vec);
    if (m_has_jes)
    {
      const auto vec = static_cast<float>(pt_vec);
      h.h2ConeSubVecCalibPtCent[cls]->Fill(cent, vec > 0 ? jes_calib(ir, vec, static_cast<float>(ed.zvtx), static_cast<float>(cd.eta)) : m_pt_not_calib);
    }
  }
  bool in_time = false;  // the jets' timing cut (with the cone time and the timing files)
  if (m_has_cone_tcorr)
  {
    // the jets' timing cut, x = OHCal fraction of the subtracted cone (NaN for a cone of zero energy: not in time)
    const double x = cd.e_sub != 0 ? cd.ohcal_e_sub / cd.e_sub : std::numeric_limits<double>::quiet_NaN();
    const double tc = JetEventSel::time_corr(m_timing[ir], cd.t_sub, x, ed.t0);
    in_time = m_timing[ir].in_window(tc);
    if (in_time)
    {
      h.h2ConeSubPtCent_tw[cls]->Fill(cent, cd.pt_sub);
      if (m_has_cone_ptvec)
      {
        h.h2ConeSubPtVecCent_tw[cls]->Fill(cent, pt_vec);
      }
    }
    const int iqc = qa_cent_class(cent);
    if (cls == SEL && iqc >= 0 && std::isfinite(tc))
    {
      h.h2ConeTimeCorrPt[static_cast<size_t>(iqc)]->Fill(cd.pt_sub, tc);
    }
  }
  if (m_has_jes)
  {
    // calibrated like a jet of this raw pT at the cone eta (float, as a Jet); f has poles at negative pT, so only the
    // positive side is calibrated, and the mirrored cones at |raw pT|
    const auto raw = static_cast<float>(cd.pt_sub);
    const auto zvtx = static_cast<float>(ed.zvtx);
    const auto eta = static_cast<float>(cd.eta);
    const double calib = raw > 0 ? jes_calib(ir, raw, zvtx, eta) : m_pt_not_calib;
    const double mirror = raw < 0 ? jes_calib(ir, -raw, zvtx, eta) : m_pt_not_calib;
    h.h2ConeSubCalibPtCent[cls]->Fill(cent, calib);
    h.h2ConeMirrorCalibPtCent[cls]->Fill(cent, mirror);
    if (in_time)
    {
      h.h2ConeSubCalibPtCent_tw[cls]->Fill(cent, calib);
      h.h2ConeMirrorCalibPtCent_tw[cls]->Fill(cent, mirror);
    }
    if (cls == SEL && raw > 0)
    {
      h.h2ConeCalibRawPt->Fill(calib, cd.pt_sub);
    }
  }
  if (cls == SEL)
  {
    h.pConeBkgPt->Fill(cent, cd.pt - cd.pt_sub);
    h.h2ConeEtaPhi->Fill(cd.eta, cd.phi);
    if (m_has_cone_time)
    {
      const int iqc = qa_cent_class(cent);
      if (!std::isfinite(cd.t_sub))
      {
        h.hConeNoTimePt->Fill(cd.pt_sub);
      }
      else if (iqc >= 0)
      {
        h.h2ConeTimePt[static_cast<size_t>(iqc)]->Fill(cd.pt_sub, cd.t_sub - ed.t0);
      }
    }
    if (psi != nullptr)
    {
      for (size_t ip = 0; ip < N_PLANES; ++ip)
      {
        const double dphi = fold_dphi(cd.phi, (*psi)[ip]);
        h.p2ConeSubPtDphi[ip]->Fill(cent, dphi, cd.pt_sub);
        h.p2ConeUnsubPtDphi[ip]->Fill(cent, dphi, cd.pt);
      }
      const auto ic = static_cast<size_t>(cent / m_cent10_width);  // cent in [0, 60)
      h.h2ConeSubPtDphi[ic]->Fill(fold_dphi(cd.phi, (*psi)[PLANE_NS]), cd.pt_sub);
      if (in_time)
      {
        h.h2ConeSubPtDphi_tw[ic]->Fill(fold_dphi(cd.phi, (*psi)[PLANE_NS]), cd.pt_sub);
      }
    }
  }
}

// The jet cuts: E > 0, |eta| < eta_max of the radius, finite raw pT, calibrated pT and eta
bool JetRCone::pass_jet(const JetData &jd, size_t j, size_t ir) const
{
  const double eta = (*jd.eta)[j];
  return (*jd.e)[j] > 0 && std::isfinite((*jd.pt)[j]) && std::isfinite((*jd.pt_calib)[j]) && std::isfinite(eta) && std::abs(eta) < m_jet_eta_max[ir];
}

// The jets of one radius passing pass_jet: raw pT vs centrality (and the in-time copy), and for the selected events the
// raw vs calibrated pT map
void JetRCone::fill_jets(size_t ir, EvClass cls)
{
  const auto &ed = m_event_data;
  const JetData &jd = ed.jets[ir];
  RadiusHists &h = m_hists[ir];
  const double cent = ed.centrality;
  const int iqc = qa_cent_class(cent);

  const size_t n_jets = jd.pt->size();
  if (jd.pt_calib->size() != n_jets || jd.e->size() != n_jets || jd.eta->size() != n_jets ||
      ((m_has_timing || m_has_cone_time) && jd.t->size() != n_jets) || (m_has_timing && jd.ohcal_frac->size() != n_jets))
  {
    throw std::runtime_error(std::format("Jet vectors of iter_{} differ in size (run {} event {})", m_radius_tag[ir], ed.run, ed.event));
  }

  for (size_t j = 0; j < n_jets; ++j)
  {
    if (!pass_jet(jd, j, ir))
    {
      continue;
    }
    const double pt = (*jd.pt)[j];
    const double pt_calib = (*jd.pt_calib)[j];
    h.h2JetRawPtCent[cls]->Fill(cent, pt);
    h.h2JetCalibPtCent[cls]->Fill(cent, pt_calib);
    if (m_has_timing)
    {
      const double tc = JetEventSel::time_corr(m_timing[ir], (*jd.t)[j], (*jd.ohcal_frac)[j], ed.t0);
      if (m_timing[ir].in_window(tc))
      {
        h.h2JetRawPtCent_tw[cls]->Fill(cent, pt);
        h.h2JetCalibPtCent_tw[cls]->Fill(cent, pt_calib);
      }
      if (m_has_cone_tcorr && cls == SEL && iqc >= 0 && std::isfinite(tc))
      {
        h.h2JetTimeCorrPt[static_cast<size_t>(iqc)]->Fill(pt, tc);
      }
    }
    if (m_has_cone_time && cls == SEL)
    {
      const double t = (*jd.t)[j];
      if (!std::isfinite(t))
      {
        h.hJetNoTimePt->Fill(pt);
      }
      else if (iqc >= 0)
      {
        h.h2JetTimePt[static_cast<size_t>(iqc)]->Fill(pt, t - ed.t0);
      }
    }
    // the cones get the jets' calibration only if it reproduces the stored pt_calib
    if (m_has_jes && cls == SEL)
    {
      const float recalib = jes_calib(ir, static_cast<float>(pt), static_cast<float>(ed.zvtx), static_cast<float>((*jd.eta)[j]));
      h.hJesClosure->Fill(0);
      if (!(std::abs(recalib - pt_calib) <= m_jes_closure_tol * std::abs(pt_calib)))
      {
        h.hJesClosure->Fill(1);
      }
    }
    if (cls == SEL && iqc >= 0)
    {
      h.h2JetCalibRawPt[static_cast<size_t>(iqc)]->Fill((*jd.pt_calib)[j], pt);
    }
  }
}

void JetRCone::process_events()
{
  std::cout << "Processing... process_events" << std::endl;
  long long n_entries = m_chain->GetEntries();
  if (m_events_to_process > 0)
  {
    n_entries = std::min(m_events_to_process, n_entries);
  }

  const auto &ed = m_event_data;
  for (long long event = 0; event < n_entries; ++event)
  {
    m_chain->GetEntry(event);
    if (event == 0)
    {
      check_run();
    }

    if (event % 100000 == 0)
    {
      std::cout << std::format("Processing {}/{}: {:.2f} %", event, n_entries, static_cast<double>(event) * 100. / static_cast<double>(n_entries)) << std::endl;
    }

    m_hEvent->Fill(ENTRIES);
    if (!(std::abs(ed.zvtx) < m_zvtx_max))
    {
      continue;
    }
    m_hEvent->Fill(ZVTX);

    const double cent = ed.centrality;
    if (!(cent >= 0) || !(cent < m_cent_max))
    {
      continue;
    }
    m_hEvent->Fill(CENT);

    if (!check_CaloMBD())
    {
      continue;
    }
    m_hEvent->Fill(CALOMBD);

    m_h2EPStatusCent->Fill(cent, ed.ep_status);
    if (ed.ep_status != m_ep_calibrated || !q_finite())
    {
      continue;
    }
    m_hEvent->Fill(EP);

    // flow failure: the iter subtraction (cones and jets) has no flow modulation, the event is not used
    if (ed.is_flow_failure)
    {
      m_hFlowFailCent->Fill(cent);
      continue;
    }
    m_hEvent->Fill(NO_FLOW_FAIL);

    // calo v2 cut (NaN is cut): cones and jets into the _v2cut hists
    m_h2CaloV2Cent->Fill(cent, ed.calo_v2);
    const EvClass cls = (m_calo_v2_max > 0 && !(std::abs(ed.calo_v2) < m_calo_v2_max)) ? V2CUT : SEL;
    if (cls == SEL)
    {
      m_hEvent->Fill(CALO_V2);
    }
    m_hCentrality[cls]->Fill(cent);

    bool psi_ok = false;
    const auto psi = event_planes(psi_ok);
    if (cls == SEL && !psi_ok)
    {
      m_hPsiNSBadCent->Fill(cent);
    }

    for (size_t ir = 0; ir < m_n_radii; ++ir)
    {
      fill_cone(ir, cls, psi_ok ? &psi : nullptr);
      fill_jets(ir, cls);
    }
  }

  std::cout << "Finished... process_events" << std::endl;
}

void JetRCone::save_results() const
{
  std::filesystem::create_directories(m_output_dir);

  const std::string output_stem = std::filesystem::path(m_input_file).stem().string();
  const std::string output_filename = std::format("{}/Jet-RCone_{}.root", m_output_dir, output_stem);

  auto output_file = std::make_unique<TFile>(output_filename.c_str(), "RECREATE");
  for (const auto &[name, hist] : m_hists_all)
  {
    hist->Write();
  }
  output_file->Close();

  std::cout << "Event cut flow:\n";
  for (int i = 1; i <= m_hEvent->GetNbinsX(); ++i)
  {
    std::cout << std::format("  {:<24} {:.0f}\n", m_hEvent->GetXaxis()->GetBinLabel(i), m_hEvent->GetBinContent(i));
  }
  for (size_t ir = 0; ir < m_n_radii; ++ir)
  {
    const RadiusHists &h = m_hists[ir];
    std::cout << std::format("Cones {}: {:.0f} in |eta| < {:.1f}, {:.0f} outside it, {:.0f} outside the vertex range (selected events)\n",
                             m_radius_tag[ir], h.h2ConeSubPtCent[SEL]->GetEntries(), m_jet_eta_max[ir], h.hConeEtaCutCent->GetEntries(),
                             h.hConeOutOfRangeCent->GetEntries());
    if (m_has_cone_time)
    {
      double n_time = 0;
      for (const TH2 *h2 : h.h2ConeTimePt)
      {
        n_time += h2->GetEntries();
      }
      std::cout << std::format("Cone time {}: {:.0f} cones with a time, {:.0f} without\n", m_radius_tag[ir], n_time, h.hConeNoTimePt->GetEntries());
      double n_jet_time = 0;
      for (const TH2 *h2 : h.h2JetTimePt)
      {
        n_jet_time += h2->GetEntries();
      }
      std::cout << std::format("Jet time {}: {:.0f} jets with a time, {:.0f} without\n", m_radius_tag[ir], n_jet_time, h.hJetNoTimePt->GetEntries());
    }
    if (m_has_cone_tcorr)
    {
      const double n_all = h.h2ConeSubPtCent[SEL]->GetEntries();
      const double n_tw = h.h2ConeSubPtCent_tw[SEL]->GetEntries();
      const double j_all = h.h2JetRawPtCent[SEL]->GetEntries();
      const double j_tw = h.h2JetRawPtCent_tw[SEL]->GetEntries();
      std::cout << std::format("Timing cut {}: cones in time {:.0f} of {:.0f} ({:.2f}% cut), jets in time {:.0f} of {:.0f} ({:.2f}% cut)\n",
                               m_radius_tag[ir], n_tw, n_all, 100 * (1 - n_tw / n_all), j_tw, j_all, 100 * (1 - j_tw / j_all));
    }
    if (m_has_jes)
    {
      std::cout << std::format("JES closure {}: {:.0f} jets checked, {:.0f} disagree with pt_calib (must be 0)\n", m_radius_tag[ir],
                               h.hJesClosure->GetBinContent(1), h.hJesClosure->GetBinContent(2));
    }
  }
  std::cout << std::format("Results saved to: {}", output_filename) << std::endl;
}

// ====================================================================
// Main
// ====================================================================
int main(int argc, const char *const argv[])
{
  gROOT->SetBatch(true);
  TH1::AddDirectory(false);

  if (argc < 3 || argc > 10)
  {
    std::cout << "Usage: " << argv[0]
              << " input_file calo_mbd_file [events] [output_directory] [sigma_cut] [calo_v2_max] [timing_corr_file] [timing_window_file] [jes_file]" << std::endl;
    return 1;
  }

  int ctr = 1;
  const std::string input_file = argv[ctr++];
  const std::string calo_mbd_file = argv[ctr++];
  const long long events = (argc >= ctr + 1) ? std::atoll(argv[ctr++]) : 0;
  const std::string output_dir = (argc >= ctr + 1) ? argv[ctr++] : ".";
  const double sigma_cut = (argc >= ctr + 1) ? std::stod(argv[ctr++]) : 3.5;
  const double calo_v2_max = (argc >= ctr + 1) ? std::stod(argv[ctr++]) : 0.48;
  const std::string timing_corr_file = (argc >= ctr + 1) ? argv[ctr++] : "none";
  const std::string timing_window_file = (argc >= ctr + 1) ? argv[ctr++] : "none";
  const std::string jes_file = (argc >= ctr + 1) ? argv[ctr++] : JetRCone::m_jes_default;

  std::cout << std::format("{:#<20}\n", "");
  std::cout << std::format("Run Params\n");
  std::cout << std::format("Input: {}\n", input_file);
  std::cout << std::format("Calo-MBD File: {}\n", calo_mbd_file);
  std::cout << std::format("Events: {}\n", events);
  std::cout << std::format("Output Dir: {}\n", output_dir);
  std::cout << std::format("Sigma Cut: {:.2f}\n", sigma_cut);
  std::cout << std::format("Calo v2 Max: {}\n", calo_v2_max > 0 ? std::format("{:g}", calo_v2_max) : std::string("no cut"));
  std::cout << std::format("Timing Correction File: {}\n", timing_corr_file);
  std::cout << std::format("Timing Window File: {}\n", timing_window_file);
  std::cout << std::format("JES File: {}\n", jes_file);
  std::cout << std::format("{:#<20}\n", "");

  try
  {
    JetRCone analysis(input_file, calo_mbd_file, events, output_dir);
    analysis.set_sigma_cut(sigma_cut);
    analysis.set_calo_v2_max(calo_v2_max);
    analysis.set_timing_files(timing_corr_file, timing_window_file);
    analysis.set_jes_file(jes_file);
    analysis.run();
  }
  catch (const std::exception &e)
  {
    std::cout << std::format("An exception occurred: {}", e.what()) << std::endl;
    return 1;
  }

  std::cout << "Analysis complete." << std::endl;
  return 0;
}
