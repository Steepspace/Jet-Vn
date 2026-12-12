// Jet v2 vs centrality with the scalar product method (tasks/jet-v2-sp.md)
//
// Reads the f4a_bkgsub trees (12-04-26 on: needs the recentered Q branches qx_rec_*) with both jet types: 'iter'
// (flow-modulated UE subtraction) and 'iternf' (no flow), R = 0.2 and 0.3. Event selection: |z| < 10 cm (MB from the
// skim), centrality 0-60 %, Good Calo-Cent (the Calo-MBD cut of Jet-Dijet), calibrated sEPD Q vectors (ep_status 0,
// finite), no flow failure of the iter subtraction, and |calo_v2_iter| < calo_v2_max (default 0.48, as Jet-Dijet /
// Jet-Anav3: above 0.5 the flow modulation goes negative and the subtraction makes fake jets), for both jet types, so
// iter and iternf use the same events. The flow-failure events (iternf jets) and the calo v2 cut events (both jet
// types) fill separate hists (_ffail, _v2cut), so "without the cut" is the sum and needs no rerun. Jets: E > 0,
// |eta| < 0.9 (R = 0.2) or 0.8 (R = 0.3); the pT axis is the calibrated pT, thresholds are applied in the plot script.
//
// Scalar product with u = exp(2i phi_jet) and the n = 2 sEPD Q vectors of the south (S) and north (N) arms. The result
// pairs every jet with the arm in the opposite hemisphere (eta > 0 with Q_S, eta < 0 with Q_N); the other two pairs are
// filled too (non-flow check). The means are exact averages: TProfile / TProfile2D vs centrality (1 % bins) and calibrated
// pT (1 GeV bins, 10 - 100 GeV), for three versions of Q:
//   flattened  qx_<S|N>, qy_<S|N> from the tree (recentered x flattening matrix): the result;
//   recentered qx_rec_<S|N>, qy_rec_<S|N> from the tree;
//   raw        qx_raw_*, qy_raw_*: <u Q_raw*> and <Q_S,raw Q_N,raw*>.
// Resolution term <Q_S Q_N*> over all selected events. Distributions of Re(Q_S Q_N*) and of Re(u Q_opp*) per pT class,
// and the |Q_opp|-weighted phi - Psi_opp distributions, are QA only.
//
// Jet timing (with both timing files, tasks/jet-dijet-timing-iter.md): t_corr = t - t0 - f(clamp(x, x_lo, x_hi)), x the
// jet's OHCal energy fraction, f the 0-60 % dijet quartic per radius (files/calib/timing_dijet_fit_iter.csv); a jet is in
// time if t_lo <= t_corr <= t_hi, the single dijet leading-jet mu +- 3 sigma window of the radius (the pt_lo = pt_hi = -1
// rows of files/calib/timing_window_dijet_iter.csv). The same files are used for both jet types. Jets with t, t0 or x
// not finite are out of time. The in-time jets fill copies of the jet hists (_tw); the events are the same, so the
// resolution term is shared.
//
// Partner tags (dijet check, tasks/jet-v2-bias.md Step 5; definitions in JetPartner.h), selected events: a jet is tagged
// per dphi window (b2b, near, perp) and partner calibrated pT threshold (10, 15, 20 GeV) if another jet of the same type
// and radius passing the jet cuts, with |deta| > 0.6, lies in the window. The tagged jets fill <Re(u Q_opp*)>
// (opposite-side arm only) and counts; the in-time copies (_tw) need the jet and the partner in time. QA: |dphi| to
// every other jet above each threshold with |deta| > 0.6 vs the jet's pT, per 20 % class (h2PairDphi_*).
//
// Hard-core requirement (fake-jet check, tasks/jet-v2-bias.md Step 3; definitions in JetCore.h), selected events: the jets
// whose leading constituent tower (lead_pt_<jet>_<r>, after the UE subtraction, one calo layer) is at or above each
// threshold (3, 4, 5, 6 GeV) fill <Re(u Q_opp*)> (opposite-side arm only) and counts (p2uQopp_re_*_leadpt<t>,
// h2JetPtCent_*_leadpt<t>); the in-time copies (_tw) need the jet in time. QA: leading-tower pT vs jet pT per 20 % class
// and calo layer of the leading tower (h2LeadPt_*).
//
// One output file per input (a job chunk of one run): all hists merge with hadd.

// -- utils
#include "myUtils.C"
#include "JetEventSel.h"  // Calo-MBD cut, CSV, jet timing (shared with Jet-RCone)
#include "JetPartner.h"   // partner tags of the dijet check (shared with Jet-V2Overlay)
#include "JetCore.h"      // hard-core requirement of the fake-jet check (shared with Jet-V2Overlay)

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
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// ====================================================================
// ROOT Includes
// ====================================================================
#include <TChain.h>
#include <TFile.h>
#include <TH1.h>
#include <TH2.h>
#include <TProfile.h>
#include <TProfile2D.h>
#include <TROOT.h>

// ====================================================================
// The Analysis Class
// ====================================================================
class JetV2
{
 public:
  JetV2(std::string input_file, std::string calo_mbd_file, long long events, std::string output_dir)
    : m_input_file(std::move(input_file))
    , m_calo_mbd_file(std::move(calo_mbd_file))
    , m_events_to_process(events)
    , m_output_dir(std::move(output_dir))
  {
  }

  void run()
  {
    setup_calo_mbd_cut();
    setup_timing();
    setup_chain();
    init_hists();
    process_events();
    save_results();
  }

  void set_sigma_cut(double sigma) { m_sigma_cut = sigma; }
  // Skip events with |calo_v2_iter| >= v2_max (both jet types); <= 0: no cut
  void set_calo_v2_max(double v2_max) { m_calo_v2_max = v2_max; }
  // Timing correction f(x) and window CSVs (see the header); both "none" (or empty): no timing hists
  void set_timing_files(std::string corr_file, std::string window_file)
  {
    m_timing_corr_file = std::move(corr_file);
    m_timing_window_file = std::move(window_file);
  }

 private:
  // Event selection
  static constexpr double m_zvtx_max = 10;  /*cm*/
  static constexpr double m_cent_max = 60;  /*%, centrality in [0, m_cent_max)*/

  // Centrality axis: 1 % bins centred on the integer percentiles 0 ... 59
  static constexpr int m_bins_cent = 60;
  static constexpr double m_cent_low = -0.5;
  static constexpr double m_cent_high = 59.5;

  // Calibrated jet pT axis of the SP profiles: 1 GeV bins, 10 - 100 GeV (the tree holds pT_calib >= 10 GeV), overflow kept
  static constexpr int m_bins_pt = 90;
  static constexpr double m_pt_low = 10;
  static constexpr double m_pt_high = 100;
  // Coarse calibrated pT classes of the QA distributions
  static constexpr std::array<double, 8> m_dist_pt_edges = {10, 15, 20, 25, 30, 40, 60, 100};
  static constexpr size_t m_n_dist_pt = m_dist_pt_edges.size() - 1;

  // Radii with the jet |eta| cut of Jet-Anav3 / Jet-Dijet
  static constexpr size_t m_n_radii = 2;
  static constexpr std::array<const char *, m_n_radii> m_radius_tag = {"r02", "r03"};
  static constexpr std::array<double, m_n_radii> m_jet_eta_max = {0.9, 0.8};

  // Jet types: iter = flow-modulated UE subtraction, iternf = no flow
  enum JetType : std::uint8_t
  {
    ITER,
    ITERNF,
    N_JET_TYPES
  };
  static constexpr std::array<const char *, N_JET_TYPES> m_jet_tag = {"iter", "iternf"};

  // sEPD arms (the order of the Q branches); index 0 of each Q vector is n = 2
  enum Arm : std::uint8_t
  {
    SOUTH,
    NORTH,
    N_ARMS
  };
  static constexpr std::array<const char *, N_ARMS> m_arm_tag = {"S", "N"};
  static constexpr size_t m_q_index_n2 = 0;

  // Jet hemispheres: eta > 0 (opposite arm: south), eta <= 0 (opposite arm: north)
  enum Hemi : std::uint8_t
  {
    ETAPOS,
    ETANEG,
    N_HEMIS
  };
  static constexpr std::array<const char *, N_HEMIS> m_hemi_tag = {"etapos", "etaneg"};
  static constexpr std::array<Arm, N_HEMIS> m_opp_arm = {SOUTH, NORTH};

  // Partner tags (JetPartner.h)
  static constexpr size_t N_TAGS = JetPartner::N_WINDOWS;
  static constexpr size_t m_n_partner = JetPartner::n_pt_min;
  // Hard-core thresholds (JetCore.h)
  static constexpr size_t m_n_core = JetCore::n_lead_pt_min;

  // ep_status of GlobalQA
  static constexpr int m_ep_calibrated = 0;
  static constexpr int m_n_ep_status = 5;

  // QA distribution axes
  static constexpr int m_bins_qsqn = 2000;  // Re(Q_S Q_N*): 1e-4 bins
  static constexpr double m_qsqn_max = 0.1;
  static constexpr int m_bins_uq = 600;  // Re(u Q*): 1e-3 bins
  static constexpr double m_uq_max = 0.3;
  static constexpr int m_bins_dphi = 64;  // phi - Psi_2 over one period [-pi/2, pi/2)
  static constexpr int m_bins_seeds = 200;
  static constexpr double m_seeds_max = 200;
  static constexpr int m_bins_calo_v2 = 200;  // calo_v2_iter: 0.01 bins over [-1, 1] (9999 = not filled: overflow)
  static constexpr double m_calo_v2_axis = 1;

  // 20 % centrality classes of the calo v2 and timing QA hists
  static constexpr std::array<double, 4> m_qa_cent_edges = {0, 20, 40, 60};
  static constexpr size_t m_n_qa_cent = m_qa_cent_edges.size() - 1;
  // Leading-jet calibrated pT axis of the calo v2 QA: [0, 10) = no jet passing the cuts (the tree holds pT_calib >= 10),
  // then 1 GeV bins to 100 GeV and 10 GeV bins to 300 GeV
  static std::vector<double> lead_pt_edges()
  {
    std::vector<double> e = {0};
    for (int k = 10; k < 100; ++k)
    {
      e.push_back(k);
    }
    for (int k = 100; k <= 300; k += 10)
    {
      e.push_back(k);
    }
    return e;
  }
  static constexpr double m_lead_pt_no_jet = 5;  // fill value of events without a jet
  // Corrected jet time axis of the timing QA: 0.1 ns bins over +-20 ns
  static constexpr int m_bins_time = 400;
  static constexpr double m_time_max = 20;

  // Event classes after the ep_status cut: selected, flow failure (iternf jets only), cut by calo v2 (both jet types)
  enum EvClass : std::uint8_t
  {
    SEL,
    FFAIL,
    V2CUT
  };

  struct QVec
  {
    double x{0};  // NOLINT(misc-non-private-member-variables-in-classes)
    double y{0};  // NOLINT(misc-non-private-member-variables-in-classes)
  };

  struct JetData
  {
    std::vector<double> *pt_calib{nullptr};  // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<double> *e{nullptr};         // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<double> *eta{nullptr};       // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<double> *phi{nullptr};       // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<double> *t{nullptr};         // NOLINT(misc-non-private-member-variables-in-classes) jet time (timing only)
    std::vector<double> *ohcal_frac{nullptr};  // NOLINT(misc-non-private-member-variables-in-classes) (timing only)
    std::vector<double> *lead_pt{nullptr};     // NOLINT(misc-non-private-member-variables-in-classes) leading constituent tower pT
    std::vector<int> *lead_calo{nullptr};      // NOLINT(misc-non-private-member-variables-in-classes) its calo layer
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
    int seeds{0};
    float calo_v2{0};
    float t0{0};  // MBD t0 (timing only)
    std::array<std::vector<float> *, N_ARMS> qx{};
    std::array<std::vector<float> *, N_ARMS> qy{};
    std::array<std::vector<float> *, N_ARMS> qx_rec{};
    std::array<std::vector<float> *, N_ARMS> qy_rec{};
    std::array<std::vector<float> *, N_ARMS> qx_raw{};
    std::array<std::vector<float> *, N_ARMS> qy_raw{};
    std::array<std::array<JetData, m_n_radii>, N_JET_TYPES> jets{};
  };

  // Per jet type and radius
  struct JetHists
  {
    // [hemisphere][arm]: <Re(u Q*)>, <Im(u Q*)> (flattened Q), <Re(u Q_rec*)>, <Re(u Q_raw*)> vs centrality and
    // calibrated pT
    std::array<std::array<TProfile2D *, N_ARMS>, N_HEMIS> p2uQ_re{};
    std::array<std::array<TProfile2D *, N_ARMS>, N_HEMIS> p2uQ_im{};
    std::array<std::array<TProfile2D *, N_ARMS>, N_HEMIS> p2uQRec_re{};
    std::array<std::array<TProfile2D *, N_ARMS>, N_HEMIS> p2uQRaw_re{};
    // [hemisphere]: <cos 2phi>, <sin 2phi> (acceptance QA), jet counts
    std::array<TProfile2D *, N_HEMIS> p2ux{};
    std::array<TProfile2D *, N_HEMIS> p2uy{};
    std::array<TH2 *, N_HEMIS> h2JetPtCent{};
    // Flow-failure events, iternf only: [hemisphere][arm] <Re(u Q*)>, [hemisphere] jet counts
    std::array<std::array<TProfile2D *, N_ARMS>, N_HEMIS> p2uQ_re_ffail{};
    std::array<TH2 *, N_HEMIS> h2JetPtCent_ffail{};
    // Calo v2 cut events, both jet types: [hemisphere][arm] <Re(u Q*)>, [hemisphere] jet counts; _tw: in-time jets only
    std::array<std::array<TProfile2D *, N_ARMS>, N_HEMIS> p2uQ_re_v2cut{};
    std::array<TH2 *, N_HEMIS> h2JetPtCent_v2cut{};
    std::array<std::array<TProfile2D *, N_ARMS>, N_HEMIS> p2uQ_re_v2cut_tw{};
    std::array<TH2 *, N_HEMIS> h2JetPtCent_v2cut_tw{};
    // QA distributions per coarse pT class, opposite-hemisphere arm: Re(u Q_opp*) vs centrality, and phi - Psi_opp
    // vs centrality weighted by |Q_opp|
    std::array<TH2 *, m_n_dist_pt> h2uQ_re{};
    std::array<TH2 *, m_n_dist_pt> h2DphiQw{};
    // In-time jets (timing only): the hists above without the raw level and the Re(u Q_opp*) distributions
    std::array<std::array<TProfile2D *, N_ARMS>, N_HEMIS> p2uQ_re_tw{};
    std::array<std::array<TProfile2D *, N_ARMS>, N_HEMIS> p2uQ_im_tw{};
    std::array<std::array<TProfile2D *, N_ARMS>, N_HEMIS> p2uQRec_re_tw{};
    std::array<TProfile2D *, N_HEMIS> p2ux_tw{};
    std::array<TProfile2D *, N_HEMIS> p2uy_tw{};
    std::array<TH2 *, N_HEMIS> h2JetPtCent_tw{};
    std::array<TH2 *, m_n_dist_pt> h2DphiQw_tw{};
    // Calo v2 QA (before the calo v2 cut, no flow failure): calo_v2_iter vs leading-jet calibrated pT, per 20 % class
    std::array<TH2 *, m_n_qa_cent> h2CaloV2LeadPt{};
    // Timing QA (selected events, timing only): t_corr vs calibrated pT per 20 % class; jets with t_corr not finite
    std::array<TH2 *, m_n_qa_cent> h2TimeCorrPt{};
    TH1 *hTimeNaNPt{nullptr};
    // Partner tags (selected events): [tag][threshold][hemisphere] <Re(u Q_opp*)> and counts; _tw: jet and partner in time
    std::array<std::array<std::array<TProfile2D *, N_HEMIS>, m_n_partner>, N_TAGS> p2uQopp_re_tag{};
    std::array<std::array<std::array<TH2 *, N_HEMIS>, m_n_partner>, N_TAGS> h2JetPtCent_tag{};
    std::array<std::array<std::array<TProfile2D *, N_HEMIS>, m_n_partner>, N_TAGS> p2uQopp_re_tag_tw{};
    std::array<std::array<std::array<TH2 *, N_HEMIS>, m_n_partner>, N_TAGS> h2JetPtCent_tag_tw{};
    // Pair QA (selected events): |dphi| to every other jet above the threshold vs the jet's pT, [threshold][20 % class]
    std::array<std::array<TH2 *, m_n_qa_cent>, m_n_partner> h2PairDphi{};
    std::array<std::array<TH2 *, m_n_qa_cent>, m_n_partner> h2PairDphi_tw{};
    // Hard core (selected events): [threshold][hemisphere] <Re(u Q_opp*)> and counts of the jets with the leading tower at
    // or above the threshold; _tw: in-time jets
    std::array<std::array<TProfile2D *, N_HEMIS>, m_n_core> p2uQopp_re_core{};
    std::array<std::array<TH2 *, N_HEMIS>, m_n_core> h2JetPtCent_core{};
    std::array<std::array<TProfile2D *, N_HEMIS>, m_n_core> p2uQopp_re_core_tw{};
    std::array<std::array<TH2 *, N_HEMIS>, m_n_core> h2JetPtCent_core_tw{};
    // Leading-tower QA (selected events): leading-tower pT vs jet pT, [20 % class][calo layer of the leading tower]
    std::array<std::array<TH2 *, JetCore::n_calo>, m_n_qa_cent> h2LeadPt{};
    std::array<std::array<TH2 *, JetCore::n_calo>, m_n_qa_cent> h2LeadPt_tw{};
  };

  // Per-event cache of the jets of one type and radius (fill_jets): passes the cuts, in time
  struct JetFlags
  {
    std::vector<char> pass;     // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<char> in_time;  // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<double> t_corr; // NOLINT(misc-non-private-member-variables-in-classes)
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
  std::vector<JetEventSel::Timing> m_timing;  // per radius (JetEventSel::read_timing), empty without timing files
  bool m_has_timing{false};

  // --- State ---
  EventData m_event_data;
  std::array<QVec, N_ARMS> m_q{};      // flattened, n = 2
  std::array<QVec, N_ARMS> m_q_rec{};  // recentered, n = 2
  std::array<QVec, N_ARMS> m_q_raw{};  // raw, n = 2
  std::unique_ptr<TChain> m_chain;
  JetEventSel::CaloMBDCut m_calo_mbd;

  // Event hists
  TH1 *m_hEvent{nullptr};
  TH1 *m_hCentrality{nullptr};
  TH2 *m_h2EPStatusCent{nullptr};
  TH1 *m_hFlowFailCent{nullptr};
  std::array<TH2 *, 2> m_h2SeedsCent{};   // [ok, ffail]
  std::array<TH2 *, 2> m_h2CaloV2Cent{};  // [ok, ffail]
  TProfile *m_pQSQN_re{nullptr};
  TProfile *m_pQSQN_im{nullptr};
  TProfile *m_pQSQN_re_ffail{nullptr};
  TH1 *m_hCaloV2CutCent{nullptr};
  TProfile *m_pQSQN_re_v2cut{nullptr};
  TProfile *m_pQSQNRec_re{nullptr};
  TProfile *m_pQSQNRec_im{nullptr};
  TProfile *m_pQSQNRaw_re{nullptr};
  TProfile *m_pQSQNRaw_im{nullptr};
  std::array<TProfile *, N_ARMS> m_pQ2{};     // <|Q|^2>, flattened
  std::array<TProfile *, N_ARMS> m_pQx{};     // <Qx>, flattened (should be 0)
  std::array<TProfile *, N_ARMS> m_pQy{};
  std::array<TProfile *, N_ARMS> m_pQxRec{};  // <Qx_rec> (should be 0)
  std::array<TProfile *, N_ARMS> m_pQyRec{};
  std::array<TProfile *, N_ARMS> m_pQxRaw{};  // <Qx_raw>: the recentering offsets
  std::array<TProfile *, N_ARMS> m_pQyRaw{};
  TH2 *m_h2QSQN_re{nullptr};

  std::array<std::array<JetHists, m_n_radii>, N_JET_TYPES> m_jet_hists{};
  JetFlags m_flags;

  std::map<std::string, std::unique_ptr<TH1>> m_hists_all;  // owns every hist, saved by name

  // --- Helpers ---
  void setup_calo_mbd_cut();
  void setup_timing();
  void setup_chain();
  void init_hists();
  bool check_CaloMBD() const;
  bool read_q();
  void check_run() const;
  void fill_event_qa(bool ffail);
  void fill_event();
  void fill_calo_v2_qa();
  void fill_jets(size_t it, size_t ir, EvClass cls);
  void fill_partner_tags(size_t it, size_t ir, size_t j, size_t ih, double ux, double uy, int iqc);
  void fill_core(size_t it, size_t ir, size_t j, size_t ih, double ux, double uy, int iqc, bool in_time);
  bool pass_jet(const JetData &jd, size_t j, size_t ir) const;
  double time_corr(size_t ir, const JetData &jd, size_t j) const;
  void process_events();
  void save_results() const;
  static int dist_pt_class(double pt);
  static int qa_cent_class(double cent);
  static std::string edge_tag(double x);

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

// The Calo-MBD consistency cut, as in Jet-Dijet / Jet-Anav3 (JetEventSel::CaloMBDCut): total calo energy within sigma_cut
// standard deviations of its mean at the event's MBD charge, from h2TotalCaloE_MBD of the run's event_qa file
void JetV2::setup_calo_mbd_cut()
{
  m_calo_mbd.load(m_calo_mbd_file, m_sigma_cut);
}

bool JetV2::check_CaloMBD() const
{
  const auto &ed = m_event_data;
  const double total_energy = ed.emcal_energy + ed.ihcal_energy + ed.ohcal_energy;
  const double mbd_total = ed.mbd_charge_south + ed.mbd_charge_north;
  return m_calo_mbd.pass(total_energy, mbd_total);
}

// The timing correction f(x) (one 0-60 % row per radius) and the single timing window per radius (the pt_lo = pt_hi = -1
// rows; the per-pT rows are not used), JetEventSel::read_timing. Both files or none.
void JetV2::setup_timing()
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

// t_corr = t - t0 - f(clamp(x, x_lo, x_hi)) of jet j; NaN if t, t0 or x is not finite
double JetV2::time_corr(size_t ir, const JetData &jd, size_t j) const
{
  return JetEventSel::time_corr(m_timing[ir], (*jd.t)[j], (*jd.ohcal_frac)[j], m_event_data.t0);
}

void JetV2::setup_chain()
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
      throw std::runtime_error(std::format("Could not find Branch '{}' in file '{}'", name, m_input_file));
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
  enable("seeds_iter", &ed.seeds);
  enable("calo_v2_iter", &ed.calo_v2);
  if (m_has_timing)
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

  for (size_t it = 0; it < N_JET_TYPES; ++it)
  {
    for (size_t ir = 0; ir < m_n_radii; ++ir)
    {
      const std::string tag = std::format("{}_{}", m_jet_tag[it], m_radius_tag[ir]);
      JetData &jd = ed.jets[it][ir];
      enable(std::format("pt_calib_{}", tag), &jd.pt_calib);
      enable(std::format("e_{}", tag), &jd.e);
      enable(std::format("eta_{}", tag), &jd.eta);
      enable(std::format("phi_{}", tag), &jd.phi);
      enable(std::format("lead_pt_{}", tag), &jd.lead_pt);
      enable(std::format("lead_calo_{}", tag), &jd.lead_calo);
      if (m_has_timing)
      {
        enable(std::format("t_{}", tag), &jd.t);
        enable(std::format("ohcal_frac_{}", tag), &jd.ohcal_frac);
      }
    }
  }
}

std::string JetV2::edge_tag(double x)
{
  return (x == std::floor(x)) ? std::format("{:.0f}", x) : std::format("{}", x);
}

int JetV2::dist_pt_class(double pt)
{
  if (!(pt >= m_dist_pt_edges.front()) || !(pt < m_dist_pt_edges.back()))
  {
    return -1;
  }
  const auto it = std::upper_bound(m_dist_pt_edges.begin(), m_dist_pt_edges.end(), pt);
  return static_cast<int>(std::distance(m_dist_pt_edges.begin(), it)) - 1;
}

// The 20 % class of the QA hists; -1 outside 0-60 %
int JetV2::qa_cent_class(double cent)
{
  if (!(cent >= m_qa_cent_edges.front()) || !(cent < m_qa_cent_edges.back()))
  {
    return -1;
  }
  const auto it = std::upper_bound(m_qa_cent_edges.begin(), m_qa_cent_edges.end(), cent);
  return static_cast<int>(std::distance(m_qa_cent_edges.begin(), it)) - 1;
}

void JetV2::init_hists()
{
  std::cout << "Processing... init_hists" << std::endl;

  const std::string cent_axis = "Centrality [%]";
  const std::string pt_axis = "Calibrated Jet p_{T} [GeV]";
  const std::string sel_label = "|z| < 10 cm, MB, Good Calo-Cent, ep_status 0";

  // --- Event hists ---
  m_hEvent = book<TH1D>("hEvent", "Events; ; Events", N_EVENT_BINS, 0, N_EVENT_BINS);
  const std::string v2_label = m_calo_v2_max > 0 ? std::format("|v_{{2}}^{{calo}}| < {:g}", m_calo_v2_max) : std::string("No v_{2}^{calo} Cut");
  const std::array<std::string, N_EVENT_BINS> labels = {
      "Entries (MB skim)", "|z| < 10 cm", "Centrality 0-60%", "Good Calo-Cent", "ep_status 0, Q finite", "No Flow Failure", v2_label};
  for (size_t i = 0; i < labels.size(); ++i)
  {
    m_hEvent->GetXaxis()->SetBinLabel(static_cast<int>(i) + 1, labels[i].c_str());
  }

  m_hCentrality = book<TH1D>("hCentrality", std::format("Selected Events; {}; Events", cent_axis).c_str(), m_bins_cent, m_cent_low, m_cent_high);

  m_h2EPStatusCent = book<TH2D>("h2EPStatusCent", std::format("ep_status (|z| < 10 cm, Good Calo-Cent); {}; ep_status", cent_axis).c_str(),
                                m_bins_cent, m_cent_low, m_cent_high, m_n_ep_status, -0.5, m_n_ep_status - 0.5);
  const std::array<std::string, m_n_ep_status> status_labels = {"Calibrated", "Zero Charge", "Cent Out of Range", "No Calib", "Non-finite Q"};
  for (size_t i = 0; i < status_labels.size(); ++i)
  {
    m_h2EPStatusCent->GetYaxis()->SetBinLabel(static_cast<int>(i) + 1, status_labels[i].c_str());
  }

  m_hFlowFailCent = book<TH1D>("hFlowFailCent", std::format("Flow-Failure Events ({}); {}; Events", sel_label, cent_axis).c_str(),
                               m_bins_cent, m_cent_low, m_cent_high);
  const std::array<const char *, 2> ok_tag = {"ok", "ffail"};
  for (size_t k = 0; k < 2; ++k)
  {
    m_h2SeedsCent[k] = book<TH2D>(std::format("h2SeedsCent_{}", ok_tag[k]), std::format("{} Events; {}; Seeds (iter)", ok_tag[k], cent_axis).c_str(),
                                  m_bins_cent, m_cent_low, m_cent_high, m_bins_seeds, -0.5, m_seeds_max - 0.5);
    // before the calo v2 cut
    m_h2CaloV2Cent[k] = book<TH2D>(std::format("h2CaloV2Cent_{}", ok_tag[k]), std::format("{} Events; {}; Calo v_{{2}} (iter)", ok_tag[k], cent_axis).c_str(),
                                   m_bins_cent, m_cent_low, m_cent_high, m_bins_calo_v2, -m_calo_v2_axis, m_calo_v2_axis);
  }
  m_hCaloV2CutCent = book<TH1D>("hCaloV2CutCent", std::format("Events Cut by {} (No Flow Failure); {}; Events", v2_label, cent_axis).c_str(),
                                m_bins_cent, m_cent_low, m_cent_high);

  auto event_profile = [&](const std::string &name, const std::string &ylabel)
  {
    return book<TProfile>(name, std::format("Selected Events; {}; {}", cent_axis, ylabel).c_str(), m_bins_cent, m_cent_low, m_cent_high);
  };
  m_pQSQN_re = event_profile("pQSQN_re", "#LTRe(Q_{2}^{S} Q_{2}^{N*})#GT");
  m_pQSQN_im = event_profile("pQSQN_im", "#LTIm(Q_{2}^{S} Q_{2}^{N*})#GT");
  m_pQSQN_re_ffail = book<TProfile>("pQSQN_re_ffail", std::format("Flow-Failure Events; {}; #LTRe(Q_{{2}}^{{S}} Q_{{2}}^{{N*}})#GT", cent_axis).c_str(),
                                    m_bins_cent, m_cent_low, m_cent_high);
  m_pQSQN_re_v2cut = book<TProfile>("pQSQN_re_v2cut", std::format("Events Cut by {}; {}; #LTRe(Q_{{2}}^{{S}} Q_{{2}}^{{N*}})#GT", v2_label, cent_axis).c_str(),
                                    m_bins_cent, m_cent_low, m_cent_high);
  m_pQSQNRec_re = event_profile("pQSQNRec_re", "#LTRe(Q_{2,rec}^{S} Q_{2,rec}^{N*})#GT");
  m_pQSQNRec_im = event_profile("pQSQNRec_im", "#LTIm(Q_{2,rec}^{S} Q_{2,rec}^{N*})#GT");
  m_pQSQNRaw_re = event_profile("pQSQNRaw_re", "#LTRe(Q_{2,raw}^{S} Q_{2,raw}^{N*})#GT");
  m_pQSQNRaw_im = event_profile("pQSQNRaw_im", "#LTIm(Q_{2,raw}^{S} Q_{2,raw}^{N*})#GT");
  for (size_t ia = 0; ia < N_ARMS; ++ia)
  {
    const char *a = m_arm_tag[ia];
    m_pQ2[ia] = event_profile(std::format("pQ{}2", a), std::format("#LT|Q_{{2}}^{{{}}}|^{{2}}#GT", a));
    m_pQx[ia] = event_profile(std::format("pQx_{}", a), std::format("#LTQ_{{2,x}}^{{{}}}#GT", a));
    m_pQy[ia] = event_profile(std::format("pQy_{}", a), std::format("#LTQ_{{2,y}}^{{{}}}#GT", a));
    m_pQxRec[ia] = event_profile(std::format("pQxRec_{}", a), std::format("#LTQ_{{2,x,rec}}^{{{}}}#GT", a));
    m_pQyRec[ia] = event_profile(std::format("pQyRec_{}", a), std::format("#LTQ_{{2,y,rec}}^{{{}}}#GT", a));
    m_pQxRaw[ia] = event_profile(std::format("pQxRaw_{}", a), std::format("#LTQ_{{2,x,raw}}^{{{}}}#GT", a));
    m_pQyRaw[ia] = event_profile(std::format("pQyRaw_{}", a), std::format("#LTQ_{{2,y,raw}}^{{{}}}#GT", a));
  }

  m_h2QSQN_re = book<TH2D>("h2QSQN_re", std::format("Selected Events; {}; Re(Q_{{2}}^{{S}} Q_{{2}}^{{N*}})", cent_axis).c_str(),
                           m_bins_cent, m_cent_low, m_cent_high, m_bins_qsqn, -m_qsqn_max, m_qsqn_max);

  // --- Jet hists ---
  for (size_t it = 0; it < N_JET_TYPES; ++it)
  {
    for (size_t ir = 0; ir < m_n_radii; ++ir)
    {
      const char *r = m_radius_tag[ir];
      const std::string jt = std::format("{}_{}", m_jet_tag[it], r);
      const std::string jet_label = std::format("{} R = 0.{}, E > 0, |#eta| < {}", m_jet_tag[it], r[2], m_jet_eta_max[ir]);
      JetHists &h = m_jet_hists[it][ir];

      auto jet_profile = [&](const std::string &name, const std::string &label, const std::string &zlabel)
      {
        return book<TProfile2D>(name, std::format("{}; {}; {}; {}", label, cent_axis, pt_axis, zlabel).c_str(),
                                m_bins_cent, m_cent_low, m_cent_high, m_bins_pt, m_pt_low, m_pt_high);
      };

      auto jet_count = [&](const std::string &name, const std::string &label)
      {
        return book<TH2D>(name, std::format("{}; {}; {}; Jets", label, cent_axis, pt_axis).c_str(), m_bins_cent, m_cent_low, m_cent_high, m_bins_pt,
                          m_pt_low, m_pt_high);
      };

      for (size_t ih = 0; ih < N_HEMIS; ++ih)
      {
        const char *hm = m_hemi_tag[ih];
        const std::string label = std::format("{}, {}", jet_label, ih == ETAPOS ? "#eta > 0" : "#eta #leq 0");
        const std::string label_tw = label + ", in time";
        const std::string label_v2cut = std::format("{}, events cut by {}", label, v2_label);
        for (size_t ia = 0; ia < N_ARMS; ++ia)
        {
          const char *a = m_arm_tag[ia];
          const std::string re_label = std::format("#LTRe(u Q_{{2}}^{{{}*}})#GT", a);
          const std::string im_label = std::format("#LTIm(u Q_{{2}}^{{{}*}})#GT", a);
          const std::string rec_label = std::format("#LTRe(u Q_{{2,rec}}^{{{}*}})#GT", a);
          h.p2uQ_re[ih][ia] = jet_profile(std::format("p2uQ{}_re_{}_{}", a, jt, hm), label, re_label);
          h.p2uQ_im[ih][ia] = jet_profile(std::format("p2uQ{}_im_{}_{}", a, jt, hm), label, im_label);
          h.p2uQRec_re[ih][ia] = jet_profile(std::format("p2uQ{}Rec_re_{}_{}", a, jt, hm), label, rec_label);
          h.p2uQRaw_re[ih][ia] = jet_profile(std::format("p2uQ{}Raw_re_{}_{}", a, jt, hm), label, std::format("#LTRe(u Q_{{2,raw}}^{{{}*}})#GT", a));
          if (it == ITERNF)
          {
            h.p2uQ_re_ffail[ih][ia] = jet_profile(std::format("p2uQ{}_re_{}_{}_ffail", a, jt, hm), label + ", flow-failure events", re_label);
          }
          h.p2uQ_re_v2cut[ih][ia] = jet_profile(std::format("p2uQ{}_re_{}_{}_v2cut", a, jt, hm), label_v2cut, re_label);
          if (m_has_timing)
          {
            h.p2uQ_re_tw[ih][ia] = jet_profile(std::format("p2uQ{}_re_{}_{}_tw", a, jt, hm), label_tw, re_label);
            h.p2uQ_im_tw[ih][ia] = jet_profile(std::format("p2uQ{}_im_{}_{}_tw", a, jt, hm), label_tw, im_label);
            h.p2uQRec_re_tw[ih][ia] = jet_profile(std::format("p2uQ{}Rec_re_{}_{}_tw", a, jt, hm), label_tw, rec_label);
            h.p2uQ_re_v2cut_tw[ih][ia] = jet_profile(std::format("p2uQ{}_re_{}_{}_v2cut_tw", a, jt, hm), label_v2cut + ", in time", re_label);
          }
        }
        h.p2ux[ih] = jet_profile(std::format("p2ux_{}_{}", jt, hm), label, "#LTcos 2#phi#GT");
        h.p2uy[ih] = jet_profile(std::format("p2uy_{}_{}", jt, hm), label, "#LTsin 2#phi#GT");
        h.h2JetPtCent[ih] = jet_count(std::format("h2JetPtCent_{}_{}", jt, hm), label);
        if (it == ITERNF)
        {
          h.h2JetPtCent_ffail[ih] = jet_count(std::format("h2JetPtCent_{}_{}_ffail", jt, hm), label + ", flow-failure events");
        }
        h.h2JetPtCent_v2cut[ih] = jet_count(std::format("h2JetPtCent_{}_{}_v2cut", jt, hm), label_v2cut);
        if (m_has_timing)
        {
          h.p2ux_tw[ih] = jet_profile(std::format("p2ux_{}_{}_tw", jt, hm), label_tw, "#LTcos 2#phi#GT");
          h.p2uy_tw[ih] = jet_profile(std::format("p2uy_{}_{}_tw", jt, hm), label_tw, "#LTsin 2#phi#GT");
          h.h2JetPtCent_tw[ih] = jet_count(std::format("h2JetPtCent_{}_{}_tw", jt, hm), label_tw);
          h.h2JetPtCent_v2cut_tw[ih] = jet_count(std::format("h2JetPtCent_{}_{}_v2cut_tw", jt, hm), label_v2cut + ", in time");
        }
      }

      // calo v2 QA (before the calo v2 cut) and timing QA, per 20 % class
      const std::vector<double> lead_edges = lead_pt_edges();
      for (size_t ic = 0; ic < m_n_qa_cent; ++ic)
      {
        const std::string ctag = std::format("cent_{}_{}", edge_tag(m_qa_cent_edges[ic]), edge_tag(m_qa_cent_edges[ic + 1]));
        const std::string clabel = std::format("{}-{}%", edge_tag(m_qa_cent_edges[ic]), edge_tag(m_qa_cent_edges[ic + 1]));
        h.h2CaloV2LeadPt[ic] = book<TH2D>(std::format("h2CaloV2LeadPt_{}_{}", jt, ctag),
                                          std::format("{}, {}, no flow failure, before the v_{{2}}^{{calo}} cut ([0, 10): no jet); Leading {}; Calo v_{{2}} (iter)",
                                                      jet_label, clabel, pt_axis).c_str(),
                                          static_cast<int>(lead_edges.size()) - 1, lead_edges.data(), m_bins_calo_v2, -m_calo_v2_axis, m_calo_v2_axis);
        if (m_has_timing)
        {
          h.h2TimeCorrPt[ic] = book<TH2D>(std::format("h2TimeCorrPt_{}_{}", jt, ctag),
                                          std::format("{}, {}; {}; t - t_{{0}} - f(x) [ns]", jet_label, clabel, pt_axis).c_str(), m_bins_pt, m_pt_low,
                                          m_pt_high, m_bins_time, -m_time_max, m_time_max);
        }
      }
      if (m_has_timing)
      {
        h.hTimeNaNPt = book<TH1D>(std::format("hTimeNaNPt_{}", jt), std::format("{}, t, t_{{0}} or x not finite; {}; Jets", jet_label, pt_axis).c_str(),
                                  m_bins_pt, m_pt_low, m_pt_high);
      }

      for (size_t ip = 0; ip < m_n_dist_pt; ++ip)
      {
        const std::string pt_tag = std::format("pt_{}_{}", edge_tag(m_dist_pt_edges[ip]), edge_tag(m_dist_pt_edges[ip + 1]));
        const std::string label = std::format("{}, {} #leq p_{{T}} < {} GeV, opposite-hemisphere arm", jet_label,
                                              edge_tag(m_dist_pt_edges[ip]), edge_tag(m_dist_pt_edges[ip + 1]));
        h.h2uQ_re[ip] = book<TH2D>(std::format("h2uQ_re_{}_{}", jt, pt_tag), std::format("{}; {}; Re(u Q_{{2}}^{{opp*}}); Jets", label, cent_axis).c_str(),
                                   m_bins_cent, m_cent_low, m_cent_high, m_bins_uq, -m_uq_max, m_uq_max);
        h.h2DphiQw[ip] = book<TH2D>(std::format("h2DphiQw_{}_{}", jt, pt_tag),
                                    std::format("{}; {}; #phi - #Psi_{{2}}^{{opp}}; #Sigma |Q_{{2}}^{{opp}}|", label, cent_axis).c_str(),
                                    m_bins_cent, m_cent_low, m_cent_high, m_bins_dphi, -std::numbers::pi / 2, std::numbers::pi / 2);
        h.h2DphiQw[ip]->Sumw2();
        if (m_has_timing)
        {
          h.h2DphiQw_tw[ip] = book<TH2D>(std::format("h2DphiQw_{}_{}_tw", jt, pt_tag),
                                         std::format("{}, in time; {}; #phi - #Psi_{{2}}^{{opp}}; #Sigma |Q_{{2}}^{{opp}}|", label, cent_axis).c_str(),
                                         m_bins_cent, m_cent_low, m_cent_high, m_bins_dphi, -std::numbers::pi / 2, std::numbers::pi / 2);
          h.h2DphiQw_tw[ip]->Sumw2();
        }
      }

      // partner tags and the pair QA
      for (size_t ip = 0; ip < m_n_partner; ++ip)
      {
        const std::string ptag = std::format("ptmin{}", edge_tag(JetPartner::pt_min[ip]));
        for (size_t ig = 0; ig < N_TAGS; ++ig)
        {
          const std::string tlabel = std::format("{} partner p_{{T}} #geq {} GeV, |#Delta#eta| > {:g}", JetPartner::window_label[ig],
                                                 edge_tag(JetPartner::pt_min[ip]), JetPartner::deta_min);
          for (size_t ih = 0; ih < N_HEMIS; ++ih)
          {
            const char *hm = m_hemi_tag[ih];
            const std::string label = std::format("{}, {}, {}", jet_label, ih == ETAPOS ? "#eta > 0" : "#eta #leq 0", tlabel);
            const std::string re_label = std::format("#LTRe(u Q_{{2}}^{{{}*}})#GT", m_arm_tag[m_opp_arm[ih]]);
            const std::string name = std::format("{}_{}_{}_{}", jt, hm, JetPartner::window_tag[ig], ptag);
            h.p2uQopp_re_tag[ig][ip][ih] = jet_profile(std::format("p2uQopp_re_{}", name), label, re_label);
            h.h2JetPtCent_tag[ig][ip][ih] = jet_count(std::format("h2JetPtCent_{}", name), label);
            if (m_has_timing)
            {
              h.p2uQopp_re_tag_tw[ig][ip][ih] = jet_profile(std::format("p2uQopp_re_{}_tw", name), label + ", jet and partner in time", re_label);
              h.h2JetPtCent_tag_tw[ig][ip][ih] = jet_count(std::format("h2JetPtCent_{}_tw", name), label + ", jet and partner in time");
            }
          }
        }
        for (size_t ic = 0; ic < m_n_qa_cent; ++ic)
        {
          const std::string ctag = std::format("cent_{}_{}", edge_tag(m_qa_cent_edges[ic]), edge_tag(m_qa_cent_edges[ic + 1]));
          const std::string clabel = std::format("{}-{}%", edge_tag(m_qa_cent_edges[ic]), edge_tag(m_qa_cent_edges[ic + 1]));
          const std::string title = std::format("{}, {}, pairs with an other jet of p_{{T}} #geq {} GeV, |#Delta#eta| > {:g}", jet_label, clabel,
                                                edge_tag(JetPartner::pt_min[ip]), JetPartner::deta_min);
          h.h2PairDphi[ip][ic] = book<TH2D>(std::format("h2PairDphi_{}_{}_{}", jt, ptag, ctag), std::format("{}; {}; |#Delta#phi|; Pairs", title, pt_axis).c_str(),
                                            m_bins_pt, m_pt_low, m_pt_high, JetPartner::bins_pair_dphi, 0, std::numbers::pi);
          if (m_has_timing)
          {
            h.h2PairDphi_tw[ip][ic] = book<TH2D>(std::format("h2PairDphi_{}_{}_{}_tw", jt, ptag, ctag),
                                                 std::format("{}, both in time; {}; |#Delta#phi|; Pairs", title, pt_axis).c_str(), m_bins_pt, m_pt_low,
                                                 m_pt_high, JetPartner::bins_pair_dphi, 0, std::numbers::pi);
          }
        }
      }

      // hard core and the leading-tower QA
      for (size_t ik = 0; ik < m_n_core; ++ik)
      {
        const std::string ktag = std::format("leadpt{}", edge_tag(JetCore::lead_pt_min[ik]));
        for (size_t ih = 0; ih < N_HEMIS; ++ih)
        {
          const char *hm = m_hemi_tag[ih];
          const std::string label = std::format("{}, {}, leading tower p_{{T}} #geq {} GeV", jet_label, ih == ETAPOS ? "#eta > 0" : "#eta #leq 0",
                                                edge_tag(JetCore::lead_pt_min[ik]));
          const std::string re_label = std::format("#LTRe(u Q_{{2}}^{{{}*}})#GT", m_arm_tag[m_opp_arm[ih]]);
          const std::string name = std::format("{}_{}_{}", jt, hm, ktag);
          h.p2uQopp_re_core[ik][ih] = jet_profile(std::format("p2uQopp_re_{}", name), label, re_label);
          h.h2JetPtCent_core[ik][ih] = jet_count(std::format("h2JetPtCent_{}", name), label);
          if (m_has_timing)
          {
            h.p2uQopp_re_core_tw[ik][ih] = jet_profile(std::format("p2uQopp_re_{}_tw", name), label + ", in time", re_label);
            h.h2JetPtCent_core_tw[ik][ih] = jet_count(std::format("h2JetPtCent_{}_tw", name), label + ", in time");
          }
        }
      }
      for (size_t ic = 0; ic < m_n_qa_cent; ++ic)
      {
        const std::string ctag = std::format("cent_{}_{}", edge_tag(m_qa_cent_edges[ic]), edge_tag(m_qa_cent_edges[ic + 1]));
        const std::string clabel = std::format("{}-{}%", edge_tag(m_qa_cent_edges[ic]), edge_tag(m_qa_cent_edges[ic + 1]));
        for (size_t ik = 0; ik < JetCore::n_calo; ++ik)
        {
          const std::string title = std::format("{}, {}, leading tower in the {}", jet_label, clabel, JetCore::calo_label[ik]);
          const std::string name = std::format("h2LeadPt_{}_{}_{}", jt, JetCore::calo_tag[ik], ctag);
          h.h2LeadPt[ic][ik] = book<TH2D>(name, std::format("{}; {}; Leading Tower p_{{T}} [GeV]; Jets", title, pt_axis).c_str(), m_bins_pt, m_pt_low,
                                          m_pt_high, JetCore::bins_lead_pt, 0, JetCore::lead_pt_max);
          if (m_has_timing)
          {
            h.h2LeadPt_tw[ic][ik] = book<TH2D>(name + "_tw", std::format("{}, in time; {}; Leading Tower p_{{T}} [GeV]; Jets", title, pt_axis).c_str(),
                                               m_bins_pt, m_pt_low, m_pt_high, JetCore::bins_lead_pt, 0, JetCore::lead_pt_max);
          }
        }
      }
    }
  }

  std::cout << std::format("Booked {} histograms\n", m_hists_all.size());
}

// The n = 2 Q vectors of both arms, flattened, recentered and raw; false if a vector is missing or not finite
bool JetV2::read_q()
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
    m_q[ia] = {(*ed.qx[ia])[m_q_index_n2], (*ed.qy[ia])[m_q_index_n2]};
    m_q_rec[ia] = {(*ed.qx_rec[ia])[m_q_index_n2], (*ed.qy_rec[ia])[m_q_index_n2]};
    m_q_raw[ia] = {(*ed.qx_raw[ia])[m_q_index_n2], (*ed.qy_raw[ia])[m_q_index_n2]};
  }
  return true;
}

// The Calo-MBD file must belong to the run of the trees (checked when its name is <run>.root, as the event_qa files are)
void JetV2::check_run() const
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

// Seeds and calo v2 of the iter subtraction, flow failure or not, before the calo v2 cut
void JetV2::fill_event_qa(bool ffail)
{
  const auto &ed = m_event_data;
  m_h2SeedsCent[ffail ? 1 : 0]->Fill(ed.centrality, ed.seeds);
  m_h2CaloV2Cent[ffail ? 1 : 0]->Fill(ed.centrality, ed.calo_v2);
}

// The event profiles of the selected events
void JetV2::fill_event()
{
  const double cent = m_event_data.centrality;
  const QVec &s = m_q[SOUTH];
  const QVec &n = m_q[NORTH];
  const QVec &sc = m_q_rec[SOUTH];
  const QVec &nc = m_q_rec[NORTH];
  const QVec &sr = m_q_raw[SOUTH];
  const QVec &nr = m_q_raw[NORTH];
  const double qsqn_re = s.x * n.x + s.y * n.y;

  m_hCentrality->Fill(cent);
  m_pQSQN_re->Fill(cent, qsqn_re);
  m_pQSQN_im->Fill(cent, s.y * n.x - s.x * n.y);
  m_pQSQNRec_re->Fill(cent, sc.x * nc.x + sc.y * nc.y);
  m_pQSQNRec_im->Fill(cent, sc.y * nc.x - sc.x * nc.y);
  m_pQSQNRaw_re->Fill(cent, sr.x * nr.x + sr.y * nr.y);
  m_pQSQNRaw_im->Fill(cent, sr.y * nr.x - sr.x * nr.y);
  for (size_t ia = 0; ia < N_ARMS; ++ia)
  {
    m_pQ2[ia]->Fill(cent, m_q[ia].x * m_q[ia].x + m_q[ia].y * m_q[ia].y);
    m_pQx[ia]->Fill(cent, m_q[ia].x);
    m_pQy[ia]->Fill(cent, m_q[ia].y);
    m_pQxRec[ia]->Fill(cent, m_q_rec[ia].x);
    m_pQyRec[ia]->Fill(cent, m_q_rec[ia].y);
    m_pQxRaw[ia]->Fill(cent, m_q_raw[ia].x);
    m_pQyRaw[ia]->Fill(cent, m_q_raw[ia].y);
  }
  m_h2QSQN_re->Fill(cent, qsqn_re);
}

// The jet cuts: E > 0, |eta| < eta_max of the radius, finite calibrated pT, eta and phi
bool JetV2::pass_jet(const JetData &jd, size_t j, size_t ir) const
{
  const double eta = (*jd.eta)[j];
  return (*jd.e)[j] > 0 && std::isfinite((*jd.pt_calib)[j]) && std::isfinite(eta) && std::isfinite((*jd.phi)[j]) && std::abs(eta) < m_jet_eta_max[ir];
}

// calo_v2_iter vs the leading calibrated pT of every jet type and radius (no flow failure, before the calo v2 cut);
// events without a jet passing the cuts are filled at m_lead_pt_no_jet
void JetV2::fill_calo_v2_qa()
{
  const auto &ed = m_event_data;
  const int ic = qa_cent_class(ed.centrality);
  if (ic < 0)
  {
    return;
  }
  for (size_t it = 0; it < N_JET_TYPES; ++it)
  {
    for (size_t ir = 0; ir < m_n_radii; ++ir)
    {
      const JetData &jd = ed.jets[it][ir];
      double lead = m_lead_pt_no_jet;
      for (size_t j = 0; j < jd.pt_calib->size(); ++j)
      {
        if (pass_jet(jd, j, ir))
        {
          lead = std::max(lead, (*jd.pt_calib)[j]);
        }
      }
      m_jet_hists[it][ir].h2CaloV2LeadPt[static_cast<size_t>(ic)]->Fill(lead, ed.calo_v2);
    }
  }
}

// Jets of one type and radius passing pass_jet, by event class:
//   SEL    the SP hists, the QA distributions, the timing QA and the in-time copies (_tw);
//   FFAIL  iternf only: <Re(u Q*)> and counts (_ffail);
//   V2CUT  <Re(u Q*)> and counts (_v2cut), and their in-time copies (_v2cut_tw).
void JetV2::fill_jets(size_t it, size_t ir, EvClass cls)
{
  const JetData &jd = m_event_data.jets[it][ir];
  JetHists &h = m_jet_hists[it][ir];
  const double cent = m_event_data.centrality;
  const int iqc = qa_cent_class(cent);

  const size_t n_jets = jd.pt_calib->size();
  if (jd.e->size() != n_jets || jd.eta->size() != n_jets || jd.phi->size() != n_jets || jd.lead_pt->size() != n_jets ||
      jd.lead_calo->size() != n_jets || (m_has_timing && (jd.t->size() != n_jets || jd.ohcal_frac->size() != n_jets)))
  {
    throw std::runtime_error(std::format("Jet vectors of {}_{} differ in size (run {} event {})", m_jet_tag[it], m_radius_tag[ir],
                                         m_event_data.run, m_event_data.event));
  }

  // the cuts and the timing of every jet first: the partner tags need them for the other jets of the event
  JetFlags &fl = m_flags;
  fl.pass.assign(n_jets, 0);
  fl.in_time.assign(n_jets, 0);
  fl.t_corr.assign(n_jets, std::numeric_limits<double>::quiet_NaN());
  for (size_t j = 0; j < n_jets; ++j)
  {
    fl.pass[j] = static_cast<char>(pass_jet(jd, j, ir));
    if (fl.pass[j] && m_has_timing && cls != FFAIL)
    {
      // in time: t_corr finite and inside the window of the radius
      const double tc = time_corr(ir, jd, j);
      fl.t_corr[j] = tc;
      fl.in_time[j] = static_cast<char>(std::isfinite(tc) && tc >= m_timing[ir].t_lo && tc <= m_timing[ir].t_hi);
    }
  }

  for (size_t j = 0; j < n_jets; ++j)
  {
    if (!fl.pass[j])
    {
      continue;
    }
    const double pt = (*jd.pt_calib)[j];
    const double eta = (*jd.eta)[j];
    const double phi = (*jd.phi)[j];

    const size_t ih = (eta > 0) ? ETAPOS : ETANEG;
    const double ux = std::cos(2 * phi);
    const double uy = std::sin(2 * phi);

    if (cls == FFAIL)
    {
      for (size_t ia = 0; ia < N_ARMS; ++ia)
      {
        h.p2uQ_re_ffail[ih][ia]->Fill(cent, pt, ux * m_q[ia].x + uy * m_q[ia].y);
      }
      h.h2JetPtCent_ffail[ih]->Fill(cent, pt);
      continue;
    }

    const double tc = fl.t_corr[j];
    const bool in_time = fl.in_time[j] != 0;

    if (cls == V2CUT)
    {
      for (size_t ia = 0; ia < N_ARMS; ++ia)
      {
        const double re = ux * m_q[ia].x + uy * m_q[ia].y;
        h.p2uQ_re_v2cut[ih][ia]->Fill(cent, pt, re);
        if (in_time)
        {
          h.p2uQ_re_v2cut_tw[ih][ia]->Fill(cent, pt, re);
        }
      }
      h.h2JetPtCent_v2cut[ih]->Fill(cent, pt);
      if (in_time)
      {
        h.h2JetPtCent_v2cut_tw[ih]->Fill(cent, pt);
      }
      continue;
    }

    for (size_t ia = 0; ia < N_ARMS; ++ia)
    {
      const QVec &q = m_q[ia];
      const QVec &qc = m_q_rec[ia];
      const QVec &qr = m_q_raw[ia];
      const double re = ux * q.x + uy * q.y;
      const double im = uy * q.x - ux * q.y;
      const double rec = ux * qc.x + uy * qc.y;
      h.p2uQ_re[ih][ia]->Fill(cent, pt, re);
      h.p2uQ_im[ih][ia]->Fill(cent, pt, im);
      h.p2uQRec_re[ih][ia]->Fill(cent, pt, rec);
      h.p2uQRaw_re[ih][ia]->Fill(cent, pt, ux * qr.x + uy * qr.y);
      if (in_time)
      {
        h.p2uQ_re_tw[ih][ia]->Fill(cent, pt, re);
        h.p2uQ_im_tw[ih][ia]->Fill(cent, pt, im);
        h.p2uQRec_re_tw[ih][ia]->Fill(cent, pt, rec);
      }
    }
    h.p2ux[ih]->Fill(cent, pt, ux);
    h.p2uy[ih]->Fill(cent, pt, uy);
    h.h2JetPtCent[ih]->Fill(cent, pt);
    if (in_time)
    {
      h.p2ux_tw[ih]->Fill(cent, pt, ux);
      h.p2uy_tw[ih]->Fill(cent, pt, uy);
      h.h2JetPtCent_tw[ih]->Fill(cent, pt);
    }

    // timing QA
    if (m_has_timing)
    {
      if (!std::isfinite(tc))
      {
        h.hTimeNaNPt->Fill(pt);
      }
      else if (iqc >= 0)
      {
        h.h2TimeCorrPt[static_cast<size_t>(iqc)]->Fill(pt, tc);
      }
    }

    fill_partner_tags(it, ir, j, ih, ux, uy, iqc);
    fill_core(it, ir, j, ih, ux, uy, iqc, in_time);

    // QA distributions with the opposite-hemisphere arm
    const int ip = dist_pt_class(pt);
    if (ip >= 0)
    {
      const QVec &q = m_q[m_opp_arm[ih]];
      const auto ipc = static_cast<size_t>(ip);
      h.h2uQ_re[ipc]->Fill(cent, ux * q.x + uy * q.y);
      const double q_mag = std::hypot(q.x, q.y);
      if (q_mag > 0)
      {
        const double psi = std::atan2(q.y, q.x) / 2;
        const double dphi = std::remainder(phi - psi, std::numbers::pi);
        h.h2DphiQw[ipc]->Fill(cent, dphi, q_mag);
        if (in_time)
        {
          h.h2DphiQw_tw[ipc]->Fill(cent, dphi, q_mag);
        }
      }
    }
  }
}

// Partner tags of jet j (selected events, after fill_jets has set m_flags; JetPartner.h): the highest partner pT per
// window, of all jets and of the in-time jets (j in time too); the jet fills the tag hists of every threshold its partner
// passes. Also the pair QA.
void JetV2::fill_partner_tags(size_t it, size_t ir, size_t j, size_t ih, double ux, double uy, int iqc)
{
  const JetData &jd = m_event_data.jets[it][ir];
  JetHists &h = m_jet_hists[it][ir];
  const JetFlags &fl = m_flags;
  const double cent = m_event_data.centrality;
  const double pt = (*jd.pt_calib)[j];

  auto pair_qa = [&](const auto &hists, size_t k, double adphi)
  {
    if (iqc < 0)
    {
      return;
    }
    for (size_t ip = 0; ip < m_n_partner; ++ip)
    {
      if ((*jd.pt_calib)[k] >= JetPartner::pt_min[ip])
      {
        hists[ip][static_cast<size_t>(iqc)]->Fill(pt, adphi);
      }
    }
  };
  const auto best = JetPartner::best_partner(j, *jd.pt_calib, *jd.eta, *jd.phi, [&](size_t k) { return fl.pass[k] != 0; },
                                             [&](size_t k, double adphi) { pair_qa(h.h2PairDphi, k, adphi); });
  std::array<double, N_TAGS> best_tw{};
  best_tw.fill(-1);
  if (m_has_timing && fl.in_time[j] != 0)
  {
    best_tw = JetPartner::best_partner(j, *jd.pt_calib, *jd.eta, *jd.phi, [&](size_t k) { return fl.pass[k] != 0 && fl.in_time[k] != 0; },
                                       [&](size_t k, double adphi) { pair_qa(h.h2PairDphi_tw, k, adphi); });
  }

  const QVec &q = m_q[m_opp_arm[ih]];
  const double re = ux * q.x + uy * q.y;
  for (size_t ig = 0; ig < N_TAGS; ++ig)
  {
    for (size_t ip = 0; ip < m_n_partner; ++ip)
    {
      if (best[ig] >= JetPartner::pt_min[ip])
      {
        h.p2uQopp_re_tag[ig][ip][ih]->Fill(cent, pt, re);
        h.h2JetPtCent_tag[ig][ip][ih]->Fill(cent, pt);
      }
      if (best_tw[ig] >= JetPartner::pt_min[ip])
      {
        h.p2uQopp_re_tag_tw[ig][ip][ih]->Fill(cent, pt, re);
        h.h2JetPtCent_tag_tw[ig][ip][ih]->Fill(cent, pt);
      }
    }
  }
}

// Hard core of jet j (selected events; JetCore.h): the jet fills the hists of every threshold its leading tower passes
// (and their in-time copies if in time), and the leading-tower QA
void JetV2::fill_core(size_t it, size_t ir, size_t j, size_t ih, double ux, double uy, int iqc, bool in_time)
{
  const JetData &jd = m_event_data.jets[it][ir];
  JetHists &h = m_jet_hists[it][ir];
  const double cent = m_event_data.centrality;
  const double pt = (*jd.pt_calib)[j];
  const double lead = (*jd.lead_pt)[j];
  const QVec &q = m_q[m_opp_arm[ih]];
  const double re = ux * q.x + uy * q.y;
  for (size_t ik = 0; ik < m_n_core; ++ik)
  {
    if (!JetCore::passes(lead, ik))
    {
      break;  // increasing thresholds
    }
    h.p2uQopp_re_core[ik][ih]->Fill(cent, pt, re);
    h.h2JetPtCent_core[ik][ih]->Fill(cent, pt);
    if (in_time)
    {
      h.p2uQopp_re_core_tw[ik][ih]->Fill(cent, pt, re);
      h.h2JetPtCent_core_tw[ik][ih]->Fill(cent, pt);
    }
  }
  const size_t calo = JetCore::calo((*jd.lead_calo)[j]);
  if (iqc >= 0 && calo < JetCore::n_calo && std::isfinite(lead))
  {
    h.h2LeadPt[static_cast<size_t>(iqc)][calo]->Fill(pt, lead);
    if (in_time)
    {
      h.h2LeadPt_tw[static_cast<size_t>(iqc)][calo]->Fill(pt, lead);
    }
  }
}

void JetV2::process_events()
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
    if (ed.ep_status != m_ep_calibrated || !read_q())
    {
      continue;
    }
    m_hEvent->Fill(EP);

    // flow failure: iternf jets into the _ffail hists
    const bool ffail = ed.is_flow_failure;
    fill_event_qa(ffail);
    if (ffail)
    {
      m_hFlowFailCent->Fill(cent);
      m_pQSQN_re_ffail->Fill(cent, m_q[SOUTH].x * m_q[NORTH].x + m_q[SOUTH].y * m_q[NORTH].y);
      for (size_t ir = 0; ir < m_n_radii; ++ir)
      {
        fill_jets(ITERNF, ir, FFAIL);
      }
      continue;
    }
    m_hEvent->Fill(NO_FLOW_FAIL);

    // calo v2 cut (NaN is cut): both jet types into the _v2cut hists
    fill_calo_v2_qa();
    const EvClass cls = (m_calo_v2_max > 0 && !(std::abs(ed.calo_v2) < m_calo_v2_max)) ? V2CUT : SEL;
    if (cls == V2CUT)
    {
      m_hCaloV2CutCent->Fill(cent);
      m_pQSQN_re_v2cut->Fill(cent, m_q[SOUTH].x * m_q[NORTH].x + m_q[SOUTH].y * m_q[NORTH].y);
    }
    else
    {
      m_hEvent->Fill(CALO_V2);
      fill_event();
    }

    for (size_t it = 0; it < N_JET_TYPES; ++it)
    {
      for (size_t ir = 0; ir < m_n_radii; ++ir)
      {
        fill_jets(it, ir, cls);
      }
    }
  }

  std::cout << "Finished... process_events" << std::endl;
}

void JetV2::save_results() const
{
  std::filesystem::create_directories(m_output_dir);

  const std::string output_stem = std::filesystem::path(m_input_file).stem().string();
  const std::string output_filename = std::format("{}/Jet-V2_{}.root", m_output_dir, output_stem);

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
  std::cout << std::format("Results saved to: {}", output_filename) << std::endl;
}

// ====================================================================
// Main
// ====================================================================
int main(int argc, const char *const argv[])
{
  gROOT->SetBatch(true);
  TH1::AddDirectory(false);

  if (argc < 3 || argc > 9)
  {
    std::cout << "Usage: " << argv[0]
              << " input_file calo_mbd_file [events] [output_directory] [sigma_cut] [calo_v2_max] [timing_corr_file] [timing_window_file]" << std::endl;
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
  std::cout << std::format("{:#<20}\n", "");

  try
  {
    JetV2 analysis(input_file, calo_mbd_file, events, output_dir);
    analysis.set_sigma_cut(sigma_cut);
    analysis.set_calo_v2_max(calo_v2_max);
    analysis.set_timing_files(timing_corr_file, timing_window_file);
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
