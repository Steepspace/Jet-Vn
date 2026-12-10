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
// Normalization (in the plot script): the selected events of a centrality bin (hCentrality) give jets per event; the
// cones are one per event inside the acceptance, so the cone pT distribution divided by its number of cones is a
// probability per cone. The number of independent cones per event is about 2 pi Delta_eta / (pi R^2), with Delta_eta the
// width of the allowed cone-centre range (the vertex range intersected with |eta| < eta_max), whose mean per centrality
// bin is pDetaAcc. Fake jets per event ~ P(cone pT) x 2 Delta_eta / R^2.
//
// Jet timing (with both timing files, as Jet-V2, tasks/jet-dijet-timing-iter.md): t_corr = t - t0 - f(clamp(x)); the
// in-time jets fill copies of the jet hists (_tw). The cones have no time.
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
#include <TFile.h>
#include <TH1.h>
#include <TH2.h>
#include <TProfile.h>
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
  // Unsubtracted cone pT: 0.5 GeV bins, 0 - 150 GeV
  static constexpr int m_bins_pt_unsub = 300;
  static constexpr double m_pt_unsub_high = 150;
  // Raw vs calibrated jet pT: calibrated 1 GeV bins 10 - 110 GeV, raw 0.5 GeV bins -10 - 110 GeV
  static constexpr int m_bins_pt_calib = 100;
  static constexpr double m_pt_calib_low = 10;
  static constexpr double m_pt_calib_high = 110;
  static constexpr int m_bins_pt_raw_map = 240;
  static constexpr double m_pt_raw_map_low = -10;
  static constexpr double m_pt_raw_map_high = 110;
  // Cone position QA
  static constexpr int m_bins_eta = 100;
  static constexpr double m_eta_axis = 1;
  static constexpr int m_bins_phi = 64;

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
    float t0{0};  // MBD t0 (timing only)
    std::array<std::vector<float> *, N_ARMS> qx{};
    std::array<std::vector<float> *, N_ARMS> qy{};
    std::array<std::vector<float> *, N_ARMS> qx_rec{};
    std::array<std::vector<float> *, N_ARMS> qy_rec{};
    std::array<std::vector<float> *, N_ARMS> qx_raw{};
    std::array<std::vector<float> *, N_ARMS> qy_raw{};
    std::array<JetData, m_n_radii> jets{};
    std::array<ConeData, m_n_radii> cones{};
  };

  // Per radius
  struct RadiusHists
  {
    // [event class]: cones inside the acceptance and jets passing the cuts, vs centrality
    std::array<TH2 *, N_EV_CLASSES> h2ConeSubPtCent{};    // subtracted cone pT (the fake jet candidate)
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

  std::array<RadiusHists, m_n_radii> m_hists{};

  std::map<std::string, std::unique_ptr<TH1>> m_hists_all;  // owns every hist, saved by name

  // --- Helpers ---
  void setup_timing();
  void setup_chain();
  void init_hists();
  bool check_CaloMBD() const;
  bool q_finite() const;
  void check_run() const;
  void fill_cone(size_t ir, EvClass cls);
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

  for (size_t ir = 0; ir < m_n_radii; ++ir)
  {
    const char *r = m_radius_tag[ir];
    JetData &jd = ed.jets[ir];
    enable(std::format("pt_iter_{}", r), &jd.pt);
    enable(std::format("pt_calib_iter_{}", r), &jd.pt_calib);
    enable(std::format("e_iter_{}", r), &jd.e);
    enable(std::format("eta_iter_{}", r), &jd.eta);
    if (m_has_timing)
    {
      enable(std::format("t_iter_{}", r), &jd.t);
      enable(std::format("ohcal_frac_iter_{}", r), &jd.ohcal_frac);
    }

    ConeData &cd = ed.cones[ir];
    enable(std::format("rcone_{}_eta", r), &cd.eta);
    enable(std::format("rcone_{}_phi", r), &cd.phi);
    enable(std::format("rcone_{}_pt", r), &cd.pt);
    enable(std::format("rcone_{}_sub1_pt", r), &cd.pt_sub);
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
      h.h2ConeUnsubPtCent[k] = book<TH2D>(std::format("h2ConeUnsubPtCent_{}{}", r, sfx),
                                          std::format("Random Cones (Unsubtracted), {}; {}; Cone p_{{T}} (no UE subtraction) [GeV]", lab, cent_axis).c_str(),
                                          m_bins_cent, m_cent_low, m_cent_high, m_bins_pt_unsub, 0, m_pt_unsub_high);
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
void JetRCone::fill_cone(size_t ir, EvClass cls)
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
  if (cls == SEL)
  {
    h.pConeBkgPt->Fill(cent, cd.pt - cd.pt_sub);
    h.h2ConeEtaPhi->Fill(cd.eta, cd.phi);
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
      (m_has_timing && (jd.t->size() != n_jets || jd.ohcal_frac->size() != n_jets)))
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
    h.h2JetRawPtCent[cls]->Fill(cent, pt);
    if (m_has_timing)
    {
      const double tc = JetEventSel::time_corr(m_timing[ir], (*jd.t)[j], (*jd.ohcal_frac)[j], ed.t0);
      if (m_timing[ir].in_window(tc))
      {
        h.h2JetRawPtCent_tw[cls]->Fill(cent, pt);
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

    for (size_t ir = 0; ir < m_n_radii; ++ir)
    {
      fill_cone(ir, cls);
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
    JetRCone analysis(input_file, calo_mbd_file, events, output_dir);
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
