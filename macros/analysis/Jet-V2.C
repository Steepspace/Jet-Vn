// Jet v2 vs centrality with the scalar product method (tasks/jet-v2-sp.md)
//
// Reads the f4a_bkgsub trees (11-26-26 on) with both jet types: 'iter' (flow-modulated UE subtraction) and 'iternf'
// (no flow), R = 0.2 and 0.3. Event selection: |z| < 10 cm (MB from the skim), centrality 0-60 %, Good Calo-Cent (the
// Calo-MBD cut of Jet-Dijet), calibrated sEPD Q vectors (ep_status 0, finite), and no flow failure of the iter
// subtraction (excluded by default; the failure events fill separate QA hists). Jets: E > 0, |eta| < 0.9 (R = 0.2) or
// 0.8 (R = 0.3); the pT axis is the calibrated pT, thresholds are applied later in the plot script.
//
// Scalar product with u = exp(2i phi_jet) and the n = 2 sEPD Q vectors of the south (S) and north (N) arms. The result
// pairs every jet with the arm in the opposite hemisphere (eta > 0 with Q_S, eta < 0 with Q_N); the other two pairs are
// filled too (non-flow check). The means are exact averages: TProfile / TProfile2D vs centrality (1 % bins) and calibrated
// pT (1 GeV bins, 10 - 100 GeV), for three versions of Q:
//   flattened  qx_<S|N>, qy_<S|N> from the tree (recentered x flattening matrix): the result;
//   raw        qx_raw_*, qy_raw_*: <u Q_raw*> and <Q_S,raw Q_N,raw*>;
//   recentered rebuilt in the plot script per run, from the raw sums and <Q_raw> (events), <u> (jets):
//              <u (Q_raw - <Q_raw>)*> = <u Q_raw*> - <u><Q_raw>*.
// Resolution term <Q_S Q_N*> over all selected events. Distributions of Re(Q_S Q_N*) and of Re(u Q_opp*) per pT class,
// and the |Q_opp|-weighted phi - Psi_opp distributions, are QA only.
//
// One output file per input (a job chunk of one run): all hists merge with hadd.

// -- utils
#include "myUtils.C"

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
#include <map>
#include <memory>
#include <numbers>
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
    setup_chain();
    init_hists();
    process_events();
    save_results();
  }

  void set_sigma_cut(double sigma) { m_sigma_cut = sigma; }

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
  static constexpr int m_bins_calo_v2 = 120;
  static constexpr double m_calo_v2_max = 0.3;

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
    std::array<std::vector<float> *, N_ARMS> qx{};
    std::array<std::vector<float> *, N_ARMS> qy{};
    std::array<std::vector<float> *, N_ARMS> qx_raw{};
    std::array<std::vector<float> *, N_ARMS> qy_raw{};
    std::array<std::array<JetData, m_n_radii>, N_JET_TYPES> jets{};
  };

  // Per jet type and radius
  struct JetHists
  {
    // [hemisphere][arm]: <Re(u Q*)>, <Im(u Q*)> (flattened Q), <Re(u Q_raw*)> vs centrality and calibrated pT
    std::array<std::array<TProfile2D *, N_ARMS>, N_HEMIS> p2uQ_re{};
    std::array<std::array<TProfile2D *, N_ARMS>, N_HEMIS> p2uQ_im{};
    std::array<std::array<TProfile2D *, N_ARMS>, N_HEMIS> p2uQRaw_re{};
    // [hemisphere]: <cos 2phi>, <sin 2phi> (for the recentered level and the acceptance QA), jet counts
    std::array<TProfile2D *, N_HEMIS> p2ux{};
    std::array<TProfile2D *, N_HEMIS> p2uy{};
    std::array<TH2 *, N_HEMIS> h2JetPtCent{};
    // Flow-failure events, iternf only: [hemisphere][arm] <Re(u Q*)>, [hemisphere] jet counts
    std::array<std::array<TProfile2D *, N_ARMS>, N_HEMIS> p2uQ_re_ffail{};
    std::array<TH2 *, N_HEMIS> h2JetPtCent_ffail{};
    // QA distributions per coarse pT class, opposite-hemisphere arm: Re(u Q_opp*) vs centrality, and phi - Psi_opp
    // vs centrality weighted by |Q_opp|
    std::array<TH2 *, m_n_dist_pt> h2uQ_re{};
    std::array<TH2 *, m_n_dist_pt> h2DphiQw{};
  };

  enum EventBin : std::uint8_t
  {
    ENTRIES,
    ZVTX,
    CENT,
    CALOMBD,
    EP,
    NO_FLOW_FAIL,
    N_EVENT_BINS
  };

  // --- Configuration ---
  std::string m_input_file;
  std::string m_calo_mbd_file;
  long long m_events_to_process;
  std::string m_output_dir;
  double m_sigma_cut{3.5};

  // --- State ---
  EventData m_event_data;
  std::array<QVec, N_ARMS> m_q{};      // flattened, n = 2
  std::array<QVec, N_ARMS> m_q_raw{};  // raw, n = 2
  std::unique_ptr<TChain> m_chain;
  std::unique_ptr<TProfile> m_profile_calo_mbd;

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
  TProfile *m_pQSQNRaw_re{nullptr};
  TProfile *m_pQSQNRaw_im{nullptr};
  std::array<TProfile *, N_ARMS> m_pQ2{};     // <|Q|^2>, flattened
  std::array<TProfile *, N_ARMS> m_pQx{};     // <Qx>, flattened (should be 0)
  std::array<TProfile *, N_ARMS> m_pQy{};
  std::array<TProfile *, N_ARMS> m_pQxRaw{};  // <Qx_raw>: the recentering offsets
  std::array<TProfile *, N_ARMS> m_pQyRaw{};
  TH2 *m_h2QSQN_re{nullptr};

  std::array<std::array<JetHists, m_n_radii>, N_JET_TYPES> m_jet_hists{};

  std::map<std::string, std::unique_ptr<TH1>> m_hists_all;  // owns every hist, saved by name

  // --- Helpers ---
  void setup_calo_mbd_cut();
  void setup_chain();
  void init_hists();
  bool check_CaloMBD() const;
  bool read_q();
  void check_run() const;
  void fill_event(bool ffail);
  void fill_jets(size_t it, size_t ir, bool ffail);
  void process_events();
  void save_results() const;
  static int dist_pt_class(double pt);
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

// The Calo-MBD consistency cut, as in Jet-Dijet / Jet-Anav3: total calo energy within sigma_cut standard deviations of its
// mean at the event's MBD charge, from h2TotalCaloE_MBD of the run's event_qa file
void JetV2::setup_calo_mbd_cut()
{
  if (m_calo_mbd_file.empty() || !std::filesystem::exists(m_calo_mbd_file))
  {
    throw std::runtime_error(std::format("Calo-MBD file does not exist: '{}'", m_calo_mbd_file));
  }

  std::unique_ptr<TFile> tfile(TFile::Open(m_calo_mbd_file.c_str(), "READ"));
  if (!tfile || tfile->IsZombie())
  {
    throw std::runtime_error(std::format("Could not open Calo-MBD file: {}", m_calo_mbd_file));
  }

  auto *h2 = dynamic_cast<TH2 *>(tfile->Get("h2TotalCaloE_MBD"));
  if (!h2)
  {
    throw std::runtime_error(std::format("h2TotalCaloE_MBD not found in {}", m_calo_mbd_file));
  }

  TProfile *pfx = h2->ProfileX("pfx_calo_mbd_cut", 1, -1, "s");
  pfx->SetDirectory(nullptr);
  m_profile_calo_mbd.reset(pfx);

  std::cout << std::format("Loaded h2TotalCaloE_MBD from {} (sigma cut: {:.2f})\n", m_calo_mbd_file, m_sigma_cut);
}

bool JetV2::check_CaloMBD() const
{
  const auto &ed = m_event_data;
  const double total_energy = ed.emcal_energy + ed.ihcal_energy + ed.ohcal_energy;
  const double mbd_total = ed.mbd_charge_south + ed.mbd_charge_north;

  const int bin = m_profile_calo_mbd->FindBin(mbd_total);
  if (bin < 1 || bin > m_profile_calo_mbd->GetNbinsX())
  {
    return false;
  }
  const double mean = m_profile_calo_mbd->GetBinContent(bin);
  const double sigma = m_profile_calo_mbd->GetBinError(bin);
  return sigma > 0.0 && std::abs(total_energy - mean) <= m_sigma_cut * sigma;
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

  for (size_t ia = 0; ia < N_ARMS; ++ia)
  {
    const char *a = m_arm_tag[ia];
    enable(std::format("qx_{}", a), &ed.qx[ia]);
    enable(std::format("qy_{}", a), &ed.qy[ia]);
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

void JetV2::init_hists()
{
  std::cout << "Processing... init_hists" << std::endl;

  const std::string cent_axis = "Centrality [%]";
  const std::string pt_axis = "Calibrated Jet p_{T} [GeV]";
  const std::string sel_label = "|z| < 10 cm, MB, Good Calo-Cent, ep_status 0";

  // --- Event hists ---
  m_hEvent = book<TH1D>("hEvent", "Events; ; Events", N_EVENT_BINS, 0, N_EVENT_BINS);
  const std::array<std::string, N_EVENT_BINS> labels = {
      "Entries (MB skim)", "|z| < 10 cm", "Centrality 0-60%", "Good Calo-Cent", "ep_status 0, Q finite", "No Flow Failure"};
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
    m_h2CaloV2Cent[k] = book<TH2D>(std::format("h2CaloV2Cent_{}", ok_tag[k]), std::format("{} Events; {}; Calo v_{{2}} (iter)", ok_tag[k], cent_axis).c_str(),
                                   m_bins_cent, m_cent_low, m_cent_high, m_bins_calo_v2, -m_calo_v2_max, m_calo_v2_max);
  }

  auto event_profile = [&](const std::string &name, const std::string &ylabel)
  {
    return book<TProfile>(name, std::format("Selected Events; {}; {}", cent_axis, ylabel).c_str(), m_bins_cent, m_cent_low, m_cent_high);
  };
  m_pQSQN_re = event_profile("pQSQN_re", "#LTRe(Q_{2}^{S} Q_{2}^{N*})#GT");
  m_pQSQN_im = event_profile("pQSQN_im", "#LTIm(Q_{2}^{S} Q_{2}^{N*})#GT");
  m_pQSQN_re_ffail = book<TProfile>("pQSQN_re_ffail", std::format("Flow-Failure Events; {}; #LTRe(Q_{{2}}^{{S}} Q_{{2}}^{{N*}})#GT", cent_axis).c_str(),
                                    m_bins_cent, m_cent_low, m_cent_high);
  m_pQSQNRaw_re = event_profile("pQSQNRaw_re", "#LTRe(Q_{2,raw}^{S} Q_{2,raw}^{N*})#GT");
  m_pQSQNRaw_im = event_profile("pQSQNRaw_im", "#LTIm(Q_{2,raw}^{S} Q_{2,raw}^{N*})#GT");
  for (size_t ia = 0; ia < N_ARMS; ++ia)
  {
    const char *a = m_arm_tag[ia];
    m_pQ2[ia] = event_profile(std::format("pQ{}2", a), std::format("#LT|Q_{{2}}^{{{}}}|^{{2}}#GT", a));
    m_pQx[ia] = event_profile(std::format("pQx_{}", a), std::format("#LTQ_{{2,x}}^{{{}}}#GT", a));
    m_pQy[ia] = event_profile(std::format("pQy_{}", a), std::format("#LTQ_{{2,y}}^{{{}}}#GT", a));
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

      for (size_t ih = 0; ih < N_HEMIS; ++ih)
      {
        const char *hm = m_hemi_tag[ih];
        const std::string label = std::format("{}, {}", jet_label, ih == ETAPOS ? "#eta > 0" : "#eta #leq 0");
        for (size_t ia = 0; ia < N_ARMS; ++ia)
        {
          const char *a = m_arm_tag[ia];
          h.p2uQ_re[ih][ia] = jet_profile(std::format("p2uQ{}_re_{}_{}", a, jt, hm), label, std::format("#LTRe(u Q_{{2}}^{{{}*}})#GT", a));
          h.p2uQ_im[ih][ia] = jet_profile(std::format("p2uQ{}_im_{}_{}", a, jt, hm), label, std::format("#LTIm(u Q_{{2}}^{{{}*}})#GT", a));
          h.p2uQRaw_re[ih][ia] = jet_profile(std::format("p2uQ{}Raw_re_{}_{}", a, jt, hm), label, std::format("#LTRe(u Q_{{2,raw}}^{{{}*}})#GT", a));
          if (it == ITERNF)
          {
            h.p2uQ_re_ffail[ih][ia] = jet_profile(std::format("p2uQ{}_re_{}_{}_ffail", a, jt, hm), label + ", flow-failure events",
                                                  std::format("#LTRe(u Q_{{2}}^{{{}*}})#GT", a));
          }
        }
        h.p2ux[ih] = jet_profile(std::format("p2ux_{}_{}", jt, hm), label, "#LTcos 2#phi#GT");
        h.p2uy[ih] = jet_profile(std::format("p2uy_{}_{}", jt, hm), label, "#LTsin 2#phi#GT");
        h.h2JetPtCent[ih] = book<TH2D>(std::format("h2JetPtCent_{}_{}", jt, hm), std::format("{}; {}; {}; Jets", label, cent_axis, pt_axis).c_str(),
                                       m_bins_cent, m_cent_low, m_cent_high, m_bins_pt, m_pt_low, m_pt_high);
        if (it == ITERNF)
        {
          h.h2JetPtCent_ffail[ih] = book<TH2D>(std::format("h2JetPtCent_{}_{}_ffail", jt, hm),
                                               std::format("{}, flow-failure events; {}; {}; Jets", label, cent_axis, pt_axis).c_str(),
                                               m_bins_cent, m_cent_low, m_cent_high, m_bins_pt, m_pt_low, m_pt_high);
        }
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
      }
    }
  }

  std::cout << std::format("Booked {} histograms\n", m_hists_all.size());
}

// The n = 2 Q vectors of both arms, flattened and raw; false if a vector is missing or not finite
bool JetV2::read_q()
{
  const auto &ed = m_event_data;
  for (size_t ia = 0; ia < N_ARMS; ++ia)
  {
    for (const auto *v : {ed.qx[ia], ed.qy[ia], ed.qx_raw[ia], ed.qy_raw[ia]})
    {
      if (v == nullptr || v->size() <= m_q_index_n2 || !std::isfinite((*v)[m_q_index_n2]))
      {
        return false;
      }
    }
    m_q[ia] = {(*ed.qx[ia])[m_q_index_n2], (*ed.qy[ia])[m_q_index_n2]};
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

void JetV2::fill_event(bool ffail)
{
  const auto &ed = m_event_data;
  const double cent = ed.centrality;
  const QVec &s = m_q[SOUTH];
  const QVec &n = m_q[NORTH];
  const double qsqn_re = s.x * n.x + s.y * n.y;

  m_h2SeedsCent[ffail ? 1 : 0]->Fill(cent, ed.seeds);
  m_h2CaloV2Cent[ffail ? 1 : 0]->Fill(cent, ed.calo_v2);

  if (ffail)
  {
    m_hFlowFailCent->Fill(cent);
    m_pQSQN_re_ffail->Fill(cent, qsqn_re);
    return;
  }

  const QVec &sr = m_q_raw[SOUTH];
  const QVec &nr = m_q_raw[NORTH];
  m_hCentrality->Fill(cent);
  m_pQSQN_re->Fill(cent, qsqn_re);
  m_pQSQN_im->Fill(cent, s.y * n.x - s.x * n.y);
  m_pQSQNRaw_re->Fill(cent, sr.x * nr.x + sr.y * nr.y);
  m_pQSQNRaw_im->Fill(cent, sr.y * nr.x - sr.x * nr.y);
  for (size_t ia = 0; ia < N_ARMS; ++ia)
  {
    m_pQ2[ia]->Fill(cent, m_q[ia].x * m_q[ia].x + m_q[ia].y * m_q[ia].y);
    m_pQx[ia]->Fill(cent, m_q[ia].x);
    m_pQy[ia]->Fill(cent, m_q[ia].y);
    m_pQxRaw[ia]->Fill(cent, m_q_raw[ia].x);
    m_pQyRaw[ia]->Fill(cent, m_q_raw[ia].y);
  }
  m_h2QSQN_re->Fill(cent, qsqn_re);
}

// Jets of one type and radius: E > 0, |eta| < eta_max, finite calibrated pT, eta and phi. In flow-failure events only the
// iternf jets are filled (into the _ffail hists)
void JetV2::fill_jets(size_t it, size_t ir, bool ffail)
{
  const JetData &jd = m_event_data.jets[it][ir];
  JetHists &h = m_jet_hists[it][ir];
  const double cent = m_event_data.centrality;

  const size_t n_jets = jd.pt_calib->size();
  if (jd.e->size() != n_jets || jd.eta->size() != n_jets || jd.phi->size() != n_jets)
  {
    throw std::runtime_error(std::format("Jet vectors of {}_{} differ in size (run {} event {})", m_jet_tag[it], m_radius_tag[ir],
                                         m_event_data.run, m_event_data.event));
  }

  for (size_t j = 0; j < n_jets; ++j)
  {
    const double pt = (*jd.pt_calib)[j];
    const double e = (*jd.e)[j];
    const double eta = (*jd.eta)[j];
    const double phi = (*jd.phi)[j];
    if (!(e > 0) || !std::isfinite(pt) || !std::isfinite(eta) || !std::isfinite(phi) || !(std::abs(eta) < m_jet_eta_max[ir]))
    {
      continue;
    }

    const size_t ih = (eta > 0) ? ETAPOS : ETANEG;
    const double ux = std::cos(2 * phi);
    const double uy = std::sin(2 * phi);

    if (ffail)
    {
      for (size_t ia = 0; ia < N_ARMS; ++ia)
      {
        h.p2uQ_re_ffail[ih][ia]->Fill(cent, pt, ux * m_q[ia].x + uy * m_q[ia].y);
      }
      h.h2JetPtCent_ffail[ih]->Fill(cent, pt);
      continue;
    }

    for (size_t ia = 0; ia < N_ARMS; ++ia)
    {
      const QVec &q = m_q[ia];
      const QVec &qr = m_q_raw[ia];
      h.p2uQ_re[ih][ia]->Fill(cent, pt, ux * q.x + uy * q.y);
      h.p2uQ_im[ih][ia]->Fill(cent, pt, uy * q.x - ux * q.y);
      h.p2uQRaw_re[ih][ia]->Fill(cent, pt, ux * qr.x + uy * qr.y);
    }
    h.p2ux[ih]->Fill(cent, pt, ux);
    h.p2uy[ih]->Fill(cent, pt, uy);
    h.h2JetPtCent[ih]->Fill(cent, pt);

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
        h.h2DphiQw[ipc]->Fill(cent, std::remainder(phi - psi, std::numbers::pi), q_mag);
      }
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

    const bool ffail = ed.is_flow_failure;
    fill_event(ffail);
    if (ffail)
    {
      for (size_t ir = 0; ir < m_n_radii; ++ir)
      {
        fill_jets(ITERNF, ir, true);
      }
      continue;
    }
    m_hEvent->Fill(NO_FLOW_FAIL);

    for (size_t it = 0; it < N_JET_TYPES; ++it)
    {
      for (size_t ir = 0; ir < m_n_radii; ++ir)
      {
        fill_jets(it, ir, false);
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

  if (argc < 3 || argc > 6)
  {
    std::cout << "Usage: " << argv[0] << " input_file calo_mbd_file [events] [output_directory] [sigma_cut]" << std::endl;
    return 1;
  }

  int ctr = 1;
  const std::string input_file = argv[ctr++];
  const std::string calo_mbd_file = argv[ctr++];
  const long long events = (argc >= ctr + 1) ? std::atoll(argv[ctr++]) : 0;
  const std::string output_dir = (argc >= ctr + 1) ? argv[ctr++] : ".";
  const double sigma_cut = (argc >= ctr + 1) ? std::stod(argv[ctr++]) : 3.5;

  std::cout << std::format("{:#<20}\n", "");
  std::cout << std::format("Run Params\n");
  std::cout << std::format("Input: {}\n", input_file);
  std::cout << std::format("Calo-MBD File: {}\n", calo_mbd_file);
  std::cout << std::format("Events: {}\n", events);
  std::cout << std::format("Output Dir: {}\n", output_dir);
  std::cout << std::format("Sigma Cut: {:.2f}\n", sigma_cut);
  std::cout << std::format("{:#<20}\n", "");

  try
  {
    JetV2 analysis(input_file, calo_mbd_file, events, output_dir);
    analysis.set_sigma_cut(sigma_cut);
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
