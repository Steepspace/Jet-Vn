// Jet v2 bias in the data+MC overlay (tasks/jet-v2-bias.md, Step 2): the scalar product of Jet-V2 on overlay trees
// made with the data+MC sEPD event plane (Fun4All_BkgSub overlay, --do-flow 3). The PYTHIA jets are embedded at random
// angles to the data event plane, so their true v2 is 0: what the reco jets show is bias (with the data Q) or bias plus
// the non-flow of the embedded jet's own particles in the sEPD (with the data+MC Q).
//
// Inputs: the overlay trees of one pT-hat sample (one job = one sample), the Calo-MBD file of the data run, the window
// [lead_truth_pt_min, lead_truth_pt_max) of the leading truth R = 0.4 jet pT of the sample (as Jet-JES; the samples are
// weighted and summed afterwards). No jet timing: the timing of the embedded jets is not that of the data.
//
// Event selection: |z| < 10 cm, centrality 0-60 %, Good Calo-Cent (JetEventSel::CaloMBDCut), calibrated sEPD event
// plane with finite Q for the data and the data+MC sEPD (ep_status, ep_status_emb), no flow failure and |calo v2| <
// calo_v2_max for both flow subtractions (iter, iteremb), the truth window. One selection for every jet type and Q.
//
// Jets: E > 0, |eta| < 0.9 (R = 0.2) or 0.8 (R = 0.3), calibrated pT (the trees hold pT_calib >= 10 GeV). Jet types:
//   iter     flow-modulated UE subtraction with the data sEPD Psi_2;
//   iteremb  the same with the data+MC sEPD Psi_2 (as in data, where the jet's own particles are in the sEPD);
//   iternf   no flow modulation.
// Q vectors: flattened n = 2 Q of the south (S) and north (N) arms of the data sEPD (qdata: qx_<S|N>) or of the data+MC
// sEPD (qemb: qx_<S|N>_emb). Jet type x Q pairs:
//   iter    x qdata   subtraction bias, no non-flow (the main bias);
//   iteremb x qemb    as in data: bias + non-flow;
//   iternf  x qdata   no flow subtraction (Step 1's no-flow check);
//   iter    x qemb    with iteremb x qemb, separates the subtraction plane from the Q.
//
// Matching (JetMatch::match, as the OHCal fraction templates of Jet-JES): one to one over all stored truth jets (pT >= 5
// GeV, by decreasing pT), the closest free reco jet with E > 0 within Delta R < 0.75 R. Each reco jet is matched (real
// jet; its v2 is the energy-scale and width bias) or unmatched (fakes, and the data event's own jets).
//
// Histograms (u = exp(2i phi_jet); every jet filled with both arms, the opposite-side arm is the result as in Jet-V2):
//   pQSQN_re_<q>, pQSQN_im_<q>, pQ<S|N>2_<q>                 reference flow and |Q|^2 vs centrality (1 % bins)
//   p2uQ<S|N>_<re|im>_<jet>_<q>_<r>_<etapos|etaneg>_<matched|unmatched>
//                                                            <u Q*> vs (centrality, reco calibrated pT)
//   h2JetPtCent_<jet>_<r>_<etapos|etaneg>_<matched|unmatched> jet counts
//   p2uQopp_re_<jet>_<q>_<r>_cent_<lo>_<hi>                  matched jets, 20 % classes: <Re(u Q_opp*)> vs (reco
//                                                            calibrated pT, truth pT), to reweight the truth spectrum
//   h2RecoTruthPt_<jet>_<r>_cent_<lo>_<hi>                   their counts
//   p2uQopp_re_<jet>_qdata_<r>_<b2b|near|perp>_ptmin<p>_<matched|unmatched>
//                                                            partner tags (dijet check, JetPartner.h; data Q pairs only):
//   h2JetPtCent_<jet>_qdata_<r>_<b2b|near|perp>_ptmin<p>_<matched|unmatched>
//                                                            <Re(u Q_opp*)> and counts of the tagged jets vs (centrality,
//                                                            reco pT), the partner any reco jet passing the cuts
//   h2PairDphi_<jet>_qdata_<r>_ptmin<p>_<matched|unmatched>_cent_<lo>_<hi>
//                                                            |dphi| to every other jet above the threshold (|deta| > 0.6)
//   p2uQopp_re_<jet>_qdata_<r>_leadpt<t>_<matched|unmatched>  hard core (fake-jet check, JetCore.h; data Q pairs only):
//   h2JetPtCent_<jet>_qdata_<r>_leadpt<t>_<matched|unmatched> <Re(u Q_opp*)> and counts of the jets with the leading
//                                                            tower at or above t (3, 4, 5, 6 GeV) vs (centrality, reco pT)
//   p2uQopp_re_<jet>_qdata_<r>_leadpt<t>_cent_<lo>_<hi>       their matched jets vs (reco pT, truth pT), 20 % classes
//   h2RecoTruthPt_<jet>_<r>_leadpt<t>_cent_<lo>_<hi>          their counts (every jet type)
//   h2LeadPt_<jet>_<r>_<matched|unmatched>_<emcal|ihcal|ohcal>_cent_<lo>_<hi>
//                                                            leading-tower pT vs reco pT per calo layer of the leading tower
//   p2uQ<S|N>_re_truth_<q>_<r>_<etapos|etaneg>              truth jets (|eta| < eta_max of the radius) vs (centrality,
//   h2JetPtCent_truth_<r>_<etapos|etaneg>                    truth pT): with qdata a closure (0), with qemb the non-flow
//
// One output file per input (a job chunk of one sample): all hists merge with hadd.

// -- utils
#include "myUtils.C"
#include "JetEventSel.h"  // Calo-MBD cut (shared with Jet-V2, Jet-RCone)
#include "JetMatch.h"     // one-to-one truth-reco matching (shared with Jet-JES)
#include "JetPartner.h"   // partner tags of the dijet check (shared with Jet-V2)
#include "JetCore.h"      // hard-core requirement of the fake-jet check (shared with Jet-V2)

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
#include <numeric>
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
class JetV2Overlay
{
 public:
  JetV2Overlay(std::string input_file, std::string calo_mbd_file, long long events, std::string output_dir)
    : m_input_file(std::move(input_file))
    , m_calo_mbd_file(std::move(calo_mbd_file))
    , m_events_to_process(events)
    , m_output_dir(std::move(output_dir))
  {
  }

  void run()
  {
    m_calo_mbd.load(m_calo_mbd_file, m_sigma_cut);
    setup_chain();
    init_hists();
    process_events();
    save_results();
  }

  // leading truth R = 0.4 jet pT window [min, max), max < 0: no upper edge
  void set_lead_truth_pt_window(double lo, double hi)
  {
    m_lead_truth_pt_min = lo;
    m_lead_truth_pt_max = hi;
  }
  void set_sigma_cut(double sigma) { m_sigma_cut = sigma; }
  // Skip events with |calo_v2_iter| or |calo_v2_iteremb| >= v2_max; <= 0: no cut
  void set_calo_v2_max(double v2_max) { m_calo_v2_max = v2_max; }

 private:
  // Event selection
  static constexpr double m_zvtx_max = 10; /*cm*/
  static constexpr double m_cent_max = 60; /*%, centrality in [0, m_cent_max)*/

  // Centrality axis: 1 % bins centred on the integer percentiles 0 ... 59
  static constexpr int m_bins_cent = 60;
  static constexpr double m_cent_low = -0.5;
  static constexpr double m_cent_high = 59.5;

  // Reco calibrated pT axis: 1 GeV bins, 10 - 100 GeV (the trees hold pT_calib >= 10 GeV), as Jet-V2
  static constexpr int m_bins_pt = 90;
  static constexpr double m_pt_low = 10;
  static constexpr double m_pt_high = 100;
  // Truth pT axis: 1 GeV bins, 0 - 100 GeV (the trees hold truth jets with pT >= 5 GeV)
  static constexpr int m_bins_pt_truth = 100;
  static constexpr double m_pt_truth_low = 0;
  static constexpr double m_pt_truth_high = 100;

  // 20 % centrality classes of the matched-jet maps
  static constexpr std::array<double, 4> m_cent20_edges = {0, 20, 40, 60};
  static constexpr size_t m_n_cent20 = m_cent20_edges.size() - 1;

  // Radii with the jet |eta| cut of Jet-V2
  static constexpr size_t m_n_radii = 2;
  static constexpr std::array<const char *, m_n_radii> m_radius_tag = {"r02", "r03"};
  static constexpr std::array<double, m_n_radii> m_radius = {0.2, 0.3};
  static constexpr std::array<double, m_n_radii> m_jet_eta_max = {0.9, 0.8};

  // Matching radius: Delta R < m_match_radius_frac * R (Jet-JES)
  static constexpr double m_match_radius_frac = 0.75;

  enum JetType : std::uint8_t
  {
    ITER,
    ITEREMB,
    ITERNF,
    N_JET_TYPES
  };
  static constexpr std::array<const char *, N_JET_TYPES> m_jet_tag = {"iter", "iteremb", "iternf"};

  // Q vector sources: data sEPD, data+MC sEPD
  enum QSrc : std::uint8_t
  {
    QDATA,
    QEMB,
    N_QSRC
  };
  static constexpr std::array<const char *, N_QSRC> m_q_tag = {"qdata", "qemb"};
  static constexpr std::array<const char *, N_QSRC> m_q_branch_suffix = {"", "_emb"};
  static constexpr std::array<const char *, N_QSRC> m_ep_status_branch = {"ep_status", "ep_status_emb"};

  // Jet type x Q pairs (see the header)
  struct Combo
  {
    JetType jet;
    QSrc q;
  };
  static constexpr std::array<Combo, 4> m_combos = {{{ITER, QDATA}, {ITEREMB, QEMB}, {ITERNF, QDATA}, {ITER, QEMB}}};
  static constexpr size_t m_n_combos = m_combos.size();
  // the first pair of its jet type fills the jet counts and the reco vs truth pT maps (once per jet type)
  static constexpr bool first_of_type(size_t ic)
  {
    for (size_t k = 0; k < ic; ++k)
    {
      if (m_combos[k].jet == m_combos[ic].jet)
      {
        return false;
      }
    }
    return true;
  }

  // sEPD arms (the order of the Q branches); index 0 of each Q vector is n = 2
  enum Arm : std::uint8_t
  {
    SOUTH,
    NORTH,
    N_ARMS
  };
  static constexpr std::array<const char *, N_ARMS> m_arm_tag = {"S", "N"};
  static constexpr size_t m_q_index_n2 = 0;

  // Jet eta halves: eta > 0 (opposite arm: south), eta <= 0 (opposite arm: north)
  enum Hemi : std::uint8_t
  {
    ETAPOS,
    ETANEG,
    N_HEMIS
  };
  static constexpr std::array<const char *, N_HEMIS> m_hemi_tag = {"etapos", "etaneg"};
  static constexpr std::array<Arm, N_HEMIS> m_opp_arm = {SOUTH, NORTH};

  enum MatchState : std::uint8_t
  {
    MATCHED,
    UNMATCHED,
    N_MATCH
  };
  static constexpr std::array<const char *, N_MATCH> m_match_tag = {"matched", "unmatched"};

  // ep_status of GlobalQA
  static constexpr int m_ep_calibrated = 0;

  enum EventBin : std::uint8_t
  {
    ENTRIES,
    ZVTX,
    CENT,
    CALOMBD,
    EP,
    NO_FLOW_FAIL,
    CALO_V2,
    TRUTH_WINDOW,  // the selected events
    N_EVENT_BINS
  };

  struct QVec
  {
    double x{0};  // NOLINT(misc-non-private-member-variables-in-classes)
    double y{0};  // NOLINT(misc-non-private-member-variables-in-classes)
  };

  struct JetData
  {
    std::vector<double> *pt{nullptr};        // NOLINT(misc-non-private-member-variables-in-classes) truth only
    std::vector<double> *pt_calib{nullptr};  // NOLINT(misc-non-private-member-variables-in-classes) reco only
    std::vector<double> *e{nullptr};         // NOLINT(misc-non-private-member-variables-in-classes) reco only
    std::vector<double> *eta{nullptr};       // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<double> *phi{nullptr};       // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<double> *lead_pt{nullptr};   // NOLINT(misc-non-private-member-variables-in-classes) reco only: leading constituent tower pT
    std::vector<int> *lead_calo{nullptr};    // NOLINT(misc-non-private-member-variables-in-classes) reco only: its calo layer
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
    double max_pt_truth_r04{0};
    std::array<int, N_QSRC> ep_status{};
    bool is_flow_failure_iter{false};
    bool is_flow_failure_iteremb{false};
    float calo_v2_iter{0};
    float calo_v2_iteremb{0};
    std::array<std::array<std::vector<float> *, N_ARMS>, N_QSRC> qx{};
    std::array<std::array<std::vector<float> *, N_ARMS>, N_QSRC> qy{};
    std::array<std::array<JetData, m_n_radii>, N_JET_TYPES> jets{};
    std::array<JetData, m_n_radii> truth{};
  };

  // Per jet type x Q pair and radius
  struct ComboHists
  {
    // [match][hemi][arm]
    std::array<std::array<std::array<TProfile2D *, N_ARMS>, N_HEMIS>, N_MATCH> p2uQ_re{};
    std::array<std::array<std::array<TProfile2D *, N_ARMS>, N_HEMIS>, N_MATCH> p2uQ_im{};
    // [20 % class], matched jets: <Re(u Q_opp*)> vs (reco calibrated pT, truth pT)
    std::array<TProfile2D *, m_n_cent20> p2uQopp_re_map{};
    // Partner tags (pairs with the data Q only): [window][threshold][match] <Re(u Q_opp*)> and counts vs (centrality,
    // reco pT); pair QA [threshold][match][20 % class]: |dphi| vs reco pT
    std::array<std::array<std::array<TProfile2D *, N_MATCH>, JetPartner::n_pt_min>, JetPartner::N_WINDOWS> p2uQopp_re_tag{};
    std::array<std::array<std::array<TH2 *, N_MATCH>, JetPartner::n_pt_min>, JetPartner::N_WINDOWS> h2JetPtCent_tag{};
    std::array<std::array<std::array<TH2 *, m_n_cent20>, N_MATCH>, JetPartner::n_pt_min> h2PairDphi{};
    // Hard core (pairs with the data Q only): [threshold][match] <Re(u Q_opp*)> and counts vs (centrality, reco pT) of the
    // jets with the leading tower at or above the threshold; [threshold][20 % class] their matched jets vs (reco, truth pT)
    std::array<std::array<TProfile2D *, N_MATCH>, JetCore::n_lead_pt_min> p2uQopp_re_core{};
    std::array<std::array<TH2 *, N_MATCH>, JetCore::n_lead_pt_min> h2JetPtCent_core{};
    std::array<std::array<TProfile2D *, m_n_cent20>, JetCore::n_lead_pt_min> p2uQopp_re_map_core{};
  };

  // Per jet type and radius
  struct JetHists
  {
    std::array<std::array<TH2 *, N_HEMIS>, N_MATCH> h2JetPtCent{};  // [match][hemi]
    std::array<TH2 *, m_n_cent20> h2RecoTruthPt{};                   // matched jets: reco calibrated pT vs truth pT
    // the same for the matched jets passing each hard-core threshold: [threshold][20 % class]
    std::array<std::array<TH2 *, m_n_cent20>, JetCore::n_lead_pt_min> h2RecoTruthPt_core{};
    // leading-tower pT vs reco pT: [match][20 % class][calo layer of the leading tower]
    std::array<std::array<std::array<TH2 *, JetCore::n_calo>, m_n_cent20>, N_MATCH> h2LeadPt{};
  };

  // Truth jets per radius
  struct TruthHists
  {
    std::array<std::array<std::array<TProfile2D *, N_ARMS>, N_HEMIS>, N_QSRC> p2uQ_re{};  // [q][hemi][arm]
    std::array<TH2 *, N_HEMIS> h2JetPtCent{};
  };

  // --- Configuration ---
  std::string m_input_file;
  std::string m_calo_mbd_file;
  long long m_events_to_process;
  std::string m_output_dir;
  double m_lead_truth_pt_min{0};
  double m_lead_truth_pt_max{-1};
  double m_sigma_cut{3.5};
  double m_calo_v2_max{0.48};

  // --- State ---
  EventData m_event_data;
  std::array<std::array<QVec, N_ARMS>, N_QSRC> m_q{};  // flattened, n = 2
  std::unique_ptr<TChain> m_chain;
  JetEventSel::CaloMBDCut m_calo_mbd;
  // per jet type and radius: the matched truth jet of each reco jet (-1: none)
  std::array<std::array<std::vector<int>, m_n_radii>, N_JET_TYPES> m_reco_match{};
  // matching buffers
  std::vector<size_t> m_truth_order;
  std::vector<bool> m_reco_used;
  JetMatch::Result m_match;

  // --- Hists ---
  TH1 *m_hEvent{nullptr};
  TH1 *m_hCentrality{nullptr};
  TH1 *m_hMaxPtTruthR04_all{nullptr};
  TH1 *m_hMaxPtTruthR04_window{nullptr};
  std::array<TProfile *, N_QSRC> m_pQSQN_re{};
  std::array<TProfile *, N_QSRC> m_pQSQN_im{};
  std::array<std::array<TProfile *, N_ARMS>, N_QSRC> m_pQ2{};
  std::array<std::array<ComboHists, m_n_radii>, m_n_combos> m_combo_hists{};
  std::array<std::array<JetHists, m_n_radii>, N_JET_TYPES> m_jet_hists{};
  std::array<TruthHists, m_n_radii> m_truth_hists{};

  std::map<std::string, std::unique_ptr<TH1>> m_hists_all;  // owns every hist, saved by name

  // --- Helpers ---
  void setup_chain();
  void init_hists();
  bool check_CaloMBD() const;
  bool check_truth_window() const;
  bool read_q();
  void check_run() const;
  void fill_event();
  void match_jets(size_t it, size_t ir);
  void fill_jets(size_t ic, size_t ir);
  void fill_truth(size_t ir);
  bool pass_jet(const JetData &jd, size_t j, size_t ir) const;
  void process_events();
  void save_results() const;
  static int cent20_class(double cent);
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

bool JetV2Overlay::check_CaloMBD() const
{
  const auto &ed = m_event_data;
  return m_calo_mbd.pass(ed.emcal_energy + ed.ihcal_energy + ed.ohcal_energy, ed.mbd_charge_south + ed.mbd_charge_north);
}

bool JetV2Overlay::check_truth_window() const
{
  const double pt = m_event_data.max_pt_truth_r04;
  return pt >= m_lead_truth_pt_min && (m_lead_truth_pt_max < 0 || pt < m_lead_truth_pt_max);
}

void JetV2Overlay::setup_chain()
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
      throw std::runtime_error(std::format("Could not find Branch '{}' in file '{}' (overlay trees made with --do-flow 3 are needed)", name, m_input_file));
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
  enable("max_pt_truth_r04", &ed.max_pt_truth_r04);
  enable("is_flow_failure_iter", &ed.is_flow_failure_iter);
  enable("is_flow_failure_iteremb", &ed.is_flow_failure_iteremb);
  enable("calo_v2_iter", &ed.calo_v2_iter);
  enable("calo_v2_iteremb", &ed.calo_v2_iteremb);

  for (size_t iq = 0; iq < N_QSRC; ++iq)
  {
    enable(m_ep_status_branch[iq], &ed.ep_status[iq]);
    for (size_t ia = 0; ia < N_ARMS; ++ia)
    {
      enable(std::format("qx_{}{}", m_arm_tag[ia], m_q_branch_suffix[iq]), &ed.qx[iq][ia]);
      enable(std::format("qy_{}{}", m_arm_tag[ia], m_q_branch_suffix[iq]), &ed.qy[iq][ia]);
    }
  }

  for (size_t ir = 0; ir < m_n_radii; ++ir)
  {
    const char *r = m_radius_tag[ir];
    for (size_t it = 0; it < N_JET_TYPES; ++it)
    {
      const std::string tag = std::format("{}_{}", m_jet_tag[it], r);
      JetData &jd = ed.jets[it][ir];
      enable(std::format("pt_calib_{}", tag), &jd.pt_calib);
      enable(std::format("e_{}", tag), &jd.e);
      enable(std::format("eta_{}", tag), &jd.eta);
      enable(std::format("phi_{}", tag), &jd.phi);
      enable(std::format("lead_pt_{}", tag), &jd.lead_pt);
      enable(std::format("lead_calo_{}", tag), &jd.lead_calo);
    }
    JetData &truth = ed.truth[ir];
    enable(std::format("pt_truth_{}", r), &truth.pt);
    enable(std::format("eta_truth_{}", r), &truth.eta);
    enable(std::format("phi_truth_{}", r), &truth.phi);
  }
}

std::string JetV2Overlay::edge_tag(double x)
{
  return (x == std::floor(x)) ? std::format("{:.0f}", x) : std::format("{}", x);
}

// The 20 % class; -1 outside 0-60 %
int JetV2Overlay::cent20_class(double cent)
{
  if (!(cent >= m_cent20_edges.front()) || !(cent < m_cent20_edges.back()))
  {
    return -1;
  }
  const auto it = std::upper_bound(m_cent20_edges.begin(), m_cent20_edges.end(), cent);
  return static_cast<int>(std::distance(m_cent20_edges.begin(), it)) - 1;
}

void JetV2Overlay::init_hists()
{
  std::cout << "Processing... init_hists" << std::endl;

  const std::string cent_axis = "Centrality [%]";
  const std::string pt_axis = "Calibrated Jet p_{T} [GeV]";
  const std::string truth_axis = "Truth Jet p_{T} [GeV]";

  // --- Event hists ---
  m_hEvent = book<TH1D>("hEvent", "Events; ; Events", N_EVENT_BINS, 0, N_EVENT_BINS);
  const std::string v2_label = m_calo_v2_max > 0 ? std::format("|v_{{2}}^{{calo}}| < {:g} (iter, iteremb)", m_calo_v2_max) : std::string("No v_{2}^{calo} Cut");
  const std::string window_label = std::format("Lead Truth R=0.4 p_{{T}} [{:g}, {})", m_lead_truth_pt_min,
                                               m_lead_truth_pt_max < 0 ? std::string("#infty") : std::format("{:g}", m_lead_truth_pt_max));
  const std::array<std::string, N_EVENT_BINS> labels = {
      "Entries", "|z| < 10 cm", "Centrality 0-60%", "Good Calo-Cent", "ep_status 0, Q finite (data, data+MC)", "No Flow Failure (iter, iteremb)", v2_label,
      window_label};
  for (size_t i = 0; i < labels.size(); ++i)
  {
    m_hEvent->GetXaxis()->SetBinLabel(static_cast<int>(i) + 1, labels[i].c_str());
  }

  m_hCentrality = book<TH1D>("hCentrality", std::format("Selected Events; {}; Events", cent_axis).c_str(), m_bins_cent, m_cent_low, m_cent_high);
  m_hMaxPtTruthR04_all = book<TH1D>("hMaxPtTruthR04_all", "All Entries; Leading Truth R=0.4 Jet p_{T} [GeV]; Events", 150, 0, 150);
  m_hMaxPtTruthR04_window = book<TH1D>("hMaxPtTruthR04_window", "Selected Events; Leading Truth R=0.4 Jet p_{T} [GeV]; Events", 150, 0, 150);

  for (size_t iq = 0; iq < N_QSRC; ++iq)
  {
    const char *q = m_q_tag[iq];
    const std::string sep = iq == QDATA ? "data sEPD" : "data+MC sEPD";
    auto event_profile = [&](const std::string &name, const std::string &ylabel)
    {
      return book<TProfile>(name, std::format("Selected Events, {}; {}; {}", sep, cent_axis, ylabel).c_str(), m_bins_cent, m_cent_low, m_cent_high);
    };
    m_pQSQN_re[iq] = event_profile(std::format("pQSQN_re_{}", q), "#LTRe(Q_{2}^{S} Q_{2}^{N*})#GT");
    m_pQSQN_im[iq] = event_profile(std::format("pQSQN_im_{}", q), "#LTIm(Q_{2}^{S} Q_{2}^{N*})#GT");
    for (size_t ia = 0; ia < N_ARMS; ++ia)
    {
      const char *a = m_arm_tag[ia];
      m_pQ2[iq][ia] = event_profile(std::format("pQ{}2_{}", a, q), std::format("#LT|Q_{{2}}^{{{}}}|^{{2}}#GT", a));
    }
  }

  // --- Jet hists ---
  for (size_t ir = 0; ir < m_n_radii; ++ir)
  {
    const char *r = m_radius_tag[ir];
    const std::string reco_cut = std::format("R = {:g}, E > 0, |#eta| < {:g}", m_radius[ir], m_jet_eta_max[ir]);

    auto cent_profile = [&](const std::string &name, const std::string &label, const std::string &xlabel_pt, int bins, double lo, double hi,
                            const std::string &zlabel)
    {
      return book<TProfile2D>(name, std::format("{}; {}; {}; {}", label, cent_axis, xlabel_pt, zlabel).c_str(), m_bins_cent, m_cent_low, m_cent_high, bins, lo,
                              hi);
    };

    for (size_t ic = 0; ic < m_n_combos; ++ic)
    {
      const Combo &cb = m_combos[ic];
      const std::string jq = std::format("{}_{}", m_jet_tag[cb.jet], m_q_tag[cb.q]);
      const std::string jq_label = std::format("{} jets, Q of the {}, {}", m_jet_tag[cb.jet], cb.q == QDATA ? "data sEPD" : "data+MC sEPD", reco_cut);
      ComboHists &h = m_combo_hists[ic][ir];
      for (size_t im = 0; im < N_MATCH; ++im)
      {
        for (size_t ih = 0; ih < N_HEMIS; ++ih)
        {
          const std::string label = std::format("{}, {}, {}", jq_label, ih == ETAPOS ? "#eta > 0" : "#eta #leq 0", m_match_tag[im]);
          for (size_t ia = 0; ia < N_ARMS; ++ia)
          {
            const char *a = m_arm_tag[ia];
            const std::string suffix = std::format("{}_{}_{}_{}", jq, r, m_hemi_tag[ih], m_match_tag[im]);
            h.p2uQ_re[im][ih][ia] = cent_profile(std::format("p2uQ{}_re_{}", a, suffix), label, pt_axis, m_bins_pt, m_pt_low, m_pt_high,
                                                 std::format("#LTRe(u Q_{{2}}^{{{}*}})#GT", a));
            h.p2uQ_im[im][ih][ia] = cent_profile(std::format("p2uQ{}_im_{}", a, suffix), label, pt_axis, m_bins_pt, m_pt_low, m_pt_high,
                                                 std::format("#LTIm(u Q_{{2}}^{{{}*}})#GT", a));
          }
        }
      }
      for (size_t icc = 0; icc < m_n_cent20; ++icc)
      {
        const std::string ctag = std::format("cent_{}_{}", edge_tag(m_cent20_edges[icc]), edge_tag(m_cent20_edges[icc + 1]));
        const std::string clabel = std::format("{}-{}%", edge_tag(m_cent20_edges[icc]), edge_tag(m_cent20_edges[icc + 1]));
        h.p2uQopp_re_map[icc] = book<TProfile2D>(std::format("p2uQopp_re_{}_{}_{}", jq, r, ctag),
                                                 std::format("{}, matched, {}, opposite-side arm; {}; {}; #LTRe(u Q_{{2}}^{{opp*}})#GT", jq_label, clabel,
                                                             pt_axis, truth_axis)
                                                     .c_str(),
                                                 m_bins_pt, m_pt_low, m_pt_high, m_bins_pt_truth, m_pt_truth_low, m_pt_truth_high);
      }

      // partner tags and the pair QA, data Q only
      if (cb.q != QDATA)
      {
        continue;
      }
      for (size_t ip = 0; ip < JetPartner::n_pt_min; ++ip)
      {
        const std::string ptag = std::format("ptmin{}", edge_tag(JetPartner::pt_min[ip]));
        for (size_t im = 0; im < N_MATCH; ++im)
        {
          for (size_t ig = 0; ig < JetPartner::N_WINDOWS; ++ig)
          {
            const std::string name = std::format("{}_{}_{}_{}_{}", jq, r, JetPartner::window_tag[ig], ptag, m_match_tag[im]);
            const std::string label = std::format("{}, {}, {} partner p_{{T}} #geq {} GeV, |#Delta#eta| > {:g}", jq_label, m_match_tag[im],
                                                  JetPartner::window_label[ig], edge_tag(JetPartner::pt_min[ip]), JetPartner::deta_min);
            h.p2uQopp_re_tag[ig][ip][im] = cent_profile(std::format("p2uQopp_re_{}", name), label, pt_axis, m_bins_pt, m_pt_low, m_pt_high,
                                                        "#LTRe(u Q_{2}^{opp*})#GT");
            h.h2JetPtCent_tag[ig][ip][im] = book<TH2D>(std::format("h2JetPtCent_{}", name), std::format("{}; {}; {}; Jets", label, cent_axis, pt_axis).c_str(),
                                                       m_bins_cent, m_cent_low, m_cent_high, m_bins_pt, m_pt_low, m_pt_high);
          }
          for (size_t icc = 0; icc < m_n_cent20; ++icc)
          {
            const std::string ctag = std::format("cent_{}_{}", edge_tag(m_cent20_edges[icc]), edge_tag(m_cent20_edges[icc + 1]));
            h.h2PairDphi[ip][im][icc] = book<TH2D>(std::format("h2PairDphi_{}_{}_{}_{}_{}", jq, r, ptag, m_match_tag[im], ctag),
                                                   std::format("{}, {}, {}-{}%, pairs with an other jet of p_{{T}} #geq {} GeV, |#Delta#eta| > {:g}; {}; |#Delta#phi|; Pairs",
                                                               jq_label, m_match_tag[im], edge_tag(m_cent20_edges[icc]), edge_tag(m_cent20_edges[icc + 1]),
                                                               edge_tag(JetPartner::pt_min[ip]), JetPartner::deta_min, pt_axis)
                                                       .c_str(),
                                                   m_bins_pt, m_pt_low, m_pt_high, JetPartner::bins_pair_dphi, 0, std::numbers::pi);
          }
        }
      }

      // hard core, data Q only
      for (size_t ik = 0; ik < JetCore::n_lead_pt_min; ++ik)
      {
        const std::string ktag = std::format("leadpt{}", edge_tag(JetCore::lead_pt_min[ik]));
        const std::string klabel = std::format("leading tower p_{{T}} #geq {} GeV", edge_tag(JetCore::lead_pt_min[ik]));
        for (size_t im = 0; im < N_MATCH; ++im)
        {
          const std::string name = std::format("{}_{}_{}_{}", jq, r, ktag, m_match_tag[im]);
          const std::string label = std::format("{}, {}, {}", jq_label, m_match_tag[im], klabel);
          h.p2uQopp_re_core[ik][im] = cent_profile(std::format("p2uQopp_re_{}", name), label, pt_axis, m_bins_pt, m_pt_low, m_pt_high,
                                                   "#LTRe(u Q_{2}^{opp*})#GT");
          h.h2JetPtCent_core[ik][im] = book<TH2D>(std::format("h2JetPtCent_{}", name), std::format("{}; {}; {}; Jets", label, cent_axis, pt_axis).c_str(),
                                                  m_bins_cent, m_cent_low, m_cent_high, m_bins_pt, m_pt_low, m_pt_high);
        }
        for (size_t icc = 0; icc < m_n_cent20; ++icc)
        {
          const std::string ctag = std::format("cent_{}_{}", edge_tag(m_cent20_edges[icc]), edge_tag(m_cent20_edges[icc + 1]));
          const std::string clabel = std::format("{}-{}%", edge_tag(m_cent20_edges[icc]), edge_tag(m_cent20_edges[icc + 1]));
          h.p2uQopp_re_map_core[ik][icc] = book<TProfile2D>(std::format("p2uQopp_re_{}_{}_{}_{}", jq, r, ktag, ctag),
                                                            std::format("{}, matched, {}, {}, opposite-side arm; {}; {}; #LTRe(u Q_{{2}}^{{opp*}})#GT", jq_label,
                                                                        klabel, clabel, pt_axis, truth_axis)
                                                                .c_str(),
                                                            m_bins_pt, m_pt_low, m_pt_high, m_bins_pt_truth, m_pt_truth_low, m_pt_truth_high);
        }
      }
    }

    for (size_t it = 0; it < N_JET_TYPES; ++it)
    {
      const std::string jt = std::format("{}_{}", m_jet_tag[it], r);
      JetHists &h = m_jet_hists[it][ir];
      for (size_t im = 0; im < N_MATCH; ++im)
      {
        for (size_t ih = 0; ih < N_HEMIS; ++ih)
        {
          h.h2JetPtCent[im][ih] = book<TH2D>(std::format("h2JetPtCent_{}_{}_{}", jt, m_hemi_tag[ih], m_match_tag[im]),
                                             std::format("{} jets, {}, {}, {}; {}; {}; Jets", m_jet_tag[it], reco_cut, ih == ETAPOS ? "#eta > 0" : "#eta #leq 0",
                                                         m_match_tag[im], cent_axis, pt_axis)
                                                 .c_str(),
                                             m_bins_cent, m_cent_low, m_cent_high, m_bins_pt, m_pt_low, m_pt_high);
        }
      }
      for (size_t icc = 0; icc < m_n_cent20; ++icc)
      {
        const std::string ctag = std::format("cent_{}_{}", edge_tag(m_cent20_edges[icc]), edge_tag(m_cent20_edges[icc + 1]));
        const std::string clabel = std::format("{}-{}%", edge_tag(m_cent20_edges[icc]), edge_tag(m_cent20_edges[icc + 1]));
        h.h2RecoTruthPt[icc] = book<TH2D>(std::format("h2RecoTruthPt_{}_{}", jt, ctag),
                                          std::format("{} jets, {}, matched, {}; {}; {}; Jets", m_jet_tag[it], reco_cut, clabel, pt_axis, truth_axis).c_str(),
                                          m_bins_pt, m_pt_low, m_pt_high, m_bins_pt_truth, m_pt_truth_low, m_pt_truth_high);
        for (size_t ik = 0; ik < JetCore::n_lead_pt_min; ++ik)
        {
          const std::string ktag = std::format("leadpt{}", edge_tag(JetCore::lead_pt_min[ik]));
          h.h2RecoTruthPt_core[ik][icc] = book<TH2D>(std::format("h2RecoTruthPt_{}_{}_{}", jt, ktag, ctag),
                                                     std::format("{} jets, {}, matched, leading tower p_{{T}} #geq {} GeV, {}; {}; {}; Jets", m_jet_tag[it], reco_cut,
                                                                 edge_tag(JetCore::lead_pt_min[ik]), clabel, pt_axis, truth_axis)
                                                         .c_str(),
                                                     m_bins_pt, m_pt_low, m_pt_high, m_bins_pt_truth, m_pt_truth_low, m_pt_truth_high);
        }
        for (size_t im = 0; im < N_MATCH; ++im)
        {
          for (size_t ik = 0; ik < JetCore::n_calo; ++ik)
          {
            h.h2LeadPt[im][icc][ik] = book<TH2D>(std::format("h2LeadPt_{}_{}_{}_{}", jt, m_match_tag[im], JetCore::calo_tag[ik], ctag),
                                                 std::format("{} jets, {}, {}, {}, leading tower in the {}; {}; Leading Tower p_{{T}} [GeV]; Jets", m_jet_tag[it],
                                                             reco_cut, m_match_tag[im], clabel, JetCore::calo_label[ik], pt_axis)
                                                     .c_str(),
                                                 m_bins_pt, m_pt_low, m_pt_high, JetCore::bins_lead_pt, 0, JetCore::lead_pt_max);
          }
        }
      }
    }

    TruthHists &th = m_truth_hists[ir];
    const std::string truth_cut = std::format("Truth jets, R = {:g}, |#eta| < {:g}", m_radius[ir], m_jet_eta_max[ir]);
    for (size_t ih = 0; ih < N_HEMIS; ++ih)
    {
      const std::string label = std::format("{}, {}", truth_cut, ih == ETAPOS ? "#eta > 0" : "#eta #leq 0");
      for (size_t iq = 0; iq < N_QSRC; ++iq)
      {
        for (size_t ia = 0; ia < N_ARMS; ++ia)
        {
          const char *a = m_arm_tag[ia];
          th.p2uQ_re[iq][ih][ia] = cent_profile(std::format("p2uQ{}_re_truth_{}_{}_{}", a, m_q_tag[iq], r, m_hemi_tag[ih]),
                                                std::format("{}, Q of the {}", label, iq == QDATA ? "data sEPD" : "data+MC sEPD"), truth_axis, m_bins_pt_truth,
                                                m_pt_truth_low, m_pt_truth_high, std::format("#LTRe(u Q_{{2}}^{{{}*}})#GT", a));
        }
      }
      th.h2JetPtCent[ih] = book<TH2D>(std::format("h2JetPtCent_truth_{}_{}", r, m_hemi_tag[ih]), std::format("{}; {}; {}; Jets", label, cent_axis, truth_axis).c_str(),
                                      m_bins_cent, m_cent_low, m_cent_high, m_bins_pt_truth, m_pt_truth_low, m_pt_truth_high);
    }
  }

  std::cout << std::format("Booked {} histograms\n", m_hists_all.size());
}

// The flattened n = 2 Q vectors of both arms, data and data+MC sEPD; false if a vector is missing or not finite
bool JetV2Overlay::read_q()
{
  const auto &ed = m_event_data;
  for (size_t iq = 0; iq < N_QSRC; ++iq)
  {
    for (size_t ia = 0; ia < N_ARMS; ++ia)
    {
      for (const auto *v : {ed.qx[iq][ia], ed.qy[iq][ia]})
      {
        if (v == nullptr || v->size() <= m_q_index_n2 || !std::isfinite((*v)[m_q_index_n2]))
        {
          return false;
        }
      }
      m_q[iq][ia] = {(*ed.qx[iq][ia])[m_q_index_n2], (*ed.qy[iq][ia])[m_q_index_n2]};
    }
  }
  return true;
}

// The Calo-MBD file must belong to the data run of the trees (checked when its name is <run>.root, as the event_qa files are)
void JetV2Overlay::check_run() const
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

// The event profiles of the selected events
void JetV2Overlay::fill_event()
{
  const double cent = m_event_data.centrality;
  m_hCentrality->Fill(cent);
  m_hMaxPtTruthR04_window->Fill(m_event_data.max_pt_truth_r04);
  for (size_t iq = 0; iq < N_QSRC; ++iq)
  {
    const QVec &s = m_q[iq][SOUTH];
    const QVec &n = m_q[iq][NORTH];
    m_pQSQN_re[iq]->Fill(cent, s.x * n.x + s.y * n.y);
    m_pQSQN_im[iq]->Fill(cent, s.y * n.x - s.x * n.y);
    for (size_t ia = 0; ia < N_ARMS; ++ia)
    {
      m_pQ2[iq][ia]->Fill(cent, m_q[iq][ia].x * m_q[iq][ia].x + m_q[iq][ia].y * m_q[iq][ia].y);
    }
  }
}

// The jet cuts: E > 0, |eta| < eta_max of the radius, finite calibrated pT, eta and phi (Jet-V2)
bool JetV2Overlay::pass_jet(const JetData &jd, size_t j, size_t ir) const
{
  const double eta = (*jd.eta)[j];
  return (*jd.e)[j] > 0 && std::isfinite((*jd.pt_calib)[j]) && std::isfinite(eta) && std::isfinite((*jd.phi)[j]) && std::abs(eta) < m_jet_eta_max[ir];
}

// One-to-one match of the reco jets of one type and radius to all stored truth jets (by decreasing truth pT; reco jets
// with E <= 0 are never matched): m_reco_match[it][ir] = matched truth jet of each reco jet, -1 if none
void JetV2Overlay::match_jets(size_t it, size_t ir)
{
  const JetData &truth = m_event_data.truth[ir];
  const JetData &reco = m_event_data.jets[it][ir];
  const size_t n_reco = reco.pt_calib->size();
  if (reco.e->size() != n_reco || reco.eta->size() != n_reco || reco.phi->size() != n_reco || reco.lead_pt->size() != n_reco ||
      reco.lead_calo->size() != n_reco)
  {
    throw std::runtime_error(std::format("Jet vectors of {}_{} differ in size (event {})", m_jet_tag[it], m_radius_tag[ir], m_event_data.event));
  }

  m_reco_used.assign(n_reco, false);
  for (size_t j = 0; j < n_reco; ++j)
  {
    m_reco_used[j] = !((*reco.e)[j] > 0);
  }
  m_truth_order.resize(truth.pt->size());
  std::iota(m_truth_order.begin(), m_truth_order.end(), size_t{0});
  std::ranges::sort(m_truth_order, [&](size_t a, size_t b) noexcept
                    { return (*truth.pt)[a] > (*truth.pt)[b]; });
  JetMatch::match(m_truth_order, *truth.eta, *truth.phi, *reco.eta, *reco.phi, m_match_radius_frac * m_radius[ir], m_reco_used, m_match);
  m_reco_match[it][ir] = m_match.reco_match;
}

// The SP numerators of one jet type x Q pair and radius, by match state; the jet counts and the matched-jet maps are
// filled with the first pair of each jet type
void JetV2Overlay::fill_jets(size_t ic, size_t ir)
{
  const Combo &cb = m_combos[ic];
  const JetData &jd = m_event_data.jets[cb.jet][ir];
  const JetData &truth = m_event_data.truth[ir];
  const std::vector<int> &rm = m_reco_match[cb.jet][ir];
  ComboHists &h = m_combo_hists[ic][ir];
  JetHists &jh = m_jet_hists[cb.jet][ir];
  const auto &q = m_q[cb.q];
  const double cent = m_event_data.centrality;
  const int icc = cent20_class(cent);
  const bool first = first_of_type(ic);

  for (size_t j = 0; j < jd.pt_calib->size(); ++j)
  {
    if (!pass_jet(jd, j, ir))
    {
      continue;
    }
    const double pt = (*jd.pt_calib)[j];
    const double eta = (*jd.eta)[j];
    const double phi = (*jd.phi)[j];
    const size_t ih = (eta > 0) ? ETAPOS : ETANEG;
    const size_t im = rm[j] >= 0 ? MATCHED : UNMATCHED;
    const double ux = std::cos(2 * phi);
    const double uy = std::sin(2 * phi);

    for (size_t ia = 0; ia < N_ARMS; ++ia)
    {
      h.p2uQ_re[im][ih][ia]->Fill(cent, pt, ux * q[ia].x + uy * q[ia].y);
      h.p2uQ_im[im][ih][ia]->Fill(cent, pt, uy * q[ia].x - ux * q[ia].y);
    }
    const double lead = (*jd.lead_pt)[j];
    if (first)
    {
      jh.h2JetPtCent[im][ih]->Fill(cent, pt);
      const size_t calo = JetCore::calo((*jd.lead_calo)[j]);
      if (icc >= 0 && calo < JetCore::n_calo && std::isfinite(lead))
      {
        jh.h2LeadPt[im][static_cast<size_t>(icc)][calo]->Fill(pt, lead);
      }
    }

    if (im == MATCHED && icc >= 0)
    {
      const double pt_truth = (*truth.pt)[static_cast<size_t>(rm[j])];
      const QVec &qo = q[m_opp_arm[ih]];
      h.p2uQopp_re_map[static_cast<size_t>(icc)]->Fill(pt, pt_truth, ux * qo.x + uy * qo.y);
      if (first)
      {
        jh.h2RecoTruthPt[static_cast<size_t>(icc)]->Fill(pt, pt_truth);
        for (size_t ik = 0; ik < JetCore::n_lead_pt_min && JetCore::passes(lead, ik); ++ik)
        {
          jh.h2RecoTruthPt_core[ik][static_cast<size_t>(icc)]->Fill(pt, pt_truth);
        }
      }
      if (cb.q == QDATA)
      {
        for (size_t ik = 0; ik < JetCore::n_lead_pt_min && JetCore::passes(lead, ik); ++ik)
        {
          h.p2uQopp_re_map_core[ik][static_cast<size_t>(icc)]->Fill(pt, pt_truth, ux * qo.x + uy * qo.y);
        }
      }
    }

    // partner tags (data Q only, JetPartner.h): the partner is any other reco jet passing the cuts
    if (cb.q == QDATA)
    {
      const auto best = JetPartner::best_partner(
          j, *jd.pt_calib, *jd.eta, *jd.phi, [&](size_t k) { return pass_jet(jd, k, ir); },
          [&](size_t k, double adphi)
          {
            if (icc < 0)
            {
              return;
            }
            for (size_t ip = 0; ip < JetPartner::n_pt_min; ++ip)
            {
              if ((*jd.pt_calib)[k] >= JetPartner::pt_min[ip])
              {
                h.h2PairDphi[ip][im][static_cast<size_t>(icc)]->Fill(pt, adphi);
              }
            }
          });
      const QVec &qo = q[m_opp_arm[ih]];
      const double re = ux * qo.x + uy * qo.y;
      for (size_t ig = 0; ig < JetPartner::N_WINDOWS; ++ig)
      {
        for (size_t ip = 0; ip < JetPartner::n_pt_min; ++ip)
        {
          if (best[ig] >= JetPartner::pt_min[ip])
          {
            h.p2uQopp_re_tag[ig][ip][im]->Fill(cent, pt, re);
            h.h2JetPtCent_tag[ig][ip][im]->Fill(cent, pt);
          }
        }
      }
      // hard core (JetCore.h)
      for (size_t ik = 0; ik < JetCore::n_lead_pt_min && JetCore::passes(lead, ik); ++ik)
      {
        h.p2uQopp_re_core[ik][im]->Fill(cent, pt, re);
        h.h2JetPtCent_core[ik][im]->Fill(cent, pt);
      }
    }
  }
}

// Truth jets with |eta| < eta_max of the radius: <u Q*> with both Q sources and both arms vs (centrality, truth pT)
void JetV2Overlay::fill_truth(size_t ir)
{
  const JetData &truth = m_event_data.truth[ir];
  TruthHists &th = m_truth_hists[ir];
  const double cent = m_event_data.centrality;
  for (size_t j = 0; j < truth.pt->size(); ++j)
  {
    const double eta = (*truth.eta)[j];
    if (!(std::abs(eta) < m_jet_eta_max[ir]))
    {
      continue;
    }
    const double pt = (*truth.pt)[j];
    const double phi = (*truth.phi)[j];
    const size_t ih = (eta > 0) ? ETAPOS : ETANEG;
    const double ux = std::cos(2 * phi);
    const double uy = std::sin(2 * phi);
    for (size_t iq = 0; iq < N_QSRC; ++iq)
    {
      for (size_t ia = 0; ia < N_ARMS; ++ia)
      {
        th.p2uQ_re[iq][ih][ia]->Fill(cent, pt, ux * m_q[iq][ia].x + uy * m_q[iq][ia].y);
      }
    }
    th.h2JetPtCent[ih]->Fill(cent, pt);
  }
}

void JetV2Overlay::process_events()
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
    m_hMaxPtTruthR04_all->Fill(ed.max_pt_truth_r04);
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

    if (ed.ep_status[QDATA] != m_ep_calibrated || ed.ep_status[QEMB] != m_ep_calibrated || !read_q())
    {
      continue;
    }
    m_hEvent->Fill(EP);

    if (ed.is_flow_failure_iter || ed.is_flow_failure_iteremb)
    {
      continue;
    }
    m_hEvent->Fill(NO_FLOW_FAIL);

    // NaN is cut
    if (m_calo_v2_max > 0 && (!(std::abs(ed.calo_v2_iter) < m_calo_v2_max) || !(std::abs(ed.calo_v2_iteremb) < m_calo_v2_max)))
    {
      continue;
    }
    m_hEvent->Fill(CALO_V2);

    if (!check_truth_window())
    {
      continue;
    }
    m_hEvent->Fill(TRUTH_WINDOW);

    fill_event();
    for (size_t ir = 0; ir < m_n_radii; ++ir)
    {
      for (size_t it = 0; it < N_JET_TYPES; ++it)
      {
        match_jets(it, ir);
      }
      for (size_t ic = 0; ic < m_n_combos; ++ic)
      {
        fill_jets(ic, ir);
      }
      fill_truth(ir);
    }
  }

  std::cout << "Finished... process_events" << std::endl;
}

void JetV2Overlay::save_results() const
{
  std::filesystem::create_directories(m_output_dir);

  const std::string output_stem = std::filesystem::path(m_input_file).stem().string();
  const std::string output_filename = std::format("{}/Jet-V2Overlay_{}.root", m_output_dir, output_stem);

  auto output_file = std::make_unique<TFile>(output_filename.c_str(), "RECREATE");
  for (const auto &[name, hist] : m_hists_all)
  {
    hist->Write();
  }
  output_file->Close();

  std::cout << "Event cut flow:\n";
  for (int i = 1; i <= m_hEvent->GetNbinsX(); ++i)
  {
    std::cout << std::format("  {:<44} {:.0f}\n", m_hEvent->GetXaxis()->GetBinLabel(i), m_hEvent->GetBinContent(i));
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
              << " input_file calo_mbd_file [events] [output_directory] [lead_truth_pt_min] [lead_truth_pt_max] [sigma_cut] [calo_v2_max]" << std::endl;
    std::cout << "  lead_truth_pt_max < 0: no upper edge of the leading truth R = 0.4 jet pT window" << std::endl;
    return 1;
  }

  int ctr = 1;
  const std::string input_file = argv[ctr++];
  const std::string calo_mbd_file = argv[ctr++];
  const long long events = (argc >= ctr + 1) ? std::atoll(argv[ctr++]) : 0;
  const std::string output_dir = (argc >= ctr + 1) ? argv[ctr++] : ".";
  const double lead_truth_pt_min = (argc >= ctr + 1) ? std::stod(argv[ctr++]) : 0;
  const double lead_truth_pt_max = (argc >= ctr + 1) ? std::stod(argv[ctr++]) : -1;
  const double sigma_cut = (argc >= ctr + 1) ? std::stod(argv[ctr++]) : 3.5;
  const double calo_v2_max = (argc >= ctr + 1) ? std::stod(argv[ctr++]) : 0.48;

  std::cout << std::format("{:#<20}\n", "");
  std::cout << std::format("Run Params\n");
  std::cout << std::format("Input: {}\n", input_file);
  std::cout << std::format("Calo-MBD File: {}\n", calo_mbd_file);
  std::cout << std::format("Events: {}\n", events);
  std::cout << std::format("Output Dir: {}\n", output_dir);
  std::cout << std::format("Lead Truth R=0.4 Jet pT Window: [{}, {}) [GeV]\n", lead_truth_pt_min, lead_truth_pt_max < 0 ? "inf" : std::format("{}", lead_truth_pt_max));
  std::cout << std::format("Sigma Cut: {:.2f}\n", sigma_cut);
  std::cout << std::format("Calo v2 Max (iter, iteremb): {}\n", calo_v2_max > 0 ? std::format("{:g}", calo_v2_max) : std::string("no cut"));
  std::cout << std::format("{:#<20}\n", "");

  try
  {
    JetV2Overlay analysis(input_file, calo_mbd_file, events, output_dir);
    analysis.set_lead_truth_pt_window(lead_truth_pt_min, lead_truth_pt_max);
    analysis.set_sigma_cut(sigma_cut);
    analysis.set_calo_v2_max(calo_v2_max);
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
