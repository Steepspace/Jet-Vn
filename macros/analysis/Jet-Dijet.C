// Clean dijet control sample (tasks/jet-dijet-control.md)
//
// Reads one stored jet type (jet_type: 'iter' = flow-modulated UE subtraction, the default, or 'iternf' = no flow; trees
// from f4a_bkgsub 11-26-26 on, which store both; in older trees 'iter' held the iternf jets) for R = 0.2 and 0.3, with
// the event selection of Jet-Anav3 (|z| < 10 cm and MB from the skim, Good Calo-Cent, centrality 0 - 60 %); for 'iter'
// the flow-failure events (is_flow_failure_iter) are skipped, as in Jet-V2, and so are the events with
// |calo_v2_iter| >= calo_v2_max (default 0.48, the nominal cut of Jet-Anav3: above 0.5 the modulation
// 1 + 2 v2 cos 2(phi - Psi2) goes negative and the subtraction adds energy, giving fake high-pT jets). Before that cut,
// for iter: calo_v2_iter vs centrality (h2CaloV2Cent) and, per radius and 20 % class, vs the leading-jet raw pT
// (h2CaloV2LeadPt_<r>_cent_<c>; pT bin [0, 1) = no jet). Per radius and 10 % centrality
// class and raw pT_lead class it fills TH2s of the subleading raw pT (and of x_J) vs delta phi, so that the subleading
// pT, x_J and delta phi cuts can be scanned offline.
//
// With the chosen cut per radius (pT_sub >= pt_sub_min, delta phi > 7pi/8) it also fills, for the leading jet, TH2s of
// jet time - MBD t0 vs OHCal energy fraction in a grid of 20 % centrality classes x raw pT_lead bins, for the dijet
// sample and for the inclusive comparison (leading jet raw pT >= pt_sub_min, no dijet requirement), and the raw pT x
// centrality of every jet, in dijet events and in all events.
//
// With a timing correction file (files/calib/timing_dijet_fit_<jet_type>.csv, written by plot_jet_dijet_timing.py
// --write-calib) it also fills, for the dijet and the inclusive sample, the same grid of the corrected time
// t - t0 - f(clamp(x, x_lo, x_hi)), f a quartic per radius and centrality range (h2LeadTimeOHCalFrac_*_corr). The same
// f (fitted to the dijet sample) is applied to both. With the file it also fills, per 20 % class, the corrected time
// vs raw pT (+-75 ns, 1 GeV pT bins): of the leading jet (h2LeadTimeCorrPt_<r>_<dijet|lead>, "lead" = the leading jet of
// every selected event, raw pT >= jet_pt_raw_min) and of every jet passing the cuts (h2JetTimeCorrPt_<r>_<dijet|all>);
// the dijet versions end at 60 GeV. The uncorrected time t - t0 vs raw pT of every jet passing the cuts in all selected
// events (h2JetTimePt_<r>_all, the binning of h2JetTimeCorrPt_<r>_all) is filled with or without the file. With the file,
// per 20 % class and raw pT class (the classes of the C2 plots of plot_jet_dijet_timing.py), the OHCal fraction x vs
// the corrected time (+-75 ns), for every jet in all selected events and for their leading jet
// (h2TimeCorrOHCalFrac_<r>_<all|lead>_cent_<c>_pt_<a>_<b>), so x can be split by a timing window per pT class.

// -- utils
#include "myUtils.C"

// ====================================================================
// Standard C++ Includes
// ====================================================================
#include <algorithm>
#include <array>
#include <cmath>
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
#include <TROOT.h>

// ====================================================================
// The Analysis Class
// ====================================================================
class JetDijet
{
 public:
  JetDijet(std::string input_file, std::string calo_mbd_file, long long events, std::string output_dir)
    : m_input_file(std::move(input_file))
    , m_calo_mbd_file(std::move(calo_mbd_file))
    , m_events_to_process(events)
    , m_output_dir(std::move(output_dir))
  {
  }

  void run()
  {
    setup_calo_mbd_cut();
    setup_timing_corr();
    setup_chain();
    init_hists();
    process_events();
    save_results();
  }

  void set_jet_pt_raw_min(double pt) { m_jet_pt_raw_min = pt; }
  void set_sigma_cut(double sigma) { m_sigma_cut = sigma; }
  void set_verbosity(int verbosity) { m_verbosity = verbosity; }
  // Dijet selection for the timing and jet pT hists: subleading raw pT >= pt_sub_min of the radius (the 0-20 % cut of
  // the purity scan, used in every centrality class)
  void set_pt_sub_min(double r02, double r03) { m_pt_sub_min = {r02, r03}; }
  // Leading jet timing correction (dijet and inclusive): CSV with columns radius, cent_lo, cent_hi, x_lo, x_hi, c0 ... c4
  // (f = sum_i c_i x^i, x clamped to [x_lo, x_hi]); "none" or empty: no correction
  void set_timing_corr_file(std::string file) { m_timing_corr_file = std::move(file); }
  // Stored jet type: "iter" (flow-modulated UE subtraction) or "iternf" (no flow)
  void set_jet_type(const std::string &type)
  {
    if (type != "iter" && type != "iternf")
    {
      throw std::runtime_error(std::format("Unknown jet type '{}' (iter or iternf)", type));
    }
    m_jet_type = type;
  }
  // iter: skip events with |calo_v2_iter| >= v2_max; <= 0: no cut
  void set_calo_v2_max(double v2_max) { m_calo_v2_max = v2_max; }

 private:
  // Centrality: the selection of Jet-Anav3 (centrality <= 59.5) and 10 % classes [lo, hi), the last one closed
  static constexpr double m_cent_high = 59.5;
  static constexpr std::array<double, 7> m_cent_edges = {0, 10, 20, 30, 40, 50, 60};
  static constexpr size_t m_n_cent = m_cent_edges.size() - 1;
  // Timing classes (the timing grid, the timing correction and the corrected time vs pT hists): 20 %, each two 10 %
  // classes (10 % until 2026-11-12; the purity-scan hists keep the 10 % classes)
  static constexpr std::array<double, 4> m_tcent_edges = {0, 20, 40, 60};
  static constexpr size_t m_n_tcent = m_tcent_edges.size() - 1;
  static constexpr size_t m_tcent_width = 2;  // 10 % classes per timing class
  static_assert(m_n_cent == m_tcent_width * m_n_tcent, "every timing class is m_tcent_width 10 % classes");
  static_assert([]
                {
                  for (size_t k = 0; k <= m_n_tcent; ++k)
                  {
                    if (m_tcent_edges[k] != m_cent_edges[k * m_tcent_width])
                    {
                      return false;
                    }
                  }
                  return true;
                }(), "the timing class edges must be 10 % class edges");
  // The timing class of the 10 % class ic
  static constexpr size_t tcent_class(size_t ic) { return ic / m_tcent_width; }

  // Radii: R = 0.2, 0.3 with the jet |eta| cut of Jet-Anav3
  static constexpr size_t m_n_radii = 2;
  static constexpr std::array<const char *, m_n_radii> m_radius_tag = {"r02", "r03"};
  static constexpr std::array<double, m_n_radii> m_jet_eta_max = {0.9, 0.8};

  // Raw pT_sub binning [GeV] of the pT_sub x delta phi hists, fine so the purity scan can place the pT_sub cut between
  // whole GeV: 0.25 GeV from 7 to 30 GeV, 1 GeV to 40 GeV, then 42.5, 45, 50, 55, 60, 70, 80, 100 GeV.
  static constexpr size_t m_n_sub_fine = 92;  // (30 - 7) / 0.25
  static constexpr size_t m_n_sub_mid = 10;   // 31 ... 40
  static constexpr std::array<double, 8> m_sub_tail = {42.5, 45, 50, 55, 60, 70, 80, 100};
  static constexpr std::array<double, 1 + m_n_sub_fine + m_n_sub_mid + 8> m_sub_edges = []
  {
    std::array<double, 1 + m_n_sub_fine + m_n_sub_mid + 8> e{};
    size_t k = 0;
    for (size_t i = 0; i <= m_n_sub_fine; ++i)
    {
      e[k++] = 7.0 + 0.25 * static_cast<double>(i);  // exact in binary
    }
    for (size_t i = 1; i <= m_n_sub_mid; ++i)
    {
      e[k++] = 30.0 + static_cast<double>(i);
    }
    for (double x : m_sub_tail)
    {
      e[k++] = x;
    }
    return e;
  }();
  // Raw pT_lead classes [GeV] of the pT_sub x delta phi and x_J x delta phi hists (15, 20, 30, 40: the timing ranges)
  static constexpr std::array<int, 9> m_lead_edges = {7, 10, 15, 20, 25, 30, 40, 60, 100};
  static constexpr size_t m_n_lead = m_lead_edges.size() - 1;
  // delta phi: pi / 72 wide, so pi/3, pi/2, 2pi/3, 3pi/4 and 7pi/8 are bin edges
  static constexpr int m_bins_dphi = 72;
  static constexpr int m_bins_xj = 20;
  static constexpr double m_dphi_b2b = 7 * std::numbers::pi / 8;  // back-to-back cut of the dijet selection (the plot script uses the same)

  // Leading jet timing hists: OHCal fraction 60 bins over [-0.25, 1.25] (as h2LeadJetTimeOHCalFrac of Jet-Anav3); jet
  // t - MBD t0 over +-25 ns in variable bins (see time_edges)
  static constexpr int m_bins_frac = 60;
  static constexpr double m_frac_low = -0.25;
  static constexpr double m_frac_high = 1.25;
  static constexpr double m_dt_max = 25; /*ns*/
  // Time axes of every timing hist (from 2026-11-12; 0.5 ns uniform before): 0.1 ns bins within +-5 ns, where the
  // dijet core is (sigma ~ 0.75 ns), and 0.5 ns bins outside. The core edges are multiples of 0.5 ns, so merging five
  // fine bins gives back the uniform 0.5 ns binning.
  static constexpr int m_dt_core_tenths = 50;   // +-5 ns
  static constexpr int m_dt_fine_tenths = 1;    // 0.1 ns
  static constexpr int m_dt_coarse_tenths = 5;  // 0.5 ns
  // Raw pT_lead bins of the timing grid [GeV]: from pt_sub_min of the radius, then these edges above it
  // (100-300 GeV from 2026-11-12, for the high-pT leading jets without a partner; above 300 GeV only counted in the status)
  static constexpr std::array<double, 7> m_time_lead_upper = {20, 25, 30, 40, 60, 100, 300};
  // Corrected time vs raw pT hists (with the timing correction): 20 % classes, t - t0 - f(x) over +-75 ns (time_edges), raw pT
  // 1 GeV bins from the lower edge (the first bin up to the next whole GeV) to 60 GeV (dijet) or 300 GeV (lead, all)
  static constexpr double m_tpt_dt_max = 75; /*ns*/
  static constexpr double m_tpt_pt_high_dijet = 60;
  static constexpr double m_tpt_pt_high_incl = 300;
  // Raw pT classes [GeV] of the x vs corrected time hists (the C2 classes of plot_jet_dijet_timing.py, then 150-300;
  // jets outside are not filled)
  static constexpr std::array<int, 9> m_txpt_pt_edges = {7, 10, 15, 20, 30, 40, 60, 150, 300};
  static constexpr size_t m_n_txpt = m_txpt_pt_edges.size() - 1;
  // Jet raw pT x centrality: 1 GeV over [0, 300], 1 % centrality bins
  static constexpr int m_bins_jet_pt = 300;
  static constexpr double m_jet_pt_high = 300;
  // Selections of the timing and jet pT hists
  enum Sel : std::uint8_t
  {
    SEL_DIJET,  // leading + subleading, delta phi > 7pi/8, pT_sub >= pt_sub_min
    SEL_INCL,   // timing: leading jet pT >= pt_sub_min, no dijet requirement; jet pT: every selected event
    N_SEL
  };
  static constexpr std::array<const char *, N_SEL> m_sel_time_tag = {"dijet", "incl"};
  static constexpr std::array<const char *, N_SEL> m_sel_jet_tag = {"dijet", "all"};

  struct JetData
  {
    std::vector<double> *pt{nullptr};          // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<double> *e{nullptr};           // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<double> *phi{nullptr};         // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<double> *eta{nullptr};         // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<double> *t{nullptr};           // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<double> *ohcal_frac{nullptr};  // NOLINT(misc-non-private-member-variables-in-classes)
  };

  struct EventData
  {
    int run{0};
    int event{0};
    double centrality{0};
    double emcal_energy{0};
    double ihcal_energy{0};
    double ohcal_energy{0};
    double mbd_charge_south{0};
    double mbd_charge_north{0};
    float t0{0};
    bool is_flow_failure{false};
    float calo_v2{0};
    std::array<JetData, m_n_radii> jets;
  };

  struct DijetHists
  {
    TH2 *h2NjetsCent{nullptr};
    // [centrality class][pT_lead class]
    std::array<std::array<TH2 *, m_n_lead>, m_n_cent> h2PtSubDphi{};
    std::array<std::array<TH2 *, m_n_lead>, m_n_cent> h2XjDphi{};

    // Leading jet timing, [selection][timing class][pT_lead bin]: jet t - MBD t0 vs OHCal fraction
    std::vector<double> time_lead_edges;  // pt_sub_min, then the m_time_lead_upper edges above it
    std::array<std::array<std::vector<TH2 *>, m_n_tcent>, N_SEL> h2LeadTimeOHCalFrac{};
    std::array<TH1 *, N_SEL> hLeadTimingStatus{};
    // Corrected leading jet timing, [selection][timing class][pT_lead bin]: t - t0 - f(x) vs OHCal fraction; booked
    // only with the timing correction
    std::array<std::array<std::vector<TH2 *>, m_n_tcent>, N_SEL> h2LeadTimeCorrOHCalFrac{};
    // Corrected time t - t0 - f(x) vs raw pT, [selection][timing class]; booked only with the timing correction.
    // Leading jet: dijet sample, and the leading jet of every selected event (SEL_INCL slot, tag "lead", no pT_lead cut);
    // every jet passing the jet cuts: in dijet events, in all selected events (SEL_INCL slot, tag "all")
    std::array<std::array<TH2 *, m_n_tcent>, N_SEL> h2LeadTimeCorrPt{};
    std::array<std::array<TH2 *, m_n_tcent>, N_SEL> h2JetTimeCorrPt{};
    // OHCal fraction x vs corrected time t - t0 - f(x), [timing class][raw pT class of m_txpt_pt_edges]; booked only with
    // the timing correction. Every jet passing the jet cuts in all selected events (tag "all"), and the leading jet of
    // every selected event (tag "lead", no pT_lead cut)
    std::array<std::array<TH2 *, m_n_txpt>, m_n_tcent> h2JetTimeCorrOHCalFrac{};
    std::array<std::array<TH2 *, m_n_txpt>, m_n_tcent> h2LeadTimeCorrOHCalFracAll{};
    // Uncorrected time t - t0 vs raw pT of every jet passing the jet cuts in all selected events, [timing class]; always
    // booked, the binning of h2JetTimeCorrPt[SEL_INCL]
    std::array<TH2 *, m_n_tcent> h2JetTimePt{};
    // Raw pT x centrality of every jet passing the jet cuts, [selection]: in dijet events, in all selected events
    std::array<TH2 *, N_SEL> h2JetPtCent{};
    // Raw pT x centrality of the leading jet, [selection]: dijet sample, inclusive (pT_lead >= pt_sub_min)
    std::array<TH2 *, N_SEL> h2LeadPtCent{};
  };

  enum EventBin : std::uint8_t
  {
    ENTRIES,
    CALOCENT,
    CENT,
    NO_FLOW_FAIL,  // iter: no flow failure; iternf: every event of CENT
    CALO_V2,       // iter: |calo_v2_iter| < m_calo_v2_max; iternf: every event of NO_FLOW_FAIL
    LEAD_R02,
    DIJET_R02,
    LEAD_R03,
    DIJET_R03,
    N_EVENT_BINS
  };

  // --- Configuration ---
  std::string m_input_file;
  std::string m_calo_mbd_file;
  long long m_events_to_process;
  std::string m_output_dir;
  int m_verbosity{0};
  double m_jet_pt_raw_min{7}; /*GeV*/
  double m_sigma_cut{3.5};
  std::array<double, m_n_radii> m_pt_sub_min{14.25, 21.5}; /*GeV, raw*/
  std::string m_timing_corr_file{"none"};
  std::string m_jet_type{"iter"};
  double m_calo_v2_max{0.48};
  bool m_v2_hists{false};  // iter: the calo_v2 diagnostic hists

  // Timing correction f(x) per radius and timing class (see set_timing_corr_file)
  static constexpr size_t m_n_timing_coef = 5;
  struct TimingShape
  {
    double x_lo{0};                                // NOLINT(misc-non-private-member-variables-in-classes)
    double x_hi{0};                                // NOLINT(misc-non-private-member-variables-in-classes)
    std::array<double, m_n_timing_coef> c{};       // NOLINT(misc-non-private-member-variables-in-classes)
    bool set{false};                               // NOLINT(misc-non-private-member-variables-in-classes)
  };
  std::array<std::array<TimingShape, m_n_tcent>, m_n_radii> m_timing_fc{};
  bool m_has_timing_corr{false};

  // --- State ---
  EventData m_event_data;
  std::unique_ptr<TChain> m_chain;
  std::unique_ptr<TProfile> m_profile_calo_mbd;

  TH1 *m_hEvent{nullptr};
  TH2 *m_h2CaloV2Cent{nullptr};
  std::array<std::array<TH2 *, m_n_tcent>, m_n_radii> m_h2CaloV2LeadPt{};
  TH1 *m_hCentrality{nullptr};
  std::array<DijetHists, m_n_radii> m_hists;

  std::map<std::string, std::unique_ptr<TH1>> m_hists_all;  // owns every hist, saved by name

  // --- Helpers ---
  void setup_calo_mbd_cut();
  void setup_timing_corr();
  double timing_f(size_t ir, size_t tc, double x) const;
  void fill_time_corr_pt(TH2 *h, size_t ir, size_t tc, size_t idx, bool corr = true) const;
  void fill_time_corr_x(const std::array<TH2 *, m_n_txpt> &row, size_t ir, size_t tc, size_t idx) const;
  static std::vector<double> unit_edges(double lo, double hi);
  static std::vector<double> time_edges(double t_max);
  void setup_chain();
  void init_hists();
  bool check_CaloMBD() const;
  static int cent_class(double cent);
  static std::string edge_tag(double x);
  bool pass_jet(const JetData &jd, size_t idx, size_t ir) const;
  double lead_jet_pt(size_t ir) const;
  void fill_lead_timing(size_t ir, Sel sel, size_t tc, size_t il);
  void process_dijet(size_t ir, int cls);
  void process_events();
  void save_results() const;

  template <typename T, typename... Args>
  T *book(const std::string &name, Args &&...args)
  {
    auto h = std::make_unique<T>(name.c_str(), std::forward<Args>(args)...);
    T *ptr = h.get();
    m_hists_all[name] = std::move(h);
    return ptr;
  }
};

// ====================================================================
// Implementation
// ====================================================================

// The Calo-MBD consistency cut, as in Jet-Anav3: total calo energy within sigma_cut standard deviations of its mean at
// the event's MBD charge, from h2TotalCaloE_MBD of the Event QA file
void JetDijet::setup_calo_mbd_cut()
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

bool JetDijet::check_CaloMBD() const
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

// The leading jet timing correction (see set_timing_corr_file). Each row of the CSV sets f for the
// 10 % classes inside its [cent_lo, cent_hi]; every radius and class needs one. Parsing as setup_timing_corr of Jet-Anav3
void JetDijet::setup_timing_corr()
{
  if (m_timing_corr_file.empty() || m_timing_corr_file == "none")
  {
    return;
  }
  std::cout << "Processing... setup_timing_corr" << std::endl;
  const std::string &path = m_timing_corr_file;

  std::ifstream file(path);
  if (!file)
  {
    throw std::runtime_error(std::format("Could not open timing correction file: {}", path));
  }
  // CSV rows without '#' comment lines; the first row is the header
  std::vector<std::vector<std::string>> rows;
  std::string line;
  while (std::getline(file, line))
  {
    if (!line.empty() && line.back() == '\r')
    {
      line.pop_back();
    }
    if (line.empty() || line[0] == '#')
    {
      continue;
    }
    std::vector<std::string> fields;
    std::stringstream ss(line);
    std::string field;
    while (std::getline(ss, field, ','))
    {
      fields.push_back(field);
    }
    rows.push_back(std::move(fields));
  }
  if (rows.size() < 2)
  {
    throw std::runtime_error(std::format("No rows in timing correction file: {}", path));
  }

  const auto &hdr = rows[0];
  auto column = [&](const std::string &name)
  {
    auto it = std::ranges::find(hdr, name);
    if (it == hdr.end())
    {
      throw std::runtime_error(std::format("No column {} in {}", name, path));
    }
    return static_cast<size_t>(it - hdr.begin());
  };
  auto number = [&](const std::string &str)
  {
    try
    {
      return std::stod(str);
    }
    catch (const std::exception &)
    {
      throw std::runtime_error(std::format("Bad number '{}' in {}", str, path));
    }
  };
  const size_t i_r = column("radius");
  const size_t i_clo = column("cent_lo");
  const size_t i_chi = column("cent_hi");
  const size_t i_xlo = column("x_lo");
  const size_t i_xhi = column("x_hi");
  std::array<size_t, m_n_timing_coef> i_c{};
  for (size_t i = 0; i < m_n_timing_coef; ++i)
  {
    i_c[i] = column(std::format("c{}", i));
  }

  for (size_t row = 1; row < rows.size(); ++row)
  {
    const auto &f = rows[row];
    if (f.size() != hdr.size())
    {
      throw std::runtime_error(std::format("Row {} of {} has {} fields, expected {}", row, path, f.size(), hdr.size()));
    }
    const auto r_it = std::ranges::find(m_radius_tag, f[i_r]);
    if (r_it == m_radius_tag.end())
    {
      throw std::runtime_error(std::format("Unknown radius {} in {}", f[i_r], path));
    }
    const auto ir = static_cast<size_t>(r_it - m_radius_tag.begin());
    const double clo = number(f[i_clo]);
    const double chi = number(f[i_chi]);
    TimingShape shape;
    shape.x_lo = number(f[i_xlo]);
    shape.x_hi = number(f[i_xhi]);
    if (!(shape.x_lo < shape.x_hi))
    {
      throw std::runtime_error(std::format("Row {} of {}: x_lo {} must be below x_hi {}", row, path, shape.x_lo, shape.x_hi));
    }
    for (size_t i = 0; i < m_n_timing_coef; ++i)
    {
      shape.c[i] = number(f[i_c[i]]);
    }
    shape.set = true;
    int n_cls = 0;
    for (size_t tc = 0; tc < m_n_tcent; ++tc)
    {
      if (m_tcent_edges[tc] >= clo && m_tcent_edges[tc + 1] <= chi)
      {
        if (m_timing_fc[ir][tc].set)
        {
          throw std::runtime_error(std::format("Two rows of {} cover {} {}-{}%", path, m_radius_tag[ir], m_tcent_edges[tc], m_tcent_edges[tc + 1]));
        }
        m_timing_fc[ir][tc] = shape;
        ++n_cls;
      }
    }
    if (n_cls == 0)
    {
      throw std::runtime_error(std::format("Row {} of {}: {}-{}% contains no 20% timing class", row, path, clo, chi));
    }
  }

  for (size_t ir = 0; ir < m_n_radii; ++ir)
  {
    for (size_t tc = 0; tc < m_n_tcent; ++tc)
    {
      const TimingShape &sh = m_timing_fc[ir][tc];
      if (!sh.set)
      {
        throw std::runtime_error(std::format("No timing correction for {} {}-{}% in {}", m_radius_tag[ir], m_tcent_edges[tc], m_tcent_edges[tc + 1], path));
      }
      std::cout << std::format("Timing f {} {}-{}%: x in [{:.3f}, {:.3f}], c = {:.4f} {:.4f} {:.4f} {:.4f} {:.4f}\n", m_radius_tag[ir],
                               m_tcent_edges[tc], m_tcent_edges[tc + 1], sh.x_lo, sh.x_hi, sh.c[0], sh.c[1], sh.c[2], sh.c[3], sh.c[4]);
    }
  }
  m_has_timing_corr = true;
}

void JetDijet::setup_chain()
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
  enable("centrality", &ed.centrality);
  enable("emcal_energy", &ed.emcal_energy);
  enable("ihcal_energy", &ed.ihcal_energy);
  enable("ohcal_energy", &ed.ohcal_energy);
  enable("mbd_charge_south", &ed.mbd_charge_south);
  enable("mbd_charge_north", &ed.mbd_charge_north);
  enable("t0", &ed.t0);

  if (m_jet_type == "iter")
  {
    enable("is_flow_failure_iter", &ed.is_flow_failure);
    enable("calo_v2_iter", &ed.calo_v2);
    m_v2_hists = true;
  }

  const std::string &jt = m_jet_type;
  for (size_t ir = 0; ir < m_n_radii; ++ir)
  {
    const char *r = m_radius_tag[ir];
    JetData &jd = ed.jets[ir];
    enable(std::format("pt_{}_{}", jt, r), &jd.pt);
    enable(std::format("e_{}_{}", jt, r), &jd.e);
    enable(std::format("phi_{}_{}", jt, r), &jd.phi);
    enable(std::format("eta_{}_{}", jt, r), &jd.eta);
    enable(std::format("t_{}_{}", jt, r), &jd.t);
    enable(std::format("ohcal_frac_{}_{}", jt, r), &jd.ohcal_frac);
  }
}

void JetDijet::init_hists()
{
  std::cout << "Processing... init_hists" << std::endl;

  // fixed-width axes as edge arrays for the variable-binning TH2 constructor
  std::vector<double> dphi_edges(m_bins_dphi + 1);
  for (int i = 0; i <= m_bins_dphi; ++i)
  {
    dphi_edges[static_cast<size_t>(i)] = std::numbers::pi * i / m_bins_dphi;
  }
  std::vector<double> xj_edges(m_bins_xj + 1);
  for (int i = 0; i <= m_bins_xj; ++i)
  {
    xj_edges[static_cast<size_t>(i)] = static_cast<double>(i) / m_bins_xj;
  }

  m_hEvent = book<TH1D>("hEvent", std::format("Events ({} jets); ; Events", m_jet_type).c_str(), N_EVENT_BINS, 0, N_EVENT_BINS);
  const std::array<std::string, N_EVENT_BINS> labels = {
      "|z| < 10 cm and MB", "Good Calo-Cent", "Centrality 0-60%", "No Flow Failure",
      m_jet_type == "iter" && m_calo_v2_max > 0 ? std::format("|v_{{2}}^{{calo}}| < {:g}", m_calo_v2_max) : std::string("No v_{2}^{calo} Cut"),
      "Leading Jet R=0.2", "Dijet R=0.2", "Leading Jet R=0.3", "Dijet R=0.3"};
  for (size_t i = 0; i < labels.size(); ++i)
  {
    m_hEvent->GetXaxis()->SetBinLabel(static_cast<int>(i) + 1, labels[i].c_str());
  }

  m_hCentrality = book<TH1D>("hCentrality", "Selected Events; Centrality [%]; Events", 60, -0.5, 59.5);

  // calo_v2_iter diagnostics (iter), before the calo_v2 cut: v2 in 0.01 bins over [-1, 1], centrality in 1 % bins,
  // leading-jet raw pT in 1 GeV bins (bin [0, 1): no jet passing the jet cuts)
  if (m_v2_hists)
  {
    m_h2CaloV2Cent = book<TH2D>("h2CaloV2Cent", "Events, No Flow Failure; Centrality [%]; Calo v_{2}", 60, -0.5, 59.5, 200, -1, 1);
    for (size_t ir = 0; ir < m_n_radii; ++ir)
    {
      for (size_t tc = 0; tc < m_n_tcent; ++tc)
      {
        const auto lo = static_cast<int>(m_tcent_edges[tc]);
        const auto hi = static_cast<int>(m_tcent_edges[tc + 1]);
        m_h2CaloV2LeadPt[ir][tc] = book<TH2D>(std::format("h2CaloV2LeadPt_{}_cent_{}_{}", m_radius_tag[ir], lo, hi),
                                              std::format("Events, No Flow Failure, {}-{}%, R = 0.{}; Leading Jet Raw p_{{T}} [GeV]; Calo v_{{2}}", lo, hi, m_radius_tag[ir][2]).c_str(),
                                              300, 0, m_jet_pt_high, 200, -1, 1);
      }
    }
  }

  for (size_t ir = 0; ir < m_n_radii; ++ir)
  {
    const char *r = m_radius_tag[ir];
    const std::string jet_label = std::format("R = 0.{}, |#eta| < {}, raw p_{{T}} #geq {} GeV", r[2], m_jet_eta_max[ir], m_jet_pt_raw_min);
    DijetHists &h = m_hists[ir];

    h.h2NjetsCent = book<TH2D>(std::format("h2NjetsCent_{}", r),
                               std::format("Jets ({}); Centrality [%]; N_{{jets}}", jet_label).c_str(),
                               60, -0.5, 59.5, 20, -0.5, 19.5);

    for (size_t ic = 0; ic < m_n_cent; ++ic)
    {
      const auto lo = static_cast<int>(m_cent_edges[ic]);
      const auto hi = static_cast<int>(m_cent_edges[ic + 1]);
      const std::string tag = std::format("{}_cent_{}_{}", r, lo, hi);
      const std::string cent_label = std::format("{}-{}%", lo, hi);

      for (size_t il = 0; il < m_n_lead; ++il)
      {
        const int plo = m_lead_edges[il];
        const int phi = m_lead_edges[il + 1];
        const std::string ltag = std::format("{}_ptlead_{}_{}", tag, plo, phi);
        const std::string label = std::format("Dijet ({}, {}, {} #leq raw p_{{T,lead}} < {} GeV)", jet_label, cent_label, plo, phi);

        h.h2PtSubDphi[ic][il] = book<TH2D>(std::format("h2PtSubDphi_{}", ltag),
                                           std::format("{}; Raw p_{{T,sub}} [GeV]; #Delta#phi", label).c_str(),
                                           static_cast<int>(m_sub_edges.size()) - 1, m_sub_edges.data(),
                                           m_bins_dphi, dphi_edges.data());
        h.h2XjDphi[ic][il] = book<TH2D>(std::format("h2XjDphi_{}", ltag),
                                        std::format("{}; x_{{J}} = p_{{T,sub}} / p_{{T,lead}}; #Delta#phi", label).c_str(),
                                        m_bins_xj, xj_edges.data(), m_bins_dphi, dphi_edges.data());
      }
    }

    // Timing and jet pT hists of the chosen dijet cut
    const double cut = m_pt_sub_min[ir];
    if (!(cut >= m_jet_pt_raw_min) || cut >= m_time_lead_upper.back())
    {
      throw std::runtime_error(std::format("pt_sub_min {} of {} must be in [{}, {}) GeV", cut, r, m_jet_pt_raw_min, m_time_lead_upper.back()));
    }
    const std::vector<double> dt_edges = time_edges(m_dt_max);
    h.time_lead_edges = {cut};
    for (double e : m_time_lead_upper)
    {
      if (e > cut)
      {
        h.time_lead_edges.push_back(e);
      }
    }
    const std::array<std::string, N_SEL> sel_label = {
        std::format("Dijet: #Delta#phi > 7#pi/8, raw p_{{T,sub}} #geq {} GeV", cut),
        std::format("Inclusive: raw p_{{T,lead}} #geq {} GeV", cut)};

    for (size_t is = 0; is < N_SEL; ++is)
    {
      const std::string stag = std::format("{}_{}", r, m_sel_time_tag[is]);
      for (size_t tc = 0; tc < m_n_tcent; ++tc)
      {
        const auto clo = static_cast<int>(m_tcent_edges[tc]);
        const auto chi = static_cast<int>(m_tcent_edges[tc + 1]);
        auto &row = h.h2LeadTimeOHCalFrac[is][tc];
        row.clear();
        for (size_t ib = 0; ib + 1 < h.time_lead_edges.size(); ++ib)
        {
          const double plo = h.time_lead_edges[ib];
          const double phi = h.time_lead_edges[ib + 1];
          row.push_back(book<TH2D>(
              std::format("h2LeadTimeOHCalFrac_{}_cent_{}_{}_ptlead_{}_{}", stag, clo, chi, edge_tag(plo), edge_tag(phi)),
              std::format("Leading Jet, {} ({}, {}-{}%, {} #leq raw p_{{T,lead}} < {} GeV); OHCal Energy Fraction; Jet t - MBD t_{{0}} [ns]",
                          sel_label[is], jet_label, clo, chi, plo, phi).c_str(),
              m_bins_frac, m_frac_low, m_frac_high, static_cast<int>(dt_edges.size()) - 1, dt_edges.data()));
        }
      }

      if (m_has_timing_corr)
      {
        for (size_t tc = 0; tc < m_n_tcent; ++tc)
        {
          const auto clo = static_cast<int>(m_tcent_edges[tc]);
          const auto chi = static_cast<int>(m_tcent_edges[tc + 1]);
          auto &row = h.h2LeadTimeCorrOHCalFrac[is][tc];
          row.clear();
          for (size_t ib = 0; ib + 1 < h.time_lead_edges.size(); ++ib)
          {
            const double plo = h.time_lead_edges[ib];
            const double phi = h.time_lead_edges[ib + 1];
            row.push_back(book<TH2D>(
                std::format("h2LeadTimeOHCalFrac_{}_cent_{}_{}_ptlead_{}_{}_corr", stag, clo, chi, edge_tag(plo), edge_tag(phi)),
                std::format("Leading Jet, {} ({}, {}-{}%, {} #leq raw p_{{T,lead}} < {} GeV); OHCal Energy Fraction; Jet t - MBD t_{{0}} - f(x) [ns]",
                            sel_label[is], jet_label, clo, chi, plo, phi).c_str(),
                m_bins_frac, m_frac_low, m_frac_high, static_cast<int>(dt_edges.size()) - 1, dt_edges.data()));
          }
        }
      }

      h.hLeadTimingStatus[is] = book<TH1D>(std::format("hLeadTimingStatus_{}", stag),
                                           std::format("Leading Jet Timing, {} ({}); ; Leading Jets", sel_label[is], jet_label).c_str(),
                                           5, 0, 5);
      const std::array<const char *, 5> slabels = {"Selected", "Filled", "t NaN", "OHCal frac or t0 NaN", "p_{T,lead} #geq 300 GeV"};
      for (size_t i = 0; i < slabels.size(); ++i)
      {
        h.hLeadTimingStatus[is]->GetXaxis()->SetBinLabel(static_cast<int>(i) + 1, slabels[i]);
      }

      const std::string jlabel = is == SEL_DIJET ? std::format("Jets in dijet events ({})", sel_label[is]) : std::string("Jets in all selected events");
      h.h2JetPtCent[is] = book<TH2D>(std::format("h2JetPtCent_{}_{}", r, m_sel_jet_tag[is]),
                                     std::format("{} ({}); Jet raw p_{{T}} [GeV]; Centrality [%]", jlabel, jet_label).c_str(),
                                     m_bins_jet_pt, 0, m_jet_pt_high, 60, -0.5, 59.5);
      // the same binning as the jet pT hists; every selected leading jet, also at >= 300 GeV and with t, t0 or x NaN
      h.h2LeadPtCent[is] = book<TH2D>(std::format("h2LeadPtCent_{}_{}", r, m_sel_time_tag[is]),
                                      std::format("Leading Jet, {} ({}); Leading jet raw p_{{T}} [GeV]; Centrality [%]", sel_label[is], jet_label).c_str(),
                                      m_bins_jet_pt, 0, m_jet_pt_high, 60, -0.5, 59.5);
    }

    // Uncorrected time vs raw pT of every jet in all selected events, per 20 % class (always)
    {
      const std::vector<double> edges = unit_edges(m_jet_pt_raw_min, m_tpt_pt_high_incl);
      const std::vector<double> dt_edges_pt = time_edges(m_tpt_dt_max);
      for (size_t k = 0; k < m_n_tcent; ++k)
      {
        const auto clo = static_cast<int>(m_tcent_edges[k]);
        const auto chi = static_cast<int>(m_tcent_edges[k + 1]);
        h.h2JetTimePt[k] = book<TH2F>(
            std::format("h2JetTimePt_{}_{}_cent_{}_{}", r, m_sel_jet_tag[SEL_INCL], clo, chi),
            std::format("Jets in all selected events ({}, {}-{}%); Jet raw p_{{T}} [GeV]; Jet t - MBD t_{{0}} [ns]", jet_label, clo, chi).c_str(),
            static_cast<int>(edges.size()) - 1, edges.data(), static_cast<int>(dt_edges_pt.size()) - 1, dt_edges_pt.data());
      }
    }

    // Corrected time vs raw pT, per 20 % class (with the timing correction only)
    if (m_has_timing_corr)
    {
      if (cut >= m_tpt_pt_high_dijet)
      {
        throw std::runtime_error(std::format("pt_sub_min {} of {} must be below {} GeV", cut, r, m_tpt_pt_high_dijet));
      }
      const std::array<std::vector<double>, N_SEL> lead_edges = {unit_edges(cut, m_tpt_pt_high_dijet), unit_edges(m_jet_pt_raw_min, m_tpt_pt_high_incl)};
      const std::array<std::vector<double>, N_SEL> jet_edges = {unit_edges(m_jet_pt_raw_min, m_tpt_pt_high_dijet), unit_edges(m_jet_pt_raw_min, m_tpt_pt_high_incl)};
      const std::array<const char *, N_SEL> lead_tag = {"dijet", "lead"};
      const std::array<std::string, N_SEL> lead_label = {sel_label[SEL_DIJET], std::string("Leading jet of every selected event")};
      const std::array<std::string, N_SEL> jet_label_sel = {std::format("Jets in dijet events ({})", sel_label[SEL_DIJET]), std::string("Jets in all selected events")};
      const std::vector<double> tpt_dt_edges = time_edges(m_tpt_dt_max);
      for (size_t is = 0; is < N_SEL; ++is)
      {
        for (size_t k = 0; k < m_n_tcent; ++k)
        {
          const auto clo = static_cast<int>(m_tcent_edges[k]);
          const auto chi = static_cast<int>(m_tcent_edges[k + 1]);
          h.h2LeadTimeCorrPt[is][k] = book<TH2F>(
              std::format("h2LeadTimeCorrPt_{}_{}_cent_{}_{}", r, lead_tag[is], clo, chi),
              std::format("Leading Jet, {} ({}, {}-{}%); Leading jet raw p_{{T}} [GeV]; Jet t - MBD t_{{0}} - f(x) [ns]", lead_label[is], jet_label, clo, chi).c_str(),
              static_cast<int>(lead_edges[is].size()) - 1, lead_edges[is].data(), static_cast<int>(tpt_dt_edges.size()) - 1, tpt_dt_edges.data());
          h.h2JetTimeCorrPt[is][k] = book<TH2F>(
              std::format("h2JetTimeCorrPt_{}_{}_cent_{}_{}", r, m_sel_jet_tag[is], clo, chi),
              std::format("{} ({}, {}-{}%); Jet raw p_{{T}} [GeV]; Jet t - MBD t_{{0}} - f(x) [ns]", jet_label_sel[is], jet_label, clo, chi).c_str(),
              static_cast<int>(jet_edges[is].size()) - 1, jet_edges[is].data(), static_cast<int>(tpt_dt_edges.size()) - 1, tpt_dt_edges.data());
        }
      }

      // x vs corrected time per raw pT class: the x axis of the timing grid, the time axis of the hists above
      for (size_t k = 0; k < m_n_tcent; ++k)
      {
        const auto clo = static_cast<int>(m_tcent_edges[k]);
        const auto chi = static_cast<int>(m_tcent_edges[k + 1]);
        for (size_t ip = 0; ip < m_n_txpt; ++ip)
        {
          const int plo = m_txpt_pt_edges[ip];
          const int phi = m_txpt_pt_edges[ip + 1];
          const auto book_x = [&](const char *tag, const char *label)
          {
            return book<TH2F>(
                std::format("h2TimeCorrOHCalFrac_{}_{}_cent_{}_{}_pt_{}_{}", r, tag, clo, chi, plo, phi),
                std::format("{} ({}, {}-{}%, {} #leq raw p_{{T}} < {} GeV); OHCal Energy Fraction; Jet t - MBD t_{{0}} - f(x) [ns]",
                            label, jet_label, clo, chi, plo, phi).c_str(),
                m_bins_frac, m_frac_low, m_frac_high, static_cast<int>(tpt_dt_edges.size()) - 1, tpt_dt_edges.data());
          };
          h.h2JetTimeCorrOHCalFrac[k][ip] = book_x("all", "Jets in all selected events");
          h.h2LeadTimeCorrOHCalFracAll[k][ip] = book_x("lead", "Leading jet of every selected event");
        }
      }
    }
  }
}

// A bin edge as it appears in hist names: 14.25 -> "14p25", 20 -> "20"
std::string JetDijet::edge_tag(double x)
{
  std::string s = std::format("{:g}", x);
  std::replace(s.begin(), s.end(), '.', 'p');
  return s;
}

// Bin edges lo, then every whole number above lo, up to hi: 14.25 -> 14.25, 15, 16, ..., hi (the first bin may be
// narrower than 1 GeV)
std::vector<double> JetDijet::unit_edges(double lo, double hi)
{
  std::vector<double> e = {lo};
  for (double x = std::floor(lo) + 1; x <= hi; x += 1)
  {
    e.push_back(x);
  }
  return e;
}

// Time axis edges over +-t_max [ns]: 0.5 ns bins outside +-5 ns, 0.1 ns bins inside (built in tenths of a ns, so the
// edges are exact multiples of 0.1); t_max must be a multiple of 0.5 ns above 5 ns
std::vector<double> JetDijet::time_edges(double t_max)
{
  const auto max_tenths = static_cast<int>(std::lround(t_max * 10));
  if (max_tenths <= m_dt_core_tenths || max_tenths % m_dt_coarse_tenths != 0)
  {
    throw std::runtime_error(std::format("time axis +-{} ns must be a multiple of 0.5 ns above 5 ns", t_max));
  }
  std::vector<double> e;
  int k = -max_tenths;
  while (k < max_tenths)
  {
    e.push_back(k / 10.0);
    k += (k >= -m_dt_core_tenths && k < m_dt_core_tenths) ? m_dt_fine_tenths : m_dt_coarse_tenths;
  }
  e.push_back(max_tenths / 10.0);
  return e;
}

// Corrected time t - t0 - f(x) of jet idx (with its own OHCal fraction x) vs its raw pT, in timing class tc; jets with t,
// t0 or x NaN are skipped
// corr false: the uncorrected time t - t0 (no f(x))
void JetDijet::fill_time_corr_pt(TH2 *h, size_t ir, size_t tc, size_t idx, bool corr) const
{
  const JetData &jd = m_event_data.jets[ir];
  const double t = jd.t->at(idx);
  const double frac = jd.ohcal_frac->at(idx);
  if (!std::isfinite(t) || !std::isfinite(frac) || !std::isfinite(m_event_data.t0))
  {
    return;
  }
  h->Fill(jd.pt->at(idx), t - m_event_data.t0 - (corr ? timing_f(ir, tc, frac) : 0.0));
}

// OHCal fraction x vs corrected time t - t0 - f(x) of jet idx, in the hist of its raw pT class in row (timing class tc);
// the same jets as fill_time_corr_pt (t, t0 or x NaN skipped), and only those inside the m_txpt_pt_edges range
void JetDijet::fill_time_corr_x(const std::array<TH2 *, m_n_txpt> &row, size_t ir, size_t tc, size_t idx) const
{
  const JetData &jd = m_event_data.jets[ir];
  const double pt = jd.pt->at(idx);
  const auto it = std::upper_bound(m_txpt_pt_edges.begin(), m_txpt_pt_edges.end(), pt);
  if (it == m_txpt_pt_edges.begin() || it == m_txpt_pt_edges.end())
  {
    return;
  }
  const double t = jd.t->at(idx);
  const double frac = jd.ohcal_frac->at(idx);
  if (!std::isfinite(t) || !std::isfinite(frac) || !std::isfinite(m_event_data.t0))
  {
    return;
  }
  row[static_cast<size_t>(std::distance(m_txpt_pt_edges.begin(), it) - 1)]->Fill(frac, t - m_event_data.t0 - timing_f(ir, tc, frac));
}

// The jet cuts: E > 0, |eta| < eta_max of the radius, raw pT >= m_jet_pt_raw_min
bool JetDijet::pass_jet(const JetData &jd, size_t idx, size_t ir) const
{
  return jd.e->at(idx) > 0 && std::abs(jd.eta->at(idx)) < m_jet_eta_max[ir] && jd.pt->at(idx) >= m_jet_pt_raw_min;
}

// Leading jet time - MBD t0 vs OHCal fraction in the cell (centrality class ic, pT_lead bin) of selection sel. As in
// Jet-Anav3, only jets with t, t0 and the OHCal fraction finite are filled; times outside +-25 ns go to the flow bins
void JetDijet::fill_lead_timing(size_t ir, Sel sel, size_t tc, size_t il)
{
  const JetData &jd = m_event_data.jets[ir];
  DijetHists &h = m_hists[ir];
  TH1 *status = h.hLeadTimingStatus[sel];
  status->Fill(0.5);

  const double pt_lead = jd.pt->at(il);
  const auto &edges = h.time_lead_edges;
  const auto it = std::upper_bound(edges.begin(), edges.end(), pt_lead);
  if (it == edges.begin() || it == edges.end())  // below pt_sub_min cannot happen; >= 300 GeV is outside the grid
  {
    status->Fill(4.5);
    return;
  }
  const auto ib = static_cast<size_t>(std::distance(edges.begin(), it) - 1);

  const double t = jd.t->at(il);
  if (!std::isfinite(t))
  {
    status->Fill(2.5);
    return;
  }
  const double frac = jd.ohcal_frac->at(il);
  if (!std::isfinite(frac) || !std::isfinite(m_event_data.t0))
  {
    status->Fill(3.5);
    return;
  }
  status->Fill(1.5);
  const double dt = t - m_event_data.t0;
  h.h2LeadTimeOHCalFrac[sel][tc][ib]->Fill(frac, dt);
  if (m_has_timing_corr)
  {
    h.h2LeadTimeCorrOHCalFrac[sel][tc][ib]->Fill(frac, dt - timing_f(ir, tc, frac));
  }
}

// The timing correction f(x) of radius ir and timing class tc, with x clamped to the fitted range
double JetDijet::timing_f(size_t ir, size_t tc, double x) const
{
  const TimingShape &s = m_timing_fc[ir][tc];
  const double xc = std::clamp(x, s.x_lo, s.x_hi);
  double f = 0;
  for (size_t i = m_n_timing_coef; i-- > 0;)  // Horner
  {
    f = f * xc + s.c[i];
  }
  return f;
}

// Raw pT of the leading jet passing the jet cuts, 0 if none
double JetDijet::lead_jet_pt(size_t ir) const
{
  const JetData &jd = m_event_data.jets[ir];
  double pt_max = 0;
  for (size_t idx = 0; idx < jd.pt->size(); ++idx)
  {
    if (pass_jet(jd, idx, ir))
    {
      pt_max = std::max(pt_max, jd.pt->at(idx));
    }
  }
  return pt_max;
}

int JetDijet::cent_class(double cent)
{
  for (size_t i = 0; i < m_n_cent; ++i)
  {
    if (cent >= m_cent_edges[i] && (cent < m_cent_edges[i + 1] || (i == m_n_cent - 1 && cent <= m_cent_edges[i + 1])))
    {
      return static_cast<int>(i);
    }
  }
  return -1;
}

// Leading and subleading jet (highest and second highest raw pT among jets with E > 0, |eta| < eta_max, raw pT >=
// m_jet_pt_raw_min)
void JetDijet::process_dijet(size_t ir, int cls)
{
  const JetData &jd = m_event_data.jets[ir];
  DijetHists &h = m_hists[ir];
  const double cent = m_event_data.centrality;

  const size_t tc = tcent_class(static_cast<size_t>(cls));  // timing class
  int lead = -1;
  int sub = -1;
  int njets = 0;
  for (size_t idx = 0; idx < jd.pt->size(); ++idx)
  {
    if (!pass_jet(jd, idx, ir))
    {
      continue;
    }
    const double pt = jd.pt->at(idx);
    ++njets;
    h.h2JetPtCent[SEL_INCL]->Fill(pt, cent);  // every jet of every selected event
    fill_time_corr_pt(h.h2JetTimePt[tc], ir, tc, idx, false);
    if (m_has_timing_corr)
    {
      fill_time_corr_pt(h.h2JetTimeCorrPt[SEL_INCL][tc], ir, tc, idx);
      fill_time_corr_x(h.h2JetTimeCorrOHCalFrac[tc], ir, tc, idx);
    }
    const int i = static_cast<int>(idx);
    if (lead < 0 || pt > jd.pt->at(static_cast<size_t>(lead)))
    {
      sub = lead;
      lead = i;
    }
    else if (sub < 0 || pt > jd.pt->at(static_cast<size_t>(sub)))
    {
      sub = i;
    }
  }

  h.h2NjetsCent->Fill(cent, njets);
  if (lead < 0)
  {
    return;
  }

  const auto il = static_cast<size_t>(lead);
  const double pt_lead = jd.pt->at(il);
  m_hEvent->Fill(ir == 0 ? LEAD_R02 : LEAD_R03);

  const auto ic = static_cast<size_t>(cls);
  const double cut = m_pt_sub_min[ir];

  // Leading jet of every selected event (raw pT >= jet_pt_raw_min, no pT_lead cut), corrected time vs pT
  if (m_has_timing_corr)
  {
    fill_time_corr_pt(h.h2LeadTimeCorrPt[SEL_INCL][tc], ir, tc, il);
    fill_time_corr_x(h.h2LeadTimeCorrOHCalFracAll[tc], ir, tc, il);
  }

  // Inclusive comparison: the leading jet above the cut, no subleading jet required
  if (pt_lead >= cut)
  {
    h.h2LeadPtCent[SEL_INCL]->Fill(pt_lead, cent);
    fill_lead_timing(ir, SEL_INCL, tc, il);
  }

  if (sub < 0)
  {
    return;
  }
  m_hEvent->Fill(ir == 0 ? DIJET_R02 : DIJET_R03);

  const auto is = static_cast<size_t>(sub);
  const double pt_sub = jd.pt->at(is);
  double dphi = std::abs(jd.phi->at(il) - jd.phi->at(is));
  if (dphi > std::numbers::pi)
  {
    dphi = 2 * std::numbers::pi - dphi;
  }
  // keep exactly back-to-back (and x_J = 1) in the last bin instead of the overflow
  dphi = std::min(dphi, std::nextafter(std::numbers::pi, 0.0));
  const double xj = std::min(pt_sub / pt_lead, std::nextafter(1.0, 0.0));

  // pT_lead class; leading jets at raw pT >= 100 GeV are counted only in hEvent
  const auto lead_it = std::upper_bound(m_lead_edges.begin(), m_lead_edges.end(), pt_lead);
  if (lead_it != m_lead_edges.begin() && lead_it != m_lead_edges.end())
  {
    const auto lc = static_cast<size_t>(std::distance(m_lead_edges.begin(), lead_it) - 1);
    h.h2PtSubDphi[ic][lc]->Fill(pt_sub, dphi);
    h.h2XjDphi[ic][lc]->Fill(xj, dphi);
  }

  // Dijet selection: back to back and the subleading jet above the cut (so the leading jet is too)
  if (dphi > m_dphi_b2b && pt_sub >= cut)
  {
    h.h2LeadPtCent[SEL_DIJET]->Fill(pt_lead, cent);
    fill_lead_timing(ir, SEL_DIJET, tc, il);
    if (m_has_timing_corr)
    {
      fill_time_corr_pt(h.h2LeadTimeCorrPt[SEL_DIJET][tc], ir, tc, il);
    }
    for (size_t idx = 0; idx < jd.pt->size(); ++idx)  // every jet of the dijet event, third jets included
    {
      if (pass_jet(jd, idx, ir))
      {
        h.h2JetPtCent[SEL_DIJET]->Fill(jd.pt->at(idx), cent);
        if (m_has_timing_corr)
        {
          fill_time_corr_pt(h.h2JetTimeCorrPt[SEL_DIJET][tc], ir, tc, idx);
        }
      }
    }
  }

  if (m_verbosity > 1)
  {
    std::cout << std::format("run {} event {} R {}: cent {:.0f}, lead {:.2f}, sub {:.2f}, dphi {:.3f}, x_J {:.3f}\n",
                             m_event_data.run, m_event_data.event, m_radius_tag[ir], cent, pt_lead, pt_sub, dphi, xj);
  }
}

void JetDijet::process_events()
{
  std::cout << "Processing... process_events" << std::endl;
  long long n_entries = m_chain->GetEntries();
  if (m_events_to_process > 0)
  {
    n_entries = std::min(m_events_to_process, n_entries);
  }

  for (long long event = 0; event < n_entries; ++event)
  {
    m_chain->GetEntry(event);

    if (event % 100000 == 0)
    {
      std::cout << std::format("Processing {}/{}: {:.2f} %", event, n_entries, static_cast<double>(event) * 100. / static_cast<double>(n_entries)) << std::endl;
    }

    // Event selection, as in Jet-Anav3
    m_hEvent->Fill(ENTRIES);
    if (!check_CaloMBD())
    {
      continue;
    }
    m_hEvent->Fill(CALOCENT);

    const double cent = m_event_data.centrality;
    const int cls = cent_class(cent);
    if (!(cent <= m_cent_high) || cls < 0)
    {
      continue;
    }
    m_hEvent->Fill(CENT);
    if (m_event_data.is_flow_failure)  // stays false for iternf (branch not read)
    {
      continue;
    }
    m_hEvent->Fill(NO_FLOW_FAIL);
    if (m_v2_hists)
    {
      const float v2 = m_event_data.calo_v2;
      m_h2CaloV2Cent->Fill(cent, v2);
      const size_t tc = tcent_class(static_cast<size_t>(cls));
      for (size_t ir = 0; ir < m_n_radii; ++ir)
      {
        m_h2CaloV2LeadPt[ir][tc]->Fill(lead_jet_pt(ir), v2);
      }
      if (m_calo_v2_max > 0 && !(std::abs(v2) < m_calo_v2_max))
      {
        continue;
      }
    }
    m_hEvent->Fill(CALO_V2);
    m_hCentrality->Fill(cent);

    for (size_t ir = 0; ir < m_n_radii; ++ir)
    {
      process_dijet(ir, cls);
    }
  }

  std::cout << "Finished... process_events" << std::endl;
}

void JetDijet::save_results() const
{
  std::filesystem::create_directories(m_output_dir);

  const std::string output_stem = std::filesystem::path(m_input_file).stem().string();
  const std::string output_filename = std::format("{}/Jet-Dijet_{}.root", m_output_dir, output_stem);

  auto output_file = std::make_unique<TFile>(output_filename.c_str(), "RECREATE");
  for (const auto &[name, hist] : m_hists_all)
  {
    hist->Write();
  }
  output_file->Close();

  std::cout << std::format("Events: {:.0f} entries, {:.0f} Good Calo-Cent, {:.0f} centrality 0-60%, {:.0f} no flow failure, {:.0f} selected (calo v2 cut, {} jets)\n",
                           m_hEvent->GetBinContent(ENTRIES + 1), m_hEvent->GetBinContent(CALOCENT + 1), m_hEvent->GetBinContent(CENT + 1),
                           m_hEvent->GetBinContent(NO_FLOW_FAIL + 1), m_hEvent->GetBinContent(CALO_V2 + 1), m_jet_type);
  std::cout << std::format("Results saved to: {}", output_filename) << std::endl;
}

// ====================================================================
// Main
// ====================================================================
int main(int argc, const char *const argv[])
{
  gROOT->SetBatch(true);
  TH1::AddDirectory(false);

  if (argc < 3 || argc > 12)
  {
    std::cout << "Usage: " << argv[0] << " input_file calo_mbd_file [events] [output_directory] [jet_pt_raw_min] [sigma_cut] [pt_sub_min_r02] [pt_sub_min_r03] [timing_corr_file] [jet_type=iter|iternf] [calo_v2_max=0.48]" << std::endl;
    return 1;
  }

  int ctr = 1;
  const std::string input_file = argv[ctr++];
  const std::string calo_mbd_file = argv[ctr++];
  const long long events = (argc >= ctr + 1) ? std::atoll(argv[ctr++]) : 0;
  const std::string output_dir = (argc >= ctr + 1) ? argv[ctr++] : ".";
  const double jet_pt_raw_min = (argc >= ctr + 1) ? std::stod(argv[ctr++]) : 7;
  const double sigma_cut = (argc >= ctr + 1) ? std::stod(argv[ctr++]) : 3.5;
  const double pt_sub_min_r02 = (argc >= ctr + 1) ? std::stod(argv[ctr++]) : 14.25;
  const double pt_sub_min_r03 = (argc >= ctr + 1) ? std::stod(argv[ctr++]) : 21.5;
  const std::string timing_corr_file = (argc >= ctr + 1) ? argv[ctr++] : "none";
  const std::string jet_type = (argc >= ctr + 1) ? argv[ctr++] : "iter";
  const double calo_v2_max = (argc >= ctr + 1) ? std::stod(argv[ctr++]) : 0.48;

  std::cout << std::format("{:#<20}\n", "");
  std::cout << std::format("Run Params\n");
  std::cout << std::format("Input: {}\n", input_file);
  std::cout << std::format("Calo-MBD File: {}\n", calo_mbd_file);
  std::cout << std::format("Events: {}\n", events);
  std::cout << std::format("Output Dir: {}\n", output_dir);
  std::cout << std::format("Jet Raw pT Min: {} [GeV]\n", jet_pt_raw_min);
  std::cout << std::format("Sigma Cut: {:.2f}\n", sigma_cut);
  std::cout << std::format("Dijet pT_sub Min: R = 0.2: {} GeV, R = 0.3: {} GeV (raw; delta phi > 7pi/8)\n", pt_sub_min_r02, pt_sub_min_r03);
  std::cout << std::format("Timing Correction File: {}\n", timing_corr_file);
  std::cout << std::format("Jet Type: {}\n", jet_type);
  std::cout << std::format("Calo v2 Max (iter): {} ({})\n", calo_v2_max, calo_v2_max > 0 ? "|calo_v2_iter| < max" : "no cut");
  std::cout << std::format("{:#<20}\n", "");

  try
  {
    JetDijet analysis(input_file, calo_mbd_file, events, output_dir);
    analysis.set_jet_pt_raw_min(jet_pt_raw_min);
    analysis.set_sigma_cut(sigma_cut);
    analysis.set_pt_sub_min(pt_sub_min_r02, pt_sub_min_r03);
    analysis.set_timing_corr_file(timing_corr_file);
    analysis.set_jet_type(jet_type);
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
