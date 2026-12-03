// Data-side sEPD check of the data+MC overlay, step 2 of 2 (tasks/jet-jes-overlay-flow.md).
//
// Compares our data sEPD towers (make_data_sepd.C output) with the sEPD nodes of Blair's DST_GLOBAL,
// event by event, matched by the EventHeader sequence number:
//   - our TOWERINFO_CALIB_SEPD vs Blair's TOWERINFO_CALIB_SEPD_data: energy and status per channel;
//   - Blair's TOWERINFO_COMBINED_SEPD vs TOWERINFO_CALIB_SEPD_data + TOWERINFO_CALIB_EPD (MC only).
//
// Usage:
//   D=/direct/sphenix+tg+tg01/commissioning/CaloCalibWG/bseidlitz/embed_reboot/Jet10/OutDir0
//   root -b -l -q "compare_sepd_nodes.C(\"ours_outdir0.root\", \"$D/DST_GLOBAL_Jet10-00000021-data-00072955-00000.root\")"
//
// Result (2026-12-02, OutDir0 of Jet10, 500 events):
//   matched events 500, DST_GLOBAL events without ours 0
//   channels 372000, energy differs 299501 (events with any: 500), status differs 0, max |dE| 81.29
//   sum E ours 2.47516e+06, Blair data 2.38654e+06, MC 20157.2
//   COMBINED != data + MC: 0 channels
//   rel diff (E_blair > 0.5): mean 0.0114 rms 0.0304 entries 268051 under/over 5181/50284
// -> Blair's data sEPD is 3.7% below ours (same SEPD_NMIP_CALIB, different waveform fit), so the
//    overlay job adds the MC-only towers to our own data towers instead of using COMBINED.

#include <calobase/TowerInfo.h>
#include <calobase/TowerInfoContainer.h>
#include <ffaobjects/EventHeader.h>

#include <TFile.h>
#include <TH1D.h>
#include <TTree.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <string>

R__LOAD_LIBRARY(libcalo_io.so)
R__LOAD_LIBRARY(libffaobjects.so)

void compare_sepd_nodes(const std::string &ours, const std::string &global)
{
  TFile fo(ours.c_str());
  TTree *to = static_cast<TTree *>(fo.Get("T"));
  const char *ours_branch = "DST#SEPD#TOWERINFO_CALIB_SEPD";
  if (!to || !to->GetBranch(ours_branch))
  {
    std::cout << "Error: no T tree with " << ours_branch << " in " << ours << std::endl;
    return;
  }
  EventHeader *eh_o = nullptr;
  TowerInfoContainer *sepd_o = nullptr;
  to->SetBranchAddress("DST#EventHeader", &eh_o);
  to->SetBranchAddress(ours_branch, &sepd_o);

  std::map<int, Long64_t> seq_to_entry;
  for (Long64_t i = 0; i < to->GetEntries(); ++i)
  {
    to->GetEntry(i);
    seq_to_entry[eh_o->get_EvtSequence()] = i;
  }
  std::cout << "ours: " << to->GetEntries() << " events" << std::endl;

  TFile fg(global.c_str());
  TTree *tg = static_cast<TTree *>(fg.Get("T"));
  EventHeader *eh_g = nullptr;
  TowerInfoContainer *sepd_g = nullptr;
  TowerInfoContainer *epd_mc = nullptr;
  TowerInfoContainer *comb = nullptr;
  tg->SetBranchAddress("DST#EventHeader", &eh_g);
  tg->SetBranchAddress("DST#TOWERINFO_CALIB_SEPD_data", &sepd_g);
  tg->SetBranchAddress("DST#EPD#TOWERINFO_CALIB_EPD", &epd_mc);
  tg->SetBranchAddress("DST#EPD#TOWERINFO_COMBINED_SEPD", &comb);

  long n_matched = 0;
  long n_unmatched = 0;
  long n_ch = 0;
  long n_ch_diff = 0;
  long n_status_diff = 0;
  long n_comb_bad = 0;
  long n_ev_diff = 0;
  double max_abs = 0;
  double sum_o = 0;
  double sum_g = 0;
  double sum_mc = 0;
  TH1D h_rel("h_rel", "", 200, -0.1, 0.1);

  for (Long64_t i = 0; i < tg->GetEntries(); ++i)
  {
    tg->GetEntry(i);
    auto it = seq_to_entry.find(eh_g->get_EvtSequence());
    if (it == seq_to_entry.end())
    {
      ++n_unmatched;
      continue;
    }
    to->GetEntry(it->second);
    ++n_matched;
    if (sepd_o->size() != sepd_g->size())
    {
      std::cout << "size mismatch " << sepd_o->size() << " " << sepd_g->size() << std::endl;
      return;
    }

    bool ev_diff = false;
    for (unsigned int ch = 0; ch < sepd_g->size(); ++ch)
    {
      TowerInfo *a = sepd_o->get_tower_at_channel(ch);
      TowerInfo *b = sepd_g->get_tower_at_channel(ch);
      TowerInfo *m = epd_mc->get_tower_at_channel(ch);
      TowerInfo *c = comb->get_tower_at_channel(ch);
      const double ea = a->get_energy();
      const double eb = b->get_energy();
      const double ec = c->get_energy();
      ++n_ch;
      sum_o += ea;
      sum_g += eb;
      sum_mc += m->get_energy();

      const double d = std::abs(ea - eb);
      if (d > 1e-4 * std::max(1.0, std::abs(eb)))
      {
        ++n_ch_diff;
        ev_diff = true;
      }
      if (std::abs(eb) > 0.5)
      {
        h_rel.Fill((ea - eb) / eb);
      }
      max_abs = std::max(max_abs, d);
      if (a->get_status() != b->get_status())
      {
        ++n_status_diff;
      }
      if (std::abs(ec - (eb + m->get_energy())) > 1e-4 * std::max(1.0, std::abs(ec)))
      {
        ++n_comb_bad;
      }
    }
    if (ev_diff)
    {
      ++n_ev_diff;
    }
  }

  std::cout << "matched events " << n_matched << ", DST_GLOBAL events without ours " << n_unmatched << std::endl
            << "channels " << n_ch << ", energy differs " << n_ch_diff << " (events with any: " << n_ev_diff << ")"
            << ", status differs " << n_status_diff << ", max |dE| " << max_abs << std::endl
            << "sum E ours " << sum_o << ", Blair data " << sum_g << ", MC " << sum_mc << std::endl
            << "COMBINED != data + MC: " << n_comb_bad << " channels" << std::endl
            << "rel diff (E_blair > 0.5): mean " << h_rel.GetMean() << " rms " << h_rel.GetRMS()
            << " entries " << h_rel.GetEntries() << " under/over " << h_rel.GetBinContent(0) << "/" << h_rel.GetBinContent(201) << std::endl;
}
