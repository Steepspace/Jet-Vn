// Check of a Fun4All_BkgSub overlay tree made with do_flow = 3 (tasks/jet-jes-overlay-flow.md):
// the iter / iteremb / iternf jets and the two sEPD event planes (psi2_NS, psi2_NS_emb; in newer trees aliased
// from the North+South Q vectors qx_NS(_emb), qy_NS(_emb)).
// Prints the new branches, the event-plane status, Psi_2(emb) - Psi_2(data), the sEPD charge added
// by the MC and the jet counts per UE method.
//
// The test tree was made with (2026-12-02, OutDir0 of Jet10, 200 events):
//   D=/direct/sphenix+tg+tg01/commissioning/CaloCalibWG/bseidlitz/embed_reboot/Jet10/OutDir0
//   R=/direct/sphenix+tg+tg01/jets/anarde/run3auau
//   C=/sphenix/user/anarde/sEPD-Calib/run3auau/11-25-26-combined/CDB/72955/SEPD_EventPlaneCalib-pro001_pcdb001_v001-72955.root
//   M=macros/fun4all/Fun4All_BkgSub.C
//   root -b -l -q "$M(\"$D/DST_CALOFITTING-00072955-00000.root\", \
//     \"$R/ZDC/72955/DST_ZDC_CALIB_run3auau_pro001_pcdb001_v001-00072955-00000.root\", \
//     \"$R/sEPD/72955/DST_SEPD_CALIB_run3auau_pro001_pcdb001_v001-00072955-00000.root\", \
//     \"$C\", \"test.root\", \"tree.root\", 3, 200, 0, 0, \"newcdbtag\", \
//     \"files/calib/rho_eta_calib_cdb_signed.root\", \"\", 0, 0, \"\", \
//     \"$D/DST_CALO_Jet10-00000021-data-00072955-00000.root\", \
//     \"$D/DST_TRUTH_JET_Jet10-00000021-data-00072955-00000.root\", 10, 5, \
//     \"$D/DST_GLOBAL_Jet10-00000021-data-00072955-00000.root\")"
// Usage:
//   root -b -l -q 'check_flow_overlay_tree.C("tree.root")'
//
// Result (116 events after EventQA):
//   ep_status == 0: data 116, emb 116
//   dPsi2 (emb - data): mean 0.0004, rms 0.044 rad
//   sEPD charge rel increase (MC): mean 0.0166, never negative
//   R = 0.2 jets (pt_calib > 0): iter 81, iteremb 82, iternf 84

#include <TFile.h>
#include <TH1.h>
#include <TKey.h>
#include <TROOT.h>
#include <TString.h>
#include <TTree.h>

#include <format>
#include <iostream>
#include <string>

void check_flow_overlay_tree(const std::string &tree_file = "tree.root")
{
  TFile f(tree_file.c_str());
  TTree *t = nullptr;
  for (auto *k : *f.GetListOfKeys())
  {
    TObject *o = static_cast<TKey *>(k)->ReadObj();
    if (o->InheritsFrom("TTree"))
    {
      t = static_cast<TTree *>(o);
      break;
    }
  }
  if (!t)
  {
    std::cout << "Error: no tree in " << tree_file << std::endl;
    return;
  }
  std::cout << "tree " << t->GetName() << " entries " << t->GetEntries() << std::endl;

  // newer trees store the flattened North+South Q vector (n = 2 at index 0) instead of Psi_2
  for (const char *suffix : {"", "_emb"})
  {
    const std::string psi = std::format("psi2_NS{}", suffix);
    if (!t->GetBranch(psi.c_str()) && t->GetBranch(std::format("qx_NS{}", suffix).c_str()))
    {
      t->SetAlias(psi.c_str(), std::format("atan2(qy_NS{0}[0],qx_NS{0}[0])/2", suffix).c_str());
      std::cout << psi << ": alias from qx_NS" << suffix << ", qy_NS" << suffix << std::endl;
    }
  }

  std::cout << "event-plane / sEPD / UE branches:";
  for (auto *b : *t->GetListOfBranches())
  {
    TString n = b->GetName();
    if (n.Contains("psi2") || n.Contains("_NS") || n.Contains("ep_status") || n.Contains("sepd_charge") || n.BeginsWith("seeds") ||
        n.BeginsWith("calo_v2") || n.BeginsWith("is_flow_failure") || n.BeginsWith("pt_calib_"))
    {
      std::cout << " " << n;
    }
  }
  std::cout << std::endl;

  t->Scan("psi2_NS:psi2_NS_emb:ep_status:ep_status_emb:sepd_charge_south+sepd_charge_north:"
          "sepd_charge_south_emb+sepd_charge_north_emb-sepd_charge_south-sepd_charge_north:calo_v2_iter:calo_v2_iteremb",
          "", "", 12);

  std::cout << "ep_status == 0: data " << t->GetEntries("ep_status==0") << ", emb " << t->GetEntries("ep_status_emb==0") << std::endl;

  t->Draw("psi2_NS_emb-psi2_NS>>h_dpsi(200,-0.2,0.2)", "ep_status==0&&ep_status_emb==0", "goff");
  auto *h_dpsi = static_cast<TH1 *>(gDirectory->Get("h_dpsi"));
  std::cout << std::format("dPsi2 (emb - data): mean {:.4f} rms {:.4f} n {} under/over {}/{}",
                           h_dpsi->GetMean(), h_dpsi->GetRMS(), h_dpsi->GetEntries(), h_dpsi->GetBinContent(0), h_dpsi->GetBinContent(201))
            << std::endl;

  t->Draw("(sepd_charge_south_emb+sepd_charge_north_emb)/(sepd_charge_south+sepd_charge_north)-1>>h_q(200,-0.01,0.1)", "", "goff");
  auto *h_q = static_cast<TH1 *>(gDirectory->Get("h_q"));
  std::cout << std::format("sEPD charge rel increase (MC): mean {:.4f} rms {:.4f} negative {}",
                           h_q->GetMean(), h_q->GetRMS(), h_q->GetBinContent(0))
            << std::endl;

  for (const char *m : {"iter", "iteremb", "iternf"})
  {
    for (const char *r : {"r02", "r03"})
    {
      const std::string hn = std::format("h_n_{}_{}", m, r);
      t->Draw(std::format("Sum$(pt_calib_{}_{}>0)>>{}", m, r, hn).c_str(), "", "goff");
      auto *h = static_cast<TH1 *>(gDirectory->Get(hn.c_str()));
      std::cout << std::format("{} {}: jets {:.0f} ({:.3f} / event)", m, r, h->GetMean() * h->GetEntries(), h->GetMean()) << std::endl;
    }
  }
}
