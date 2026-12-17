// sEPD Psi_2 event-plane resolution vs centrality for run 68144.
//
// Reads hEP_res_2 (TProfile of <cos 2(Psi_S - Psi_N)> vs centrality) from the QVecCalib outputs
// with the N_mip <= 50 and N_mip <= 10 truncations, converts it to the resolution
// sqrt(2 <cos 2(Psi_S - Psi_N)>) in 10% centrality bins, and combines them:
// N_mip <= 50 for 0-30%, N_mip <= 10 for 30-60%.
//
// Output: <output_dir>/sEPD-Event-Plane-Resolution-68144.png
//
// Usage: root -b -l -q 'macros/sEPD-Performance/sEPD_EP_Resolution.C("output_dir")'   (default output_dir: ".")

#include <sPhenixStyle.C>

#include <TCanvas.h>
#include <TFile.h>
#include <TH1.h>
#include <TLatex.h>
#include <TLegend.h>
#include <TProfile.h>
#include <TROOT.h>

#include <cmath>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace sEPD_EP_Res
{
  // QVecCalib outputs for run 68144 with 0.5 <= N_mip <= 50 and 0.5 <= N_mip <= 10
  const std::string file_nmip_50 = "/gpfs02/sphenix/user/anarde/sEPD-Calib/2026-06-01-run3auau-test/stage-QVecCalib-50.0-0.5/ApplyFlattening/output/hist/QVecCalib-68144.root";
  const std::string file_nmip_10 = "/gpfs02/sphenix/user/anarde/sEPD-Calib/2026-06-01-run3auau-test/stage-QVecCalib-10.0-0.5/ApplyFlattening/output/hist/QVecCalib-68144.root";

  // Resolution sqrt(2 <cos 2(Psi_S - Psi_N)>) from hEP_res_2 in one QVecCalib output,
  // with the profile rebinned to 10% centrality bins. Returns nullptr on failure.
  std::unique_ptr<TH1> read_resolution(const std::string& file_name, const std::string& tag)
  {
    TH1::AddDirectory(kFALSE);

    auto file = std::unique_ptr<TFile>(TFile::Open(file_name.c_str()));
    if (!file || file->IsZombie())
    {
      std::cout << std::format("Error: could not open file '{}'\n", file_name);
      return nullptr;
    }

    auto* hProf = file->Get<TProfile>("hEP_res_2");
    if (!hProf)
    {
      std::cout << std::format("Error: hEP_res_2 not found in '{}'\n", file_name);
      return nullptr;
    }

    hProf->Rebin(10);

    auto hist = std::unique_ptr<TH1>(hProf->ProjectionX(std::format("hEP_res_sqrt_2{}", tag).c_str()));

    for (int bin = 1; bin <= hist->GetNbinsX(); ++bin)
    {
      double val = hist->GetBinContent(bin);
      double error = hist->GetBinError(bin);

      if (val <= 0)
      {
        continue;
      }

      double val_new = std::sqrt(2 * val);
      double error_new = error / val_new;

      hist->SetBinContent(bin, val_new);
      hist->SetBinError(bin, error_new);
    }

    return hist;
  }

  std::unique_ptr<TLatex> draw_text(double x, double y, const std::string& text, float size)
  {
    auto tex = std::make_unique<TLatex>(x, y, text.c_str());
    tex->SetNDC();
    tex->SetTextAlign(12);
    tex->SetTextSize(size);
    tex->Draw();

    return tex;
  }
}  // namespace sEPD_EP_Res

void sEPD_EP_Resolution(const std::string& output_dir = ".")
{
  using namespace sEPD_EP_Res;

  gROOT->SetBatch(true);

  auto hEP_res_50 = read_resolution(file_nmip_50, "_50");
  auto hEP_res_10 = read_resolution(file_nmip_10, "_10");

  if (!hEP_res_50 || !hEP_res_10)
  {
    return;
  }

  SetsPhenixStyle();

  auto c1 = std::make_unique<TCanvas>("c1");
  c1->SetTickx();
  c1->SetTicky();
  c1->SetCanvasSize(1200, 1000);
  c1->SetLeftMargin(0.11F);
  c1->SetRightMargin(0.03F);
  c1->SetTopMargin(0.06F);
  c1->SetBottomMargin(0.1F);

  // Combined resolution on 0-60% in 10% bins: N_mip <= 50 for 0-30%, N_mip <= 10 for 30-60%
  int bins_cent{6};
  double cent_low{0};
  double cent_high{60};

  std::string title = "; Centrality [%]; sEPD #Psi_{2} Resolution";
  auto hSP_evt_res_combined = std::make_unique<TH1F>("hSP_evt_res_combined", title.c_str(), bins_cent, cent_low, cent_high);

  for (int bin = 1; bin <= hSP_evt_res_combined->GetNbinsX(); ++bin)
  {
    const auto& hSrc = (bin <= 3) ? hEP_res_50 : hEP_res_10;

    hSP_evt_res_combined->SetBinContent(bin, hSrc->GetBinContent(bin));
    hSP_evt_res_combined->SetBinError(bin, hSrc->GetBinError(bin));

    std::cout << std::format("Centrality {:2.0f}-{:2.0f}%: resolution = {:.4f} +/- {:.4f}\n",
                             hSP_evt_res_combined->GetXaxis()->GetBinLowEdge(bin),
                             hSP_evt_res_combined->GetXaxis()->GetBinUpEdge(bin),
                             hSP_evt_res_combined->GetBinContent(bin),
                             hSP_evt_res_combined->GetBinError(bin));
  }

  hSP_evt_res_combined->SetMarkerColor(kBlue);
  hSP_evt_res_combined->SetMarkerStyle(kFullDotLarge);
  hSP_evt_res_combined->SetMarkerSize(3);
  hSP_evt_res_combined->SetLineColor(kBlue);
  hSP_evt_res_combined->SetLineWidth(3);
  hSP_evt_res_combined->SetLineStyle(kDashed);
  hSP_evt_res_combined->GetYaxis()->SetRangeUser(0, 0.6);
  hSP_evt_res_combined->GetYaxis()->SetTitleOffset(1.F);
  hSP_evt_res_combined->GetXaxis()->SetTitleOffset(0.92F);

  hSP_evt_res_combined->Draw("p e X0");

  double xshift = 0.01;
  double yshift = -0.61;

  auto leg = std::make_unique<TLegend>(0.2 + xshift, 0.8 + yshift, 0.54 + xshift, 0.95 + yshift);
  leg->SetFillStyle(0);
  leg->SetTextSize(0.05F);
  leg->AddEntry(hSP_evt_res_combined.get(), "sEPD: Run 68144", "p");
  leg->Draw("same");

  std::vector<std::unique_ptr<TLatex>> labels;
  labels.push_back(draw_text(0.13, 0.97, "Au+Au #sqrt{s_{NN}} = 200 GeV", 0.05F));
  labels.push_back(draw_text(0.62, 0.97, "Run 25", 0.05F));
  labels.push_back(draw_text(0.8, 0.97, "6/12/2026", 0.05F));

  yshift = -0.33;

  labels.push_back(draw_text(0.3, 0.85 + yshift, "#bf{#it{sPHENIX}} Performance", 0.05F));
  labels.push_back(draw_text(0.3, 0.75 + yshift, "0-30%: 0.5#kern[0.7]{#leq}#kern[0.2]{N_{mip}}#kern[0.6]{#leq}#kern[0.3]{50}", 0.05F));
  labels.push_back(draw_text(0.3, 0.67 + yshift, "30-60%: 0.5#kern[0.7]{#leq}#kern[0.2]{N_{mip}}#kern[0.6]{#leq}#kern[0.2]{10}", 0.05F));

  std::filesystem::create_directories(output_dir);
  c1->Print(std::format("{}/sEPD-Event-Plane-Resolution-68144.png", output_dir).c_str());
}
