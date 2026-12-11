// sPHENIX includes
#include <CDBUtils.C>

// c++ includes
#include <format>
#include <iostream>
#include <map>
#include <string>

void checkCDB(unsigned int runnumber, const std::string& dbtag = "newcdbtag")
{
  setGlobalTag(dbtag);

  std::map<std::string, std::string> cdb{
      {"Centrality", "Centrality"},
      {"Centrality Default", "Centrality_default"},
      {"Centrality Scale", "CentralityScale"},
      {"Centrality Scale Default", "CentralityScale_default"},
      {"Centrality Vertex Scale", "CentralityVertexScale"},
      {"Centrality Vertex Scale Default", "CentralityVertexScale_default"},
      {"MBD QFIT", "MBD_QFIT"},
      {"MBD QFIT Default", "MBD_QFIT_default"},
      {"EMCal Calib Default", "CEMC_calib_ADC_to_ETower_default"},
      {"EMCal Calib", "CEMC_calib_ADC_to_ETower"},
      {"EMCal Bad Tower Map", "CEMC_BadTowerMap"},
      {"HCALIN Bad Tower Map", "HCALIN_BadTowerMap"},
      {"HCALIN Bad Tower Map Default", "HCALIN_BadTowerMap_default"},
      {"HCALOUT Bad Tower Map", "HCALOUT_BadTowerMap"},
      {"HCALOUT Bad Tower Map Default", "HCALOUT_BadTowerMap_default"},
      {"EMCal Frac Bad Chi2", "CEMC_hotTowers_fracBadChi2"},
      {"EMCal Frac Bad Chi2 Default", "CEMC_hotTowers_fracBadChi2_default"},
      {"EMCal Mean Time", "CEMC_meanTime"},
      {"HCALIN Calib", "HCALIN_calib_ADC_to_ETower"},
      {"HCALIN Frac Bad Chi2", "HCALIN_hotTowers_fracBadChi2"},
      {"HCALIN Frac Bad Chi2 Default", "HCALIN_hotTowers_fracBadChi2_default"},
      {"HCALIN Mean Time", "HCALIN_meanTime"},
      {"HCALOUT Calib", "HCALOUT_calib_ADC_to_ETower"},
      {"HCALOUT Frac Bad Chi2", "HCALOUT_hotTowers_fracBadChi2"},
      {"HCALOUT Frac Bad Chi2 Default", "HCALOUT_hotTowers_fracBadChi2_default"},
      {"HCALOUT Mean Time", "HCALOUT_meanTime"},
      {"EMCal ZS Cross Calib", "CEMC_ZSCrossCalib"},
      {"HCALIN ZS Cross Calib", "HCALIN_ZSCrossCalib"},
      {"HCALOUT ZS Cross Calib", "HCALOUT_ZSCrossCalib"},
      {"CEMC ZS Cross Calib T0", "CEMC_ZSCrossCalibT0"},
      {"HCALIN ZS Cross Calib T0", "HCALIN_ZSCrossCalibT0"},
      {"HCALOUT ZS Cross Calib T0", "HCALOUT_ZSCrossCalibT0"},
      {"sEPD Template", "SEPD_TEMPLATE"},
      {"sEPD Calib", "SEPD_NMIP_CALIB"},
      {"sEPD Bad Tower Map", "SEPD_BadTowerMap"},
      {"sEPD Event Plane", "SEPD_EventPlaneCalib"},
      {"JES Calib Default", "JES_Calib_Default"},
      {"ZDC Calib", "data_driven_zdc_calib"},
      {"ZDC Satellite Corr", "ZDC_SatelliteCorr"},
      {"ZDC SMD Tau", "ZDC_SMD_TAU"},
      };

  for (const auto& [description, name] : cdb)
  {
    std::string path = getCalibration(name, runnumber);
    std::cout << std::format("{}: {}, {}\n", description, name, path);
  }
}

#ifndef __CINT__
int main(int argc, const char* const argv[])
{
  const std::vector<std::string> args(argv, argv + argc);

  if (args.size() < 2 || args.size() > 3)
  {
    std::cerr << "usage: " << args[0] << " <runnumber> [dbtag]" << std::endl;
    std::cerr << "  runnumber: Run" << std::endl;
    std::cerr << "  dbtag: (optional) database tag (default: newcdbtag)" << std::endl;
    return 1;  // Indicate error
  }

  unsigned int runnumber = static_cast<unsigned int>(std::stoul(args[1]));
  std::string dbtag = "newcdbtag";

  if (args.size() >= 3)
  {
    dbtag = args[2];
  }

  checkCDB(runnumber, dbtag);

  std::cout << "======================================" << std::endl;
  std::cout << "done" << std::endl;
  return 0;
}
#endif
