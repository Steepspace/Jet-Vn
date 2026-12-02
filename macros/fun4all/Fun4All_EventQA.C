// c++ includes --
#include <string>
#include <iostream>
#include <format>
#include <vector>
#include <fstream>
#include <filesystem>

// root includes --
#include <TSystem.h>
#include <TROOT.h>
#include <TF1.h>

#include <epd/EpdReco.h>

#include <ffamodules/CDBInterface.h>
#include <ffamodules/FlagHandler.h>

#include <fun4all/Fun4AllDstInputManager.h>
#include <fun4all/Fun4AllInputManager.h>
#include <fun4all/Fun4AllServer.h>
#include <fun4all/Fun4AllBase.h>
#include <fun4all/Fun4AllUtils.h>
#include <phool/recoConsts.h>

#include <mbd/MbdReco.h>
#include <mbd/MbdEvent.h>
#include <zdcinfo/ZdcReco.h>
#include <globalvertex/GlobalVertexReco.h>
#include <centrality/CentralityReco.h>
#include <calotrigger/MinimumBiasClassifier.h>
#include <calotrigger/TriggerRunInfoReco.h>

#include <jetbackground/RetowerCEMC.h>

#include <sepdvalidation/EventSkip.h>
#include <sepdvalidation/EventQA.h>
#include <sepdvalidation/GlobalQA.h>
#include <sepdvalidation/CaloQA.h>

#include "Calo_Calib.C"
#include "EventPlane_Reco.C"
#include "Provenance.C"

R__LOAD_LIBRARY(libg4detectors_io.so)
R__LOAD_LIBRARY(libjetbackground.so)
R__LOAD_LIBRARY(libsEPDValidation.so)

void Fun4All_EventQA(const std::string &flist_dst_calofit = "DST_CALOFITTING_run3auau_pro001_pcdb001_v001-00068144-00000.root",
                     const std::string &flist_dst_zdc = "/direct/sphenix+tg+tg01/jets/anarde/run3auau/ZDC/68144/DST_ZDC_CALIB_run3auau_pro001_pcdb001_v001-00068144-00000.root",
                     const std::string &flist_dst_sepd = "/direct/sphenix+tg+tg01/jets/anarde/run3auau/sEPD/68144/DST_SEPD_CALIB_run3auau_pro001_pcdb001_v001-00068144-00000.root",
                     const std::string &input_QVecCalib = "/sphenix/user/anarde/sEPD-Calib/run3auau/11-25-26-combined/CDB/68144/SEPD_EventPlaneCalib-pro001_pcdb001_v001-68144.root",
                     const std::string& output = "test.root",
                     int nEvents = 100,
                     const std::string& dbtag = "newcdbtag",
                     int nSkip = 0,
                     int event_id = 0,
                     const std::string& event_list = "",
                     const std::string& cent_calib_dir = "default")
{

  // Extract runnumber and segment from first file within list
  int runnumber = 0;
  int segment = 0;
  bool isFileList = true;
  // single file
  if (flist_dst_calofit.ends_with(".root"))
  {
    std::pair<int, int> runseg = Fun4AllUtils::GetRunSegment(flist_dst_calofit);
    runnumber = runseg.first;
    segment = runseg.second;
    isFileList = false;
  }
  // list of files
  else
  {
    std::ifstream infile_stream(flist_dst_calofit);
    if (!infile_stream) {
      std::cout << "Error: Could not open file list " << flist_dst_calofit << std::endl;
      return;
    }
    std::string filepath;
    getline(infile_stream, filepath);
    std::pair<int, int> runseg = Fun4AllUtils::GetRunSegment(filepath);
    runnumber = runseg.first;
    segment = runseg.second;
    infile_stream.close();
  }

  // the Q vector calibration must match the run ("default": CDB)
  if (!CheckEventPlaneCalibRun(input_QVecCalib, runnumber))
  {
    return;
  }

  // centrality calibration ("default": CDB), else a directory with the per-run payloads
  // <dir>/divs/cdb_centrality_<run>.root, <dir>/scales/cdb_centrality_scale_<run>.root,
  // <dir>/vertexscales/cdb_centrality_vertex_scale_<run>.root
  bool use_cent_calib = (cent_calib_dir != "default");
  std::string cent_divs = std::format("{}/divs/cdb_centrality_{}.root", cent_calib_dir, runnumber);
  std::string cent_scale = std::format("{}/scales/cdb_centrality_scale_{}.root", cent_calib_dir, runnumber);
  std::string cent_vtx = std::format("{}/vertexscales/cdb_centrality_vertex_scale_{}.root", cent_calib_dir, runnumber);
  if (use_cent_calib)
  {
    for (const std::string& path : {cent_divs, cent_scale, cent_vtx})
    {
      if (!std::filesystem::exists(path))
      {
        std::cout << "Error: centrality calib " << path << " not found" << std::endl;
        return;
      }
    }
  }

  std::cout << "########################" << std::endl;
  std::cout << "Run Parameters" << std::endl;
  std::cout << "input calofit: " << flist_dst_calofit << std::endl;
  std::cout << "input zdc: " << flist_dst_zdc << std::endl;
  std::cout << "input sepd: " << flist_dst_sepd << std::endl;
  std::cout << "Run: " << runnumber << std::endl;
  std::cout << "QVec Calib: " << input_QVecCalib << std::endl;
  std::cout << "Centrality Calib: " << cent_calib_dir << std::endl;
  if (use_cent_calib)
  {
    std::cout << "  divs: " << cent_divs << std::endl;
    std::cout << "  scale: " << cent_scale << std::endl;
    std::cout << "  vtx scale: " << cent_vtx << std::endl;
  }
  std::cout << "output: " << output << std::endl;
  std::cout << "nEvents: " << nEvents << std::endl;
  std::cout << "dbtag: " << dbtag << std::endl;
  std::cout << "nSkip: " << nSkip << std::endl;
  std::cout << "event_id: " << event_id << std::endl;
  std::cout << "event_list: " << event_list << std::endl;
  std::cout << "########################" << std::endl;

  Fun4AllServer *se = Fun4AllServer::instance();
  se->Verbosity(Fun4AllBase::VERBOSITY_SOME);
  se->VerbosityDownscale(5000);

  recoConsts *rc = recoConsts::instance();

  // conditions DB flags and timestamp
  rc->set_StringFlag("CDB_GLOBALTAG", dbtag);
  rc->set_uint64Flag("TIMESTAMP", runnumber);
  CDBInterface::instance()->Verbosity(Fun4AllBase::VERBOSITY_SOME);

  FlagHandler* flag = new FlagHandler();
  se->registerSubsystem(flag);

  // Event Skip
  EventSkip* evtSkip = new EventSkip();
  evtSkip->set_skip(nSkip);
  if (!event_list.empty())
  {
    evtSkip->set_event_ids(event_list);
  }
  else if (event_id != 0)
  {
    evtSkip->set_event_id(event_id);
  }
  evtSkip->Verbosity(Fun4AllBase::VERBOSITY_QUIET);
  se->registerSubsystem(evtSkip);

  // Calibrate Towers
  Process_Calo_Calib();

  RetowerCEMC *rcemc = new RetowerCEMC();
  rcemc->Verbosity(Fun4AllBase::VERBOSITY_QUIET);
  rcemc->set_towerinfo(true);
  rcemc->set_frac_cut(1);  // fraction of retower that must be masked to mask the full retower. 1=do not apply extra masking
  rcemc->set_do_rescale(false); // scale the retowered towers up to account for dead area?
  rcemc->set_towerNodePrefix("TOWERINFO_CALIB");
  se->registerSubsystem(rcemc);

  // MBD Reconstruction
  MbdReco* mbdreco = new MbdReco();
  se->registerSubsystem(mbdreco);

  // sEPD Reconstruction--Calib Info
  EpdReco* epdreco = new EpdReco();
  se->registerSubsystem(epdreco);

  // Official vertex storage
  GlobalVertexReco* gvertex = new GlobalVertexReco();
  gvertex->Verbosity(Fun4AllBase::VERBOSITY_QUIET);
  // MBD only: the default (UNDEFINED) also adds a z = 0 placeholder vertex every event
  gvertex->setVertexType(GlobalVertex::VTXTYPE::MBD);
  se->registerSubsystem(gvertex);

  // Trigger Info Reco
  TriggerRunInfoReco* trig = new TriggerRunInfoReco();
  trig->Verbosity(1);
  se->registerSubsystem(trig);

  // Minimum Bias Classifier
  MinimumBiasClassifier* mb = new MinimumBiasClassifier();
  if (use_cent_calib)
  {
    mb->setOverwriteScale(cent_scale);
    mb->setOverwriteVtx(cent_vtx);
  }
  se->registerSubsystem(mb);

  // Centrality Reco
  CentralityReco* cent = new CentralityReco();
  if (use_cent_calib)
  {
    cent->setOverwriteDivs(cent_divs);
    cent->setOverwriteScale(cent_scale);
    cent->setOverwriteVtx(cent_vtx);
  }
  se->registerSubsystem(cent);

  // Event QA
  EventQA* event_qa = new EventQA();
  event_qa->Verbosity(Fun4AllBase::VERBOSITY_QUIET);
  event_qa->set_do_tree(false);
  event_qa->set_strict_node_check(true);
  event_qa->set_cent_max(100);
  event_qa->set_zvtx_max(10);
  se->registerSubsystem(event_qa);

  // sEPD Event Plane, on the events EventQA keeps
  Process_EventPlane_Reco(input_QVecCalib);

  // Global QA
  GlobalQA* global_qa = new GlobalQA();
  global_qa->set_do_tree(false);
  global_qa->set_do_ep(true);
  global_qa->set_do_sepd(true);
  global_qa->set_do_mbd(true);
  global_qa->Verbosity(Fun4AllBase::VERBOSITY_QUIET);
  se->registerSubsystem(global_qa);

  // Calo QA
  CaloQA* calo_qa = new CaloQA();
  calo_qa->set_do_tree(false);
  calo_qa->set_do_sepd(true);
  calo_qa->set_do_mbd(true);
  calo_qa->Verbosity(Fun4AllBase::VERBOSITY_QUIET);
  se->registerSubsystem(calo_qa);

  std::vector<std::pair<std::string, std::string>> input_files = {
      {"calofitting", flist_dst_calofit},
      {"zdc", flist_dst_zdc},
      {"sepd", flist_dst_sepd}};

  for (const auto& [name, filepath] : input_files)
  {
    Fun4AllInputManager* in = new Fun4AllDstInputManager(name);
    if (isFileList && !filepath.ends_with(".root"))
    {
      in->AddListFile(filepath);
    }
    else
    {
      in->AddFile(filepath);
    }
    se->registerInputManager(in);
  }

  se->run(nEvents);
  se->End();

  se->dumpHistos(output);

  // job provenance (CDB tag and payloads, input files), before delete se
  Provenance::Write({output});

  CDBInterface::instance()->Print();  // print used DB files
  se->PrintTimer();
  delete se;
  std::cout << "All done!" << std::endl;
  gSystem->Exit(0);
  std::quick_exit(0);
}

