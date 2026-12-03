// Data-side sEPD check of the data+MC overlay, step 1 of 2 (tasks/jet-jes-overlay-flow.md).
//
// Runs our data sEPD chain on the data events of one overlay OutDir: the production TOWERS_SEPD
// (DST_SEPD_CALIB) -> EpdReco (newcdbtag, run 72955), synced to Blair's DST_CALOFITTING, exactly as
// Fun4All_BkgSub.C does in overlay mode. Writes EventHeader + TOWERINFO_CALIB_SEPD, which
// compare_sepd_nodes.C compares with the sEPD nodes of Blair's DST_GLOBAL.
//
// Usage (2026-12-02, OutDir0 of Jet10, segment 0):
//   D=/direct/sphenix+tg+tg01/commissioning/CaloCalibWG/bseidlitz/embed_reboot/Jet10/OutDir0
//   S=/direct/sphenix+tg+tg01/jets/anarde/run3auau/sEPD/72955/DST_SEPD_CALIB_run3auau_pro001_pcdb001_v001-00072955-00000.root
//   root -b -l -q "make_data_sepd.C(\"$D/DST_CALOFITTING-00072955-00000.root\", \"$S\", \"ours_outdir0.root\")"
// The production sEPD DST holds only TOWERS_SEPD; TOWERINFO_CALIB_SEPD is made by EpdReco
// (SEPD_NMIP_CALIB from CDB, under DST/SEPD).

#include <epd/EpdReco.h>
#include <ffamodules/CDBInterface.h>
#include <ffamodules/FlagHandler.h>
#include <fun4all/Fun4AllDstInputManager.h>
#include <fun4all/Fun4AllDstOutputManager.h>
#include <fun4all/Fun4AllServer.h>
#include <phool/recoConsts.h>

#include <TSystem.h>

#include <string>

R__LOAD_LIBRARY(libfun4all.so)
R__LOAD_LIBRARY(libffamodules.so)
R__LOAD_LIBRARY(libepd.so)

void make_data_sepd(const std::string &calofit, const std::string &sepd, const std::string &out,
                    int nevents = 0, int runnumber = 72955, const std::string &dbtag = "newcdbtag")
{
  Fun4AllServer *se = Fun4AllServer::instance();
  recoConsts *rc = recoConsts::instance();
  rc->set_StringFlag("CDB_GLOBALTAG", dbtag);
  rc->set_uint64Flag("TIMESTAMP", runnumber);
  se->registerSubsystem(new FlagHandler());
  se->registerSubsystem(new EpdReco());

  // Blair's data-only DST_CALOFITTING leads the sync (its events = the overlay events)
  Fun4AllDstInputManager *in_calofit = new Fun4AllDstInputManager("calofitting");
  in_calofit->BranchSelect("*", 0);
  in_calofit->BranchSelect("DST#Sync", 1);
  in_calofit->BranchSelect("DST#EventHeader", 1);
  in_calofit->AddFile(calofit);
  se->registerInputManager(in_calofit);

  Fun4AllDstInputManager *in_sepd = new Fun4AllDstInputManager("sepd");
  in_sepd->AddFile(sepd);
  se->registerInputManager(in_sepd);

  Fun4AllDstOutputManager *o = new Fun4AllDstOutputManager("OUT", out);
  o->AddNode("EventHeader");
  o->AddNode("TOWERINFO_CALIB_SEPD");
  se->registerOutputManager(o);

  se->run(nevents);
  se->End();
  CDBInterface::instance()->Print();
  delete se;
  gSystem->Exit(0);
}
