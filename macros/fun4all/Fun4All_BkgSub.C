// c++ includes --
#include <string>
#include <iostream>
#include <vector>
#include <format>
#include <fstream>

// root includes --
#include <TSystem.h>
#include <TROOT.h>
#include <TF1.h>


#include <mbd/MbdReco.h>
#include <mbd/MbdEvent.h>
#include <epd/EpdReco.h>
#include <globalvertex/GlobalVertexReco.h>
#include <centrality/CentralityReco.h>
#include <calotrigger/MinimumBiasClassifier.h>
#include <caloembedding/CombineTowerInfo.h>

#include <ffamodules/CDBInterface.h>
#include <ffamodules/FlagHandler.h>

#include <fun4all/Fun4AllHistoManager.h>
#include <fun4all/Fun4AllDstInputManager.h>
#include <fun4all/Fun4AllDstOutputManager.h>
#include <fun4all/Fun4AllInputManager.h>
#include <fun4all/Fun4AllNoSyncDstInputManager.h>
#include <fun4all/Fun4AllServer.h>
#include <fun4all/Fun4AllBase.h>
#include <fun4all/Fun4AllUtils.h>

#include <phool/recoConsts.h>

#include <calotrigger/TriggerRunInfoReco.h>

#include <sepdvalidation/EventSkip.h>
#include <sepdvalidation/EventQA.h>
#include <sepdvalidation/GlobalQA.h>
#include <sepdvalidation/CaloQA.h>
#include <sepdvalidation/JetValidationv3.h>
#include <sepdvalidation/RandomConeValidation.h>
#include <sepdvalidation/TruthJetValidation.h>

#include <treefiller/TreeFiller.h>

#include "Calo_Calib.C"
#include "EventPlane_Reco.C"
#include "HIJetReco.C"
#include "Provenance.C"

R__LOAD_LIBRARY(libg4detectors_io.so)
R__LOAD_LIBRARY(libCaloEmbedding.so)
R__LOAD_LIBRARY(libsEPDValidation.so)
R__LOAD_LIBRARY(libTreeFiller.so)

void Fun4All_BkgSub(const std::string &flist_dst_calofit = "DST_CALOFITTING_run3auau_pro001_pcdb001_v001-00068144-00000.root",
                    const std::string &flist_dst_zdc = "/direct/sphenix+tg+tg01/jets/anarde/run3auau/ZDC/68144/DST_ZDC_CALIB_run3auau_pro001_pcdb001_v001-00068144-00000.root",
                    const std::string &flist_dst_sepd = "/direct/sphenix+tg+tg01/jets/anarde/run3auau/sEPD/68144/DST_SEPD_CALIB_run3auau_pro001_pcdb001_v001-00068144-00000.root",
                    const std::string &input_QVecCalib = "/sphenix/user/anarde/sEPD-Calib/run3auau/11-25-26-combined/CDB/68144/SEPD_EventPlaneCalib-pro001_pcdb001_v001-68144.root",
                    const std::string &output = "test.root",
                    const std::string &output_tree = "tree.root",
                    int do_flow = 3,
                    int nEvents = 100,
                    int nSkip = 0,
                    int event_id = 0,
                    const std::string &dbtag = "newcdbtag",
                    const std::string &eta_calib_direct_path = "/direct/sphenix+u/anarde/Documents/sPHENIX/Jet-Vn/files/calib/rho_eta_calib_cdb_signed.root",
                    const std::string &event_list = "",
                    bool do_rcone = false,
                    bool do_mult = false,
                    const std::string &output_dst = "",
                    const std::string &overlay_dst_calo = "",
                    const std::string &overlay_dst_truth_jet = "",
                    float jet_pt_min = 10.0F,
                    float truth_jet_pt_min = 5.0F,
                    const std::string &overlay_dst_global = "")
{
  // data+MC overlay: flist_dst_calofit is the data-only DST_CALOFITTING of the overlay sample
  // (event aligned with the overlay DSTs), flist_dst_zdc/sepd the data ZDC/sEPD DSTs of the same
  // segment. The calo towers are swapped for the embedded MC+data towers of DST_CALO, everything
  // else is reconstructed exactly as in data.
  // With do_flow == 3 the overlay also needs DST_GLOBAL (overlay_dst_global), for the MC-only sEPD
  // towers (TOWERINFO_CALIB_EPD): they are added to our data sEPD towers (TOWERINFO_CALIB_SEPD_EMB)
  // and give a second event plane (EventplaneinfoMap_Emb) and a second flow-modulated jet chain.
  bool is_overlay = !overlay_dst_calo.empty() && overlay_dst_calo != "none";
  bool is_single_dst = flist_dst_zdc.empty() || flist_dst_zdc == "none";
  bool has_overlay_global = !overlay_dst_global.empty() && overlay_dst_global != "none";
  // overlay with sEPD flow: Psi_2 from the data sEPD (iter) and from the data+MC sEPD (iteremb)
  bool do_emb = is_overlay && do_flow == 3;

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

  // ZDC and sEPD inputs must come from the same run as calofit
  // (the default paths are for run 68144)
  if (!is_single_dst)
  {
    const std::vector<std::pair<std::string, std::string>> run_inputs = {
        {"zdc", flist_dst_zdc},
        {"sepd", flist_dst_sepd}};

    for (const auto& [name, path] : run_inputs)
    {
      // same list-vs-single-file handling as the calofit input
      std::string filepath = path;
      if (isFileList)
      {
        std::ifstream list_stream(path);
        std::getline(list_stream, filepath);
      }

      int input_run = Fun4AllUtils::GetRunSegment(filepath).first;
      if (input_run != runnumber)
      {
        std::cout << "Error: " << name << " input run " << input_run
                  << " does not match calofit run " << runnumber << std::endl;
        return;
      }
    }
  }

  if (is_overlay)
  {
    if (isFileList)
    {
      std::cout << "Error: overlay mode takes single files, not lists: " << flist_dst_calofit << std::endl;
      return;
    }
    if (is_single_dst)
    {
      std::cout << "Error: overlay mode needs the data ZDC and sEPD DSTs of the segment" << std::endl;
      return;
    }
    // the prepared DST_CALOFITTING holds the events of one data segment
    for (const auto& path : {flist_dst_zdc, flist_dst_sepd})
    {
      int input_segment = Fun4AllUtils::GetRunSegment(path).second;
      if (input_segment != segment)
      {
        std::cout << "Error: " << path << " segment " << input_segment
                  << " does not match calofit segment " << segment << std::endl;
        return;
      }
    }
    if (overlay_dst_truth_jet.empty() || overlay_dst_truth_jet == "none")
    {
      std::cout << "Error: overlay mode needs the DST_TRUTH_JET input" << std::endl;
      return;
    }
    // do_flow == 0: no event plane (no EpdReco / EventPlaneReco, input_QVecCalib unused) and only the iterative
    // jets without flow modulation are stored, under "iter" (no "iternf" chain)
    // do_flow == 3: iter (Psi_2 from the data sEPD), iteremb (Psi_2 from the data+MC sEPD) and iternf
    if (do_flow != 0 && do_flow != 3)
    {
      std::cout << "Error: overlay mode supports do_flow 0 or 3, not " << do_flow << std::endl;
      return;
    }
    if (do_emb && !has_overlay_global)
    {
      std::cout << "Error: overlay mode with do_flow == 3 needs the DST_GLOBAL input (MC sEPD towers)" << std::endl;
      return;
    }

    std::vector<std::pair<std::string, std::string>> overlay_inputs = {
        {"calo", overlay_dst_calo},
        {"truth jet", overlay_dst_truth_jet}};
    if (do_emb)
    {
      overlay_inputs.emplace_back("global", overlay_dst_global);
    }

    for (const auto& [name, path] : overlay_inputs)
    {
      int input_run = Fun4AllUtils::GetRunSegment(path).first;
      if (input_run != runnumber)
      {
        std::cout << "Error: overlay " << name << " input run " << input_run
                  << " does not match calofit run " << runnumber << std::endl;
        return;
      }
    }

    // only the iterative jets are needed for the overlay (with and without flow modulation for do_flow != 0)
    do_mult = false;
  }

  // the Q vector calibration (sEPD event plane, do_flow == 3) must also match the run
  if (do_flow == 3 && !CheckEventPlaneCalibRun(input_QVecCalib, runnumber))
  {
    return;
  }

  std::cout << "########################" << std::endl;
  std::cout << "Run Parameters" << std::endl;
  if (is_overlay)
  {
    std::cout << "overlay mode" << std::endl;
    std::cout << "input calofit (data): " << flist_dst_calofit << std::endl;
    std::cout << "input zdc: " << flist_dst_zdc << std::endl;
    std::cout << "input sepd: " << flist_dst_sepd << std::endl;
    std::cout << "input calo (data+MC): " << overlay_dst_calo << std::endl;
    std::cout << "input truth jet: " << overlay_dst_truth_jet << std::endl;
    std::cout << "input global (MC sEPD): " << (do_emb ? overlay_dst_global : std::string("not read")) << std::endl;
  }
  else if (is_single_dst)
  {
    std::cout << "input single DST: " << flist_dst_calofit << std::endl;
  }
  else
  {
    std::cout << "input calofit: " << flist_dst_calofit << std::endl;
    std::cout << "input zdc: " << flist_dst_zdc << std::endl;
    std::cout << "input sepd: " << flist_dst_sepd << std::endl;
  }
  std::cout << "Run: " << runnumber << std::endl;
  std::cout << "QVec Calib: " << input_QVecCalib << std::endl;
  std::cout << "output: " << output << std::endl;
  std::cout << "output tree: " << output_tree << std::endl;
  std::cout << "output dst: " << output_dst << std::endl;
  std::cout << "do_flow: " << do_flow << std::endl;
  std::cout << "nEvents: " << nEvents << std::endl;
  std::cout << "nSkip: " << nSkip << std::endl;
  std::cout << "event_id: " << event_id << std::endl;
  std::cout << "event_list: " << event_list << std::endl;
  std::cout << "dbtag: " << dbtag << std::endl;
  std::cout << "eta_calib_direct_path: " << eta_calib_direct_path << std::endl;
  std::cout << "do_rcone: " << do_rcone << std::endl;
  std::cout << "do_mult: " << do_mult << std::endl;
  std::cout << "jet_pt_min: " << jet_pt_min << std::endl;
  if (is_overlay)
  {
    std::cout << "truth_jet_pt_min: " << truth_jet_pt_min << std::endl;
  }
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

  // Calibrate Towers (negative energy threshold: Calo_Calib defaults, on at -2 GeV)
  Process_Calo_Calib();

  // Truth Jets (overlay only), on the MC top node: checks that each MC event matches the data
  // event and counts the analyzed events for the luminosity. It runs after Process_Calo_Calib, so
  // the count excludes the events CaloStatusSkimmer drops (data events with missing calorimeter
  // packets, e.g. an EMCal sector lost from segment 28 of run 68145): those aborts depend only on
  // the data, so the luminosity is that of the events the rest of the chain can analyze. It runs
  // before the event selection (EventQA). Alignment stays safe: a mismatch on a skimmed event is
  // caught on the next event, at the cost of that next data event.
  if (is_overlay)
  {
    TruthJetValidation* truth_jet_validation = new TruthJetValidation();
    truth_jet_validation->set_jet_radii({0.2F, 0.3F});
    truth_jet_validation->set_jet_pt_min(truth_jet_pt_min);
    truth_jet_validation->set_data_topnode("TOP");
    // data events dropped by the overlay production are skipped by pushing back the MC inputs
    std::vector<std::string> mc_inputs = {"calo", "truthjet"};
    if (do_emb)
    {
      mc_inputs.emplace_back("global");
    }
    truth_jet_validation->set_mc_input_managers(mc_inputs);
    truth_jet_validation->Verbosity(Fun4AllBase::VERBOSITY_QUIET);
    se->registerSubsystem(truth_jet_validation, "TOPMC");
  }

  // MBD Reconstruction
  MbdReco* mbdreco = new MbdReco();
  se->registerSubsystem(mbdreco);

  // sEPD Reconstruction--Calib Info
  if (do_flow == 3)
  {
    EpdReco* epdreco = new EpdReco();
    se->registerSubsystem(epdreco);
  }

  // overlay: data+MC sEPD towers = our data towers + the MC-only towers of DST_GLOBAL (MIP units,
  // same channel map), channel by channel. Built here rather than read from DST_GLOBAL
  // (TOWERINFO_COMBINED_SEPD): the data part there comes from the overlay's own waveform fit, which
  // differs from the production sEPD by a few % (3.7% in total charge, OutDir0 of run 72955).
  if (do_emb)
  {
    CombineTowerInfo* comb_sepd = new CombineTowerInfo("CombineSEPD_Emb");
    comb_sepd->set_inputNodeA("TOWERINFO_CALIB_SEPD");
    comb_sepd->set_inputNodeB("TOWERINFO_CALIB_EPD");
    comb_sepd->set_outputNode("TOWERINFO_CALIB_SEPD_EMB");
    // composite node of TOWERINFO_CALIB_SEPD (EpdReco), where the output goes
    comb_sepd->set_detector("SEPD");
    se->registerSubsystem(comb_sepd);
  }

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
  se->registerSubsystem(mb);

  // Centrality Reco
  CentralityReco* cent = new CentralityReco();
  se->registerSubsystem(cent);

  bool do_detailed = !event_list.empty() || event_id != 0;

  // Event QA
  EventQA* event_qa = new EventQA();
  if (do_detailed)
  {
    event_qa->set_do_hist(false);
  }
  event_qa->set_cent_max(80);
  event_qa->Verbosity(Fun4AllBase::VERBOSITY_QUIET);
  se->registerSubsystem(event_qa);

  // sEPD Event Plane (do_flow == 3: Psi_2 for the flow-modulated background)
  if (do_flow == 3)
  {
    Process_EventPlane_Reco(input_QVecCalib);
  }
  // overlay: event plane of the data+MC sEPD, same (data) Q vector calibration
  if (do_emb)
  {
    Process_EventPlane_Reco(input_QVecCalib, "TOWERINFO_CALIB_SEPD_EMB", HIJETS::eventplane_node_emb);
  }

  // Jet Reco
  // Enable::HIJETS_VERBOSITY = 10;
  HIJETS::do_flow = do_flow;
  if (eta_calib_direct_path != "none" && !eta_calib_direct_path.empty())
  {
    HIJETS::eta_calib_direct_path = eta_calib_direct_path;
  }
  Enable::HIJETS_TOWER_MULTSUB = do_mult;
  // jets: iterative with flow modulation and, for do_flow != 0, without (iternf); no unsubtracted jets
  Enable::HIJETS_TOWER_NOBKG = false;
  // with do_flow == 0 the default iterative/mult chains are already no-flow
  Enable::HIJETS_TOWER_NOFLOW = (do_flow != 0);
  Enable::HIJETS_TOWER_MULTSUB_NOFLOW = do_mult && (do_flow != 0);
  // overlay: 2nd flow-modulated iterative chain with the data+MC sEPD Psi_2 (iteremb)
  Enable::HIJETS_TOWER_EMB = do_emb;
  HIJetReco();

  // Calo QA
  CaloQA* calo_qa = new CaloQA();
  calo_qa->set_do_hist(false);
  calo_qa->set_do_detailed(do_detailed);
  calo_qa->set_do_iter(do_detailed);
  calo_qa->set_do_mult(do_detailed && do_mult);
  calo_qa->Verbosity(Fun4AllBase::VERBOSITY_QUIET);
  se->registerSubsystem(calo_qa);

  // Global QA
  GlobalQA* global_qa = new GlobalQA();
  global_qa->set_do_ep(do_flow);
  // TOWERINFO_CALIB_SEPD only exists when EpdReco runs
  global_qa->set_do_sepd(do_flow == 3);
  global_qa->set_do_hist(false);
  global_qa->Verbosity(Fun4AllBase::VERBOSITY_QUIET);
  se->registerSubsystem(global_qa);

  // overlay: event plane and sEPD charge of the data+MC sEPD (psi2_NS_emb, sepd_charge_*_emb, ...)
  if (do_emb)
  {
    GlobalQA* global_qa_emb = new GlobalQA("GlobalQA_Emb");
    global_qa_emb->set_ep_node(HIJETS::eventplane_node_emb);
    global_qa_emb->set_sepd_node("TOWERINFO_CALIB_SEPD_EMB");
    global_qa_emb->set_name_suffix("_emb");
    global_qa_emb->set_do_ep(true);
    global_qa_emb->set_do_sepd(true);
    global_qa_emb->set_do_mbd(false);
    global_qa_emb->set_do_hist(false);
    global_qa_emb->Verbosity(Fun4AllBase::VERBOSITY_QUIET);
    se->registerSubsystem(global_qa_emb);
  }

  // Jet Validation
  JetValidationv3* jet_validation = new JetValidationv3();
  jet_validation->set_do_unsub(Enable::HIJETS_TOWER_NOBKG);
  jet_validation->set_do_mult(do_mult);
  jet_validation->set_do_iter_noflow(Enable::HIJETS_TOWER_NOFLOW);
  jet_validation->set_do_iter_emb(Enable::HIJETS_TOWER_EMB);
  jet_validation->set_do_mult_noflow(Enable::HIJETS_TOWER_MULTSUB_NOFLOW);
  jet_validation->set_do_detailed(do_detailed);
  jet_validation->set_do_timing(true);
  jet_validation->set_do_lead_constituent(true);
  jet_validation->set_jet_pt_min(jet_pt_min);
  jet_validation->Verbosity(Fun4AllBase::VERBOSITY_QUIET);
  se->registerSubsystem(jet_validation);

  // Random Cone Validation
  if (do_rcone)
  {
    RandomConeValidation* random_cone_validation = new RandomConeValidation();
    random_cone_validation->set_do_detailed(do_detailed);
    random_cone_validation->Verbosity(Fun4AllBase::VERBOSITY_QUIET);
    se->registerSubsystem(random_cone_validation);
  }

  // Tree Filler
  TreeFiller* tree_filler = TreeFiller::instance();
  tree_filler->setOutfileName(output_tree);
  tree_filler->Verbosity(Fun4AllBase::VERBOSITY_QUIET);
  se->registerSubsystem(tree_filler);

  // Output DST for detailed events (event_id or event_list)
  if (do_detailed && output_dst != "none")
  {
    std::string dst_name = output_dst;
    if (dst_name.empty())
    {
      dst_name = std::format("dst-{:08d}-{:05d}.root", runnumber, segment);
    }

    Fun4AllDstOutputManager *dst_out = new Fun4AllDstOutputManager("DSTOUT", dst_name);
    dst_out->SplitLevel(99);
    dst_out->AddNode("Sync");
    dst_out->AddNode("EventHeader");
    dst_out->AddNode("14001");
    dst_out->AddNode("MbdRawContainer");
    dst_out->AddNode("TOWERS_CEMC");
    dst_out->AddNode("TOWERS_HCALIN");
    dst_out->AddNode("TOWERS_HCALOUT");
    dst_out->AddNode("TOWERS_SEPD");
    dst_out->AddNode("Zdcinfo");
    se->registerOutputManager(dst_out);
  }

  if (is_overlay)
  {
    // Data side, synced as in data (run 68144): the prepared DST_CALOFITTING leads, the data
    // ZDC/sEPD DSTs of the segment are synced to its events.
    // From DST_CALOFITTING only the raw inputs of the data production are read (GL1 packet, raw MBD),
    // as in the production DST_CALOFITTING. Not read: its data-only towers (same node paths as the
    // embedded towers of DST_CALO) and its reco nodes (made with an older tag, e.g. MinimumBiasInfov1
    // cannot hold the bunch class, so no t0 and no centrality).
    Fun4AllInputManager* in_calofit = new Fun4AllDstInputManager("calofitting");
    in_calofit->BranchSelect("*", 0);
    in_calofit->BranchSelect("DST#Sync", 1);
    in_calofit->BranchSelect("DST#EventHeader", 1);
    in_calofit->BranchSelect("DST#PacketsKeep#14001", 1);
    in_calofit->BranchSelect("DST#MBD#MbdRawContainer", 1);
    in_calofit->AddFile(flist_dst_calofit);
    se->registerInputManager(in_calofit);

    const std::vector<std::pair<std::string, std::string>> data_files = {
        {"zdc", flist_dst_zdc},
        {"sepd", flist_dst_sepd}};

    for (const auto& [name, filepath] : data_files)
    {
      Fun4AllInputManager* in = new Fun4AllDstInputManager(name);
      in->AddFile(filepath);
      se->registerInputManager(in);
    }

    // MC side: the overlay DSTs carry the MC run number (21) in their Sync object, so they cannot be
    // synced to the data. Their entries are event aligned with DST_CALOFITTING, so they are read in
    // file order. The embedded towers go to the data top node; the truth jets (with their own
    // Sync/EventHeader) to the MC top node, where TruthJetValidation checks the alignment.
    Fun4AllInputManager* in_calo = new Fun4AllNoSyncDstInputManager("calo");
    in_calo->BranchSelect("DST#Sync", 0);
    in_calo->BranchSelect("DST#EventHeader", 0);
    in_calo->AddFile(overlay_dst_calo);
    se->registerInputManager(in_calo);

    Fun4AllInputManager* in_truthjet = new Fun4AllNoSyncDstInputManager("truthjet", "DST", "TOPMC");
    in_truthjet->AddFile(overlay_dst_truth_jet);
    se->registerInputManager(in_truthjet);

    // MC-only sEPD towers, same file order as DST_CALO. Only that node is read: DST_GLOBAL also
    // holds data reco nodes (GlobalVertexMap, CentralityInfo, MbdOut, ...) that would replace ours.
    if (do_emb)
    {
      Fun4AllInputManager* in_global = new Fun4AllNoSyncDstInputManager("global");
      in_global->BranchSelect("*", 0);
      in_global->BranchSelect("DST#EPD#TOWERINFO_CALIB_EPD", 1);
      in_global->AddFile(overlay_dst_global);
      se->registerInputManager(in_global);
    }
  }
  else if (is_single_dst)
  {
    Fun4AllInputManager* in = new Fun4AllDstInputManager("DSTin");
    if (isFileList)
    {
      in->AddListFile(flist_dst_calofit);
    }
    else
    {
      in->AddFile(flist_dst_calofit);
    }
    se->registerInputManager(in);
  }
  else
  {
    const std::vector<std::pair<std::string, std::string>> input_files = {
        {"calofitting", flist_dst_calofit},
        {"zdc", flist_dst_zdc},
        {"sepd", flist_dst_sepd}};

    for (const auto& [name, filepath] : input_files)
    {
      Fun4AllInputManager* in = new Fun4AllDstInputManager(name);
      if (isFileList)
      {
        in->AddListFile(filepath);
      }
      else
      {
        in->AddFile(filepath);
      }
      se->registerInputManager(in);
    }
  }

  se->run(nEvents+nSkip);
  se->End();

  if (do_detailed)
  {
    // UPDATE: TreeFiller already wrote the tree to this file in End
    se->dumpHistos(output_tree, "UPDATE");
  }
  else
  {
    se->dumpHistos(output);
  }

  // job provenance (CDB tag and payloads, input files), before delete se
  Provenance::Write(do_detailed ? std::vector<std::string>{output_tree} : std::vector<std::string>{output_tree, output});

  CDBInterface::instance()->Print();  // print used DB files
  se->PrintTimer();
  delete se;
  std::cout << "All done!" << std::endl;
  gSystem->Exit(0);
  std::quick_exit(0);
}

// ----------------------------------------------------------------------------
// Overloaded Wrapper for Single DST Input
// ----------------------------------------------------------------------------
void Fun4All_BkgSub(const std::string &input_dst,
                    const std::string &input_QVecCalib,
                    const std::string &output,
                    const std::string &output_tree,
                    int do_flow,
                    int nEvents,
                    int nSkip,
                    int event_id,
                    const std::string &dbtag,
                    const std::string &eta_calib_direct_path,
                    const std::string &event_list,
                    bool do_rcone,
                    bool do_mult,
                    const std::string &output_dst,
                    const std::string &overlay_dst_calo = "",
                    const std::string &overlay_dst_truth_jet = "",
                    float jet_pt_min = 10.0F,
                    float truth_jet_pt_min = 5.0F)
{
  Fun4All_BkgSub(input_dst, /*flist_dst_zdc=*/"", /*flist_dst_sepd=*/"",
                 input_QVecCalib, output, output_tree, do_flow, nEvents, nSkip, event_id,
                 dbtag, eta_calib_direct_path, event_list, do_rcone, do_mult, output_dst,
                 overlay_dst_calo, overlay_dst_truth_jet, jet_pt_min, truth_jet_pt_min);
}
