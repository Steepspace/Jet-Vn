#include "EventQA.h"
#include "JetUtils.h"

#include <treefiller/TreeFiller.h>

#include <format>
#include <iostream>

#include <ffaobjects/EventHeader.h>
#include <fun4all/Fun4AllReturnCodes.h>
#include <fun4all/Fun4AllServer.h>
#include <phool/PHCompositeNode.h>
#include <phool/getClass.h>

#include <pdbcalbase/PdbParameterMap.h>
#include <phparameter/PHParameters.h>

#include <globalvertex/GlobalVertex.h>
#include <globalvertex/GlobalVertexMap.h>

#include <calotrigger/MinimumBiasClassifier.h>
#include <calotrigger/MinimumBiasInfo.h>
#include <centrality/CentralityInfo.h>

#include <calotrigger/TriggerAnalyzer.h>
#include <calotrigger/TriggerRunInfo.h>

#include <TH1F.h>
#include <TH2F.h>
#include <TTree.h>

EventQA::EventQA(const std::string &name)
  : SubsysReco(name),
    hZVertexTrig(TrigIdx::NUM_TRIG),
    h2ZVertexCentralityTrig(TrigIdx::NUM_TRIG)
{
}

int EventQA::Init([[maybe_unused]] PHCompositeNode *topNode)
{
  Fun4AllServer *se = Fun4AllServer::instance();

  m_triggerAnalyzer = std::make_unique<TriggerAnalyzer>();

  const std::string zcut = std::format("|z| < {} cm", m_cuts.m_zvtx_max);
  m_eventType = {"All", "Has Z", std::format("|z| < {} cm", m_cuts.m_zvtx_max_v2), zcut, "MB Trig", "MB", "Cent"};
  m_eventTriggerType = {
      zcut,
      "Trig 12",
      "Trig 14",
      "Trig 12 | Trig 14",
      zcut + " & Trig 12",
      zcut + " & Trig 14",
      zcut + " & (Trig 12 | Trig 14)"};

  if (m_do_hist)
  {
    hEvent = new TH1F("hEvent", "Event Type; Type; Events", static_cast<unsigned int>(m_eventType.size()), 0, static_cast<double>(m_eventType.size()));
    se->registerHisto(hEvent);

    hEventMinBias = new TH1F("hEventMinBias", "Event Type; Type; Events", static_cast<unsigned int>(m_MinBias_Type.size()), 0, static_cast<double>(m_MinBias_Type.size()));
    se->registerHisto(hEventMinBias);

    // Event Trigger Counter Histogram
    hEventTrigger = new TH1F("hEventTrigger", "Event Selection; Type; Events", static_cast<unsigned int>(m_eventTriggerType.size()), 0, static_cast<double>(m_eventTriggerType.size()));
    for (unsigned int i = 0; i < m_eventTriggerType.size(); ++i)
    {
      hEventTrigger->GetXaxis()->SetBinLabel(i + 1, m_eventTriggerType[i].c_str());
    }
    se->registerHisto(hEventTrigger);

    hVtxZ = new TH1F("hVtxZ", "Z Vertex; z [cm]; Events", m_hist_config.m_bins_zvtx, m_hist_config.m_zvtx_low, m_hist_config.m_zvtx_high);
    se->registerHisto(hVtxZ);

    hVtxZ_MB = new TH1F("hVtxZ_MB", "Z Vertex; z [cm]; Events", m_hist_config.m_bins_zvtx, m_hist_config.m_zvtx_low, m_hist_config.m_zvtx_high);
    se->registerHisto(hVtxZ_MB);

    hZVertex = new TH1F("hZVertex", "Min Bias; Z [cm]; Events", m_hist_config.m_bins_zvtx, m_hist_config.m_zvtx_low, m_hist_config.m_zvtx_high);
    se->registerHisto(hZVertex);

    // Combined Trigger 12 or 14 Vertex
    hZVertex_Trig12_or_Trig14 = new TH1F("hZVertex_Trig12_or_Trig14", "Trig 12 | Trig 14; Z [cm]; Events", m_hist_config.m_bins_zvtx, m_hist_config.m_zvtx_low, m_hist_config.m_zvtx_high);
    se->registerHisto(hZVertex_Trig12_or_Trig14);

    hZVertex_Trig12_or_Trig14_MB = new TH1F("hZVertex_Trig12_or_Trig14_MB", "Trig 12 | Trig 14 and MB; Z [cm]; Events", m_hist_config.m_bins_zvtx, m_hist_config.m_zvtx_low, m_hist_config.m_zvtx_high);
    se->registerHisto(hZVertex_Trig12_or_Trig14_MB);

    // Luminosity Histogram
    std::vector<std::string> lumiType{zcut + " & MBD Trig", zcut, zcut + " & Trig 12", zcut + " & Trig 14"};
    hLuminosity = new TH1F("hLuminosity", "; Type; Luminosity [nb^{-1}]", lumiType.size(), 0, lumiType.size());
    for (unsigned int i = 0; i < lumiType.size(); ++i)
    {
      hLuminosity->GetXaxis()->SetBinLabel(i + 1, lumiType[i].c_str());
    }
    se->registerHisto(hLuminosity);

    // MBD t0 relative to the main bunch (events passing MB, z-vertex and centrality cuts)
    std::string title_t0 = std::format("Min Bias, {}, Centrality Cut; t_{{0}} - t_{{0}}^{{main}} [ns]; Events", zcut);
    hT0Corrected = new TH1F("hT0Corrected", title_t0.c_str(), m_hist_config.m_bins_t0, m_hist_config.m_t0_low, m_hist_config.m_t0_high);
    se->registerHisto(hT0Corrected);

    // MBD vertex t0 before the MinimumBiasClassifier residual offset (same events and binning as hT0Corrected)
    std::string title_t0_mbd = std::format("Min Bias, {}, Centrality Cut; MBD t_{{0}} [ns]; Events", zcut);
    hT0MBD = new TH1F("hT0MBD", title_t0_mbd.c_str(), m_hist_config.m_bins_t0, m_hist_config.m_t0_low, m_hist_config.m_t0_high);
    se->registerHisto(hT0MBD);

    // 2D Vertex vs Centrality
    h2ZVertexCentrality = new TH2F("h2ZVertexCentrality", "Min Bias; Z [cm]; Centrality [%]", m_hist_config.m_bins_zvtx, m_hist_config.m_zvtx_low, m_hist_config.m_zvtx_high, m_hist_config.m_bins_cent, m_hist_config.m_cent_low, m_hist_config.m_cent_high);
    se->registerHisto(h2ZVertexCentrality);

    for (size_t i = 0; i < m_triggerHistIds.size(); ++i)
    {
      int triggerIdx = m_triggerHistIds[i];
      const auto &trig = m_triggernames[i];

      size_t idx_relaxed = 2 * i;
      size_t idx_tight = 2 * i + 1;

      // Relaxed (trigger-only, without offline MB)
      std::string title_h1 = std::format("{}; Z [cm]; Events", trig);
      std::string title_h2 = std::format("{}; Z [cm]; Centrality [%]", trig);

      std::string name_h1 = std::format("hZVertex_Trig{}", triggerIdx);
      std::string name_h2 = std::format("h2ZVertexCentrality_Trig{}", triggerIdx);

      hZVertexTrig[idx_relaxed] = new TH1F(name_h1.c_str(), title_h1.c_str(), m_hist_config.m_bins_zvtx, m_hist_config.m_zvtx_low, m_hist_config.m_zvtx_high);
      h2ZVertexCentralityTrig[idx_relaxed] = new TH2F(name_h2.c_str(), title_h2.c_str(), m_hist_config.m_bins_zvtx, m_hist_config.m_zvtx_low, m_hist_config.m_zvtx_high, m_hist_config.m_bins_cent, m_hist_config.m_cent_low, m_hist_config.m_cent_high);

      se->registerHisto(hZVertexTrig[idx_relaxed]);
      se->registerHisto(h2ZVertexCentralityTrig[idx_relaxed]);

      // Tight (trigger + offline MB)
      std::string title_h1_MB = std::format("{} and MB; Z [cm]; Events", trig);
      std::string title_h2_MB = std::format("{} and MB; Z [cm]; Centrality [%]", trig);

      std::string name_h1_MB = std::format("hZVertex_Trig{}_MB", triggerIdx);
      std::string name_h2_MB = std::format("h2ZVertexCentrality_Trig{}_MB", triggerIdx);

      hZVertexTrig[idx_tight] = new TH1F(name_h1_MB.c_str(), title_h1_MB.c_str(), m_hist_config.m_bins_zvtx, m_hist_config.m_zvtx_low, m_hist_config.m_zvtx_high);
      h2ZVertexCentralityTrig[idx_tight] = new TH2F(name_h2_MB.c_str(), title_h2_MB.c_str(), m_hist_config.m_bins_zvtx, m_hist_config.m_zvtx_low, m_hist_config.m_zvtx_high, m_hist_config.m_bins_cent, m_hist_config.m_cent_low, m_hist_config.m_cent_high);

      se->registerHisto(hZVertexTrig[idx_tight]);
      se->registerHisto(h2ZVertexCentralityTrig[idx_tight]);
    }

    for (unsigned int i = 0; i < m_eventType.size(); ++i)
    {
      hEvent->GetXaxis()->SetBinLabel(i + 1, m_eventType[i].c_str());
    }

    for (unsigned int i = 0; i < m_MinBias_Type.size(); ++i)
    {
      hEventMinBias->GetXaxis()->SetBinLabel(i + 1, m_MinBias_Type[i].c_str());
    }
  }

  if (m_do_tree)
  {
    TTree *tree = TreeFiller::getTree();
    if (tree)
    {
      tree->Branch("run", &m_data.run);
      tree->Branch("event", &m_data.event);
      tree->Branch("zvtx", &m_data.zvtx);
      tree->Branch("centrality", &m_data.centrality);
      tree->Branch("t0", &m_data.t0);
      tree->Branch("t0_mbd", &m_data.t0_mbd);
    }
  }

  return Fun4AllReturnCodes::EVENT_OK;
}

int EventQA::InitRun(PHCompositeNode *topNode)
{
  // without trigger check (simulation) there are no trigger bits to resolve
  if (!m_check_trigger)
  {
    return Fun4AllReturnCodes::EVENT_OK;
  }

  TriggerRunInfo *trigInfo = findNode::getClass<TriggerRunInfo>(topNode, "TriggerRunInfo");
  if (!trigInfo)
  {
    std::cout << "Aborting Run: TriggerRunInfo null" << std::endl;
    return Fun4AllReturnCodes::ABORTRUN;
  }

  // getTriggerBitByName returns 0 for an unknown name, so confirm the round trip
  auto resolve_bit = [trigInfo](const std::string &name) -> int
  {
    int bit = static_cast<int>(trigInfo->getTriggerBitByName(name));
    return (trigInfo->getTriggerName(bit) == name) ? bit : -1;
  };

  m_bit_mbd_narrow = resolve_bit(m_trig_mbd_narrow);
  m_bit_mbd_wide = resolve_bit(m_trig_mbd_wide);

  if (m_bit_mbd_narrow < 0 || m_bit_mbd_wide < 0)
  {
    std::cout << std::format("Aborting Run: MBD trigger not found in TriggerRunInfo: \"{}\" -> {}, \"{}\" -> {}",
                             m_trig_mbd_narrow, m_bit_mbd_narrow, m_trig_mbd_wide, m_bit_mbd_wide) << std::endl;
    return Fun4AllReturnCodes::ABORTRUN;
  }

  if (Verbosity() > 0)
  {
    std::cout << std::format("EventQA::InitRun - \"{}\" -> bit {}, \"{}\" -> bit {}",
                             m_trig_mbd_narrow, m_bit_mbd_narrow, m_trig_mbd_wide, m_bit_mbd_wide) << std::endl;
  }

  m_prescale_12 = trigInfo->getPrescaleByBit(m_bit_mbd_narrow);
  m_prescale_14 = trigInfo->getPrescaleByBit(m_bit_mbd_wide);

  return Fun4AllReturnCodes::EVENT_OK;
}

int EventQA::process_event_check(PHCompositeNode *topNode)
{
  if (m_do_hist)
  {
    hEvent->Fill(static_cast<std::uint8_t>(EventType::ALL));
  }

  EventHeader *eventInfo = findNode::getClass<EventHeader>(topNode, "EventHeader");
  if (!eventInfo)
  {
    std::cout << "Aborting Run: EventHeader null" << std::endl;
    return Fun4AllReturnCodes::ABORTRUN;
  }

  m_data.run = eventInfo->get_RunNumber();
  m_data.event = eventInfo->get_EvtSequence();

  // zvertex
  double zvtx = -9999;
  GlobalVertexMap *vertexmap = findNode::getClass<GlobalVertexMap>(topNode, "GlobalVertexMap");

  if (!vertexmap)
  {
    std::cout << "Aborting Run: GlobalVertexMap null" << std::endl;
    return Fun4AllReturnCodes::ABORTRUN;
  }

  GlobalVertex *vtx = JetUtils::get_event_vertex(vertexmap);
  if (vtx)
  {
    m_data.zvtx = vtx->get_z();
    zvtx = m_data.zvtx;

    if (m_do_hist)
    {
      hEvent->Fill(static_cast<std::uint8_t>(EventType::ZVTX));
    }
  }

  // MBD vertex t0 (MBD t0corr applied), before the MinimumBiasClassifier residual offset;
  // same MBD vertex as the classifier uses
  std::vector<GlobalVertex *> mbd_vtxs = vertexmap->get_gvtxs_with_type({GlobalVertex::VTXTYPE::MBD});
  if (!mbd_vtxs.empty() && mbd_vtxs.front()->isValid())
  {
    m_data.t0_mbd = mbd_vtxs.front()->get_t();
  }

  if (m_do_hist)
  {
    hVtxZ->Fill(zvtx);
  }

  bool pass_zvtx = std::abs(zvtx) < m_cuts.m_zvtx_max;
  m_pass_Zvtx = pass_zvtx;

  if (m_do_hist)
  {
    if (std::abs(zvtx) < m_cuts.m_zvtx_max_v2)
    {
      hEvent->Fill(static_cast<std::uint8_t>(EventType::ZVTX150));
    }
    if (pass_zvtx)
    {
      hEvent->Fill(static_cast<std::uint8_t>(EventType::ZVTX_CUT));
    }
  }

  // MBD Trigger
  // without trigger check (simulation) the trigger bits stay false and the trigger requirement is skipped
  if (m_check_trigger)
  {
    // decodeTriggers does not reset the trigger vectors on failure, so the previous event's bits would be reused
    if (m_triggerAnalyzer->decodeTriggers(topNode) != 0)
    {
      std::cout << "Aborting Run: TriggerAnalyzer failed to decode triggers (TriggerRunInfo or Gl1Packet null)" << std::endl;
      return Fun4AllReturnCodes::ABORTRUN;
    }

    m_didTrig14Fire = m_triggerAnalyzer->didTriggerFire(m_bit_mbd_wide);
    m_didTrig12Fire = m_triggerAnalyzer->didTriggerFire(m_bit_mbd_narrow);
  }

  bool mbd_trigger_fire = m_didTrig12Fire || m_didTrig14Fire;

  if (m_do_hist)
  {
    if (hEventTrigger)
    {
      if (m_didTrig12Fire)
      {
        hEventTrigger->Fill(static_cast<std::uint8_t>(EventTriggerType::TRIG12));
      }
      if (m_didTrig14Fire)
      {
        hEventTrigger->Fill(static_cast<std::uint8_t>(EventTriggerType::TRIG14));
      }
      if (mbd_trigger_fire)
      {
        hEventTrigger->Fill(static_cast<std::uint8_t>(EventTriggerType::TRIG12_OR_TRIG14));
      }
      if (pass_zvtx)
      {
        hEventTrigger->Fill(static_cast<std::uint8_t>(EventTriggerType::ZVTX_CUT));
        if (m_didTrig12Fire)
        {
          hEventTrigger->Fill(static_cast<std::uint8_t>(EventTriggerType::ZVTX_CUT_TRIG12));
        }
        if (m_didTrig14Fire)
        {
          hEventTrigger->Fill(static_cast<std::uint8_t>(EventTriggerType::ZVTX_CUT_TRIG14));
        }
        if (mbd_trigger_fire)
        {
          hEventTrigger->Fill(static_cast<std::uint8_t>(EventTriggerType::ZVTX_CUT_TRIG12_OR_TRIG14));
        }
      }
    }

    if (!vertexmap->empty())
    {
      if (mbd_trigger_fire && hZVertex_Trig12_or_Trig14)
      {
        hZVertex_Trig12_or_Trig14->Fill(zvtx);
      }
      if (m_didTrig12Fire && hZVertexTrig[TrigIdx::TRIG12])
      {
        hZVertexTrig[TrigIdx::TRIG12]->Fill(zvtx);
      }
      if (m_didTrig14Fire && hZVertexTrig[TrigIdx::TRIG14])
      {
        hZVertexTrig[TrigIdx::TRIG14]->Fill(zvtx);
      }
    }
  }

  // Update luminosity event counters
  if (pass_zvtx)
  {
    ++m_n_zvtx;
    if (mbd_trigger_fire)
    {
      ++m_n_zvtx_trig_or;
    }
    if (m_didTrig12Fire)
    {
      ++m_n_zvtx_trig12;
    }
    if (m_didTrig14Fire)
    {
      ++m_n_zvtx_trig14;
    }
  }

  if (pass_zvtx && mbd_trigger_fire)
  {
    if (m_do_hist)
    {
      hEvent->Fill(static_cast<std::uint8_t>(EventType::MB_TRIG));
    }
  }

  // Minimum Bias Classifier
  if (m_check_mb)
  {
    MinimumBiasInfo *m_mb_info = findNode::getClass<MinimumBiasInfo>(topNode, "MinimumBiasInfo");
    PdbParameterMap *pdb = findNode::getClass<PdbParameterMap>(topNode, "MinBiasParams");

    if (!m_mb_info || !pdb)
    {
      if (m_strict_node_check)
      {
        std::cout << "Aborting Run: MinimumBiasInfo or MinBiasParams null" << std::endl;
        return Fun4AllReturnCodes::ABORTRUN;
      }
      static bool warned_mb = false;
      if (!warned_mb)
      {
        std::cout << "EventQA: MinimumBiasInfo or MinBiasParams not found on node tree. Skipping offline MB checks." << std::endl;
        warned_mb = true;
      }
      m_check_mb = false;
    }
    else
    {
      PHParameters pdb_params("MinBiasParams");
      pdb_params.FillFrom(pdb);

      m_data.t0 = m_mb_info->getT0Corrected();

      bool minbias_side_hit_low = pdb_params.get_int_param("minbias_two_hit_min_fail");
      bool minbias_zdc_low = pdb_params.get_int_param("minbias_zdc_energy_min_fail");
      bool minbias_mbd_high = pdb_params.get_int_param("minbias_mbd_total_energy_max_fail");
      bool minbias_bunch_none = pdb_params.get_int_param("minbias_bunch_class_fail");

      if (Verbosity() > 0)
      {
        std::cout << "EventQA::process_event_check - [Event " << m_data.event << "] Run: " << m_data.run
                  << " | zvtx: " << zvtx << " cm"
                  << " | MBD Trig: " << mbd_trigger_fire << " (trig12=" << m_didTrig12Fire << ", trig14=" << m_didTrig14Fire << ")"
                  << " | isAuAuMB: " << m_mb_info->isAuAuMinimumBias()
                  << std::endl;
      }
      if (Verbosity() > 1)
      {
        std::cout << "    MinBias fails -> side_hit_low: " << minbias_side_hit_low
                  << " | zdc_low: " << minbias_zdc_low
                  << " | mbd_high: " << minbias_mbd_high
                  << " | bunch_none: " << minbias_bunch_none
                  << std::endl;
      }

      if (m_do_hist && pass_zvtx && mbd_trigger_fire)
      {
        if (minbias_side_hit_low)
        {
          hEventMinBias->Fill(static_cast<std::uint8_t>(MinBiasType::SIDE_HIT_LOW));
        }
        if (minbias_zdc_low)
        {
          hEventMinBias->Fill(static_cast<std::uint8_t>(MinBiasType::ZDC_LOW));
        }
        if (minbias_mbd_high)
        {
          hEventMinBias->Fill(static_cast<std::uint8_t>(MinBiasType::MBD_HIGH));
        }
        if (minbias_bunch_none)
        {
          hEventMinBias->Fill(static_cast<std::uint8_t>(MinBiasType::BUNCH_NONE));
        }
      }

      // Check minimum bias
      if (!m_mb_info->isAuAuMinimumBias())
      {
        if (Verbosity() > 0)
        {
          std::cout << "EventQA::process_event_check - [Event " << m_data.event << "] isAuAuMinimumBias failed" << std::endl;
        }
        ++m_ctr["process_eventCheck_isAuAuMinBias_fail"];
      }
      else
      {
        m_pass_MB = true;

        if (m_do_hist)
        {
          hVtxZ_MB->Fill(zvtx);
          if (hZVertex)
          {
            hZVertex->Fill(zvtx);
          }
          if (mbd_trigger_fire && hZVertex_Trig12_or_Trig14_MB)
          {
            hZVertex_Trig12_or_Trig14_MB->Fill(zvtx);
          }
          if (m_didTrig12Fire && hZVertexTrig[TrigIdx::TRIG12_MB])
          {
            hZVertexTrig[TrigIdx::TRIG12_MB]->Fill(zvtx);
          }
          if (m_didTrig14Fire && hZVertexTrig[TrigIdx::TRIG14_MB])
          {
            hZVertexTrig[TrigIdx::TRIG14_MB]->Fill(zvtx);
          }
        }
      }
    }
  }

  // skip event if not fire MBD Trigger
  if (m_check_trigger && !mbd_trigger_fire)
  {
    if (Verbosity() > 0)
    {
      std::cout << "EventQA::process_event_check - [Event " << m_data.event << "] REJECTED: MBD trigger did not fire" << std::endl;
    }
    ++m_ctr["process_eventCheck_mbd_trigger_fail"];
    return (m_doAbort) ? Fun4AllReturnCodes::ABORTEVENT : Fun4AllReturnCodes::EVENT_OK;
  }

  if (Verbosity() > 0)
  {
    std::cout << "EventQA::process_event_check - [Event " << m_data.event << "] PASSED event selection" << std::endl;
  }

  return Fun4AllReturnCodes::EVENT_OK;
}

bool EventQA::pass_zvtx_mb_selection()
{
  // skip event if zvtx is too large
  if (!m_pass_Zvtx)
  {
    if (Verbosity() > 0)
    {
      std::cout << "EventQA::pass_zvtx_mb_selection - [Event " << m_data.event << "] REJECTED: |zvtx| = " << std::abs(m_data.zvtx) << " cm >= " << m_cuts.m_zvtx_max << " cm" << std::endl;
    }
    ++m_ctr["process_eventCheck_zvtx_large"];
    return false;
  }

  // skip event if not minimum bias
  if (m_check_mb && !m_pass_MB)
  {
    return false;
  }

  if (m_do_hist)
  {
    hEvent->Fill(static_cast<std::uint8_t>(EventType::MB));
  }

  return true;
}

int EventQA::process_centrality(PHCompositeNode *topNode)
{
  const int reject = (m_doAbort) ? Fun4AllReturnCodes::ABORTEVENT : Fun4AllReturnCodes::EVENT_OK;

  if (!m_check_centrality)
  {
    return pass_zvtx_mb_selection() ? Fun4AllReturnCodes::EVENT_OK : reject;
  }

  CentralityInfo *centInfo = findNode::getClass<CentralityInfo>(topNode, "CentralityInfo");
  if (!centInfo)
  {
    if (m_strict_node_check)
    {
      std::cout << "Aborting Run: CentralityInfo null" << std::endl;
      return Fun4AllReturnCodes::ABORTRUN;
    }
    static bool warned_cent = false;
    if (!warned_cent)
    {
      std::cout << "EventQA: CentralityInfo not found on node tree. Skipping centrality checks." << std::endl;
      warned_cent = true;
    }
    m_check_centrality = false;
    return pass_zvtx_mb_selection() ? Fun4AllReturnCodes::EVENT_OK : reject;
  }

  m_data.centrality = centInfo->get_centile(CentralityInfo::PROP::mbd_NS) * 100;
  double cent = m_data.centrality;

  if (Verbosity() > 0)
  {
    std::cout << "EventQA::process_centrality - [Event " << m_data.event << "] Centrality: " << cent << "% (cut < " << m_cuts.m_cent_max << "%)" << std::endl;
  }

  if (!std::isfinite(cent) || cent < 0 || cent >= m_hist_config.m_cent_high)
  {
    if (Verbosity() > 0)
    {
      std::cout << std::format("EventQA::process_centrality - [Event {}] Invalid centrality centile ({:.2f}). Expected [0, {}).",
                               m_data.event, cent, m_hist_config.m_cent_high) << std::endl;
    }
    ++m_ctr["events_centrality_bad"];
    return (m_doAbort) ? Fun4AllReturnCodes::ABORTEVENT : Fun4AllReturnCodes::EVENT_OK;
  }

  if (m_do_hist)
  {
    // Histograms requiring offline MB
    if (m_pass_MB)
    {
      if (h2ZVertexCentrality)
      {
        h2ZVertexCentrality->Fill(m_data.zvtx, cent);
      }
    }

    // Trigger 12
    if (m_didTrig12Fire)
    {
      // Relaxed: trigger only
      if (h2ZVertexCentralityTrig[TrigIdx::TRIG12])
      {
        h2ZVertexCentralityTrig[TrigIdx::TRIG12]->Fill(m_data.zvtx, cent);
      }

      // Tight: trigger + offline MB
      if (m_pass_MB)
      {
        if (h2ZVertexCentralityTrig[TrigIdx::TRIG12_MB])
        {
          h2ZVertexCentralityTrig[TrigIdx::TRIG12_MB]->Fill(m_data.zvtx, cent);
        }
      }
    }

    // Trigger 14
    if (m_didTrig14Fire)
    {
      // Relaxed: trigger only
      if (h2ZVertexCentralityTrig[TrigIdx::TRIG14])
      {
        h2ZVertexCentralityTrig[TrigIdx::TRIG14]->Fill(m_data.zvtx, cent);
      }

      // Tight: trigger + offline MB
      if (m_pass_MB)
      {
        if (h2ZVertexCentralityTrig[TrigIdx::TRIG14_MB])
        {
          h2ZVertexCentralityTrig[TrigIdx::TRIG14_MB]->Fill(m_data.zvtx, cent);
        }
      }
    }
  }

  if (!pass_zvtx_mb_selection())
  {
    return reject;
  }

  // skip event if centrality is too peripheral
  if (cent >= m_cuts.m_cent_max)
  {
    if (Verbosity() > 0)
    {
      std::cout << "EventQA::process_centrality - [Event " << m_data.event << "] REJECTED: Centrality = " << cent << "% >= " << m_cuts.m_cent_max << "%" << std::endl;
    }
    ++m_ctr["process_eventCheck_centrality_large"];
    return (m_doAbort) ? Fun4AllReturnCodes::ABORTEVENT : Fun4AllReturnCodes::EVENT_OK;
  }

  if (m_do_hist)
  {
    hEvent->Fill(static_cast<std::uint8_t>(EventType::CENT));
    if (hT0Corrected && std::isfinite(m_data.t0))
    {
      hT0Corrected->Fill(m_data.t0);
    }
    if (hT0MBD && std::isfinite(m_data.t0_mbd))
    {
      hT0MBD->Fill(m_data.t0_mbd);
    }
  }

  if (Verbosity() > 0)
  {
    std::cout << "EventQA::process_centrality - [Event " << m_data.event << "] PASSED centrality cut" << std::endl;
  }

  return Fun4AllReturnCodes::EVENT_OK;
}

int EventQA::process_event(PHCompositeNode *topNode)
{
  ++m_total_events;

  int ret = process_event_check(topNode);
  if (ret && m_doAbort)
  {
    return ret;
  }

  ret = process_centrality(topNode);
  if (ret && m_doAbort)
  {
    return ret;
  }

  return Fun4AllReturnCodes::EVENT_OK;
}

int EventQA::ResetEvent([[maybe_unused]] PHCompositeNode *topNode)
{
  ++m_ctr["event_reset"];

  // Event
  m_data.run = 0;
  m_data.event = 0;
  m_data.zvtx = 9999;
  m_data.centrality = 9999;
  m_data.t0 = std::numeric_limits<float>::quiet_NaN();
  m_data.t0_mbd = std::numeric_limits<float>::quiet_NaN();

  m_pass_MB = false;
  m_pass_Zvtx = false;
  m_didTrig12Fire = false;
  m_didTrig14Fire = false;

  return Fun4AllReturnCodes::EVENT_OK;
}

int EventQA::End([[maybe_unused]] PHCompositeNode *topNode)
{
  std::cout << "EventQA::End" << std::endl;

  int prescale_12 = m_prescale_12;
  int prescale_14 = m_prescale_14;

  std::cout << std::format("Trigger: {} (bit {}), Prescale: {}\n", m_trig_mbd_narrow, m_bit_mbd_narrow, prescale_12);
  std::cout << std::format("Trigger: {} (bit {}), Prescale: {}\n", m_trig_mbd_wide, m_bit_mbd_wide, prescale_14);

  if (m_do_hist && hLuminosity)
  {
    double lumi_trig = 0.0;
    double lumi_vtx = 0.0;
    double lumi_trig12 = 0.0;
    double lumi_trig14 = 0.0;

    if (prescale_12 > 0 || prescale_14 > 0)
    {
      lumi_trig = static_cast<double>(m_n_zvtx_trig_or) / m_sigma_mbd * 1e-9;
    }

    if (prescale_12 > 0)
    {
      lumi_trig12 = static_cast<double>(m_n_zvtx_trig12) / m_sigma_mbd * 1e-9;
    }

    if (prescale_14 > 0)
    {
      lumi_trig14 = static_cast<double>(m_n_zvtx_trig14) / m_sigma_mbd * 1e-9;
    }

    // VTX-only calculation (ignores trigger prescale statuses)
    lumi_vtx = static_cast<double>(m_n_zvtx) / m_sigma_mbd * 1e-9;

    hLuminosity->SetBinContent(1, lumi_trig);
    hLuminosity->SetBinContent(2, lumi_vtx);
    hLuminosity->SetBinContent(3, lumi_trig12);
    hLuminosity->SetBinContent(4, lumi_trig14);
  }

  std::cout << std::format("{:#<20}\n", "");
  std::cout << "stats" << std::endl;

  std::cout << std::format("{:#<20}\n", "");
  std::cout << "Abort Events Types" << std::endl;
  std::cout << std::format("process event, Total Event Calls: {}", m_total_events) << std::endl;
  std::cout << std::format("process event, Reset Event Calls : {}", m_ctr["event_reset"]) << std::endl;
  std::cout << std::format("process event, MBD Trigger Fail: {}", m_ctr["process_eventCheck_mbd_trigger_fail"]) << std::endl;
  std::cout << std::format("process event, isAuAuMinBias Fail: {}", m_ctr["process_eventCheck_isAuAuMinBias_fail"]) << std::endl;
  std::cout << std::format("process event, |z| >= {} cm: {}", m_cuts.m_zvtx_max, m_ctr["process_eventCheck_zvtx_large"]) << std::endl;
  std::cout << std::format("process event, Centrality >= {}%: {}", m_cuts.m_cent_max, m_ctr["process_eventCheck_centrality_large"]) << std::endl;

  if (m_do_hist && hEvent)
  {
    std::cout << std::format("{:#<20}\n", "");
    std::cout << "Events" << std::endl;
    for (unsigned int i = 0; i < m_eventType.size(); ++i)
    {
      std::cout << m_eventType[i] << ": " << hEvent->GetBinContent(i + 1) << std::endl;
    }
    std::cout << std::format("{:#<20}\n", "");
  }

  return Fun4AllReturnCodes::EVENT_OK;
}
