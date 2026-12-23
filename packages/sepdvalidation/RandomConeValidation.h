#pragma once

#include <fun4all/SubsysReco.h>

#include "RandomConeMaker.h"

#include <array>
#include <limits>
#include <string>
#include <vector>

class PHCompositeNode;

class RandomConeValidation : public SubsysReco
{
 public:
  explicit RandomConeValidation(const std::string &name = "RandomConeValidation");

  int Init(PHCompositeNode *topNode) override;
  int InitRun(PHCompositeNode *topNode) override;
  int process_event(PHCompositeNode *topNode) override;
  int ResetEvent(PHCompositeNode *topNode) override;
  int End(PHCompositeNode *topNode) override;

  void set_do_detailed(bool b = true) { m_do_detailed = b; }
  bool get_do_detailed() const { return m_do_detailed; }

  void set_seed_offset(uint32_t offset = 0) { m_seed_offset = offset; }
  uint32_t get_seed_offset() const { return m_seed_offset; }

  // energy threshold of the towers entering the cone time [GeV] (default 0.1, as the jets)
  void set_timing_e_threshold(double e)
  {
    m_maker_r02.setTimingEThreshold(e);
    m_maker_r03.setTimingEThreshold(e);
  }

 private:
  struct ConeData
  {
    double eta{0};          // NOLINT(misc-non-private-member-variables-in-classes)
    double phi{0};          // NOLINT(misc-non-private-member-variables-in-classes)
    double pt{0};           // NOLINT(misc-non-private-member-variables-in-classes)
    double energy{0};       // NOLINT(misc-non-private-member-variables-in-classes)
    double pt_sub1{0};      // NOLINT(misc-non-private-member-variables-in-classes)
    double energy_sub1{0};  // NOLINT(misc-non-private-member-variables-in-classes)
    double pt_vec_sub1{0};  // NOLINT(misc-non-private-member-variables-in-classes) vector-sum pT (as a jet), >= 0

    // Timing of the subtracted cone (as the iter jets: energy-weighted time [ns] of the SUB1 towers above the timing
    // threshold, NaN if none), per calorimeter (EMCal, IHCal, OHCal), and the SUB1 energy per calorimeter (calo fractions)
    double t_sub1{std::numeric_limits<double>::quiet_NaN()};       // NOLINT(misc-non-private-member-variables-in-classes)
    std::array<double, 3> t_calo_sub1{};                            // NOLINT(misc-non-private-member-variables-in-classes)
    std::array<double, 3> calo_energy_sub1{};                       // NOLINT(misc-non-private-member-variables-in-classes)

    // Leading summed tower of the subtracted cone (SummedTower.h), vertex-corrected pT; NaN if no tower is in the cone
    double lead_sum_pt_sub1{std::numeric_limits<double>::quiet_NaN()};  // NOLINT(misc-non-private-member-variables-in-classes)

    // pT of the hard summed towers of the subtracted cone (>= SummedTowerMaker::HARD_PT_MIN), highest first
    std::vector<float> hard_tower_pt_sub1;  // NOLINT(misc-non-private-member-variables-in-classes)

    // Detailed tower info - Unsubtracted
    std::vector<int> emcal_tower_index;     // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<double> emcal_tower_energy;  // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<double> emcal_tower_pt;      // NOLINT(misc-non-private-member-variables-in-classes)

    std::vector<int> ihcal_tower_index;     // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<double> ihcal_tower_energy;  // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<double> ihcal_tower_pt;      // NOLINT(misc-non-private-member-variables-in-classes)

    std::vector<int> ohcal_tower_index;     // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<double> ohcal_tower_energy;  // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<double> ohcal_tower_pt;      // NOLINT(misc-non-private-member-variables-in-classes)

    // Detailed tower info - Subtracted (sub1)
    std::vector<double> emcal_sub1_tower_energy;  // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<double> emcal_sub1_tower_pt;      // NOLINT(misc-non-private-member-variables-in-classes)

    std::vector<double> ihcal_sub1_tower_energy;  // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<double> ihcal_sub1_tower_pt;      // NOLINT(misc-non-private-member-variables-in-classes)

    std::vector<double> ohcal_sub1_tower_energy;  // NOLINT(misc-non-private-member-variables-in-classes)
    std::vector<double> ohcal_sub1_tower_pt;      // NOLINT(misc-non-private-member-variables-in-classes)

    void clear()
    {
      eta = 0;
      phi = 0;
      pt = 0;
      energy = 0;
      pt_sub1 = 0;
      energy_sub1 = 0;
      pt_vec_sub1 = 0;
      t_sub1 = std::numeric_limits<double>::quiet_NaN();
      t_calo_sub1.fill(std::numeric_limits<double>::quiet_NaN());
      calo_energy_sub1.fill(0);
      lead_sum_pt_sub1 = std::numeric_limits<double>::quiet_NaN();
      hard_tower_pt_sub1.clear();

      emcal_tower_index.clear();
      emcal_tower_energy.clear();
      emcal_tower_pt.clear();

      ihcal_tower_index.clear();
      ihcal_tower_energy.clear();
      ihcal_tower_pt.clear();

      ohcal_tower_index.clear();
      ohcal_tower_energy.clear();
      ohcal_tower_pt.clear();

      emcal_sub1_tower_energy.clear();
      emcal_sub1_tower_pt.clear();

      ihcal_sub1_tower_energy.clear();
      ihcal_sub1_tower_pt.clear();

      ohcal_sub1_tower_energy.clear();
      ohcal_sub1_tower_pt.clear();
    }
  };

  struct EventData
  {
    ConeData r02;
    ConeData r03;
  };

  EventData m_data;

  RandomConeMaker m_maker_r02;
  RandomConeMaker m_maker_r03;

  bool m_do_detailed{false};
  uint32_t m_seed_offset{0};
};
