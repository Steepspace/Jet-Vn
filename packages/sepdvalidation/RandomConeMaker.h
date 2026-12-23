#pragma once

#include <calobase/RawTowerDefs.h>
#include <calobase/RawTowerGeom.h>
#include <calobase/RawTowerGeomContainer.h>
#include <calobase/TowerInfo.h>
#include <calobase/TowerInfoContainer.h>

#include "JetUtils.h"
#include "SummedTower.h"
#include "geometry_constants.h"

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <random>
#include <vector>

struct RandomCone {
  double eta = 0.0;
  double phi = 0.0;
  double pt = 0.0;      // signed scalar sum of the tower ET = E / cosh(eta) (negative for a negative tower sum)
  double energy = 0.0;
  double radius = 0.0;
  // Vector sum of the tower ET (as a jet's pT, FastJetAlgoSub: |sum px, sum py| over the towers, signed tower
  // energies included); never negative
  double px = 0.0;
  double py = 0.0;
  double pt_vec = 0.0;

  // Timing, as for the jets (FastJetAlgoSub, JetValidationv3): energy-weighted tower time [ns] over the towers in the
  // cone with energy above the timing threshold (NaN if none); per calorimeter (EMCal, IHCal, OHCal) the same and the
  // summed tower energy of the cone (all towers in the cone, as the jet's calo fractions)
  double t = std::numeric_limits<double>::quiet_NaN();
  std::array<double, 3> t_calo{std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN(),
                               std::numeric_limits<double>::quiet_NaN()};
  std::array<double, 3> calo_energy{};

  // Leading summed tower of the cone, as for the jets (index -1 and NaN if no tower is in the cone)
  SummedTower lead_sum;

  // pT of the summed towers with pT >= SummedTowerMaker::HARD_PT_MIN, highest first, as for the jets
  std::vector<float> hard_tower_pt;

  // Tower level details per calorimeter
  std::vector<int> emcal_tower_index;
  std::vector<double> emcal_tower_energy;
  std::vector<double> emcal_tower_pt;

  std::vector<int> ihcal_tower_index;
  std::vector<double> ihcal_tower_energy;
  std::vector<double> ihcal_tower_pt;

  std::vector<int> ohcal_tower_index;
  std::vector<double> ohcal_tower_energy;
  std::vector<double> ohcal_tower_pt;
};

class RandomConeMaker {
public:
  // Initialize with a cone radius and an optional seed for reproducibility.
  explicit RandomConeMaker(double radius, uint32_t seed = 1);

  void init(RawTowerGeomContainer* geom_hcalin, RawTowerGeomContainer* geom_hcalout);

  // Call this per-event to get a random cone (or supply manual cone_eta/cone_phi)
  // z_vrtx allows for correcting the tower kinematics for the event vertex
  RandomCone generate(
      TowerInfoContainer *cemc_retower,
      TowerInfoContainer *hcalin,
      TowerInfoContainer *hcalout,
      double z_vrtx = 0.0,
      bool save_tower_info = false,
      std::optional<double> cone_eta = std::nullopt,
      std::optional<double> cone_phi = std::nullopt);

  void setSeed(uint32_t seed);
  void setRadius(double radius);
  void setTimingEThreshold(double e) { m_timing_e_threshold = e; }
  bool isInitialized() const { return m_initialized; }

private:
  static constexpr size_t N_HCAL_TOWERS = CaloGeometry::HCAL_ETA_BINS * CaloGeometry::HCAL_PHI_BINS;

  struct TowerGeomInfo {
    double eta = 0.0;
    double phi = 0.0;
    double z0 = 0.0;
    bool is_valid = false;
  };

  using TowerGeomArray = std::array<TowerGeomInfo, N_HCAL_TOWERS>;

  bool m_initialized = false;
  double m_radius;
  double m_timing_e_threshold = 0.1;  // GeV, as TowerJetInput / JetValidationv3
  static constexpr double NS_PER_SAMPLE = 17.6;
  double m_radius_sq;
  std::mt19937 m_generator;

  // Detector radii (in cm) from JetUtils
  double m_r_cemc = JetUtils::radius_EM;
  double m_r_hcalin = JetUtils::radius_IH;
  double m_r_hcalout = JetUtils::radius_OH;

  // Distribution for phi: [0, 2pi)
  std::uniform_real_distribution<double> m_phi_dist;

  // Cache the geometries in flat contiguous arrays (indexed by (ieta * HCAL_PHI_BINS + iphi))
  TowerGeomArray m_geom_cemc{};
  TowerGeomArray m_geom_hcalin{};
  TowerGeomArray m_geom_hcalout{};

  // Helper method to process a single calorimeter's towers
  void process_calorimeter(
      TowerInfoContainer *towers,
      size_t calo,  // 0 = EMCal, 1 = IHCal, 2 = OHCal
      const TowerGeomArray &geom_map,
      double detector_radius,
      double cone_eta,
      double cone_phi,
      double z_vrtx,
      double &total_pt,
      double &total_px,
      double &total_py,
      double &total_energy,
      double &calo_energy,
      double &t_sum,
      double &t_e_sum,
      SummedTowerMaker &summed_towers,
      std::vector<int> *tower_indices = nullptr,
      std::vector<double> *tower_energies = nullptr,
      std::vector<double> *tower_pts = nullptr) const;
};
