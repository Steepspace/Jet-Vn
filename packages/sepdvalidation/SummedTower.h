#pragma once

#include "geometry_constants.h"

#include <array>
#include <cstddef>
#include <limits>
#include <vector>

// Summed 0.1 x 0.1 tower (tasks/jet-leading-tower.md): the towers of a jet or a cone at the same (ieta, iphi) of the
// HCal grid, added over the EMCal (retowered), IHCal and OHCal. Signed: negative (over-subtracted) towers are included.
struct SummedTower
{
  int index{-1};                                       // ieta * HCAL_PHI_BINS + iphi; -1 if there is none
  double pt{std::numeric_limits<double>::quiet_NaN()};  // sum of the vertex-corrected tower E / cosh(eta) [GeV]
  double e{std::numeric_limits<double>::quiet_NaN()};   // sum of the tower E [GeV]
  std::array<double, 3> calo_e{std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN(),
                               std::numeric_limits<double>::quiet_NaN()};  // E per layer: EMCal, IHCal, OHCal [GeV]
};

// Adds the towers of one jet or cone and finds the highest-pT summed tower. clear() before the next jet or cone.
class SummedTowerMaker
{
 public:
  // idx = ieta * HCAL_PHI_BINS + iphi; calo: 0 = EMCal, 1 = IHCal, 2 = OHCal
  void add(std::size_t idx, std::size_t calo, double e, double pt)
  {
    SummedTower &t = m_towers.at(idx);
    if (t.index < 0)
    {
      t = {static_cast<int>(idx), 0, 0, {}};
      m_used.push_back(idx);
    }
    t.pt += pt;
    t.e += e;
    t.calo_e.at(calo) += e;
  }

  // The summed tower with the highest pT; index -1 and NaN if no tower was added
  SummedTower leading() const
  {
    SummedTower lead;
    for (std::size_t idx : m_used)
    {
      if (lead.index < 0 || m_towers[idx].pt > lead.pt)
      {
        lead = m_towers[idx];
      }
    }
    return lead;
  }

  void clear()
  {
    for (std::size_t idx : m_used)
    {
      m_towers[idx] = SummedTower{};
    }
    m_used.clear();
  }

 private:
  static constexpr std::size_t N_TOWERS = static_cast<std::size_t>(CaloGeometry::HCAL_ETA_BINS) * CaloGeometry::HCAL_PHI_BINS;

  std::array<SummedTower, N_TOWERS> m_towers{};
  std::vector<std::size_t> m_used;  // indices with at least one tower
};
