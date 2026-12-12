// Hard-core requirement of the fake-jet check (tasks/jet-v2-bias.md, Step 3), shared by Jet-V2 and Jet-V2Overlay.
//
// A jet passes a threshold if its leading constituent tower is at or above it. The tower is lead_pt_<jet>_<r> of the
// trees (JetValidationv3, set_do_lead_constituent): the highest vertex-corrected tower pT among the jet's constituents
// after the UE subtraction, in one calorimeter layer (lead_calo: 0 EMCal retowered to 0.1 x 0.1, 1 IHCal, 2 OHCal). A
// jet without a valid constituent tower (lead_pt NaN, lead_calo -1) passes no threshold.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace JetCore
{
  inline constexpr std::array<double, 4> lead_pt_min = {3, 4, 5, 6};  // leading-tower pT thresholds [GeV]
  inline constexpr size_t n_lead_pt_min = lead_pt_min.size();
  static_assert(std::ranges::is_sorted(lead_pt_min), "the fill loops stop at the first threshold not passed");

  // QA axis of the leading-tower pT: 0.25 GeV bins, 0 - 50 GeV
  inline constexpr int bins_lead_pt = 200;
  inline constexpr double lead_pt_max = 50;

  // Calorimeter layer of the leading tower (lead_calo)
  inline constexpr size_t n_calo = 3;
  inline constexpr std::array<const char *, n_calo> calo_tag = {"emcal", "ihcal", "ohcal"};
  inline constexpr std::array<const char *, n_calo> calo_label = {"EMCal", "IHCal", "OHCal"};

  inline bool passes(double lead_pt, size_t i)
  {
    return std::isfinite(lead_pt) && lead_pt >= lead_pt_min[i];
  }

  // The calo layer index of a lead_calo value; n_calo if none
  inline size_t calo(int lead_calo)
  {
    return (lead_calo >= 0 && static_cast<size_t>(lead_calo) < n_calo) ? static_cast<size_t>(lead_calo) : n_calo;
  }
}  // namespace JetCore
