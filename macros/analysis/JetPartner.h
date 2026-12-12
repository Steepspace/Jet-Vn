// Partner tags of the dijet check (tasks/jet-v2-bias.md, Step 5), shared by Jet-V2 and Jet-V2Overlay.
//
// A jet is tagged in a dphi window if another jet of the same type and radius (passing the caller's cuts) with |deta| >
// deta_min and calibrated pT above a threshold lies in it. Three windows of the same dphi acceptance:
//   b2b   |dphi| > 7pi/8            back to back: true dijets plus random pairs;
//   near  |dphi| < pi/8             the random-pair control: the n = 2 modulation of the UE is the same at dphi = 0 and
//                                   pi, so random pairs (and their in-plane preference) are the same there, while true
//                                   dijets are only back to back; the |deta| gap keeps the near-side partner a distinct jet;
//   perp  ||dphi| - pi/2| < pi/16   perpendicular: random pairs with the opposite plane preference.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>

namespace JetPartner
{
  enum Window : std::uint8_t
  {
    B2B,
    NEAR,
    PERP,
    N_WINDOWS
  };
  inline constexpr std::array<const char *, N_WINDOWS> window_tag = {"b2b", "near", "perp"};
  inline constexpr std::array<const char *, N_WINDOWS> window_label = {"back-to-back (|#Delta#phi| > 7#pi/8)", "near-side (|#Delta#phi| < #pi/8)",
                                                                       "perpendicular (||#Delta#phi| - #pi/2| < #pi/16)"};

  inline constexpr std::array<double, 3> pt_min = {10, 15, 20};  // partner calibrated pT thresholds [GeV]
  inline constexpr size_t n_pt_min = pt_min.size();
  inline constexpr double deta_min = 0.6;
  inline constexpr double b2b_dphi_min = 7 * std::numbers::pi / 8;
  inline constexpr double near_dphi_max = std::numbers::pi / 8;
  inline constexpr double perp_half_width = std::numbers::pi / 16;
  inline constexpr int bins_pair_dphi = 32;  // pair QA: |dphi| in [0, pi]

  inline double abs_dphi(double phi1, double phi2)
  {
    return std::abs(std::remainder(phi1 - phi2, 2 * std::numbers::pi));
  }

  // The window of a pair's |dphi|; N_WINDOWS if none
  inline size_t window(double adphi)
  {
    if (adphi > b2b_dphi_min)
    {
      return B2B;
    }
    if (adphi < near_dphi_max)
    {
      return NEAR;
    }
    if (std::abs(adphi - std::numbers::pi / 2) < perp_half_width)
    {
      return PERP;
    }
    return N_WINDOWS;
  }

  // Highest partner pT of jet j in each window (-1: none), over the jets k != j with ok(k) and |deta| > deta_min;
  // visit(k, |dphi|) is called for each of them (pair QA)
  template <typename Ok, typename Visit>
  std::array<double, N_WINDOWS> best_partner(size_t j, const std::vector<double> &pt, const std::vector<double> &eta, const std::vector<double> &phi, Ok ok,
                                             Visit visit)
  {
    std::array<double, N_WINDOWS> best{};
    best.fill(-1);
    for (size_t k = 0; k < pt.size(); ++k)
    {
      if (k == j || !ok(k) || !(std::abs(eta[j] - eta[k]) > deta_min))
      {
        continue;
      }
      const double adphi = abs_dphi(phi[j], phi[k]);
      visit(k, adphi);
      const size_t w = window(adphi);
      if (w != N_WINDOWS && pt[k] > best[w])
      {
        best[w] = pt[k];
      }
    }
    return best;
  }
}  // namespace JetPartner
