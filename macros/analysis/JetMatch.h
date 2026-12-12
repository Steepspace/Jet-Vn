// Truth-reco jet matching shared by the MC jet macros (Jet-JES, Jet-V2Overlay)
//
//   delta_phi    phi1 - phi2 in [-pi, pi)
//   delta_r      sqrt(Delta eta^2 + Delta phi^2)
//   closest_free the closest reco jet not yet used to (eta, phi), and its Delta R
//   match        greedy one-to-one matching: the truth jets, in the caller's order (e.g. decreasing pT), each take the
//                closest free reco jet if it is within dr_max
//
// Header only: each macro is its own executable and includes it once.
#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <optional>
#include <utility>
#include <vector>

namespace JetMatch
{
  // phi1 - phi2 in [-pi, pi)
  inline double delta_phi(double phi1, double phi2)
  {
    double dphi = std::fmod(phi1 - phi2 + std::numbers::pi, 2 * std::numbers::pi);
    if (dphi < 0)
    {
      dphi += 2 * std::numbers::pi;
    }
    return dphi - std::numbers::pi;
  }

  inline double delta_r(double eta1, double phi1, double eta2, double phi2)
  {
    return std::hypot(eta1 - eta2, delta_phi(phi1, phi2));
  }

  // The closest reco jet with used[j] false to (eta, phi), and its Delta R; nullopt if every reco jet is used. Ties go
  // to the lower index.
  inline std::optional<std::pair<size_t, double>> closest_free(double eta, double phi, const std::vector<double> &reco_eta,
                                                               const std::vector<double> &reco_phi, const std::vector<bool> &used)
  {
    double dr_best = std::numeric_limits<double>::max();
    std::optional<size_t> best;
    for (size_t j = 0; j < reco_eta.size(); ++j)
    {
      if (used[j])
      {
        continue;
      }
      const double dr = delta_r(eta, phi, reco_eta[j], reco_phi[j]);
      if (dr < dr_best)
      {
        dr_best = dr;
        best = j;
      }
    }
    if (!best)
    {
      return std::nullopt;
    }
    return std::make_pair(*best, dr_best);
  }

  // Result of match, indexed by the truth jet index in the event (truth jets not in the order: -1) and by the reco jet
  // index (reco_match)
  struct Result
  {
    std::vector<int> match;          // NOLINT(misc-non-private-member-variables-in-classes) matched reco jet, -1: none
    std::vector<int> closest;        // NOLINT(misc-non-private-member-variables-in-classes) closest free reco jet tried, -1: none free
    std::vector<double> closest_dr;  // NOLINT(misc-non-private-member-variables-in-classes) its Delta R (-1: none)
    std::vector<int> reco_match;     // NOLINT(misc-non-private-member-variables-in-classes) matched truth jet of each reco jet, -1: none
  };

  // Greedy one-to-one matching. The truth jets in order (indices into truth_eta / truth_phi) each take the closest reco
  // jet not used yet, if its Delta R < dr_max. used (size of the reco jets): on input the reco jets that may not be
  // matched (e.g. E <= 0), on return also the matched ones. The buffers of res are reused.
  inline void match(const std::vector<size_t> &order, const std::vector<double> &truth_eta, const std::vector<double> &truth_phi,
                    const std::vector<double> &reco_eta, const std::vector<double> &reco_phi, double dr_max, std::vector<bool> &used,
                    Result &res)
  {
    res.match.assign(truth_eta.size(), -1);
    res.closest.assign(truth_eta.size(), -1);
    res.closest_dr.assign(truth_eta.size(), -1);
    res.reco_match.assign(reco_eta.size(), -1);
    for (size_t idx : order)
    {
      const auto closest = closest_free(truth_eta[idx], truth_phi[idx], reco_eta, reco_phi, used);
      if (!closest)
      {
        continue;
      }
      const auto [j, dr] = *closest;
      res.closest[idx] = static_cast<int>(j);
      res.closest_dr[idx] = dr;
      if (dr >= dr_max)
      {
        continue;
      }
      used[j] = true;
      res.match[idx] = static_cast<int>(j);
      res.reco_match[j] = static_cast<int>(idx);
    }
  }
}  // namespace JetMatch
