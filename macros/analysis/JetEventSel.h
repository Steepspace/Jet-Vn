// Event and jet cuts shared by the jet analysis macros (Jet-V2, Jet-RCone; tasks/jet-random-cone-fakes.md)
//
//   CaloMBDCut   the Calo-MBD consistency cut: total calo energy within sigma_cut standard deviations of its mean at
//                the event's total MBD charge, from h2TotalCaloE_MBD of the run's event_qa file
//   read_csv     CSV rows without the '#' comment lines; the first row is the header
//   read_timing  the jet timing correction f(x) (one row per radius covering the whole centrality range) and the single
//                timing window per radius (the pt_lo = pt_hi = -1 rows), tasks/jet-dijet-timing-iter.md
//   time_corr    t_corr = t - t0 - f(clamp(x, x_lo, x_hi)), x the jet's OHCal energy fraction; NaN if t, t0 or x is
//                not finite
//
// Header only: each macro is its own executable and includes it once.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <TFile.h>
#include <TH2.h>
#include <TProfile.h>

namespace JetEventSel
{
  // "none" or empty: an optional input that is not given
  inline bool is_none(const std::string &s)
  {
    return s.empty() || s == "none";
  }

  // ------------------------------------------------------------------
  // Calo-MBD consistency cut
  // ------------------------------------------------------------------
  class CaloMBDCut
  {
   public:
    void load(const std::string &calo_mbd_file, double sigma_cut)
    {
      m_sigma_cut = sigma_cut;
      if (calo_mbd_file.empty() || !std::filesystem::exists(calo_mbd_file))
      {
        throw std::runtime_error(std::format("Calo-MBD file does not exist: '{}'", calo_mbd_file));
      }

      std::unique_ptr<TFile> tfile(TFile::Open(calo_mbd_file.c_str(), "READ"));
      if (!tfile || tfile->IsZombie())
      {
        throw std::runtime_error(std::format("Could not open Calo-MBD file: {}", calo_mbd_file));
      }

      auto *h2 = dynamic_cast<TH2 *>(tfile->Get("h2TotalCaloE_MBD"));
      if (!h2)
      {
        throw std::runtime_error(std::format("h2TotalCaloE_MBD not found in {}", calo_mbd_file));
      }

      TProfile *pfx = h2->ProfileX("pfx_calo_mbd_cut", 1, -1, "s");
      pfx->SetDirectory(nullptr);
      m_profile.reset(pfx);

      std::cout << std::format("Loaded h2TotalCaloE_MBD from {} (sigma cut: {:.2f})\n", calo_mbd_file, m_sigma_cut);
    }

    // total_energy = EMCal + IHCal + OHCal energy, mbd_total = MBD charge south + north
    bool pass(double total_energy, double mbd_total) const
    {
      if (!m_profile)
      {
        throw std::runtime_error("CaloMBDCut::pass called before load");
      }
      const int bin = m_profile->FindBin(mbd_total);
      if (bin < 1 || bin > m_profile->GetNbinsX())
      {
        return false;
      }
      const double mean = m_profile->GetBinContent(bin);
      const double sigma = m_profile->GetBinError(bin);
      return sigma > 0.0 && std::abs(total_energy - mean) <= m_sigma_cut * sigma;
    }

    double sigma_cut() const { return m_sigma_cut; }

   private:
    std::unique_ptr<TProfile> m_profile;
    double m_sigma_cut{3.5};
  };

  // ------------------------------------------------------------------
  // CSV
  // ------------------------------------------------------------------
  using CsvRows = std::vector<std::vector<std::string>>;

  // CSV rows without the '#' comment lines; the first row is the header, every row must have as many fields
  inline CsvRows read_csv(const std::string &path)
  {
    std::ifstream file(path);
    if (!file)
    {
      throw std::runtime_error(std::format("Could not open {}", path));
    }
    CsvRows rows;
    std::string line;
    while (std::getline(file, line))
    {
      if (!line.empty() && line.back() == '\r')
      {
        line.pop_back();
      }
      if (line.empty() || line[0] == '#')
      {
        continue;
      }
      std::vector<std::string> fields;
      std::stringstream ss(line);
      std::string field;
      while (std::getline(ss, field, ','))
      {
        fields.push_back(field);
      }
      if (!rows.empty() && fields.size() != rows[0].size())
      {
        throw std::runtime_error(std::format("Row {} of {} has {} fields, expected {}", rows.size(), path, fields.size(), rows[0].size()));
      }
      rows.push_back(std::move(fields));
    }
    if (rows.size() < 2)
    {
      throw std::runtime_error(std::format("No rows in {}", path));
    }
    return rows;
  }

  // ------------------------------------------------------------------
  // Jet timing
  // ------------------------------------------------------------------
  inline constexpr size_t N_TIMING_COEF = 5;

  // Timing correction f(x) and single window of one radius
  struct Timing
  {
    double x_lo{0};                         // NOLINT(misc-non-private-member-variables-in-classes)
    double x_hi{0};                         // NOLINT(misc-non-private-member-variables-in-classes)
    std::array<double, N_TIMING_COEF> c{};  // NOLINT(misc-non-private-member-variables-in-classes) f(x) = sum c_i x^i
    double t_lo{0};                         // NOLINT(misc-non-private-member-variables-in-classes)
    double t_hi{0};                         // NOLINT(misc-non-private-member-variables-in-classes)
    bool has_f{false};                      // NOLINT(misc-non-private-member-variables-in-classes)
    bool has_window{false};                 // NOLINT(misc-non-private-member-variables-in-classes)

    bool in_window(double t_corr) const { return std::isfinite(t_corr) && t_corr >= t_lo && t_corr <= t_hi; }
  };

  // One Timing per radius tag, in the order of radius_tags, from the f(x) CSV (columns radius, cent_lo, cent_hi, x_lo,
  // x_hi, c0 ... c4; one row per radius covering [0, cent_max]) and the window CSV (columns radius, pt_lo, pt_hi, t_lo,
  // t_hi; the single window is the pt_lo = pt_hi = -1 row, the per-pT rows are skipped). Both files "none" (or empty):
  // an empty vector (no timing). Only one of them: an error.
  inline std::vector<Timing> read_timing(const std::string &corr_file, const std::string &window_file,
                                         const std::vector<std::string> &radius_tags, double cent_max)
  {
    if (is_none(corr_file) && is_none(window_file))
    {
      return {};
    }
    if (is_none(corr_file) || is_none(window_file))
    {
      throw std::runtime_error("The timing cut needs both the timing correction file and the timing window file");
    }

    auto column = [](const CsvRows &rows, const std::string &name, const std::string &path)
    {
      const auto &hdr = rows[0];
      auto it = std::ranges::find(hdr, name);
      if (it == hdr.end())
      {
        throw std::runtime_error(std::format("No column {} in {}", name, path));
      }
      return static_cast<size_t>(it - hdr.begin());
    };
    auto number = [](const std::string &str, const std::string &path)
    {
      try
      {
        return std::stod(str);
      }
      catch (const std::exception &)
      {
        throw std::runtime_error(std::format("Bad number '{}' in {}", str, path));
      }
    };
    auto radius_index = [&radius_tags](const std::string &tag, const std::string &path)
    {
      const auto it = std::ranges::find(radius_tags, tag);
      if (it == radius_tags.end())
      {
        throw std::runtime_error(std::format("Unknown radius {} in {}", tag, path));
      }
      return static_cast<size_t>(it - radius_tags.begin());
    };

    std::vector<Timing> timing(radius_tags.size());

    // f(x)
    {
      const std::string &path = corr_file;
      const CsvRows rows = read_csv(path);
      const size_t i_r = column(rows, "radius", path);
      const size_t i_clo = column(rows, "cent_lo", path);
      const size_t i_chi = column(rows, "cent_hi", path);
      const size_t i_xlo = column(rows, "x_lo", path);
      const size_t i_xhi = column(rows, "x_hi", path);
      std::array<size_t, N_TIMING_COEF> i_c{};
      for (size_t i = 0; i < N_TIMING_COEF; ++i)
      {
        i_c[i] = column(rows, std::format("c{}", i), path);
      }
      for (size_t row = 1; row < rows.size(); ++row)
      {
        const auto &f = rows[row];
        const size_t ir = radius_index(f[i_r], path);
        Timing &tm = timing[ir];
        if (tm.has_f)
        {
          throw std::runtime_error(std::format("Two rows for {} in {}: one 0-{}% f(x) per radius is expected", radius_tags[ir], path, cent_max));
        }
        if (number(f[i_clo], path) > 0 || number(f[i_chi], path) < cent_max)
        {
          throw std::runtime_error(std::format("Row {} of {} does not cover 0-{}%: one 0-{}% f(x) per radius is expected", row, path, cent_max, cent_max));
        }
        tm.x_lo = number(f[i_xlo], path);
        tm.x_hi = number(f[i_xhi], path);
        if (!(tm.x_lo < tm.x_hi))
        {
          throw std::runtime_error(std::format("Row {} of {}: x_lo {} must be below x_hi {}", row, path, tm.x_lo, tm.x_hi));
        }
        for (size_t i = 0; i < N_TIMING_COEF; ++i)
        {
          tm.c[i] = number(f[i_c[i]], path);
        }
        tm.has_f = true;
      }
    }

    // single window
    {
      const std::string &path = window_file;
      const CsvRows rows = read_csv(path);
      const size_t i_r = column(rows, "radius", path);
      const size_t i_plo = column(rows, "pt_lo", path);
      const size_t i_phi = column(rows, "pt_hi", path);
      const size_t i_tlo = column(rows, "t_lo", path);
      const size_t i_thi = column(rows, "t_hi", path);
      for (size_t row = 1; row < rows.size(); ++row)
      {
        const auto &f = rows[row];
        if (number(f[i_plo], path) != -1 || number(f[i_phi], path) != -1)
        {
          continue;  // a per-pT window
        }
        const size_t ir = radius_index(f[i_r], path);
        Timing &tm = timing[ir];
        if (tm.has_window)
        {
          throw std::runtime_error(std::format("Two single windows (pt_lo = pt_hi = -1) for {} in {}", radius_tags[ir], path));
        }
        tm.t_lo = number(f[i_tlo], path);
        tm.t_hi = number(f[i_thi], path);
        if (!(tm.t_lo < tm.t_hi))
        {
          throw std::runtime_error(std::format("Row {} of {}: t_lo {} must be below t_hi {}", row, path, tm.t_lo, tm.t_hi));
        }
        tm.has_window = true;
      }
    }

    for (size_t ir = 0; ir < radius_tags.size(); ++ir)
    {
      const Timing &tm = timing[ir];
      if (!tm.has_f)
      {
        throw std::runtime_error(std::format("No timing correction for {} in {}", radius_tags[ir], corr_file));
      }
      if (!tm.has_window)
      {
        throw std::runtime_error(std::format("No single timing window for {} in {}", radius_tags[ir], window_file));
      }
      std::cout << std::format("Timing {}: f x in [{:.3f}, {:.3f}], c = {:.4f} {:.4f} {:.4f} {:.4f} {:.4f}; window [{:.4f}, {:.4f}] ns\n",
                               radius_tags[ir], tm.x_lo, tm.x_hi, tm.c[0], tm.c[1], tm.c[2], tm.c[3], tm.c[4], tm.t_lo, tm.t_hi);
    }
    return timing;
  }

  // t_corr = t - t0 - f(clamp(x, x_lo, x_hi)); NaN if t, t0 or x is not finite
  inline double time_corr(const Timing &tm, double t, double x, double t0)
  {
    if (!std::isfinite(t) || !std::isfinite(x) || !std::isfinite(t0))
    {
      return std::numeric_limits<double>::quiet_NaN();
    }
    const double xc = std::clamp(x, tm.x_lo, tm.x_hi);
    double f = 0;
    for (size_t i = N_TIMING_COEF; i-- > 0;)
    {
      f = f * xc + tm.c[i];
    }
    return t - t0 - f;
  }
}  // namespace JetEventSel
