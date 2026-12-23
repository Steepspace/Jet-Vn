// Legacy jet energy scale calibration, for objects without a stored calibrated pT (random cones); shared by the jet macros
// (Jet-RCone, Jet-JES)
//
// The method of JetCalib (coresoftware offline/packages/jetbase/JetCalib.cc) with the z and eta dependent calibration, as the
// jets of the f4a trees: calibrated pT = f(raw pT), f the TF1 JES_Calib_Func_R0X_Z<iz>[_Eta<ie>] of the CDB file
// JES_Calib_Default.
//
//   default_file  the JES file the f4a_bkgsub (data) and f4a_bkgsub_mc trees were made with
//   LegacyJES     load(file, radii), then calib(ir, pt, zvtx, eta), ir the index in radii
//   closes        whether a recomputed jet pT agrees with the stored pt_calib: every macro that calibrates cones should check
//                 this on its jets, which shows that the file and the method are those of the trees
//
// f has poles at negative pT: only calibrate pT > 0.
//
// Header only: each macro is its own executable and includes it once.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <TF1.h>
#include <TFile.h>

namespace JetJESCalib
{
  // Every Run 3 Au+Au run (12-08-26 production log) and the MC of 12-21-26 (HIJING, embedded and p+p logs)
  inline constexpr const char *default_file =
      "/cvmfs/sphenix.sdcc.bnl.gov/calibrations/sphnxpro/cdb/JES_Calib_Default/0b/08/0b0822d756de4bfc5c3793e6db0716c4_JES_Calib_Default_47289-53864_v6.root";

  // 5 z bins (|z| < 30, -60 - -30, 30 - 60, |z| > 60 cm, no vertex) x 4 eta bins (z bins 0-2 only, R <= 0.4)
  inline constexpr size_t n_z = 5;
  inline constexpr size_t n_eta = 4;
  inline constexpr size_t n_z_eta = 3;
  inline constexpr double r_eta_max = 0.4;

  // relative tolerance of closes()
  inline constexpr double closure_tol = 1e-5;

  inline bool closes(double recalib, double pt_calib)
  {
    return std::abs(recalib - pt_calib) <= closure_tol * std::abs(pt_calib);
  }

  // JetCalib.cc getZvrtxBin (z < -900: no vertex)
  inline size_t z_bin(float zvtx)
  {
    if (zvtx >= -60.0 && zvtx < -30.0)
    {
      return 1;
    }
    if (zvtx >= -30.0 && zvtx < 30.0)
    {
      return 0;
    }
    if (zvtx >= 30.0 && zvtx < 60)
    {
      return 2;
    }
    if ((zvtx < -60.0 && zvtx >= -900) || (zvtx >= 60.0 && zvtx < 900))
    {
      return 3;
    }
    if (zvtx < -900)
    {
      return 4;
    }
    return 0;
  }

  // JetCalib.cc getEtaBin: quarters of the z-bin eta range. JetCalib evaluates each expression in double and stores it in
  // float; the explicit casts keep exactly that rounding
  inline size_t eta_bin(size_t iz, float eta, float radius)
  {
    float eta_low = 0;
    float eta_high = 0;
    if (iz == 0)
    {
      eta_low = static_cast<float>(-1.2 + radius);
      eta_high = static_cast<float>(1.2 - radius);
    }
    else if (iz == 1)
    {
      eta_low = static_cast<float>(-0.95 + radius);
      eta_high = static_cast<float>(1.25 - radius);
    }
    else if (iz == 2)
    {
      eta_low = static_cast<float>(-1.25 + radius);
      eta_high = static_cast<float>(0.95 - radius);
    }
    else
    {
      return 0;
    }
    const auto threshold1 = static_cast<float>(eta_low + ((eta_high - eta_low) / 4.0));
    const auto threshold2 = static_cast<float>(eta_low + ((eta_high - eta_low) / 2.0));
    const auto threshold3 = static_cast<float>(eta_low + (3.0 * (eta_high - eta_low) / 4.0));
    if (eta < threshold1)
    {
      return 0;
    }
    if (eta < threshold2)
    {
      return 1;
    }
    if (eta < threshold3)
    {
      return 2;
    }
    return 3;
  }

  class LegacyJES
  {
   public:
    // The functions per radius, z bin and eta bin, as JetCalib::initLegacyCalib: Z<iz>_Eta<ie> for z bins 0-2 (R <= 0.4),
    // Z<iz> for the others (JetCalib uses eta bin 0 there; the same function is put in every eta bin)
    void load(const std::string &jes_file, const std::vector<double> &radii)
    {
      std::unique_ptr<TFile> file(TFile::Open(jes_file.c_str(), "READ"));
      if (!file || file->IsZombie())
      {
        throw std::runtime_error(std::format("Could not open the JES file {}", jes_file));
      }
      m_radii = radii;
      m_funcs.assign(radii.size(), {});
      for (size_t ir = 0; ir < radii.size(); ++ir)
      {
        const std::string base = std::format("JES_Calib_Func_R0{}", std::lround(radii[ir] * 10));
        for (size_t iz = 0; iz < n_z; ++iz)
        {
          for (size_t ie = 0; ie < n_eta; ++ie)
          {
            const std::string name = (iz < n_z_eta && radii[ir] <= r_eta_max) ? std::format("{}_Z{}_Eta{}", base, iz, ie) : std::format("{}_Z{}", base, iz);
            if (!m_owned.contains(name))
            {
              auto *func = file->Get<TF1>(name.c_str());
              if (func == nullptr)
              {
                throw std::runtime_error(std::format("Could not find the JES function {} in {}", name, jes_file));
              }
              m_owned[name].reset(func);
            }
            m_funcs[ir][iz][ie] = m_owned.at(name).get();
          }
        }
      }
    }

    bool loaded() const { return !m_funcs.empty(); }

    // Calibrated pT of a jet (or cone) of raw pT pt at eta and the event vertex, as JetCalib::doCalibration (in float: Jet
    // holds float pT and eta)
    float calib(size_t ir, float pt, float zvtx, float eta) const
    {
      const size_t iz = z_bin(zvtx);
      const size_t ie = iz < n_z_eta ? eta_bin(iz, eta, static_cast<float>(m_radii[ir])) : 0;
      return static_cast<float>(m_funcs[ir][iz][ie]->Eval(pt));
    }

   private:
    using Funcs = std::array<std::array<TF1 *, n_eta>, n_z>;
    std::vector<double> m_radii;
    std::vector<Funcs> m_funcs;                           // per radius
    std::map<std::string, std::unique_ptr<TF1>> m_owned;  // by name
  };
}  // namespace JetJESCalib
