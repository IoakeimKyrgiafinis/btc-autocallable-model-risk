#pragma once
#include "qlib/vol/ssvi_surface.hpp"

namespace qlib::vol {

// Interface shared by the PDE, Monte Carlo and LSV calibration code:
// sigma(S, t) as seen from today (t = 0).
class LocalVolSurface {
public:
    virtual ~LocalVolSurface() = default;
    [[nodiscard]] virtual double local_vol(double spot, double t) const = 0;
};

class FlatVol final : public LocalVolSurface {
public:
    explicit FlatVol(double sigma);
    [[nodiscard]] double local_vol(double, double) const override { return sigma_; }

private:
    double sigma_;
};

// Dupire local vol computed analytically from an SSVI surface:
//   sigma_loc^2(K, T) = (dw/dT) / g(k),  k = ln(K / F_T),
// where g is Gatheral's butterfly density factor. Because SSVI is smooth in k
// there is no finite differencing of noisy option prices.
class DupireLocalVol final : public LocalVolSurface {
public:
    DupireLocalVol(SSVISurface surface, double spot, double rate, double dividend);

    [[nodiscard]] double local_vol(double spot, double t) const override;
    [[nodiscard]] const SSVISurface& surface() const noexcept { return surface_; }
    [[nodiscard]] double spot() const noexcept { return spot_; }

private:
    SSVISurface surface_;
    double spot_;
    double rate_;
    double dividend_;
};

} // namespace qlib::vol
