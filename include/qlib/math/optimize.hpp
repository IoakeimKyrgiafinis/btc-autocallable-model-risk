#pragma once
#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace qlib::math {

struct OptimResult {
    Eigen::VectorXd x;
    double fx{};
    int iterations{};
    bool converged{};
};

// Nelder-Mead simplex minimiser with standard coefficients (1, 2, 0.5, 0.5).
// Derivative-free: good for small, possibly non-smooth objectives.
template <class F>
OptimResult nelder_mead(F&& f, const Eigen::VectorXd& x0, double step = 0.5, int max_iter = 2000,
                        double ftol = 1e-14, double xtol = 1e-10) {
    const Eigen::Index n = x0.size();
    std::vector<Eigen::VectorXd> s(static_cast<std::size_t>(n + 1), x0);
    std::vector<double> fs(static_cast<std::size_t>(n + 1));
    for (Eigen::Index i = 0; i < n; ++i) s[static_cast<std::size_t>(i + 1)](i) += step;
    for (std::size_t i = 0; i < s.size(); ++i) fs[i] = f(s[i]);

    std::vector<std::size_t> idx(s.size());
    int it = 0;
    bool converged = false;
    for (; it < max_iter; ++it) {
        std::iota(idx.begin(), idx.end(), std::size_t{0});
        std::sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) { return fs[a] < fs[b]; });
        const std::size_t best = idx.front();
        const std::size_t worst = idx.back();
        const std::size_t second_worst = idx[idx.size() - 2];

        double size = 0.0;
        for (std::size_t i = 1; i < idx.size(); ++i) size = std::max(size, (s[idx[i]] - s[best]).norm());
        if (fs[worst] - fs[best] <= ftol * (std::abs(fs[best]) + 1e-300) || size < xtol) {
            converged = true;
            break;
        }

        Eigen::VectorXd c = Eigen::VectorXd::Zero(n);
        for (std::size_t i = 0; i + 1 < idx.size(); ++i) c += s[idx[i]];
        c /= static_cast<double>(n);

        const Eigen::VectorXd xr = c + (c - s[worst]);
        const double fr = f(xr);
        if (fr < fs[best]) {
            const Eigen::VectorXd xe = c + 2.0 * (c - s[worst]);
            const double fe = f(xe);
            if (fe < fr) { s[worst] = xe; fs[worst] = fe; }
            else { s[worst] = xr; fs[worst] = fr; }
        } else if (fr < fs[second_worst]) {
            s[worst] = xr;
            fs[worst] = fr;
        } else {
            const bool outside = fr < fs[worst];
            const Eigen::VectorXd xc = outside ? Eigen::VectorXd(c + 0.5 * (xr - c))
                                               : Eigen::VectorXd(c + 0.5 * (s[worst] - c));
            const double fc = f(xc);
            if (fc < std::min(fr, fs[worst])) {
                s[worst] = xc;
                fs[worst] = fc;
            } else {
                for (std::size_t i = 1; i < idx.size(); ++i) {
                    const std::size_t k = idx[i];
                    s[k] = s[best] + 0.5 * (s[k] - s[best]);
                    fs[k] = f(s[k]);
                }
            }
        }
    }
    const auto b = static_cast<std::size_t>(std::min_element(fs.begin(), fs.end()) - fs.begin());
    return {s[b], fs[b], it, converged};
}

// Levenberg-Marquardt for least squares min ||r(x)||^2 with a forward-difference
// Jacobian. Each step solves (J'J + lambda diag(J'J)) dx = -J'r with Eigen's LDLT.
template <class R>
OptimResult levenberg_marquardt(R&& residuals, Eigen::VectorXd x, int max_iter = 100,
                                double tol = 1e-12, double fd_step = 1e-6) {
    Eigen::VectorXd r = residuals(x);
    double cost = r.squaredNorm();
    double lambda = 1e-3;
    int it = 0;
    bool converged = false;

    for (; it < max_iter && !converged; ++it) {
        Eigen::MatrixXd J(r.size(), x.size());
        for (Eigen::Index j = 0; j < x.size(); ++j) {
            const double h = fd_step * std::max(1.0, std::abs(x(j)));
            Eigen::VectorXd xp = x;
            xp(j) += h;
            J.col(j) = (residuals(xp) - r) / h;
        }
        const Eigen::MatrixXd A = J.transpose() * J;
        const Eigen::VectorXd g = J.transpose() * r;

        bool improved = false;
        for (int tries = 0; tries < 12; ++tries) {
            Eigen::MatrixXd M = A;
            M.diagonal().array() += lambda * (A.diagonal().array() + 1e-12);
            const Eigen::VectorXd dx = M.ldlt().solve(-g);
            const Eigen::VectorXd xn = x + dx;
            const Eigen::VectorXd rn = residuals(xn);
            const double cn = rn.squaredNorm();
            if (std::isfinite(cn) && cn < cost) {
                const double prev = cost;
                x = xn;
                r = rn;
                cost = cn;
                lambda = std::max(lambda / 3.0, 1e-12);
                improved = true;
                if (dx.norm() < tol * (x.norm() + tol) || prev - cost < tol * prev) converged = true;
                break;
            }
            lambda *= 4.0;
        }
        if (!improved) {
            converged = true; // no descent direction left at this tolerance
        }
    }
    return {x, cost, it, converged};
}

} // namespace qlib::math
