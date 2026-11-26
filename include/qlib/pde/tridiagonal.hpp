#pragma once
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace qlib::pde {

// O(n) Thomas algorithm for a[i] x[i-1] + b[i] x[i] + c[i] x[i+1] = rhs[i].
// Scratch space is allocated once, so repeated solves in the time loop do not
// allocate. Stable without pivoting for diagonally dominant systems, which the
// implicit/Crank-Nicolson operators here are.
class TridiagonalSolver {
public:
    explicit TridiagonalSolver(std::size_t n) : c_prime_(n), d_prime_(n) {}

    void solve(std::span<const double> a, std::span<const double> b, std::span<const double> c,
               std::span<const double> rhs, std::span<double> x) {
        const std::size_t n = b.size();
        if (n == 0) return;
        if (n > c_prime_.size()) throw std::invalid_argument("Tridiagonal system larger than workspace.");

        c_prime_[0] = c[0] / b[0];
        d_prime_[0] = rhs[0] / b[0];
        for (std::size_t i = 1; i < n; ++i) {
            const double denom = b[i] - a[i] * c_prime_[i - 1];
            c_prime_[i] = (i + 1 < n) ? c[i] / denom : 0.0;
            d_prime_[i] = (rhs[i] - a[i] * d_prime_[i - 1]) / denom;
        }
        x[n - 1] = d_prime_[n - 1];
        for (std::size_t i = n - 1; i-- > 0;) x[i] = d_prime_[i] - c_prime_[i] * x[i + 1];
    }

private:
    std::vector<double> c_prime_;
    std::vector<double> d_prime_;
};

} // namespace qlib::pde
