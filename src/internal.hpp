#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include "segslope/segslope.hpp"

namespace segslope::detail {

/// xoshiro256++ seeded by splitmix64; every task gets its own stream.
class Rng {
    std::uint64_t s_[4];
    static std::uint64_t mix(std::uint64_t& z) {
        std::uint64_t r = (z += 0x9e3779b97f4a7c15ULL);
        r = (r ^ (r >> 30)) * 0xbf58476d1ce4e5b9ULL;
        r = (r ^ (r >> 27)) * 0x94d049bb133111ebULL;
        return r ^ (r >> 31);
    }
    static std::uint64_t rotl(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
public:
    Rng(std::uint64_t seed, std::uint64_t stream) {
        std::uint64_t a = seed, b = stream ^ 0xd1b54a32d192ed03ULL;
        std::uint64_t z = mix(a) ^ rotl(mix(b), 17);
        for (auto& v : s_) v = mix(z);
    }
    std::uint64_t next() {
        const std::uint64_t r = rotl(s_[0] + s_[3], 23) + s_[0], t = s_[1] << 17;
        s_[2] ^= s_[0]; s_[3] ^= s_[1]; s_[1] ^= s_[2]; s_[0] ^= s_[3];
        s_[2] ^= t; s_[3] = rotl(s_[3], 45);
        return r;
    }
    double uniform() { return (double(next() >> 11) + 0.5) * 0x1.0p-53; }
    /// Unbiased integer in [0, n).
    std::size_t below(std::size_t n) {
        const std::uint64_t m = n, lim = (0 - m) % m;
        std::uint64_t r;
        do r = next(); while (r < lim);
        return std::size_t(r % m);
    }
    template <class T> void shuffle(T* v, std::size_t n) {
        for (std::size_t i = n; i > 1; --i) std::swap(v[i - 1], v[below(i)]);
    }
};

/// Dynamic parallel loop; f(i) must write only to its own slot.
template <class F> void parallel_for(std::size_t n, unsigned threads, F&& f) {
    unsigned k = threads ? threads : std::max(1u, std::thread::hardware_concurrency());
    k = unsigned(std::min<std::size_t>(k, n));
    if (k <= 1) { for (std::size_t i = 0; i < n; ++i) f(i); return; }
    std::atomic<std::size_t> next{0};
    std::exception_ptr err;
    std::mutex mu;
    auto work = [&] {
        try { for (std::size_t i; (i = next.fetch_add(1)) < n;) f(i); }
        catch (...) { std::lock_guard<std::mutex> g(mu); if (!err) err = std::current_exception(); next = n; }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < k; ++t) pool.emplace_back(work);
    work();
    for (auto& t : pool) t.join();
    if (err) std::rethrow_exception(err);
}

/// Linear-interpolation quantile (numpy default / R type 7).
inline double quantile(std::vector<double> v, double q) {
    if (v.empty()) throw std::invalid_argument("quantile of empty sample");
    const double h = q * double(v.size() - 1);
    const std::size_t k = std::size_t(h);
    std::nth_element(v.begin(), v.begin() + k, v.end());
    const double lo = v[k];
    if (k + 1 >= v.size()) return lo;
    const double hi = *std::min_element(v.begin() + k + 1, v.end());
    return lo + (h - double(k)) * (hi - lo);
}
inline double dot(const double* a, const double* b, std::size_t n) {
    double s = 0;
#pragma omp simd reduction(+ : s)
    for (std::size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
inline void axpy(double w, const double* a, double* b, std::size_t n) {
#pragma omp simd
    for (std::size_t i = 0; i < n; ++i) b[i] += w * a[i];
}
inline void require(bool ok, const char* msg) { if (!ok) throw std::invalid_argument(msg); }

/// Eigendecomposition of a symmetric matrix, eigenvalues descending; V holds vectors in columns.
std::vector<double> eigh(Matrix A, Matrix* V);
/// Lower Cholesky factor; throws if not positive definite.
Matrix cholesky(const Matrix& A);
std::vector<double> solve_spd(const Matrix& A, std::vector<double> b);
double chi2_sf(double x, double df);
Matrix take_rows(const Matrix& X, const std::vector<std::size_t>& idx);
int count_levels(const std::vector<int>& g);
}  // namespace segslope::detail
