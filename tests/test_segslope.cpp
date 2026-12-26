#include <cmath>
#include <cstdio>
#include <random>
#include <tuple>
#include "../src/internal.hpp"
using namespace segslope;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
static bool near(double a, double b, double t = 1e-9) { return std::abs(a - b) <= t; }

// Exhaustive optimum over all partitions, used as an oracle for the dynamic program.
struct Oracle {
    const std::vector<double>&x, &y, &tau; std::size_t lo, hi; int bad = 1 << 20, cnt = 0; double sse = 0;
    void go(std::size_t s, int b, int c, double e) {
        if (s == y.size()) { if (std::tie(b, c) < std::tie(bad, cnt) || (b == bad && c == cnt && e < sse)) { bad = b; cnt = c; sse = e; } return; }
        for (std::size_t L = lo; L <= hi && s + L <= y.size(); ++L) {
            double mx = 0, my = 0, xy = 0, xx = 0, r2 = 0; bool ok = true;
            for (std::size_t g = s; g < s + L; ++g) { mx += x[g] / double(L); my += y[g] / double(L); }
            for (std::size_t g = s; g < s + L; ++g) { xy += (x[g] - mx) * (y[g] - my); xx += (x[g] - mx) * (x[g] - mx); }
            for (std::size_t g = s; g < s + L; ++g) { double r = y[g] - my - xy / xx * (x[g] - mx); r2 += r * r; ok = ok && std::abs(r) <= tau[g]; }
            if (ok) go(s + L, b, c + 1, e + r2); else if (L == lo) go(s + L, b + 1, c + 1, e + r2);
        }
    }
};

int main() {
    std::mt19937_64 g(1); std::normal_distribution<double> N;
    {   // eigendecomposition: A V = V D, V orthonormal
        const std::size_t n = 23; Matrix A(n, n), V;
        for (std::size_t i = 0; i < n; ++i) for (std::size_t j = 0; j <= i; ++j) A(i, j) = A(j, i) = N(g);
        auto w = detail::eigh(A, &V); auto w2 = detail::eigh(A, nullptr); double e = 0, o = 0;
        for (std::size_t i = 0; i < n; ++i) for (std::size_t j = 0; j < n; ++j) {
            double s = 0, t = 0; for (std::size_t k = 0; k < n; ++k) { s += A(i, k) * V(k, j); t += V(k, i) * V(k, j); }
            e = std::max(e, std::abs(s - V(i, j) * w[j])); o = std::max(o, std::abs(t - (i == j)));
        }
        CHECK(e < 1e-11); CHECK(o < 1e-12); for (std::size_t i = 0; i < n; ++i) CHECK(near(w[i], w2[i], 1e-11));
    }
    CHECK(near(detail::chi2_sf(3.841458820694124, 1), 0.05, 1e-12)); CHECK(near(detail::chi2_sf(2, 10), 0.99634015317265634, 1e-12));
    for (int rep = 0; rep < 200; ++rep) {   // DP equals exhaustive search
        const std::size_t n = 18; std::vector<double> x(n), y(n), t(n);
        for (std::size_t i = 0; i < n; ++i) { x[i] = double(i) * 2 + 0.3 * std::sin(double(i)); y[i] = std::abs(double(i) - 9) + 0.5 * N(g); t[i] = 0.15 + 0.006 * (rep % 100); }
        Oracle o{x, y, t, 3, 9}; o.go(0, 0, 0, 0);
        auto s = segment_curve(x, y, t, 3, 9); int bad = 0; std::size_t next = 0;
        for (auto& q : s) { bad += !q.linear; CHECK(q.first == next); next = q.last + 1; if (q.linear) CHECK(q.delta <= 1 + 1e-9); }
        double sse = 0;
        for (auto& q : s) { double mx = 0, my = 0, xy = 0, xx = 0, yy = 0; for (auto i = q.first; i <= q.last; ++i) { mx += x[i] / double(q.size()); my += y[i] / double(q.size()); }
            for (auto i = q.first; i <= q.last; ++i) { xy += (x[i] - mx) * (y[i] - my); xx += (x[i] - mx) * (x[i] - mx); yy += (y[i] - my) * (y[i] - my); } sse += yy - xy * xy / xx; }
        CHECK(next == n); CHECK(bad == o.bad); CHECK(int(s.size()) == o.cnt); CHECK(near(sse, o.sse, 1e-9));
    }
    {   // Proposition 1: slope = parabolic-weighted mean of first differences
        const std::size_t n = 31; Matrix S(1, n); std::vector<double> x(n); for (std::size_t i = 0; i < n; ++i) { x[i] = 400 + 2.0 * double(i); S(0, i) = N(g); }
        double b = 0, sw = 0, nk = n; for (std::size_t h = 1; h < n; ++h) { double w = 6.0 * double(h) * (nk - double(h)) / (nk * (nk * nk - 1)); sw += w; b += w * (S(0, h) - S(0, h - 1)) / 2.0; }
        CHECK(near(sw, 1)); CHECK(near(segment_slopes(S, x, {{0, n - 1, true, 0}})(0, 0), b, 1e-12));
    }
    Design d; d.na = 4; d.nb = 2; Matrix S(48, 300); std::vector<double> x(300), dose;
    for (std::size_t j = 0; j < 300; ++j) x[j] = double(j);
    for (int i = 0; i < 48; ++i) { d.a.push_back(i / 12); d.b.push_back(i / 6 % 2); dose.push_back(50 * (i / 12)); double u = N(g), v = N(g);
        for (std::size_t j = 0; j < 300; ++j) S(std::size_t(i), j) = std::sin(double(j) / 40) + .1 * u * std::cos(double(j) / 30) + .1 * v * std::sin(double(j) / 25) + .01 * N(g); }
    {   // thread count never changes a result
        auto b1 = credible_band(S, 500, .95, {5, 1}), b2 = credible_band(S, 500, .95, {5, 4}); CHECK(b1.c == b2.c);
        CvOptions o; o.repetitions = 2; o.band_draws = 200; o.pa_permutations = 50;
        auto r1 = cross_validate(S, x, d, dose, o, {5, 1}), r2 = cross_validate(S, x, d, dose, o, {5, 3});
        for (std::size_t q = 0; q < 4; ++q) { CHECK(r1.dose[q].rmse == r2.dose[q].rmse); CHECK(r1.binary[q].accuracy == r2.binary[q].accuracy); }
    }
    {   // PERMANOVA: sums of squares add up; exact size under the null
        int rej = 0; const int sims = 1000;
        for (int s = 0; s < sims; ++s) {
            Matrix T(48, 3); for (auto& v : T.data) v = N(g); for (std::size_t i = 0; i < 48; ++i) T(i, 0) += 5 * (d.a[i] == 0);
            auto p = permanova(T, d, 199, {std::uint64_t(s), 0}); rej += p.b.p <= .05;
            if (!s) { CHECK(near(p.a.ss + p.b.ss + p.ab.ss + p.ss_residual, p.ss_total, 1e-9)); CHECK(p.a.p == 1.0 / 200); }
        }
        std::printf("size of main-effect test at 0.05: %.3f\n", double(rej) / sims); CHECK(rej > 25 && rej < 78);
    }
    {   bool threw = false; Design u = d; u.b[0] = 1; try { permanova(Matrix(48, 2, 1.0), u, 9); } catch (const std::invalid_argument&) { threw = true; } CHECK(threw); }
    std::puts(fails ? "TESTS FAILED" : "all tests passed"); return fails != 0;
}
