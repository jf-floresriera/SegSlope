#include "internal.hpp"
#include <limits>
#include <tuple>
namespace segslope {
using namespace detail;

std::vector<int> Design::cells() const {
    std::vector<int> c(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) c[i] = a[i] * nb + b[i];
    return c;
}

Band credible_band(const Matrix& S, int draws, double level, Exec ex) {
    const std::size_t n = S.rows, G = S.cols;
    require(n >= 2 && G >= 1 && draws >= 1 && level > 0 && level < 1, "credible_band: bad arguments");
    for (double v : S.data) require(std::isfinite(v), "credible_band: non-finite value in the data");
    Band out;
    out.mean.assign(G, 0); out.sd.assign(G, 0); out.tau.resize(G);
    for (std::size_t u = 0; u < n; ++u) axpy(1.0 / double(n), S.row(u), out.mean.data(), G);
    Matrix Z(n, G);  // departures in standard-error units
    for (std::size_t u = 0; u < n; ++u)
        for (std::size_t g = 0; g < G; ++g) {
            Z(u, g) = S(u, g) - out.mean[g];
            out.sd[g] += Z(u, g) * Z(u, g);
        }
    for (auto& s : out.sd) s = std::sqrt(s / double(n - 1));
    const double rn = std::sqrt(double(n));
    for (std::size_t u = 0; u < n; ++u)
        for (std::size_t g = 0; g < G; ++g) Z(u, g) = out.sd[g] > 0 ? Z(u, g) * rn / out.sd[g] : 0.0;

    // Draws are taken in chunks and wavelengths in blocks, so that Z's block stays in cache.
    static constexpr std::size_t chunk = 64, block = 256;
    std::vector<double> dmax(static_cast<std::size_t>(draws), 0.0);
    parallel_for((dmax.size() + chunk - 1) / chunk, ex.threads, [&](std::size_t t) {
        const std::size_t lo = t * chunk, hi = std::min(lo + chunk, dmax.size());
        Matrix W(hi - lo, n);
        for (std::size_t b = lo; b < hi; ++b) {
            Rng rng(ex.seed, b);
            double sum = 0, *w = W.row(b - lo);
            for (std::size_t u = 0; u < n; ++u) sum += (w[u] = -std::log(rng.uniform()));
            for (std::size_t u = 0; u < n; ++u) w[u] /= sum;  // Dirichlet(1, ..., 1)
        }
        double acc[block];
        for (std::size_t g = 0; g < G; g += block) {
            const std::size_t len = std::min(block, G - g);
            for (std::size_t b = lo; b < hi; ++b) {
                std::fill_n(acc, len, 0.0);
                for (std::size_t u = 0; u < n; ++u) axpy(W(b - lo, u), Z.row(u) + g, acc, len);
                double m = dmax[b];
#pragma omp simd reduction(max : m)
                for (std::size_t j = 0; j < len; ++j) m = std::max(m, std::abs(acc[j]));
                dmax[b] = m;
            }
        }
    });
    out.c = quantile(std::move(dmax), level);
    for (std::size_t g = 0; g < G; ++g) out.tau[g] = out.c * out.sd[g] / rn;
    return out;
}

std::vector<Segment> segment_curve(const std::vector<double>& x, const std::vector<double>& y,
                                   const std::vector<double>& tau, std::size_t Lmin, std::size_t Lmax) {
    const std::size_t G = y.size();
    require(x.size() == G && tau.size() == G, "segment_curve: size mismatch");
    require(Lmin >= 2 && Lmin <= Lmax && G >= Lmin, "segment_curve: need 2 <= min_len <= max_len, min_len <= G");
    for (std::size_t g = 1; g < G; ++g) require(x[g] > x[g - 1], "segment_curve: x must be increasing");

    struct State { int bad, count; double sse; std::size_t prev; bool linear; };
    const State none{std::numeric_limits<int>::max(), 0, 0, 0, false};
    std::vector<State> st(G + 1, none);
    st[0] = {0, 0, 0.0, 0, true};
    auto better = [](int b, int c, double s, const State& o) {
        return std::tie(b, c, s) < std::tie(o.bad, o.count, o.sse);
    };
    for (std::size_t e = Lmin; e <= G; ++e) {
        State best = none;
        // Running sums relative to the last point keep full precision for any segment.
        const double x0 = x[e - 1], y0 = y[e - 1];
        double sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
        std::size_t witness = G;  // last point that violated the tolerance; usually violates again
        const std::size_t top = std::min(Lmax, e);
        for (std::size_t L = 1; L <= top; ++L) {
            const std::size_t q = e - L;
            const double dx = x[q] - x0, dy = y[q] - y0;
            sx += dx; sy += dy; sxx += dx * dx; sxy += dx * dy; syy += dy * dy;
            if (L < Lmin || st[q].bad == none.bad) continue;
            const double k = double(L), vx = sxx - sx * sx / k, cxy = sxy - sx * sy / k;
            const double b = cxy / vx, a = (sy - b * sx) / k;
            const double sse = st[q].sse + std::max(0.0, syy - sy * sy / k - b * cxy);
            const int cnt = st[q].count + 1;
            // Tolerance is checked only for candidates that would improve the optimum.
            if (better(st[q].bad, cnt, sse, best)) {
                auto viol = [&](std::size_t g) { return std::abs(y[g] - y0 - a - b * (x[g] - x0)) > tau[g]; };
                bool ok = !(witness < G && witness >= q && viol(witness));
                for (std::size_t g = q; ok && g < e; ++g) if (viol(g)) { witness = g; ok = false; }
                if (ok) best = {st[q].bad, cnt, sse, q, true};
                else if (L == Lmin && better(st[q].bad + 1, cnt, sse, best)) best = {st[q].bad + 1, cnt, sse, q, false};
            }
        }
        st[e] = best;
    }
    if (st[G].bad == none.bad) throw std::runtime_error("segment_curve: no partition satisfies the length limits");

    std::vector<Segment> out;
    for (std::size_t e = G; e > 0; e = st[e].prev) {
        Segment s{st[e].prev, e - 1, st[e].linear, 0.0};
        double mx = 0, my = 0, sxy = 0, sxx = 0;
        for (std::size_t g = s.first; g < e; ++g) { mx += x[g]; my += y[g]; }
        mx /= double(s.size()); my /= double(s.size());
        for (std::size_t g = s.first; g < e; ++g) { sxy += (x[g] - mx) * (y[g] - my); sxx += (x[g] - mx) * (x[g] - mx); }
        for (std::size_t g = s.first; g < e; ++g) {
            const double r = std::abs(y[g] - my - sxy / sxx * (x[g] - mx));
            if (r > 0) s.delta = std::max(s.delta, r / tau[g]);
        }
        out.push_back(s);
    }
    std::reverse(out.begin(), out.end());
    return out;
}

Matrix segment_slopes(const Matrix& S, const std::vector<double>& x, const std::vector<Segment>& segs) {
    require(S.cols == x.size(), "segment_slopes: size mismatch");
    std::size_t p = 0;
    for (auto& s : segs) p += s.linear;
    Matrix B(S.rows, p);
    std::vector<double> w;
    std::size_t k = 0;
    for (auto& s : segs) {
        if (!s.linear) continue;
        require(s.first < s.last && s.last < S.cols, "segment_slopes: bad segment");
        w.assign(x.begin() + long(s.first), x.begin() + long(s.last) + 1);
        const double m = std::accumulate(w.begin(), w.end(), 0.0) / double(w.size());
        for (auto& v : w) v -= m;
        const double ss = dot(w.data(), w.data(), w.size());
        for (std::size_t u = 0; u < S.rows; ++u) B(u, k) = dot(w.data(), S.row(u) + s.first, w.size()) / ss;
        ++k;
    }
    return B;
}
}  // namespace segslope
