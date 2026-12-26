#include "internal.hpp"
namespace segslope {
using namespace detail;
namespace {
constexpr std::size_t kChunk = 256;

/// Counts permutations whose statistic reaches the observed one (relative tolerance for ties).
template <class F> double permutation_p(double obs, int B, Exec ex, std::uint64_t salt, F&& stat) {
    require(B >= 1, "permutations must be positive");
    const std::size_t nb = std::size_t(B);
    std::vector<int> hits((nb + kChunk - 1) / kChunk, 0);
    const double cut = obs - 1e-10 * std::abs(obs);
    parallel_for(hits.size(), ex.threads, [&](std::size_t t) {
        Rng rng(ex.seed + salt, t);
        auto draw = stat();  // per-chunk workspace
        for (std::size_t b = t * kChunk; b < std::min(nb, (t + 1) * kChunk); ++b) hits[t] += draw(rng) >= cut;
    });
    return (1.0 + std::accumulate(hits.begin(), hits.end(), 0)) / (1.0 + double(B));
}

struct TwoWay {
    int na, nb; std::size_t n, m, r; double sst = 0;
    struct SS { double a, b, ab, e; };
    std::vector<double> C, A, Bv;
    /// T must be column-centred. `row(i)` is the row of T assigned to design position i.
    template <class R> SS operator()(const Matrix& T, const std::vector<int>& cell, R&& row) {
        C.assign(std::size_t(na * nb) * m, 0); A.assign(std::size_t(na) * m, 0); Bv.assign(std::size_t(nb) * m, 0);
        for (std::size_t i = 0; i < n; ++i) {
            const double* t = T.row(row(i)); double* c = &C[std::size_t(cell[i]) * m];
            for (std::size_t k = 0; k < m; ++k) c[k] += t[k];
        }
        double sc = 0, sa = 0, sb = 0;
        for (int i = 0; i < na; ++i) for (int j = 0; j < nb; ++j) for (std::size_t k = 0; k < m; ++k) {
            const double v = C[std::size_t(i * nb + j) * m + k];
            sc += v * v; A[std::size_t(i) * m + k] += v; Bv[std::size_t(j) * m + k] += v;
        }
        for (double v : A) sa += v * v;
        for (double v : Bv) sb += v * v;
        SS s;
        s.a = sa / double(r * std::size_t(nb)); s.b = sb / double(r * std::size_t(na));
        s.ab = sc / double(r) - s.a - s.b; s.e = sst - sc / double(r);
        return s;
    }
};
Matrix centred(const Matrix& T) { return group_residuals(T, std::vector<int>(T.rows, 0)); }

Matrix sscp(const Matrix& R) {
    Matrix E(R.cols, R.cols);
    for (std::size_t i = 0; i < R.rows; ++i) for (std::size_t a = 0; a < R.cols; ++a) axpy(R(i, a), R.row(i), E.row(a), R.cols);
    return E;
}
double logdet(const Matrix& A) {
    const Matrix L = cholesky(A); double s = 0;
    for (std::size_t i = 0; i < L.rows; ++i) s += 2 * std::log(L(i, i));
    return s;
}
}  // namespace

Matrix group_residuals(const Matrix& T, const std::vector<int>& g) {
    require(g.size() == T.rows, "grouping size mismatch");
    const std::size_t G = std::size_t(count_levels(g));
    Matrix M(G, T.cols); std::vector<double> cnt(G, 0);
    for (std::size_t i = 0; i < T.rows; ++i) { ++cnt[std::size_t(g[i])]; axpy(1, T.row(i), M.row(std::size_t(g[i])), T.cols); }
    Matrix R = T;
    for (std::size_t i = 0; i < T.rows; ++i) axpy(-1 / cnt[std::size_t(g[i])], M.row(std::size_t(g[i])), R.row(i), T.cols);
    return R;
}

Permanova permanova(const Matrix& T0, const Design& d, int B, Exec ex) {
    const std::size_t n = T0.rows, nc = std::size_t(d.na * d.nb);
    require(d.a.size() == n && d.b.size() == n && d.na > 1 && d.nb > 1, "permanova: bad design");
    const auto cell = d.cells();
    std::vector<std::size_t> cnt(nc, 0);
    for (std::size_t i = 0; i < n; ++i) {
        require(d.a[i] >= 0 && d.a[i] < d.na && d.b[i] >= 0 && d.b[i] < d.nb, "permanova: level out of range");
        ++cnt[std::size_t(cell[i])];
    }
    for (auto c : cnt) require(c == cnt[0] && c >= 2, "permanova: a balanced design with replication is required");

    const Matrix T = centred(T0);
    TwoWay tw{d.na, d.nb, n, T.cols, cnt[0], dot(T.data.data(), T.data.data(), T.data.size()), {}, {}, {}};
    const auto s = tw(T, cell, [](std::size_t i) { return i; });
    Permanova out;
    out.ss_total = tw.sst; out.ss_residual = s.e; out.df_residual = int(n) - d.na * d.nb;
    const double ve = out.df_residual;
    require(s.e > 0, "permanova: zero residual variation");
    auto term = [&](const char* nm, int df, double ss) { return Term{nm, df, ss, (ss / df) / (s.e / ve), ss / tw.sst, 1.0}; };
    out.a = term("A", d.na - 1, s.a); out.b = term("B", d.nb - 1, s.b); out.ab = term("A x B", (d.na - 1) * (d.nb - 1), s.ab);

    // Permuting labels within strata = permuting rows of T among the positions of each stratum.
    auto restricted = [&](const std::vector<int>& strata, int levels, bool testA) {
        std::vector<std::vector<std::size_t>> pos(static_cast<std::size_t>(levels));
        for (std::size_t i = 0; i < n; ++i) pos[std::size_t(strata[i])].push_back(i);
        const Term& tm = testA ? out.a : out.b;
        return permutation_p(tm.F, B, ex, testA ? 1 : 2, [&, pos] {
            return [&, w = tw, idx = pos, map = std::vector<std::size_t>(n)](Rng& rng) mutable {
                for (std::size_t k = 0; k < idx.size(); ++k) {
                    rng.shuffle(idx[k].data(), idx[k].size());
                    for (std::size_t q = 0; q < idx[k].size(); ++q) map[pos[k][q]] = idx[k][q];
                }
                const auto z = w(T, cell, [&](std::size_t i) { return map[i]; });
                return ((testA ? z.a : z.b) / tm.df) / (z.e / ve);
            };
        });
    };
    out.a.p = restricted(d.b, d.nb, true);
    out.b.p = restricted(d.a, d.na, false);

    // Interaction: residuals of the additive model, permuted over all observations.
    Matrix R = group_residuals(group_residuals(T, d.a), d.b);  // exact because the design is balanced
    TwoWay rw = tw; rw.sst = dot(R.data.data(), R.data.data(), R.data.size());
    out.ab.p = permutation_p(out.ab.F, B, ex, 3, [&] {
        std::vector<std::size_t> id(n); std::iota(id.begin(), id.end(), 0);
        return [&, w = rw, id](Rng& rng) mutable {
            rng.shuffle(id.data(), n);
            const auto z = w(R, cell, [&](std::size_t i) { return id[i]; });
            return (z.ab / out.ab.df) / (z.e / ve);
        };
    });
    return out;
}

TestResult permdisp(const Matrix& T, const std::vector<int>& g, int B, Exec ex) {
    const Matrix R = group_residuals(T, g);
    const std::size_t n = T.rows, G = std::size_t(count_levels(g));
    std::vector<double> dist(n), cnt(G, 0);
    for (std::size_t i = 0; i < n; ++i) { dist[i] = std::sqrt(dot(R.row(i), R.row(i), R.cols)); ++cnt[std::size_t(g[i])]; }
    for (double c : cnt) require(c > 0, "permdisp: empty group");
    require(G > 1 && n > G, "permdisp: need several groups with replication");
    const double mean = std::accumulate(dist.begin(), dist.end(), 0.0) / double(n);
    double sst = 0;
    for (auto& v : dist) { v -= mean; sst += v * v; }
    auto F = [&](const std::vector<double>& v, std::vector<double>& sum) {
        sum.assign(G, 0);
        for (std::size_t i = 0; i < n; ++i) sum[std::size_t(g[i])] += v[i];
        double sb = 0;
        for (std::size_t k = 0; k < G; ++k) sb += sum[k] * sum[k] / cnt[k];
        return (sb / double(G - 1)) / ((sst - sb) / double(n - G));
    };
    std::vector<double> tmp;
    TestResult r{F(dist, tmp), 1.0};
    r.p = permutation_p(r.statistic, B, ex, 4, [&] {
        return [&, v = dist, s = std::vector<double>(G)](Rng& rng) mutable { rng.shuffle(v.data(), n); return F(v, s); };
    });
    return r;
}

Canonical canonical_analysis(const Matrix& T, const std::vector<int>& factor, const std::vector<int>& cells) {
    const std::size_t m = T.cols, n = T.rows;
    const Matrix R = group_residuals(T, cells), E = sscp(R), Tot = sscp(centred(T)), Wf = sscp(group_residuals(T, factor));
    const int nf = count_levels(factor);
    std::vector<char> seen(std::size_t(count_levels(cells)), 0);
    for (int c : cells) seen[std::size_t(c)] = 1;
    const double ve = double(n) - double(std::count(seen.begin(), seen.end(), 1));
    const Matrix L = cholesky(E);
    // M = L^-1 H L^-T, symmetric, same eigenvalues as E^-1 H.
    Matrix Li(m, m);
    for (std::size_t j = 0; j < m; ++j) for (std::size_t i = j; i < m; ++i) {
        double s = i == j;
        for (std::size_t k = j; k < i; ++k) s -= L(i, k) * Li(k, j);
        Li(i, j) = s / L(i, i);
    }
    Matrix M(m, m), V;
    for (std::size_t i = 0; i < m; ++i) for (std::size_t j = 0; j < m; ++j)
        for (std::size_t a = 0; a <= i; ++a) for (std::size_t b = 0; b <= j; ++b)
            M(i, j) += Li(i, a) * (Tot(a, b) - Wf(a, b)) * Li(j, b);
    const auto w = eigh(M, &V);
    const std::size_t q = std::min<std::size_t>(m, std::size_t(nf - 1));
    Canonical out;
    out.coefficients = Matrix(m, q); out.structure = Matrix(m, q);
    double tot = 0;
    for (std::size_t j = 0; j < q; ++j) tot += std::max(0.0, w[j]);
    for (std::size_t j = 0; j < q; ++j) {
        out.eigenvalues.push_back(w[j]); out.share.push_back(w[j] / tot);
        std::vector<double> c(m, 0);
        for (std::size_t i = 0; i < m; ++i) { for (std::size_t k = i; k < m; ++k) c[i] += Li(k, i) * V(k, j); c[i] *= std::sqrt(ve); }
        for (std::size_t i = 0; i < m; ++i) {
            const double s = std::sqrt(E(i, i) / ve);
            out.coefficients(i, j) = c[i] * s;
            out.structure(i, j) = dot(E.row(i), c.data(), m) / ve / s;  // variate has unit within variance
        }
    }
    return out;
}

Mardia mardia(const Matrix& R0) {
    const Matrix R = centred(R0);
    const std::size_t n = R.rows, m = R.cols;
    Matrix S = sscp(R);
    for (auto& v : S.data) v /= double(n);
    const Matrix L = cholesky(S);
    Matrix Z(n, m);
    for (std::size_t i = 0; i < n; ++i) for (std::size_t k = 0; k < m; ++k)
        Z(i, k) = (R(i, k) - dot(L.row(k), Z.row(i), k)) / L(k, k);
    Mardia o;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) o.skewness += std::pow(dot(Z.row(i), Z.row(j), m), 3);
        o.kurtosis += std::pow(dot(Z.row(i), Z.row(i), m), 2);
    }
    const double N = double(n), p = double(m);
    o.skewness /= N * N; o.kurtosis /= N;
    o.p_skewness = chi2_sf(N * o.skewness / 6, p * (p + 1) * (p + 2) / 6);
    o.p_kurtosis = std::erfc(std::abs((o.kurtosis - p * (p + 2)) / std::sqrt(8 * p * (p + 2) / N)) / std::sqrt(2.0));
    return o;
}

TestResult box_m(const Matrix& R0, const std::vector<int>& g) {
    const Matrix R = group_residuals(R0, g);
    const std::size_t G = std::size_t(count_levels(g)), m = R.cols;
    std::vector<std::vector<std::size_t>> idx(G);
    for (std::size_t i = 0; i < R.rows; ++i) idx[std::size_t(g[i])].push_back(i);
    Matrix P(m, m); double v = 0, inv = 0, sum = 0;
    for (auto& ix : idx) {
        require(ix.size() > m, "box_m: each group needs more observations than variables");
        Matrix S = sscp(take_rows(R, ix)); const double vi = double(ix.size() - 1);
        for (std::size_t k = 0; k < S.data.size(); ++k) { P.data[k] += S.data[k]; S.data[k] /= vi; }
        v += vi; inv += 1 / vi; sum += vi * logdet(S);
    }
    for (auto& x : P.data) x /= v;
    const double p = double(m), k = double(G);
    const double u = (inv - 1 / v) * (2 * p * p + 3 * p - 1) / (6 * (p + 1) * (k - 1));
    TestResult r; r.statistic = v * logdet(P) - sum;
    r.p = chi2_sf((1 - u) * r.statistic, p * (p + 1) * (k - 1) / 2);
    return r;
}
}  // namespace segslope
