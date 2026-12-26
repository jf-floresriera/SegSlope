#include "internal.hpp"
#include <limits>
namespace segslope {
using namespace detail;
namespace {
using Vec = std::vector<double>;
using Idx = std::vector<std::size_t>;
double mean(const Vec& v) { return std::accumulate(v.begin(), v.end(), 0.0) / double(v.size()); }

/// Test predictions of PLS1 (NIPALS, centred, unscaled) for 1..kmax components: rows = components.
Matrix pls_path(const Matrix& X, const Vec& y, const Matrix& Xt, int kmax) {
    const std::size_t n = X.rows, p = X.cols;
    Vec mx(p, 0), f(y), w(p), pl(p), t(n);
    for (std::size_t i = 0; i < n; ++i) axpy(1.0 / double(n), X.row(i), mx.data(), p);
    Matrix A = X, B = Xt;
    for (std::size_t i = 0; i < n; ++i) axpy(-1, mx.data(), A.row(i), p);
    for (std::size_t i = 0; i < B.rows; ++i) axpy(-1, mx.data(), B.row(i), p);
    const double my = mean(y);
    for (auto& v : f) v -= my;
    Vec pred(B.rows, my);
    Matrix out(std::size_t(kmax), B.rows);
    for (int k = 0; k < kmax; ++k) {
        std::fill(w.begin(), w.end(), 0.0);
        for (std::size_t i = 0; i < n; ++i) axpy(f[i], A.row(i), w.data(), p);
        const double nw = std::sqrt(dot(w.data(), w.data(), p));
        if (nw > 1e-14) {
            for (auto& v : w) v /= nw;
            for (std::size_t i = 0; i < n; ++i) t[i] = dot(A.row(i), w.data(), p);
            const double tt = dot(t.data(), t.data(), n), q = dot(t.data(), f.data(), n) / tt;
            std::fill(pl.begin(), pl.end(), 0.0);
            for (std::size_t i = 0; i < n; ++i) axpy(t[i] / tt, A.row(i), pl.data(), p);
            for (std::size_t i = 0; i < n; ++i) { axpy(-t[i], pl.data(), A.row(i), p); f[i] -= q * t[i]; }
            for (std::size_t i = 0; i < B.rows; ++i) {
                const double tb = dot(B.row(i), w.data(), p);
                axpy(-tb, pl.data(), B.row(i), p); pred[i] += q * tb;
            }
        }
        std::copy(pred.begin(), pred.end(), out.row(std::size_t(k)));
    }
    return out;
}
Vec pick(const Vec& v, const Idx& i) { Vec r; for (auto k : i) r.push_back(v[k]); return r; }

/// PLS with the number of components chosen by an inner five-fold cross-validation.
Vec pls_predict(const Matrix& X, const Vec& y, const Matrix& Xt, int kmax, Rng& rng) {
    kmax = int(std::min<std::size_t>(std::size_t(kmax), std::min(X.cols, X.rows * 4 / 5 - 1)));
    Idx perm(X.rows); std::iota(perm.begin(), perm.end(), 0); rng.shuffle(perm.data(), perm.size());
    Vec err(std::size_t(kmax), 0.0);
    for (std::size_t f = 0; f < 5; ++f) {
        Idx tr, te;
        for (std::size_t i = 0; i < perm.size(); ++i) (i % 5 == f ? te : tr).push_back(perm[i]);
        const Matrix P = pls_path(take_rows(X, tr), pick(y, tr), take_rows(X, te), kmax);
        for (std::size_t k = 0; k < err.size(); ++k) for (std::size_t i = 0; i < te.size(); ++i)
            err[k] += (P(k, i) - y[te[i]]) * (P(k, i) - y[te[i]]);
    }
    const int k = int(std::min_element(err.begin(), err.end()) - err.begin()) + 1;
    const Matrix P = pls_path(X, y, Xt, k);
    return Vec(P.row(std::size_t(k - 1)), P.row(std::size_t(k - 1)) + Xt.rows);
}
Matrix columns(const Matrix& X, const Idx& c) {
    Matrix R(X.rows, c.size());
    for (std::size_t i = 0; i < X.rows; ++i) for (std::size_t j = 0; j < c.size(); ++j) R(i, j) = X(i, c[j]);
    return R;
}
Vec ols_predict(const Matrix& X, const Vec& y, const Matrix& Xt) {
    const std::size_t p = X.cols + 1;
    auto design = [p](const Matrix& A) { Matrix D(A.rows, p, 1.0); for (std::size_t i = 0; i < A.rows; ++i) std::copy_n(A.row(i), p - 1, D.row(i) + 1); return D; };
    const Matrix D = design(X), Dt = design(Xt);
    Matrix N(p, p); Vec b(p, 0);
    for (std::size_t i = 0; i < D.rows; ++i) { axpy(y[i], D.row(i), b.data(), p); for (std::size_t a = 0; a < p; ++a) axpy(D(i, a), D.row(i), N.row(a), p); }
    b = solve_spd(N, b);
    Vec r(Xt.rows);
    for (std::size_t i = 0; i < r.size(); ++i) r[i] = dot(Dt.row(i), b.data(), p);
    return r;
}
/// Two-class LDA, equal priors: returns values > 0.5 for class 1.
Vec lda_predict(const Matrix& X, const Vec& y, const Matrix& Xt) {
    const std::size_t p = X.cols;
    if (p == 0) return Vec(Xt.rows, 0.0);
    std::vector<int> g; for (double v : y) g.push_back(v > 0.5);
    const Matrix R = group_residuals(X, g);
    Matrix W(p, p); Vec m0(p, 0), m1(p, 0); double n1 = 0;
    for (int v : g) n1 += v;
    for (std::size_t i = 0; i < X.rows; ++i) {
        axpy(1 / (g[i] ? n1 : double(X.rows) - n1), X.row(i), g[i] ? m1.data() : m0.data(), p);
        for (std::size_t a = 0; a < p; ++a) axpy(R(i, a), R.row(i), W.row(a), p);
    }
    Vec diff(p); for (std::size_t j = 0; j < p; ++j) diff[j] = m1[j] - m0[j];
    const Vec c = solve_spd(W, diff);
    double mid = 0; for (std::size_t j = 0; j < p; ++j) mid += c[j] * (m0[j] + m1[j]) / 2;
    Vec r(Xt.rows); for (std::size_t i = 0; i < r.size(); ++i) r[i] = dot(Xt.row(i), c.data(), p) > mid ? 1.0 : 0.0;
    return r;
}
}  // namespace

CvResult cross_validate(const Matrix& S, const Vec& x, const Design& d, const Vec& dose, CvOptions o, Exec ex) {
    const std::size_t n = S.rows;
    require(dose.size() == n && d.a.size() == n && d.b.size() == n && d.nb == 2, "cross_validate: bad design");
    require(o.repetitions >= 1 && o.folds >= 2 && o.max_pls >= 1, "cross_validate: bad options");
    const std::size_t reps = std::size_t(o.repetitions), K = std::size_t(o.folds);
    const auto cell = d.cells();
    Vec lv(dose); std::sort(lv.begin(), lv.end()); lv.erase(std::unique(lv.begin(), lv.end()), lv.end());
    require(lv.size() >= 2, "cross_validate: at least two doses are required");
    const double cut = (lv[0] + lv[1]) / 2, md = mean(dose);
    Vec bin(n), fert(n);
    for (std::size_t i = 0; i < n; ++i) { bin[i] = d.b[i]; fert[i] = dose[i] > cut; }

    std::vector<std::vector<std::size_t>> fold(reps, std::vector<std::size_t>(n));
    for (std::size_t r = 0; r < reps; ++r) {
        Rng rng(ex.seed, (1ULL << 40) + r);
        for (int c = 0; c < d.na * d.nb; ++c) {
            Idx ix; for (std::size_t i = 0; i < n; ++i) if (cell[i] == c) ix.push_back(i);
            rng.shuffle(ix.data(), ix.size());
            for (std::size_t k = 0; k < ix.size(); ++k) fold[r][ix[k]] = k % K;
        }
    }
    CvResult out;
    out.segments.resize(reps * K); out.retained.resize(reps * K);
    std::vector<Matrix> pred(8, Matrix(reps, n));
    parallel_for(reps * K, ex.threads, [&](std::size_t job) {
        const std::size_t r = job / K, k = job % K;
        Idx tr, te;
        for (std::size_t i = 0; i < n; ++i) (fold[r][i] == k ? te : tr).push_back(i);
        if (te.empty()) return;
        Rng rng(ex.seed, (1ULL << 41) + job);
        const Exec serial{ex.seed + 7919 * (job + 1), 1};
        const Matrix A = take_rows(S, tr), B = take_rows(S, te);
        const Vec ya = pick(dose, tr), yb = pick(bin, tr), yf = pick(fert, tr);
        const Band band = credible_band(A, o.band_draws, o.level, serial);
        const auto segs = segment_curve(x, band.mean, band.tau, o.min_len, o.max_len);
        const Matrix sa = segment_slopes(A, x, segs), sb = segment_slopes(B, x, segs);
        const Pca f = pca(sa);
        const std::size_t m = std::max<std::size_t>(1, parallel_analysis(sa, f, o.pa_permutations, o.level, serial).retained);
        out.segments[job] = int(segs.size()); out.retained[job] = int(m);
        const Matrix za = f.transform(sa, sa.cols), zb = f.transform(sb, sb.cols);
        // PLS is invariant to the rotation by the full loading matrix, so za stands for the standardized slopes.
        Idx all(m); std::iota(all.begin(), all.end(), 0);
        std::size_t kn = 0; double best = -1; const double mf = mean(yf);
        for (std::size_t c = 0; c < m; ++c) {
            double s = 0, v = 0;
            for (std::size_t i = 0; i < tr.size(); ++i) { s += za(i, c) * (yf[i] - mf); v += za(i, c) * za(i, c); }
            if (std::abs(s) / std::sqrt(v) > best) { best = std::abs(s) / std::sqrt(v); kn = c; }
        }
        Idx rest; for (auto c : all) if (c != kn) rest.push_back(c);
        const Matrix ta = columns(za, all), tb = columns(zb, all);
        const Vec P[8] = {pls_predict(A, ya, B, o.max_pls, rng), pls_predict(za, ya, zb, o.max_pls, rng),
                          ols_predict(ta, ya, tb), ols_predict(columns(za, {kn}), ya, columns(zb, {kn})),
                          pls_predict(A, yb, B, o.max_pls, rng), pls_predict(za, yb, zb, o.max_pls, rng),
                          lda_predict(ta, yb, tb), lda_predict(columns(za, rest), yb, columns(zb, rest))};
        for (std::size_t q = 0; q < 8; ++q) for (std::size_t i = 0; i < te.size(); ++i) pred[q](r, te[i]) = P[q][i];
    });
    double sst = 0; for (double v : dose) sst += (v - md) * (v - md);
    for (std::size_t q = 0; q < 8; ++q) {
        Vec rm, r2, ac;
        for (std::size_t r = 0; r < reps; ++r) {
            double sse = 0, hit = 0;
            for (std::size_t i = 0; i < n; ++i) {
                const double p = pred[q](r, i);
                if (q < 4) { sse += (p - dose[i]) * (p - dose[i]); hit += (p > cut) == (dose[i] > cut); }
                else hit += (p > 0.5) == (bin[i] > 0.5);
            }
            rm.push_back(std::sqrt(sse / double(n))); r2.push_back(1 - sse / sst); ac.push_back(hit / double(n));
        }
        auto sd = [](const Vec& v) { double m = mean(v), s = 0; for (double a : v) s += (a - m) * (a - m); return v.size() > 1 ? std::sqrt(s / double(v.size() - 1)) : 0.0; };
        CvScore& c = q < 4 ? out.dose[q] : out.binary[q - 4];
        c.accuracy = mean(ac); c.accuracy_sd = sd(ac);
        if (q < 4) { c.rmse = mean(rm); c.rmse_sd = sd(rm); c.r2 = mean(r2); }
    }
    return out;
}
}  // namespace segslope
