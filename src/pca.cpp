#include "internal.hpp"
namespace segslope {
using namespace detail;
namespace {
Matrix standardize(const Matrix& X, std::vector<double>& c, std::vector<double>& s) {
    const std::size_t n = X.rows, p = X.cols;
    require(n >= 2 && p >= 1, "pca: need at least two rows and one column");
    c.assign(p, 0); s.assign(p, 0);
    for (std::size_t i = 0; i < n; ++i) axpy(1.0 / double(n), X.row(i), c.data(), p);
    Matrix Z(n, p);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < p; ++j) { Z(i, j) = X(i, j) - c[j]; s[j] += Z(i, j) * Z(i, j); }
    for (auto& v : s) { v = std::sqrt(v / double(n - 1)); require(v > 0, "pca: constant column"); }
    for (std::size_t i = 0; i < n; ++i) for (std::size_t j = 0; j < p; ++j) Z(i, j) /= s[j];
    return Z;
}
/// Z'Z/(n-1), or the smaller ZZ'/(n-1), which has the same non-zero eigenvalues.
Matrix cross(const Matrix& Z, bool rows) {
    const std::size_t n = Z.rows, p = Z.cols, k = rows ? n : p;
    Matrix R(k, k);
    if (rows) for (std::size_t i = 0; i < n; ++i) for (std::size_t j = 0; j <= i; ++j) R(i, j) = dot(Z.row(i), Z.row(j), p);
    else for (std::size_t i = 0; i < n; ++i) for (std::size_t a = 0; a < p; ++a) axpy(Z(i, a), Z.row(i), R.row(a), a + 1);
    for (std::size_t i = 0; i < k; ++i) for (std::size_t j = 0; j <= i; ++j) R(j, i) = R(i, j) /= double(n - 1);
    return R;
}
}  // namespace

Pca pca(const Matrix& X) {
    Pca f;
    const Matrix Z = standardize(X, f.center, f.scale);
    f.eigenvalues = eigh(cross(Z, false), &f.loadings);
    for (std::size_t j = 0; j < X.cols; ++j) {
        std::size_t k = 0;
        for (std::size_t i = 1; i < X.cols; ++i) if (std::abs(f.loadings(i, j)) > std::abs(f.loadings(k, j))) k = i;
        if (f.loadings(k, j) < 0) for (std::size_t i = 0; i < X.cols; ++i) f.loadings(i, j) *= -1;
    }
    return f;
}

Matrix Pca::transform(const Matrix& X, std::size_t m) const {
    require(X.cols == center.size() && m <= loadings.cols, "transform: size mismatch");
    Matrix T(X.rows, m);
    for (std::size_t i = 0; i < X.rows; ++i)
        for (std::size_t j = 0; j < X.cols; ++j) axpy((X(i, j) - center[j]) / scale[j], loadings.row(j), T.row(i), m);
    return T;
}

ParallelAnalysis parallel_analysis(const Matrix& X, const Pca& fit, int B, double level, Exec ex) {
    require(B >= 1, "parallel_analysis: permutations must be positive");
    std::vector<double> c, s;
    const Matrix Z = standardize(X, c, s);
    const std::size_t n = Z.rows, p = Z.cols, k = std::min(n, p);
    Matrix E(std::size_t(B), k);
    parallel_for(E.rows, ex.threads, [&](std::size_t b) {
        Rng rng(ex.seed, b);
        std::vector<double> col(n);
        Matrix P(n, p);
        for (std::size_t j = 0; j < p; ++j) {
            for (std::size_t i = 0; i < n; ++i) col[i] = Z(i, j);
            rng.shuffle(col.data(), n);
            for (std::size_t i = 0; i < n; ++i) P(i, j) = col[i];
        }
        const auto w = eigh(cross(P, n < p), nullptr);
        std::copy_n(w.begin(), k, E.row(b));
    });
    ParallelAnalysis out;
    out.threshold.resize(k);
    for (std::size_t j = 0; j < k; ++j) {
        std::vector<double> v(E.rows);
        for (std::size_t b = 0; b < E.rows; ++b) v[b] = E(b, j);
        out.threshold[j] = quantile(std::move(v), level);
    }
    while (out.retained < k && fit.eigenvalues[out.retained] > out.threshold[out.retained]) ++out.retained;
    return out;
}

Matrix loading_stability(const Matrix& X, const Pca& fit, std::size_t m, const std::vector<int>& strata, int B, Exec ex) {
    require(strata.size() == X.rows && m <= X.cols && B >= 1, "loading_stability: bad arguments");
    std::vector<std::vector<std::size_t>> groups(std::size_t(count_levels(strata)));
    for (std::size_t i = 0; i < X.rows; ++i) groups[std::size_t(strata[i])].push_back(i);
    Matrix out(std::size_t(B), m);
    parallel_for(out.rows, ex.threads, [&](std::size_t b) {
        Rng rng(ex.seed, b);
        std::vector<std::size_t> idx;
        for (auto& g : groups) for (std::size_t k = 0; k < g.size(); ++k) idx.push_back(g[rng.below(g.size())]);
        const Pca f = pca(take_rows(X, idx));
        for (std::size_t c = 0; c < m; ++c)
            for (std::size_t d = 0; d < m; ++d) {
                double s = 0;
                for (std::size_t j = 0; j < X.cols; ++j) s += fit.loadings(j, c) * f.loadings(j, d);
                out(b, c) = std::max(out(b, c), std::abs(s));  // loadings have unit norm
            }
    });
    return out;
}
}  // namespace segslope
