#include "internal.hpp"
#include <limits>
namespace segslope::detail {

// Householder tridiagonalization followed by implicit QL. Without V only eigenvalues are computed.
std::vector<double> eigh(Matrix A, Matrix* V) {
    require(A.rows == A.cols && A.rows > 0, "eigh: square matrix required");
    const std::size_t n = A.rows;
    std::vector<double> d(n), e(n, 0.0), u(n), p(n);
    Matrix Q;
    if (V) { Q = Matrix(n, n); for (std::size_t i = 0; i < n; ++i) Q(i, i) = 1; }
    for (std::size_t k = 0; k + 2 < n; ++k) {
        double nrm = 0;
        for (std::size_t i = k + 1; i < n; ++i) { u[i] = A(i, k); nrm += u[i] * u[i]; }
        nrm = std::sqrt(nrm);
        const double tail = nrm * nrm - u[k + 1] * u[k + 1];
        if (nrm == 0 || tail <= 0) { e[k] = A(k + 1, k); continue; }
        const double alpha = u[k + 1] > 0 ? -nrm : nrm;
        u[k + 1] -= alpha;
        const double h = dot(&u[k + 1], &u[k + 1], n - k - 1) / 2;
        for (std::size_t i = k + 1; i < n; ++i) p[i] = dot(A.row(i) + k + 1, &u[k + 1], n - k - 1) / h;
        const double K = dot(&u[k + 1], &p[k + 1], n - k - 1) / (2 * h);
        for (std::size_t i = k + 1; i < n; ++i) p[i] -= K * u[i];
        for (std::size_t i = k + 1; i < n; ++i) {
            axpy(-u[i], &p[k + 1], A.row(i) + k + 1, n - k - 1);
            axpy(-p[i], &u[k + 1], A.row(i) + k + 1, n - k - 1);
        }
        e[k] = alpha;
        if (V) for (std::size_t i = 0; i < n; ++i)
            axpy(-dot(Q.row(i) + k + 1, &u[k + 1], n - k - 1) / h, &u[k + 1], Q.row(i) + k + 1, n - k - 1);
    }
    if (n > 1) e[n - 2] = A(n - 1, n - 2);
    for (std::size_t i = 0; i < n; ++i) d[i] = A(i, i);

    const double eps = std::numeric_limits<double>::epsilon();
    for (std::size_t l = 0; l < n; ++l) {
        for (int it = 0;; ++it) {
            std::size_t m = l;
            for (; m + 1 < n; ++m) if (std::abs(e[m]) <= eps * (std::abs(d[m]) + std::abs(d[m + 1]))) break;
            if (m == l) break;
            if (it > 60) throw std::runtime_error("eigh: no convergence");
            double g = (d[l + 1] - d[l]) / (2 * e[l]), r = std::hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + std::copysign(r, g));
            double s = 1, c = 1, pp = 0;
            bool underflow = false;
            for (std::size_t i = m; i-- > l;) {
                const double f = s * e[i], b = c * e[i];
                r = std::hypot(f, g);
                e[i + 1] = r;
                if (r == 0) { d[i + 1] -= pp; e[m] = 0; underflow = true; break; }
                s = f / r; c = g / r;
                g = d[i + 1] - pp;
                r = (d[i] - g) * s + 2 * c * b;
                pp = s * r;
                d[i + 1] = g + pp;
                g = c * r - b;
                if (V) for (std::size_t k = 0; k < n; ++k) {
                    const double t = Q(k, i + 1);
                    Q(k, i + 1) = s * Q(k, i) + c * t;
                    Q(k, i) = c * Q(k, i) - s * t;
                }
            }
            if (underflow) continue;
            d[l] -= pp; e[l] = g; e[m] = 0;
        }
    }
    std::vector<std::size_t> o(n);
    std::iota(o.begin(), o.end(), 0);
    std::sort(o.begin(), o.end(), [&](auto i, auto j) { return d[i] > d[j]; });
    std::vector<double> w(n);
    if (V) *V = Matrix(n, n);
    for (std::size_t j = 0; j < n; ++j) {
        w[j] = d[o[j]];
        if (V) for (std::size_t i = 0; i < n; ++i) (*V)(i, j) = Q(i, o[j]);
    }
    return w;
}

Matrix cholesky(const Matrix& A) {
    const std::size_t n = A.rows;
    Matrix L(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j <= i; ++j) {
            const double s = A(i, j) - dot(L.row(i), L.row(j), j);
            if (i == j) {
                if (!(s > 0)) throw std::runtime_error("matrix is not positive definite");
                L(i, i) = std::sqrt(s);
            } else L(i, j) = s / L(j, j);
        }
    return L;
}

std::vector<double> solve_spd(const Matrix& A, std::vector<double> b) {
    const Matrix L = cholesky(A);
    const std::size_t n = L.rows;
    for (std::size_t i = 0; i < n; ++i) b[i] = (b[i] - dot(L.row(i), b.data(), i)) / L(i, i);
    for (std::size_t i = n; i-- > 0;) {
        for (std::size_t k = i + 1; k < n; ++k) b[i] -= L(k, i) * b[k];
        b[i] /= L(i, i);
    }
    return b;
}

// Regularized upper incomplete gamma Q(df/2, x/2): series or continued fraction.
double chi2_sf(double x2, double df) {
    const double a = df / 2, x = x2 / 2;
    if (x <= 0) return 1;
    const double pre = std::exp(-x + a * std::log(x) - std::lgamma(a));
    if (x < a + 1) {
        double t = 1 / a, s = t;
        for (double k = a + 1; t > s * 1e-16; ++k) s += (t *= x / k);
        return 1 - pre * s;
    }
    double b = x + 1 - a, c = 1e300, d = 1 / b, h = d;
    for (int i = 1; i < 10000; ++i) {
        const double an = -i * (i - a);
        b += 2;
        d = an * d + b; if (std::abs(d) < 1e-300) d = 1e-300;
        c = b + an / c; if (std::abs(c) < 1e-300) c = 1e-300;
        d = 1 / d;
        const double q = d * c;
        h *= q;
        if (std::abs(q - 1) < 1e-15) break;
    }
    return pre * h;
}

Matrix take_rows(const Matrix& X, const std::vector<std::size_t>& idx) {
    Matrix R(idx.size(), X.cols);
    for (std::size_t i = 0; i < idx.size(); ++i) std::copy_n(X.row(idx[i]), X.cols, R.row(i));
    return R;
}
int count_levels(const std::vector<int>& g) {
    require(!g.empty(), "empty grouping");
    require(*std::min_element(g.begin(), g.end()) >= 0, "group codes must be >= 0");
    return *std::max_element(g.begin(), g.end()) + 1;
}
}  // namespace segslope::detail
