// SegSlope: feature extraction from spectral slopes.
// Optimal segmented regression -> slope per unit -> PCA -> permutation inference.
// Equation numbers refer to the accompanying manuscript.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace segslope {

/// Dense row-major matrix.
struct Matrix {
    std::size_t rows = 0, cols = 0;
    std::vector<double> data;
    Matrix() = default;
    Matrix(std::size_t r, std::size_t c, double v = 0.0) : rows(r), cols(c), data(r * c, v) {}
    double& operator()(std::size_t i, std::size_t j) { return data[i * cols + j]; }
    double operator()(std::size_t i, std::size_t j) const { return data[i * cols + j]; }
    double* row(std::size_t i) { return data.data() + i * cols; }
    const double* row(std::size_t i) const { return data.data() + i * cols; }
};

/// Two-factor design; levels are coded 0..na-1 and 0..nb-1.
struct Design {
    std::vector<int> a, b;
    int na = 0, nb = 0;
    std::vector<int> cells() const;  ///< a * nb + b
};

/// Results depend on `seed` only, never on `threads` (0 = all cores).
struct Exec {
    std::uint64_t seed = 2026;
    unsigned threads = 0;
};

// ---- Step 1: band, segmentation, slopes -------------------------------------------
struct Band {
    std::vector<double> mean, sd, tau;  ///< tau = c * sd / sqrt(n)
    double c = 0.0;
};
/// Simultaneous credible band of the mean spectrum by Bayesian bootstrap.
Band credible_band(const Matrix& S, int draws = 4000, double level = 0.95, Exec ex = {});

struct Segment {
    std::size_t first = 0, last = 0;  ///< inclusive column indices
    bool linear = true;
    double delta = 0.0;               ///< largest |residual| / tau
    std::size_t size() const { return last - first + 1; }
};
/// Exact minimum-segment partition (Eqs. 1-2); ties broken by residual sum of squares.
/// Where no admissible line exists, a non-linear segment of min_len is kept and flagged.
std::vector<Segment> segment_curve(const std::vector<double>& x, const std::vector<double>& y,
                                   const std::vector<double>& tau, std::size_t min_len = 10,
                                   std::size_t max_len = 400);

/// Least-squares slope of every row of S on every *linear* segment (Eq. 4), per unit of x.
Matrix segment_slopes(const Matrix& S, const std::vector<double>& x, const std::vector<Segment>& segs);

// ---- Step 2: PCA --------------------------------------------------------------------
struct Pca {
    std::vector<double> center, scale, eigenvalues;
    Matrix loadings;  ///< variables x components
    Matrix transform(const Matrix& X, std::size_t m) const;
};
/// PCA of the correlation matrix (Eqs. 6-7). The largest |loading| of each component is positive.
Pca pca(const Matrix& X);

struct ParallelAnalysis {
    std::vector<double> threshold;
    std::size_t retained = 0;
};
ParallelAnalysis parallel_analysis(const Matrix& X, const Pca& fit, int permutations = 500,
                                   double level = 0.95, Exec ex = {});

/// Tucker congruence (Eq. 8) under resampling within strata: resamples x m.
Matrix loading_stability(const Matrix& X, const Pca& fit, std::size_t m, const std::vector<int>& strata,
                         int resamples = 1000, Exec ex = {});

// ---- Step 3: inference --------------------------------------------------------------
struct Term {
    std::string name;
    int df = 0;
    double ss = 0.0, F = 0.0, r2 = 0.0, p = 0.0;
};
struct Permanova {
    Term a, b, ab;
    int df_residual = 0;
    double ss_residual = 0.0, ss_total = 0.0;
};
/// Two-way PERMANOVA, Euclidean distance (Eqs. 9-10); requires a balanced design.
/// Main effects: labels permuted within levels of the other factor. Interaction: residual permutation.
Permanova permanova(const Matrix& T, const Design& d, int permutations = 9999, Exec ex = {});

struct TestResult { double statistic = 0.0, p = 0.0; };
/// Homogeneity of dispersions (Eq. 11): distances to centroids, permutation F test.
TestResult permdisp(const Matrix& T, const std::vector<int>& group, int permutations = 9999, Exec ex = {});

struct Canonical {
    std::vector<double> eigenvalues, share;
    Matrix coefficients;  ///< standardized; components x variates
    Matrix structure;     ///< pooled within-treatment correlations
};
Canonical canonical_analysis(const Matrix& T, const std::vector<int>& factor, const std::vector<int>& cells);

struct Mardia { double skewness = 0, kurtosis = 0, p_skewness = 0, p_kurtosis = 0; };
Mardia mardia(const Matrix& residuals);
/// Box's M with its chi-square approximation.
TestResult box_m(const Matrix& residuals, const std::vector<int>& group);
Matrix group_residuals(const Matrix& T, const std::vector<int>& group);

// ---- Cross-validation (Section 2.7) ---------------------------------------------------
struct CvOptions {
    int repetitions = 20, folds = 6, band_draws = 2000, pa_permutations = 200, max_pls = 5;
    std::size_t min_len = 10, max_len = 400;
    double level = 0.95;
};
struct CvScore { double rmse = 0, rmse_sd = 0, r2 = 0, accuracy = 0, accuracy_sd = 0; };
struct CvResult {
    /// full spectrum, all slopes, retained components, factor-related component(s)
    std::array<CvScore, 4> dose, binary;
    std::vector<int> segments, retained;  ///< one per training set
};
/// `dose` is the numeric value of factor a (lowest = untreated); factor b must have two levels.
/// Segmentation, standardization, PCA and choice of m are all repeated inside each training set.
CvResult cross_validate(const Matrix& S, const std::vector<double>& x, const Design& d,
                        const std::vector<double>& dose, CvOptions opt = {}, Exec ex = {});

}  // namespace segslope
