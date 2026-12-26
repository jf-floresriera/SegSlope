// segslope DATA.csv [--out DIR] [--seed N] [--draws N] [--threads N] [--level P] [--min-len N] [--max-len N] [--cv]
// CSV: factor A, factor B, then one column per wavelength (numeric header).
#include <chrono>
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include "segslope/segslope.hpp"
using namespace segslope;
static std::vector<std::string> split(std::string s) {
    if (!s.empty() && s.back() == '\r') s.pop_back();
    std::vector<std::string> v; std::stringstream ss(s); std::string f;
    while (std::getline(ss, f, ',')) v.push_back(f);
    return v;
}
int main(int argc, char** argv) try {
    std::string in, dir; Exec ex; double level = .95; std::size_t lmin = 10, lmax = 400; int draws = 4000; bool cv = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto val = [&] { if (++i >= argc) throw std::invalid_argument("missing value for " + a); return std::string(argv[i]); };
        if (a == "--out") dir = val(); else if (a == "--seed") ex.seed = std::stoull(val());
        else if (a == "--threads") ex.threads = unsigned(std::stoul(val())); else if (a == "--level") level = std::stod(val());
        else if (a == "--min-len") lmin = std::stoul(val()); else if (a == "--max-len") lmax = std::stoul(val());
        else if (a == "--draws") draws = std::stoi(val());
        else if (a == "--cv") cv = true; else if (a[0] != '-' && in.empty()) in = a;
        else throw std::invalid_argument("unknown argument " + a);
    }
    if (in.empty()) { std::cerr << "usage: segslope DATA.csv [--out DIR] [--seed N] [--draws N] [--threads N] [--level P] [--min-len N] [--max-len N] [--cv]\n"; return 2; }
    std::ifstream fi(in); if (!fi) throw std::runtime_error("cannot open " + in);
    std::string line; std::getline(fi, line);
    auto h = split(line); if (h.size() < 4) throw std::runtime_error("too few columns");
    std::vector<double> x; for (std::size_t j = 2; j < h.size(); ++j) x.push_back(std::stod(h[j]));
    Matrix S; S.cols = x.size(); Design d; std::map<std::string, int> la, lb; std::vector<std::string> na, nb; std::vector<std::string> rawa;
    while (std::getline(fi, line)) {
        if (line.empty() || line == "\r") continue;
        auto f = split(line); if (f.size() != h.size()) throw std::runtime_error("row " + std::to_string(S.rows + 2) + ": wrong number of fields");
        auto code = [](auto& m, auto& names, const std::string& k) { auto it = m.emplace(k, int(m.size())); if (it.second) names.push_back(k); return it.first->second; };
        d.a.push_back(code(la, na, f[0])); d.b.push_back(code(lb, nb, f[1])); rawa.push_back(f[0]);
        for (std::size_t j = 2; j < f.size(); ++j) S.data.push_back(std::stod(f[j]));
        ++S.rows;
    }
    d.na = int(na.size()); d.nb = int(nb.size());
    using clk = std::chrono::steady_clock; auto t0 = clk::now();
    auto lap = [&](const char* w) { auto t = clk::now(); std::fprintf(stderr, "[time] %-22s %8.1f ms\n", w, std::chrono::duration<double, std::milli>(t - t0).count()); t0 = clk::now(); };
    const auto band = credible_band(S, draws, level, ex); lap("credible band");
    const auto segs = segment_curve(x, band.mean, band.tau, lmin, lmax); lap("segmentation");
    const auto B = segment_slopes(S, x, segs); lap("slopes");
    const auto f = pca(B); const auto pa = parallel_analysis(B, f, 500, .95, ex); lap("PCA + parallel analysis");
    const std::size_t m = pa.retained;
    std::printf("n = %zu  G = %zu  c = %.3f  segments = %zu (%zu linear)  components = %zu\n", S.rows, S.cols, band.c, segs.size(), B.cols, m);
    if (!m) { std::puts("Parallel analysis retained no component."); return 0; }
    for (std::size_t j = 0; j < std::min<std::size_t>(m + 1, B.cols); ++j)
        std::printf("  PC%zu eigenvalue %.2f (%.1f%%)  threshold %.2f\n", j + 1, f.eigenvalues[j], 100 * f.eigenvalues[j] / double(B.cols), pa.threshold[j]);
    const auto T = f.transform(B, m);
    auto phi = loading_stability(B, f, m, d.cells(), 1000, ex); lap("loading stability");
    for (std::size_t j = 0; j < m; ++j) {
        std::vector<double> v; double ok = 0; for (std::size_t b = 0; b < phi.rows; ++b) { v.push_back(phi(b, j)); ok += phi(b, j) > .85; }
        std::sort(v.begin(), v.end()); std::printf("  PC%zu congruence median %.3f  5th pct %.3f  >0.85: %.1f%%\n", j + 1, v[v.size() / 2], v[v.size() / 20], 100 * ok / double(v.size()));
    }
    const auto pm = permanova(T, d, 9999, ex); lap("PERMANOVA");
    std::printf("\n%-14s %4s %9s %7s %8s\n", "PERMANOVA", "df", "pseudo-F", "R2", "p");
    for (auto* t : {&pm.a, &pm.b, &pm.ab}) std::printf("%-14s %4d %9.2f %7.3f %8.4f\n", t == &pm.a ? h[0].c_str() : t == &pm.b ? h[1].c_str() : "interaction", t->df, t->F, t->r2, t->p);
    std::printf("%-14s %4d %9s %7.3f\n\n", "residual", pm.df_residual, "", pm.ss_residual / pm.ss_total);
    const auto cells = d.cells(); const std::pair<std::string, const std::vector<int>*> gr[] = {{h[0], &d.a}, {h[1], &d.b}, {"treatments", &cells}};
    const auto R = group_residuals(T, cells);
    for (auto& g : gr) {
        const auto t = permdisp(T, *g.second, 9999, ex); std::printf("PERMDISP %-12s F = %.2f  p = %.4f", g.first.c_str(), t.statistic, t.p);
        try { std::printf("   Box M p = %.4f\n", box_m(R, *g.second).p); } catch (const std::exception&) { std::printf("   Box M not available\n"); }
    }
    const auto md = mardia(R); std::printf("Mardia skewness p = %.3f  kurtosis p = %.3f\n", md.p_skewness, md.p_kurtosis);
    for (int k = 0; k < 2; ++k) {
        const auto c = canonical_analysis(T, *gr[k].second, cells);
        std::printf("Canonical variate 1, %s (%.1f%%): coef", gr[k].first.c_str(), 100 * c.share[0]);
        for (std::size_t i = 0; i < m; ++i) std::printf(" %.2f", c.coefficients(i, 0));
        std::printf(" | structure"); for (std::size_t i = 0; i < m; ++i) std::printf(" %.2f", c.structure(i, 0)); std::puts("");
    }
    lap("dispersion + canonical");
    if (!dir.empty()) {
        std::filesystem::create_directories(dir);
        std::ofstream s(dir + "/segments.csv"), sl(dir + "/slopes.csv"), sc(dir + "/scores.csv");
        for (auto* o : {&s, &sl, &sc}) o->precision(12);
        s << "first,last,n,linear,delta"; for (std::size_t j = 0; j < m; ++j) s << ",PC" << j + 1; s << "\n";
        sl << h[0] << ',' << h[1]; sc << h[0] << ',' << h[1];
        std::size_t k = 0;
        for (auto& g : segs) {
            s << x[g.first] << ',' << x[g.last] << ',' << g.size() << ',' << g.linear << ',' << g.delta;
            for (std::size_t j = 0; j < m; ++j) { s << ','; if (g.linear) s << f.loadings(k, j); }
            s << "\n"; if (g.linear) { ++k; sl << ',' << x[g.first] << '-' << x[g.last]; }
        }
        for (std::size_t j = 0; j < m; ++j) sc << ",PC" << j + 1;
        for (std::size_t i = 0; i < S.rows; ++i) {
            for (auto* o : {&sl, &sc}) *o << "\n" << rawa[i] << ',' << nb[std::size_t(d.b[i])];
            for (std::size_t j = 0; j < B.cols; ++j) sl << ',' << B(i, j);
            for (std::size_t j = 0; j < m; ++j) sc << ',' << T(i, j);
        }
        sl << "\n"; sc << "\n";
    }
    if (cv) {
        std::vector<double> dose; for (auto& a : rawa) dose.push_back(std::stod(a));
        CvOptions o; o.min_len = lmin; o.max_len = lmax; o.level = level;
        t0 = clk::now(); const auto r = cross_validate(S, x, d, dose, o, ex); lap("cross-validation");
        const char* nm[] = {"full spectrum", "all slopes", "retained PCs", "factor-related PCs"};
        std::printf("\nCROSS-VALIDATION     RMSECV (SD)      R2    acc %% (SD)  | binary acc %% (SD)\n");
        for (std::size_t q = 0; q < 4; ++q) std::printf("%-19s %6.1f (%.1f)  %6.2f  %5.1f (%.1f)  | %5.1f (%.1f)\n", nm[q], r.dose[q].rmse, r.dose[q].rmse_sd, r.dose[q].r2, 100 * r.dose[q].accuracy, 100 * r.dose[q].accuracy_sd, 100 * r.binary[q].accuracy, 100 * r.binary[q].accuracy_sd);
        auto mm = std::minmax_element(r.segments.begin(), r.segments.end()); std::map<int, int> cm; for (int v : r.retained) ++cm[v];
        std::printf("segments %d-%d; components:", *mm.first, *mm.second); for (auto& q : cm) std::printf(" %d (x%d)", q.first, q.second); std::puts("");
    }
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr, "segslope: %s\n", e.what()); return 1; }
