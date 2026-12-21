#include "model.h"
#include <algorithm>
#include <cstring>
#include <string>

void jacobiEigen(int n, std::vector<double> a, double* val, double* v) {
  for (int i = 0; i < n * n; i++) v[i] = (i % (n + 1) == 0);
  for (int sweep = 0; sweep < 60; sweep++) {
    double off = 0, dg = 0;
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) (i == j ? dg : off) += a[i * n + j] * a[i * n + j];
    if (off <= 1e-26 * dg) break;
    for (int p = 0; p < n; p++) for (int q = p + 1; q < n; q++) {
      double g = a[p * n + q]; if (g == 0) continue;
      double th = (a[q * n + q] - a[p * n + p]) / (2 * g);
      double t = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::sqrt(th * th + 1)), c = 1 / std::sqrt(t * t + 1), s = t * c;
      for (int k = 0; k < n; k++) { double x = a[k * n + p], y = a[k * n + q]; a[k * n + p] = c * x - s * y; a[k * n + q] = s * x + c * y; }
      for (int k = 0; k < n; k++) { double x = a[p * n + k], y = a[q * n + k]; a[p * n + k] = c * x - s * y; a[q * n + k] = s * x + c * y; }
      for (int k = 0; k < n; k++) { double x = v[k * n + p], y = v[k * n + q]; v[k * n + p] = c * x - s * y; v[k * n + q] = s * x + c * y; }
    }
  }
  for (int i = 0; i < n; i++) val[i] = a[i * n + i];
}

double Model::meanRate() const {
  double r = 0;
  for (int i = 0; i < S; i++) for (int j = 0; j < S; j++) if (i != j) r += pi[i] * ex[i * S + j] * pi[j];
  return r;
}

void Model::normaliseAndDecompose() {
  double r = meanRate();
  for (int i = 0; i < S * S; i++) ex[i] /= r;
  std::vector<double> b(S * S); double q[20];
  for (int i = 0; i < S; i++) q[i] = std::sqrt(pi[i]);
  for (int i = 0; i < S; i++) {
    double d = 0;
    for (int j = 0; j < S; j++) if (j != i) { b[i * S + j] = q[i] * ex[i * S + j] * q[j]; d += ex[i * S + j] * pi[j]; }
    b[i * S + i] = -d;
  }
  double v[400]; jacobiEigen(S, b, lam, v);
  for (int k = 0; k < S; k++) if (lam[k] > -1e-12) lam[k] = 0;
  for (int i = 0; i < S; i++) for (int k = 0; k < S; k++) {
    L[i * S + k] = v[i * S + k] / q[i]; R[k * S + i] = v[i * S + k] * q[i]; E[k * S + i] = (float)(q[i] * v[i * S + k]);
  }
}

void Model::P(double t, float* out) const {
  double e[20], row[20];
  for (int k = 0; k < S; k++) e[k] = std::exp(lam[k] * t);
  for (int i = 0; i < S; i++) {
    for (int j = 0; j < S; j++) row[j] = 0;
    for (int k = 0; k < S; k++) { double c = L[i * S + k] * e[k]; const double* r = R + k * S; for (int j = 0; j < S; j++) row[j] += c * r[j]; }
    for (int j = 0; j < S; j++) out[i * S + j] = (float)std::max(row[j], 1e-9);
  }
}

static double gammaP(double a, double x) {  // regularised lower incomplete gamma
  if (x <= 0) return 0;
  double lg = std::lgamma(a);
  if (x < a + 1) {
    double s = 1 / a, t = s;
    for (int n = 1; n < 2000; n++) { t *= x / (a + n); s += t; if (t < s * 1e-15) break; }
    return s * std::exp(-x + a * std::log(x) - lg);
  }
  double b = x + 1 - a, c = 1e300, d = 1 / b, h = d;
  for (int i = 1; i < 2000; i++) {
    double an = -i * (i - a); b += 2;
    d = an * d + b; if (std::fabs(d) < 1e-300) d = 1e-300;
    c = b + an / c; if (std::fabs(c) < 1e-300) c = 1e-300;
    d = 1 / d; double de = d * c; h *= de; if (std::fabs(de - 1) < 1e-15) break;
  }
  return 1 - std::exp(-x + a * std::log(x) - lg) * h;
}

std::vector<double> gammaRates(double al, int k) {
  std::vector<double> r(k, 1.0); if (k == 1) return r;
  std::vector<double> cut(k + 1, 0.0);
  for (int i = 1; i < k; i++) {  // quantiles by bisection on log x (shape al, rate al)
    double lo = -200, hi = 8, p = (double)i / k;
    for (int it = 0; it < 80; it++) { double m = 0.5 * (lo + hi); (gammaP(al, std::exp(m) * al) < p ? lo : hi) = m; }
    cut[i] = std::exp(0.5 * (lo + hi));
  }
  double prev = 0;
  for (int i = 0; i < k; i++) { double c = i + 1 == k ? 1.0 : gammaP(al + 1, cut[i + 1] * al); r[i] = std::max((c - prev) * k, 1e-4); prev = c; }
  return r;
}

// Prior mean for exchangeabilities. DNA: transitions twice transversions.
// Protein: derived from the standard genetic code (number of single-nucleotide
// codon neighbours) and textbook side-chain classes; no fitted matrix is used.
Model initialModel(int S, const double* pi) {
  Model m; m.S = S;
  for (int i = 0; i < S; i++) m.pi[i] = pi[i];
  for (int i = 0; i < S * S; i++) m.ex[i] = 1;
  if (S == 4) { m.ex[0 * 4 + 2] = m.ex[2 * 4 + 0] = m.ex[1 * 4 + 3] = m.ex[3 * 4 + 1] = 2; }
  else {
    const std::string aa = "ACDEFGHIKLMNPQRSTVWY", base = "TCAG";
    const std::string code = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG";
    double nb[400] = {0}; int nc[20] = {0};
    for (int c = 0; c < 64; c++) {
      if (code[c] == '*') continue;
      int a = (int)aa.find(code[c]); nc[a]++;
      for (int pos = 0; pos < 3; pos++) for (int x = 0; x < 4; x++) {
        int sh = pos == 0 ? 16 : pos == 1 ? 4 : 1, cur = (c / sh) % 4; if (x == cur) continue;
        int d = c + (x - cur) * sh; if (code[d] == '*') continue;
        int b = (int)aa.find(code[d]); if (b == a) continue;
        bool ts = (cur / 2 == x / 2); nb[a * 20 + b] += ts ? 2 : 1;
      }
    }
    const char* cls[] = {"ILMV", "FWY", "HKR", "DE", "NQ", "ST", "DN", "EQ", "AGS", "KRQ", "ILMF", "AST"};
    for (int i = 0; i < 20; i++) for (int j = 0; j < 20; j++) if (i != j) {
      double v = 0.25 + 4.0 * nb[i * 20 + j] / std::sqrt((double)nc[i] * nc[j]) / 2.0;
      for (auto c : cls) if (std::strchr(c, aa[i]) && std::strchr(c, aa[j])) { v *= 2.5; break; }
      m.ex[i * 20 + j] = v;
    }
    for (int i = 0; i < 20; i++) for (int j = 0; j < i; j++) { double v = 0.5 * (m.ex[i * 20 + j] + m.ex[j * 20 + i]); m.ex[i * 20 + j] = m.ex[j * 20 + i] = v; }
  }
  m.normaliseAndDecompose();
  return m;
}

static const double BIN0 = std::log(1e-6), BINW = 0.1;
int CountBins::bin(double t) { int b = (int)std::floor((std::log(std::max(t, 1e-6)) - BIN0) / BINW); return std::max(0, std::min(NB - 1, b)); }
double CountBins::mid(int b) { return std::exp(BIN0 + (b + 0.5) * BINW); }

namespace {
struct Fit {
  int S; const double* pi; const CountBins* cb; std::vector<double> mu; double sig; std::vector<int> used; double tot;
  double eval(const std::vector<double>& th, std::vector<double>& g) const {
    int n = S; double q[20]; std::vector<double> b(n * n), s(n * n, 0.0); double lam[20], V[400];
    for (int i = 0; i < n; i++) q[i] = std::sqrt(pi[i]);
    int k = 0; double pen = 0;
    for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++, k++) { s[i * n + j] = s[j * n + i] = std::exp(th[k]); double d = (th[k] - mu[k]) / sig; pen += 0.5 * d * d; }
    for (int i = 0; i < n; i++) { double d = 0; for (int j = 0; j < n; j++) if (i != j) { b[i * n + j] = q[i] * s[i * n + j] * q[j]; d += s[i * n + j] * pi[j]; } b[i * n + i] = -d; }
    jacobiEigen(n, b, lam, V);
    std::vector<double> M(n * n, 0.0), H(n * n), W(n * n); double ll = 0;
    for (int bi : used) {
      double t = CountBins::mid(bi); const double* C = &cb->c[(size_t)bi * n * n]; double e[20];
      for (int a = 0; a < n; a++) e[a] = std::exp(lam[a] * t);
      for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
        double x = 0; for (int a = 0; a < n; a++) x += V[i * n + a] * e[a] * V[j * n + a];
        x = std::max(x, 1e-12); double c = C[i * n + j]; H[i * n + j] = c / x; ll += c * std::log(x * q[j] / q[i]);
      }
      for (int i = 0; i < n; i++) for (int a = 0; a < n; a++) { double x = 0; for (int j = 0; j < n; j++) x += H[i * n + j] * V[j * n + a]; W[i * n + a] = x; }
      for (int a = 0; a < n; a++) for (int c = 0; c < n; c++) {
        double x = 0; for (int i = 0; i < n; i++) x += V[i * n + a] * W[i * n + c];
        double d = lam[a] - lam[c], phi = std::fabs(d) * t < 1e-7 ? t * e[a] : (e[a] - e[c]) / d; M[a * n + c] += x * phi;
      }
    }
    std::vector<double> K(n * n);
    for (int i = 0; i < n; i++) for (int c = 0; c < n; c++) { double x = 0; for (int a = 0; a < n; a++) x += V[i * n + a] * M[a * n + c]; W[i * n + c] = x; }
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { double x = 0; for (int c = 0; c < n; c++) x += W[i * n + c] * V[j * n + c]; K[i * n + j] = x; }
    g.assign(th.size(), 0.0); k = 0;
    for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++, k++) {
      double d = (K[i * n + j] + K[j * n + i]) * q[i] * q[j] - pi[j] * K[i * n + i] - pi[i] * K[j * n + j];
      g[k] = -(d * s[i * n + j] - (th[k] - mu[k]) / (sig * sig)) / tot;
    }
    return -(ll - pen) / tot;
  }
};
}  // namespace

// Limited-memory BFGS minimiser (memory 8) with backtracking.
static void lbfgs(std::vector<double>& x, const std::function<double(const std::vector<double>&, std::vector<double>&)>& f, int iters) {
  size_t d = x.size(); std::vector<double> g, g2; double fx = f(x, g);
  std::vector<std::vector<double>> Sx, Yx; std::vector<double> rho;
  auto dot = [&](const std::vector<double>& a, const std::vector<double>& b) { double s = 0; for (size_t i = 0; i < d; i++) s += a[i] * b[i]; return s; };
  auto absmax = [](const std::vector<double>& p) { double m = 0; for (double v : p) m = std::max(m, std::fabs(v)); return m; };
  for (int it = 0; it < iters; it++) {
    std::vector<double> p = g, al(Sx.size());
    for (int k = (int)Sx.size() - 1; k >= 0; k--) { al[k] = rho[k] * dot(Sx[k], p); for (size_t i = 0; i < d; i++) p[i] -= al[k] * Yx[k][i]; }
    double sc = Sx.empty() ? 0.3 / std::max(1e-12, std::sqrt(dot(g, g))) : 1 / (rho.back() * dot(Yx.back(), Yx.back()));
    for (auto& v : p) v *= sc;
    for (size_t k = 0; k < Sx.size(); k++) { double be = rho[k] * dot(Yx[k], p); for (size_t i = 0; i < d; i++) p[i] += (al[k] - be) * Sx[k][i]; }
    double slope = -dot(p, g); if (slope >= 0) { p = g; slope = -dot(p, g); Sx.clear(); Yx.clear(); rho.clear(); }
    double mx = absmax(p); if (mx < 1e-7) break;
    double a = std::min(1.0, 2.0 / mx), fn = fx; std::vector<double> xn(d); bool ok = false;
    for (int tr = 0; tr < 20; tr++, a *= 0.4) { for (size_t i = 0; i < d; i++) xn[i] = x[i] - a * p[i]; fn = f(xn, g2); if (fn <= fx + 1e-4 * a * slope) { ok = true; break; } }
    if (!ok) break;
    std::vector<double> s(d), y(d); for (size_t i = 0; i < d; i++) { s[i] = xn[i] - x[i]; y[i] = g2[i] - g[i]; }
    double sy = dot(s, y), df = fx - fn;
    if (sy > 1e-16) { Sx.push_back(s); Yx.push_back(y); rho.push_back(1 / sy); if (Sx.size() > 8) { Sx.erase(Sx.begin()); Yx.erase(Yx.begin()); rho.erase(rho.begin()); } }
    x = xn; g = g2; fx = fn; if (df < 1e-8) break;
  }
}
static double prepare(Fit& f, const Model& m, const Model& prior, double sigma, const CountBins& cb) {
  int n = m.S; f.S = n; f.pi = m.pi; f.cb = &cb; f.sig = sigma; double tot = 0; f.used.clear(); f.mu.clear();
  for (int b = 0; b < CountBins::NB; b++) { double s = 0; for (int i = 0; i < n * n; i++) s += cb.c[(size_t)b * n * n + i]; if (s > 1e-9) { f.used.push_back(b); tot += s; } }
  for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) f.mu.push_back(std::log(prior.ex[i * n + j]));
  return tot;
}
static std::vector<double> logEx(const Model& m) { std::vector<double> x; for (int i = 0; i < m.S; i++) for (int j = i + 1; j < m.S; j++) x.push_back(std::log(std::max(m.ex[i * m.S + j], 1e-6))); return x; }
static void setEx(Model& m, const std::vector<double>& x) { int n = m.S; size_t k = 0; for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++, k++) m.ex[i * n + j] = m.ex[j * n + i] = std::exp(std::max(-12.0, std::min(12.0, x[k]))); }

double fitExchangeabilities(Model& m, const Model& prior, double sigma, const CountBins& cb, int iters) {
  Fit f; f.tot = prepare(f, m, prior, sigma, cb); if (f.used.empty()) return 1;
  auto x = logEx(m); lbfgs(x, [&](const std::vector<double>& a, std::vector<double>& g) { return f.eval(a, g); }, iters);
  setEx(m, x); double r = m.meanRate(); m.normaliseAndDecompose(); return r;
}

double fitShared(std::vector<Model>& ms, Model& global, const Model& prior, double sigma, const std::vector<CountBins>& cb, int iters,
                 const std::function<void(int, const std::function<void(int, int)>&)>& parallel) {
  // Each class keeps its unit-rate time scale: P_k(t) uses ex / meanRate_k, handled through the bin times.
  size_t nm = ms.size(); std::vector<Fit> f(nm); double tot = 0; std::vector<double> w(nm);
  for (size_t m = 0; m < nm; m++) { w[m] = prepare(f[m], ms[m], prior, sigma * std::sqrt((double)nm), cb[m]); tot += w[m]; }
  for (auto& q : f) q.tot = tot;
  auto x = logEx(global);
  std::vector<double> scale(nm, 0.0);  // log scale of each class, refreshed between short optimisations
  for (int outer = 0; outer < 2; outer++) {
    { Model g = global; setEx(g, x); for (size_t m = 0; m < nm; m++) { Model q = g; std::copy(ms[m].pi, ms[m].pi + 20, q.pi); scale[m] = -std::log(q.meanRate()); } }
    lbfgs(x, [&](const std::vector<double>& a, std::vector<double>& g) {
      std::vector<double> v(nm, 0.0); std::vector<std::vector<double>> gs(nm);
      parallel((int)nm, [&](int m, int) {
        if (f[m].used.empty()) { gs[m].assign(a.size(), 0.0); return; }
        std::vector<double> b = a; for (double& z : b) z += scale[m]; Fit q = f[m]; for (double& z : q.mu) z += scale[m]; v[m] = q.eval(b, gs[m]);
      });
      g.assign(a.size(), 0.0); double s = 0; for (size_t m = 0; m < nm; m++) { s += v[m]; for (size_t i = 0; i < g.size(); i++) g[i] += gs[m][i]; } return s;
    }, iters / 2);
  }
  setEx(global, x); global.normaliseAndDecompose();
  for (auto& m : ms) { std::copy(global.ex, global.ex + 400, m.ex); m.normaliseAndDecompose(); }
  return 1;
}
