#include "start.h"
#include <algorithm>
#include <cmath>
#include <numeric>

static void fillMissing(std::vector<float>& d, int n) {  // pairs without shared sites get a generous default
  float mx = 0; for (float x : d) mx = std::max(mx, x);
  if (mx == 0) mx = 1;
  for (float& x : d) if (x < 0) x = mx;
  for (int i = 0; i < n; i++) d[(size_t)i * n + i] = 0;
}

std::vector<float> simpleDistances(const Patterns& p, const Kernels& K, Pool& tp, double al) {
  int n = p.nt; std::vector<float> d((size_t)n * n, 0.f); int64_t L = (int64_t)p.site[0].size();
  double bf = p.S == 4 ? 0 : 0.94;
  tp.run(n, [&](int i, int) {
    for (int j = 0; j < i; j++) {
      int64_t o[3]; K.cmp(p.site[i].data(), p.site[j].data(), L, p.S, o); double v = -1;
      if (o[0] > 0) {
        double pd = (o[1] + 0.0) / o[0];
        if (p.S == 4) {
          double P = (double)o[2] / o[0], Q = pd - P, a = std::max(1 - 2 * P - Q, 0.02), b = std::max(1 - 2 * Q, 0.02);
          v = al / 2 * (std::pow(a, -1 / al) + 0.5 * std::pow(b, -1 / al) - 1.5);
        } else v = bf * al * (std::pow(std::max(1 - pd / bf, 0.03), -1 / al) - 1);
      }
      d[(size_t)i * n + j] = d[(size_t)j * n + i] = (float)v;
    }
  });
  fillMissing(d, n); return d;
}

// Pairwise maximum-likelihood distances under the fitted model with gamma rates.
std::vector<float> modelDistances(const Patterns& p, const Model& m, double al, Pool& tp) {
  int n = p.nt, S = p.S; std::vector<float> d((size_t)n * n, 0.f); size_t L = p.site[0].size(), step = std::max<size_t>(1, L / 20000);  // long alignments: every step-th site
  const int G = 60; std::vector<double> grid(G), lp((size_t)G * S * S); auto rates = gammaRates(al, 8);
  for (int g = 0; g < G; g++) {
    grid[g] = std::exp(std::log(1e-4) + (std::log(12.0) - std::log(1e-4)) * g / (G - 1)); float P[400]; double* o = &lp[(size_t)g * S * S];
    for (int x = 0; x < S * S; x++) o[x] = 0;
    for (double r : rates) { m.P(grid[g] * r, P); for (int x = 0; x < S * S; x++) o[x] += P[x] / 8; }
    for (int x = 0; x < S * S; x++) o[x] = std::log(o[x]);
  }
  tp.run(n, [&](int i, int) {
    std::vector<int> cnt(32 * 32); std::vector<double> c2(S * S);
    for (int j = 0; j < i; j++) {
      std::fill(cnt.begin(), cnt.end(), 0); const uint8_t *a = p.site[i].data(), *b = p.site[j].data();
      for (size_t k = 0; k < L; k += step) cnt[a[k] * 32 + b[k]]++;
      double tot = 0; for (int x = 0; x < S; x++) for (int y = 0; y < S; y++) tot += c2[x * S + y] = cnt[x * 32 + y];
      double v = -1;
      if (tot > 0) {
        auto f = [&](int g) { double s = 0; const double* o = &lp[(size_t)g * S * S]; for (int x = 0; x < S * S; x++) s += c2[x] * o[x]; return s; };
        int lo = 0, hi = G - 1; while (hi - lo > 2) { int m1 = (lo + hi) / 2; (f(m1) < f(m1 + 1) ? lo : hi) = f(m1) < f(m1 + 1) ? m1 : m1 + 1; }
        int bg = lo; double bv = f(lo); for (int g = lo + 1; g <= hi; g++) { double z = f(g); if (z > bv) { bv = z; bg = g; } }
        v = grid[bg];
        if (bg > 0 && bg < G - 1) { double y0 = f(bg - 1), y1 = bv, y2 = f(bg + 1), den = y0 - 2 * y1 + y2; if (den < 0) v = std::exp(std::log(grid[bg]) + 0.5 * (y0 - y2) / den * std::log(grid[1] / grid[0])); }
      }
      d[(size_t)i * n + j] = d[(size_t)j * n + i] = (float)v;
    }
  });
  fillMissing(d, n); return d;
}

// BIONJ (variance-weighted neighbour joining) on a full matrix, plain NJ above 16000 taxa to halve memory; ties resolve to the lowest index pair.
Tree bionj(std::vector<float> d, int n, const Kernels& K, Pool& tp) {
  Tree t; t.init(n); const bool useVar = n <= knob("VARMAX", 16000); std::vector<float> var; if (useVar) var = d; std::vector<int> node(n), used(2 * n, 0); std::iota(node.begin(), node.end(), 0);
  std::vector<float> r(n, 0.f), rb(n); std::vector<int> ri(n), rj(n); int m = n, next = n;
  auto attach = [&](int v, int u, double l) { l = std::max(l, 1e-6); int sv = used[v]++, su = used[u]++; t.link(v, sv, u, su, l); };
  while (m > 3) {
    int parts = m > 400 ? tp.size() * 4 : 1;
    if ((n - m) % 64 == 0) for (int i = 0; i < m; i++) { double s = 0; for (int j = 0; j < m; j++) s += d[(size_t)i * n + j]; r[i] = (float)s; }
    tp.run(parts, [&](int q, int) {
      int a = (int)(m * std::sqrt((double)q / parts)), b = q + 1 == parts ? m : (int)(m * std::sqrt((double)(q + 1) / parts)); float best = 1e30f;
      rb[q] = 1e30f; ri[q] = -1; int bi = -1, bj = -1;
      for (int i = std::max(a, 1); i < b; i++) { int ix = -1; float old = best; K.njrow(&d[(size_t)i * n], r.data(), r[i], (float)(m - 2), i, best, ix); if (ix >= 0 && best < old) { bi = i; bj = ix; } }
      rb[q] = best; ri[q] = bi < 0 ? -1 : bi; rj[q] = bj;
    });
    int i = -1, j = -1; float bv = 1e31f; for (int q = 0; q < parts; q++) if (ri[q] >= 0 && rb[q] < bv) { bv = rb[q]; i = ri[q]; j = rj[q]; }
    if (i < 0) { i = 1; j = 0; }
    if (j > i) std::swap(i, j);  // j < i
    float *di = &d[(size_t)i * n], *dj = &d[(size_t)j * n], *vi = useVar ? &var[(size_t)i * n] : di, *vj = useVar ? &var[(size_t)j * n] : dj; double dij = di[j], vij = useVar ? vi[j] : 0;
    double li = 0.5 * (dij + (r[i] - r[j]) / (m - 2)), lj = dij - li; double lam = 0.5;
    if (vij > 0) { double s = 0; for (int k = 0; k < m; k++) if (k != i && k != j) s += (double)vj[k] - vi[k]; lam = 0.5 + s / (2 * (m - 2) * vij); }
    lam = std::min(1.0, std::max(0.0, lam));
    int u = next++; attach(node[i], u, li); attach(node[j], u, lj);
    double ru = 0;
    for (int k = 0; k < m; k++) if (k != i && k != j) {
      float x = (float)(lam * (di[k] - li) + (1 - lam) * (dj[k] - lj)), w = useVar ? (float)(lam * vi[k] + (1 - lam) * vj[k] - lam * (1 - lam) * vij) : 0.f;
      r[k] += x - di[k] - dj[k]; ru += x; dj[k] = d[(size_t)k * n + j] = x; if (useVar) vj[k] = var[(size_t)k * n + j] = std::max(w, 0.f);
    }
    r[j] = (float)ru; node[j] = u; int last = m - 1;
    if (i != last) {
      for (int k = 0; k < m; k++) if (k != i && k != last) { d[(size_t)i * n + k] = d[(size_t)k * n + i] = d[(size_t)last * n + k]; if (useVar) var[(size_t)i * n + k] = var[(size_t)k * n + i] = var[(size_t)last * n + k]; }
      d[(size_t)i * n + i] = 0; r[i] = r[last]; node[i] = node[last];
    }
    m--;
  }
  int u = next++;
  double a = d[1], b = d[2], c = d[(size_t)n + 2];
  attach(node[0], u, 0.5 * (a + b - c)); attach(node[1], u, 0.5 * (a + c - b)); attach(node[2], u, 0.5 * (b + c - a));
  return t;
}
