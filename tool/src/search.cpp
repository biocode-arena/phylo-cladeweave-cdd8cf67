#include "search.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

void Search::applyRates() { applyFit(const_cast<View&>(E.V), F); }
void applyFit(View& V, const Fit& F) {
  for (size_t i = 0; i < V.segs.size(); i++) { const Seg& s = V.segs[i]; const SegPar& q = F.seg[s.id]; auto r = gammaRates(q.alpha, s.nb); for (int b = 0; b < s.nb; b++) { V.blocks[s.b0 + b].rate = r[b] * q.rate; V.blocks[s.b0 + b].model = q.model; } }
}

// One parabolic line step on log(alpha) or log(rate), done for all segments at once.
void Search::optRates(bool alpha, double h) {
  size_t ns = F.seg.size(); std::vector<double> x0(ns), bx(ns), bf(ns), f[3]; double mean = 0;
  auto val = [&](size_t i) -> double& { return alpha ? F.seg[i].alpha : F.seg[i].rate; };
  for (size_t i = 0; i < ns; i++) { x0[i] = std::log(val(i)); mean += x0[i] / ns; }
  auto eval = [&](const std::vector<double>& x) {
    for (size_t i = 0; i < ns; i++) val(i) = std::exp(x[i]);
    applyRates(); E.likelihoodOnly(); std::vector<double> l = E.segLnl; l.resize(ns, 0.0);
    if (ns > 1) for (size_t i = 0; i < ns; i++) l[i] -= 0.5 * (x[i] - mean) * (x[i] - mean) / 0.8;  // weak shrinkage
    return l;
  };
  double lo = alpha ? std::log(0.05) : -6, hi = alpha ? std::log(50.0) : 6;
  auto clampx = [&](double x) { return std::max(lo, std::min(hi, x)); };
  for (int k = 0; k < 3; k++) { std::vector<double> x(ns); for (size_t i = 0; i < ns; i++) x[i] = clampx(x0[i] + (k == 0 ? 0 : k == 1 ? -h : h)); f[k] = eval(x); }
  std::vector<double> x(ns);
  for (size_t i = 0; i < ns; i++) {
    bx[i] = x0[i]; bf[i] = f[0][i]; if (f[1][i] > bf[i]) { bf[i] = f[1][i]; bx[i] = clampx(x0[i] - h); } if (f[2][i] > bf[i]) { bf[i] = f[2][i]; bx[i] = clampx(x0[i] + h); }
    double d = f[1][i] - 2 * f[0][i] + f[2][i], s = d < 0 ? 0.5 * h * (f[1][i] - f[2][i]) / d : (f[2][i] > f[1][i] ? 2 * h : -2 * h);
    x[i] = clampx(x0[i] + std::max(-3 * h, std::min(3 * h, s)));
  }
  auto fx = eval(x); for (size_t i = 0; i < ns; i++) { if (fx[i] > bf[i]) bx[i] = x[i]; val(i) = std::exp(bx[i]); }
  if (!alpha) {  // keep the site-weighted mean rate at one
    double a = 0, w = 0; for (const Seg& s : E.V.segs) { double c = 0; for (int j = 0; j < s.ng * 8; j++) c += E.V.wt[(size_t)s.g0 * 8 + j]; a += c * F.seg[s.id].rate; w += c; }
    a /= w; for (auto& s : F.seg) s.rate /= a; for (auto& l : E.T.len) for (double& t : l) t *= a;
  }
  applyRates();
}

// Per-locus frequencies are only adopted where they clearly raise that locus' likelihood.
void Search::selectFrequencies() {
  size_t nm = F.models.size(); if (F.ownPi.size() != nm || nm < 2) return;
  std::vector<Model> best = F.models; std::vector<double> bl; E.likelihoodOnly(); bl = E.segLnl; bl.resize(F.seg.size(), 0.0); std::vector<double> base = bl; int S = F.global.S, used = 0; std::vector<char> own(nm, 0);
  for (double lam : {0.35, 0.7, 1.0}) {
    for (size_t m = 0; m < nm; m++) { Model& q = F.models[m]; for (int i = 0; i < S; i++) q.pi[i] = (1 - lam) * F.global.pi[i] + lam * F.ownPi[m][i]; q.normaliseAndDecompose(); }
    E.likelihoodOnly();
    for (size_t s = 0; s < E.segLnl.size(); s++) { int m = F.seg[s].model; if (E.segLnl[s] > bl[s] && E.segLnl[s] > base[s] + S) { bl[s] = E.segLnl[s]; best[m] = F.models[m]; own[m] = 1; } }
  }
  F.models = best; for (char c : own) used += c;
  if (log) fprintf(stderr, "[%.2fs] own frequencies for %d of %zu loci\n", now(), used, nm);
}

double Search::fitModel(int rounds, double eps) {
  L = E.updateAll(); size_t nm = F.models.size();
  for (int r = 0; r < rounds; r++) {
    double L0 = L; std::vector<CountBins> cb; std::vector<double> mass; E.collectCounts(cb, mass);
    CountBins sum = cb[0]; for (size_t m = 1; m < nm; m++) for (size_t i = 0; i < sum.c.size(); i++) sum.c[i] += cb[m].c[i];
    double sc;
    if (F.sharedClasses) sc = fitShared(F.models, F.global, F.prior, F.sigma, cb, r ? 12 : 25, [&](int k, const std::function<void(int, int)>& f) { tp.run(k, f); });
    else sc = fitExchangeabilities(F.global, F.prior, F.sigma, sum, r ? 15 : 40);
    if (F.sharedClasses) {}
    else if (nm == 1) F.models[0] = F.global;
    else tp.run((int)nm, [&](int m, int) {
      Model& q = F.models[m];
      if (F.ownExchange) fitExchangeabilities(q, F.global, 0.4, cb[m], r ? 15 : 40);
      else { std::copy(F.global.ex, F.global.ex + 400, q.ex); q.normaliseAndDecompose(); }
    });
    for (auto& l : E.T.len) for (double& x : l) x *= sc;
    optRates(true, r ? 0.15 : 0.4); if (F.seg.size() > 1) optRates(false, r ? 0.15 : 0.4);
    E.updateAll(); L = E.smooth(4);
    if (log) fprintf(stderr, "[%.2fs] model round %d lnL %.3f alpha %.3f\n", now(), r, L, F.seg[0].alpha);
    if (r == 0 && !F.ownPi.empty()) { selectFrequencies(); F.ownPi.clear(); L = E.updateAll(); }
    if (L - L0 < eps) break;
  }
  return L;
}

// Path (excluding p) from p to the far end of edge (u,v), never entering s. Empty if unreachable.
static std::vector<int> findPath(const Tree& T, const Move& m) {
  std::vector<int> path; thread_local std::vector<int> from; from.assign(T.nodes(), -1);
  std::vector<std::pair<int, int>> st; st.push_back({m.p, m.s}); from[m.p] = m.p;
  while (!st.empty()) {
    auto [v, u] = st.back(); st.pop_back();
    for (int j = 0; j < 3; j++) {
      int c = T.nb[v][j]; if (c < 0 || c == u) continue; from[c] = v;
      if (v == m.u && c == m.v) { for (int x = c; x != m.p; x = from[x]) path.push_back(x); return path; }
      if (c >= T.n) st.push_back({c, v});
    }
  }
  return path;
}

double Search::spr(int radius, int thorough, double eps, int maxRounds) {
  Tree& T = E.T; int n = T.n; if (n < 4) return L;
  // `active` marks inner nodes whose prunings are rescanned; a full scan starts and ends the phase.
  std::vector<char> active(T.nodes(), 1); bool full = true;
  for (int round = 0; round < maxRounds; round++) {
    std::vector<std::pair<int, int>> pr; for (int p = n; p < T.nodes(); p++) if (active[p]) for (int j = 0; j < 3; j++) pr.push_back({p, T.nb[p][j]});
    std::vector<Move> mv(pr.size()); E.precomputeMatrices(); double Lc = L;
    tp.run((int)pr.size(), [&](int i, int tid) { mv[i] = E.scan(pr[i].first, pr[i].second, radius, thorough, Lc, tid); });
    std::vector<int> idx; for (int i = 0; i < (int)mv.size(); i++) if (mv[i].u >= 0 && mv[i].gain - Lc > eps) idx.push_back(i);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return mv[a].gain != mv[b].gain ? mv[a].gain > mv[b].gain : a < b; });
    if (idx.empty()) {
      if (log) fprintf(stderr, "[%.2fs] spr r%d %s scan of %zu: no moves, lnL %.3f\n", now(), radius, full ? "full" : "partial", pr.size(), L);
      if (full) break;
      std::fill(active.begin(), active.end(), 1); full = true; continue;
    }
    Tree save = T; int applied = 0; double Lold = L; std::vector<int> touched;
    for (int limit = (int)idx.size();; limit = applied > 8 ? applied / 4 : 1) {
      std::vector<char> mark(T.nodes(), 0); applied = 0; touched.clear();
      for (int i : idx) {
        const Move& m = mv[i]; if (applied >= limit) break;
        std::vector<int> path = findPath(save, m); if (path.empty()) continue;
        path.push_back(m.p); for (int j = 0; j < 3; j++) path.push_back(save.nb[m.p][j]);
        bool ok = true; for (int x : path) if (mark[x]) { ok = false; break; }
        if (!ok) continue;
        for (int x : path) { mark[x] = 1; touched.push_back(x); }
        T.spr(m.p, m.s, m.u, m.v, m.tm, m.tu, m.tv, m.ts); applied++;
      }
      E.updateAll(); L = E.smooth(2);
      if (L > Lold || applied <= 1) break;
      T = save;
    }
    if (log) fprintf(stderr, "[%.2fs] spr r%d round %d: %zu scanned, %zu candidates, %d applied, lnL %.3f\n", now(), radius, round, pr.size(), idx.size(), applied, L);
    if (L <= Lold + 1e-3) { if (L < Lold) { T = save; L = E.updateAll(); } if (full) break; std::fill(active.begin(), active.end(), 1); full = true; continue; }
    // rescan near changes and wherever a promising move was left unapplied
    std::fill(active.begin(), active.end(), 0); std::vector<std::pair<int, int>> bfs; for (int x : touched) if (!active[x]) { active[x] = 1; bfs.push_back({x, 0}); }
    for (size_t i = 0; i < bfs.size(); i++) { auto [v, d] = bfs[i]; if (d >= 2) continue; for (int j = 0; j < 3; j++) { int c = T.nb[v][j]; if (c >= 0 && !active[c]) { active[c] = 1; bfs.push_back({c, d + 1}); } } }
    for (size_t i = 0; i < mv.size(); i++) if (mv[i].u >= 0 && mv[i].gain > Lc - 0.5) active[mv[i].p] = 1;
    int cnt = 0; for (int p = n; p < T.nodes(); p++) cnt += active[p]; full = cnt > 0.7 * (T.nodes() - n); if (full) std::fill(active.begin(), active.end(), 1);
  }
  return L;
}
