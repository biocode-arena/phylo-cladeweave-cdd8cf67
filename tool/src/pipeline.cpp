#include "pipeline.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>


// Patterns that fit into `bytes` of gamma-category CLVs (three per inner node).
size_t Pipeline::batchSize(size_t bytes) const { if (int b = knob("BATCH", 0)) return b; return std::max<size_t>(512, bytes / (3 * (size_t)P.nt * 4 * (P.S + 1) * 4)); }

void Pipeline::open(Stage& s, const Scheme& sc, const Fit& f, const std::vector<int>& pats, const Tree& t) {
  std::vector<std::vector<int>> sp(sc.n); for (int i : pats) sp[sc.seg[i]].push_back(i);
  std::vector<std::vector<Block>> sb(sc.n); for (auto& b : sb) for (int i = 0; i < 4; i++) b.push_back({0, 0, 1.0, 0.25, 0, 0});
  s.F = f; s.V.build(P, sp, sb); applyFit(s.V, s.F);
  s.E.reset(new Engine(K, tp, s.V, s.F.models)); s.E->setTree(t); s.Q.reset(new Search(K, tp, *s.E, s.F, log));
}

std::vector<double> Pipeline::patternRates(const Scheme& sc, const Fit& f, const Tree& t, Stage* whole) {
  std::vector<double> out(P.np, 1.0);
  auto take = [&](Stage& s) { s.E->likelihoodOnly(); auto r = s.E->posteriorRates(); for (size_t i = 0; i < r.size(); i++) if (s.V.slotPattern[i] >= 0) out[s.V.slotPattern[i]] = r[i]; };
  if (whole) { take(*whole); return out; }
  size_t B = batchSize((size_t)2 << 30);
  for (size_t a = 0; a < (size_t)P.np; a += B) { std::vector<int> v; for (size_t i = a; i < std::min<size_t>(P.np, a + B); i++) v.push_back((int)i); Stage s; open(s, sc, f, v, t); take(s); }
  return out;
}

// One rate per pattern: patterns are grouped by segment and posterior mean rate, so
// each group needs a single likelihood block instead of four.
void Pipeline::rateView(View& R, const Scheme& sc, const Fit& f, const std::vector<double>& rate, int bins) {
  std::vector<std::vector<std::pair<double, int>>> v(sc.n); for (int i = 0; i < P.np; i++) v[sc.seg[i]].push_back({rate[i], i});
  std::vector<std::vector<int>> sp; std::vector<std::vector<Block>> sb;
  for (int s = 0; s < sc.n; s++) {
    auto& u = v[s]; if (u.empty()) continue; std::sort(u.begin(), u.end()); int nb = std::max(1, std::min(bins, (int)(u.size() / (P.S == 4 ? 48 : 96))));
    for (int b = 0; b < nb; b++) {
      size_t a = u.size() * b / nb / 8 * 8, e = b + 1 == nb ? u.size() : u.size() * (b + 1) / nb / 8 * 8; if (a >= e) continue;
      double m = 0, w = 0; std::vector<int> pt; for (size_t i = a; i < e; i++) { double c = P.w[u[i].second]; m += c * u[i].first; w += c; pt.push_back(u[i].second); }
      sp.push_back(pt); sb.push_back({Block{0, f.seg[s].model, m / w, 1.0, 0, 0}});
    }
  }
  R.build(P, sp, sb);
}

// Site-heterogeneous protein model estimated from the alignment itself. Expected state
// arrivals per site on the current tree are clustered into composition classes, each
// class receives its own frequencies, rate and shape, exchangeabilities are refitted
// jointly, and sites are assigned by their class likelihoods. Accepted only if the full
// mixture likelihood improves the BIC.
bool Pipeline::siteClasses(Stage& base, Scheme& sc, Fit& f, const Tree& t) {
  const int S = P.S; const double* gp = base.F.global.pi; std::vector<float> slot; base.E->updateAll(); base.E->arrivals(slot);
  std::vector<double> single; base.E->siteLik(single);  // the base engine is released afterwards to bound memory
  base.Q.reset(); base.E.reset(); double Lb = 0, sites = 0; for (float w : P.w) sites += w;
  std::vector<int> id; std::vector<const float*> x; for (size_t i = 0; i < base.V.slotPattern.size(); i++) if (base.V.slotPattern[i] >= 0) { id.push_back(base.V.slotPattern[i]); x.push_back(&slot[i * S]); Lb += P.w[id.back()] * single[i]; }
  static const char* seeds[] = {"ILMV", "IV", "LMF", "FWY", "DE", "KR", "NDS", "EQK", "ST", "AS", "AG", "G", "P", "HNQ", "C", "AVC", "RKQ", "TVI"};
  const std::string aa = "ACDEFGHIKLMNPQRSTVWY"; int Kc = 19; std::vector<double> pr(Kc * S), w(Kc, 1.0 / Kc);
  for (int k = 0; k < Kc; k++) { double z = 0; for (int a = 0; a < S; a++) z += pr[k * S + a] = gp[a] * (k == 0 || std::string(seeds[k - 1]).find(aa[a]) == std::string::npos ? 1 : 12); for (int a = 0; a < S; a++) pr[k * S + a] /= z; }
  std::vector<double> lp(Kc * S), post(Kc);
  for (int it = 0; it < 60; it++) {
    std::vector<double> c(Kc * S, 0.0), nw(Kc, 0.0); double tot = 0; for (int i = 0; i < Kc * S; i++) lp[i] = std::log(pr[i]);
    for (size_t i = 0; i < x.size(); i++) {
      double mx = -1e300, z = 0; for (int k = 0; k < Kc; k++) { double l = std::log(w[k]); for (int a = 0; a < S; a++) l += x[i][a] * lp[k * S + a]; post[k] = l; mx = std::max(mx, l); }
      for (double& p : post) z += p = std::exp(p - mx); double ww = P.w[id[i]]; tot += ww;
      for (int k = 0; k < Kc; k++) { double p = post[k] / z * ww; nw[k] += p; for (int a = 0; a < S; a++) c[k * S + a] += p * x[i][a]; }
    }
    for (int k = 0; k < Kc; k++) { w[k] = (nw[k] + 0.5) / (tot + 0.5 * Kc); double z = 0; for (int a = 0; a < S; a++) z += c[k * S + a] += 10 * gp[a]; for (int a = 0; a < S; a++) pr[k * S + a] = std::max(c[k * S + a] / z, 2e-4); z = 0; for (int a = 0; a < S; a++) z += pr[k * S + a]; for (int a = 0; a < S; a++) pr[k * S + a] /= z; }
    std::vector<int> keep; for (int k = 0; k < Kc; k++) if (w[k] * tot >= std::max(40.0, 0.008 * tot) || it < 20) keep.push_back(k);  // drop classes without support
    if ((int)keep.size() < Kc && !keep.empty()) { std::vector<double> p2, w2; double z = 0; for (int k : keep) { w2.push_back(w[k]); z += w[k]; p2.insert(p2.end(), pr.begin() + k * S, pr.begin() + (k + 1) * S); } for (double& q : w2) q /= z; w = w2; pr = p2; Kc = (int)keep.size(); lp.resize(Kc * S); post.resize(Kc); }
  }
  if (Kc < 2) return false;
  Scheme s2; s2.n = Kc; s2.seg.assign(P.np, 0); Fit f2; f2.prior = f.prior; f2.global = base.F.global; f2.sigma = f.sigma; f2.sharedClasses = true;
  for (int k = 0; k < Kc; k++) { Model m = f2.global; for (int a = 0; a < S; a++) m.pi[a] = pr[k * S + a]; m.normaliseAndDecompose(); f2.models.push_back(m); f2.seg.push_back({k, 1.0, base.F.seg[0].alpha}); }
  for (int i = 0; i < Kc * S; i++) lp[i] = std::log(pr[i]);
  for (size_t i = 0; i < x.size(); i++) { double b = -1e300; for (int k = 0; k < Kc; k++) { double l = std::log(w[k]); for (int a = 0; a < S; a++) l += x[i][a] * lp[k * S + a]; if (l > b) { b = l; s2.seg[id[i]] = k; } } }
  Tree t2 = t; double Lm = 0;
  for (int round = 0; round < 2; round++) {
    { Stage c; open(c, s2, f2, fitPats, t2); c.Q->fitModel(2, 1); f2 = c.F; t2 = c.E->T; }
    // class likelihood of every pattern, in memory-bounded batches
    std::vector<std::vector<double>> lk(Kc, std::vector<double>(P.np)); size_t B = batchSize((size_t)4 << 30); Scheme one; one.seg.assign(P.np, 0);
    for (size_t a = 0; a < (size_t)P.np; a += B) {
      std::vector<int> v; for (size_t i = a; i < std::min<size_t>(P.np, a + B); i++) v.push_back((int)i);
      Fit g; g.models = {f2.models[0]}; g.seg = {f2.seg[0]}; Stage c; open(c, one, g, v, t2); std::vector<double> per;
      for (int k = 0; k < Kc; k++) { c.F.models[0] = f2.models[k]; c.F.seg[0] = f2.seg[k]; c.F.seg[0].model = 0; applyFit(c.V, c.F); c.E->likelihoodOnly(); c.E->siteLik(per); for (size_t i = 0; i < per.size(); i++) if (c.V.slotPattern[i] >= 0) lk[k][c.V.slotPattern[i]] = per[i]; }
    }
    for (int it = 0; it < 20; it++) {
      std::vector<double> nw(Kc, 0.0); Lm = 0;
      for (int i = 0; i < P.np; i++) { double mx = -1e300, z = 0; for (int k = 0; k < Kc; k++) { post[k] = std::log(w[k]) + lk[k][i]; mx = std::max(mx, post[k]); } for (int k = 0; k < Kc; k++) z += post[k] = std::exp(post[k] - mx); for (int k = 0; k < Kc; k++) nw[k] += P.w[i] * post[k] / z; Lm += P.w[i] * (mx + std::log(z)); }
      double z = 0; for (double q : nw) z += q; for (int k = 0; k < Kc; k++) w[k] = (nw[k] + 0.5) / (z + 0.5 * Kc);
    }
    for (int i = 0; i < P.np; i++) { double b = -1e300; for (int k = 0; k < Kc; k++) { double l = std::log(w[k]) + lk[k][i]; if (l > b) { b = l; s2.seg[i] = k; } } }
  }
  if (!fitAll) { std::vector<double> q(P.np, 0.0); Lb = 0; size_t B = batchSize((size_t)2 << 30); for (size_t a = 0; a < (size_t)P.np; a += B) { std::vector<int> v; for (size_t i = a; i < std::min<size_t>(P.np, a + B); i++) v.push_back((int)i); Stage c; open(c, sc, base.F, v, t); Lb += c.E->likelihoodOnly(); } }
  double pen = 0.5 * std::log(sites) * (Kc * (S + 1.0) - 2.0 * sc.n); bool ok = Lm - Lb > pen || knob("PHYLO_CLASSES", 0) == 2;
  if (log) fprintf(stderr, "[%.2fs] %d site classes: mixture lnL %.2f vs %.2f, BIC penalty %.1f -> %s\n", now(), Kc, Lm, Lb, pen, ok ? "accepted" : "rejected");
  if (ok) { sc = s2; f = f2; }
  return ok;
}

// Estimated CPU seconds of a full SPR scan, from the average number of regraft targets.
double Pipeline::scanSeconds(const Tree& t, int radius, int thorough, double cats) const {
  int n = t.n, step = std::max(1, (n - 2) / 64); double tot = 0; int m = 0;
  for (int p = n; p < t.nodes(); p += step) {
    std::vector<std::array<int, 3>> st; int s = t.nb[p][0]; for (int j = 1; j < 3; j++) st.push_back({t.nb[p][j], p, 0}); (void)s;
    while (!st.empty()) { auto [v, u, d] = st.back(); st.pop_back(); if (v < n || d >= radius) continue; for (int j = 0; j < 3; j++) if (t.nb[v][j] != u) { tot++; st.push_back({t.nb[v][j], v, d + 1}); } }
    m++;
  }
  double groups = P.np / 8.0, scr = std::min(1.0, (P.S == 4 ? 12000.0 : 3000.0) / P.np); return 3.0 * (n - 2) * groups * cats * (tot / m * 2.3 * scr + thorough * 35) * (P.S == 4 ? 8e-9 : 90e-9);
}

// Discordance-aware refinement for multi-locus input. Around each internal branch every
// locus receives marginal likelihoods of the three resolutions; a resolution's score lets
// a locus follow one of the other two with probability `la` each (as under incomplete
// lineage sorting). A branch is rearranged only when the loci demonstrably disagree and
// the discordance-aware score prefers another resolution.
int Pipeline::locusRefine(Stage& L) {
  Engine& E = *L.E; int nl = (int)L.F.seg.size(), total = 0; static const double las[] = {1e-6, 0.01, 0.03, 0.08, 0.15, 0.22, 0.28, 0.32};
  for (int round = 0; round < 12; round++) {
    E.updateAll(); Tree& T = E.T; int n = T.n; double mean = 0; int c = 0; std::vector<std::pair<int, int>> ed;
    for (int v = n; v < T.nodes(); v++) for (int j = 0; j < 3; j++) if (T.nb[v][j] > v) { ed.push_back({v, T.nb[v][j]}); mean += T.len[v][j]; c++; }
    mean = std::max(mean / std::max(c, 1), 1e-4); struct Sw { double gain; int alt, disc; }; std::vector<Sw> sw(ed.size());
    tp.run((int)ed.size(), [&](int e, int tid) {
      auto [u, v] = ed[e]; int ku = T.slot(u, v), kv = T.slot(v, u); Ref r[4]; double ln[4];
      for (int x = 0; x < 4; x++) { int p = x < 2 ? u : v, k = ((x < 2 ? ku : kv) + 1 + (x & 1)) % 3; r[x] = E.ref(T.nb[p][k], p); ln[x] = T.len[p][k]; }
      const int G = 5; static const double g[G] = {0.05, 0.2, 0.5, 1.0, 2.0}; std::vector<double> seg(3 * nl * G, 0.0), m(3 * nl); double out[3];
      for (int i = 0; i < G; i++) E.quartet(r, ln, std::max(1e-6, g[i] * mean), out, E.scratch(tid), &seg[3 * nl * i]);
      for (int l = 0; l < nl; l++) { double mx = -1e300; for (int i = 0; i < G; i++) for (int q = 0; q < 3; q++) mx = std::max(mx, seg[3 * (nl * i + l) + q]); for (int q = 0; q < 3; q++) { double z = 0; for (int i = 0; i < G; i++) z += std::exp(seg[3 * (nl * i + l) + q] - mx); m[3 * l + q] = std::max(z / G, 1e-290); } }
      double best[3], strict = 0;
      for (int q = 0; q < 3; q++) { best[q] = -1e300; for (double la : las) { double z = 0; for (int l = 0; l < nl; l++) z += std::log((1 - 2 * la) * m[3 * l + q] + la * (m[3 * l + (q + 1) % 3] + m[3 * l + (q + 2) % 3])); if (q == 0 && la == las[0]) strict = z; best[q] = std::max(best[q], z); } }
      int a = best[1] >= best[2] ? 1 : 2; sw[e] = {best[a] - best[0], a, best[0] - strict > 4.0 ? 1 : 0};
    });
    std::vector<int> idx; int disc = 0; for (int e = 0; e < (int)ed.size(); e++) { disc += sw[e].disc; if (sw[e].disc && sw[e].gain > 1.0) idx.push_back(e); }
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return sw[a].gain != sw[b].gain ? sw[a].gain > sw[b].gain : a < b; });
    std::vector<char> mark(T.nodes(), 0); int done = 0;
    for (int e : idx) {
      auto [u, v] = ed[e]; bool ok = !mark[u] && !mark[v]; for (int j = 0; j < 3; j++) ok = ok && !mark[T.nb[u][j]] && !mark[T.nb[v][j]]; if (!ok) continue;
      for (int j = 0; j < 3; j++) mark[T.nb[u][j]] = mark[T.nb[v][j]] = 1;
      int ku = T.slot(u, v), kv = T.slot(v, u), kb = (ku + 2) % 3, kc = (kv + (sw[e].alt == 1 ? 1 : 2)) % 3, B = T.nb[u][kb], C = T.nb[v][kc]; double b = T.len[u][kb], cc = T.len[v][kc]; int sb = T.slot(B, u), sC = T.slot(C, v);
      T.link(u, kb, C, sC, cc); T.link(v, kc, B, sb, b); done++;
    }
    if (log) fprintf(stderr, "[%.2fs] locus refinement: %d/%zu branches with discordant loci, %d rearranged\n", now(), disc, ed.size(), done);
    if (!done) break;
    total += done; E.updateAll(); E.smooth(3);
  }
  return total;
}

Tree Pipeline::run(const Tree& start, const std::vector<double>& pi, const Model& prior, int loci) {
  const int S = P.S, n = P.nt; Tree T = start;
  Fit F; F.prior = F.global = prior; F.sigma = S == 4 ? 1.5 : 0.7; Scheme sc; sc.seg.assign(P.np, 0);
  if (loci > 1 && P.np / loci >= 48) { sc.seg = P.locus; sc.n = loci; }
  const bool own = sc.n > 1 && S == 4 && sc.n <= knob("OWNMAX", 400);  // otherwise loci differ in rate and shape only
  for (int s = 0; s < sc.n; s++) { if (own || s == 0) F.models.push_back(prior); F.seg.push_back({own ? s : 0, 1.0, 1.0}); }
  if (own) {
    F.ownExchange = true; std::vector<std::vector<double>> q(sc.n, std::vector<double>(S)); for (auto& v : q) for (int i = 0; i < S; i++) v[i] = 200 * pi[i];
    for (int t = 0; t < n; t++) for (int i = 0; i < P.np; i++) if (P.code[t][i] < S) q[sc.seg[i]][P.code[t][i]] += P.w[i];
    for (auto& v : q) { double z = std::accumulate(v.begin(), v.end(), 0.0); for (double& x : v) x /= z; } F.ownPi = q;
  }
  size_t B = knob("FITPATS", (int)std::min<size_t>(batchSize((size_t)5 << 30), 1 << 30)); fitAll = (size_t)P.np <= B; size_t nf = fitAll ? P.np : B;
  for (size_t i = 0; i < nf; i++) fitPats.push_back((int)((unsigned __int128)i * P.np / nf));
  int bins = knob("BINS", 6); size_t screen = knob("SCREEN", S == 4 ? 12000 : 3000);
  Stage G; open(G, sc, F, fitPats, T); G.Q->init(); if (log) fprintf(stderr, "[%.2fs] start lnL %.3f\n", now(), G.Q->L);
  G.Q->fitModel(3, 1);
  {  // second starting tree from ML distances under the fitted model; the likelier one is kept
    double L0; Tree t0 = G.E->T; Tree t1 = bionj(modelDistances(P, G.F.global, G.F.seg[0].alpha, tp), n, K, tp); G.E->setTree(t1); G.E->updateAll(); G.E->smooth(4); double L1 = G.E->smooth(4); G.E->setTree(t0); G.E->updateAll(); L0 = G.E->smooth(4); G.Q->L = L0;
    if (log) fprintf(stderr, "[%.2fs] simple-distance start %.2f, model-distance start %.2f\n", now(), L0, L1);
    if (L1 > L0) { G.E->setTree(t1); G.E->updateAll(); G.E->smooth(4); G.Q->L = G.E->smooth(4); }
  }
  auto coarse = [&](int radius, int thorough, double eps) {
    auto rate = patternRates(sc, G.F, G.E->T, fitAll ? &G : nullptr); View R; rateView(R, sc, G.F, rate, bins); Engine E(K, tp, R, G.F.models); E.setScreening(screen); E.setTree(G.E->T);
    Fit f = G.F; Search Q(K, tp, E, f, log); Q.L = E.updateAll(); Q.L = E.smooth(3); Q.spr(radius, thorough, eps, 30); G.E->setTree(E.T);
  };
  coarse(8, 3, 0.05); G.Q->fitModel(3, 0.1);
  if (S == 20 && P.np >= 200 && knob("PHYLO_CLASSES", 1)) { Fit f = G.F; Tree t = G.E->T; if (siteClasses(G, sc, f, t)) { open(G, sc, f, fitPats, t); G.Q->fitModel(2, 1); } else { f = G.F; open(G, sc, f, fitPats, t); G.Q->init(); } }
  Tree& cur = G.E->T; int rad = n <= 150 ? 30 : 12; while (rad > 8 && scanSeconds(cur, rad, 5, 1) > 60) rad--;
  if (fitAll && scanSeconds(cur, rad, 5, 4) < knob("FINE", 12)) { G.E->setScreening(screen); G.Q->spr(rad, 5, 0.02, 20); }
  else coarse(rad, 4, 0.03);
  // posterior consensus, as far as the work and memory budgets allow
  double perSweep = n * (P.np / 8.0) * 14 * (S == 4 ? 8e-9 : 90e-9), chainBytes = 3.0 * n * P.np * (S + 1) * 4.0;
  int chains = 8, sweeps = (int)std::min(60.0, 100.0 / (perSweep * chains)); while (chains > 2 && chainBytes * chains > 8e9) chains -= 2;
  sweeps = knob("SWEEPS", sweeps); if (chainBytes * chains > 1.2e10) sweeps = 0;
  if (sweeps >= 15) {
    G.Q->fitModel(2, 0.1); auto rate = patternRates(sc, G.F, G.E->T, fitAll ? &G : nullptr); View R; rateView(R, sc, G.F, rate, bins);
    SplitTable st = samplePosterior(K, tp, R, G.F.models, G.E->T, chains, sweeps, std::max(5, sweeps / 8), 1.0, log);
    G.E->setTree(greedyConsensus(st, G.E->T)); G.E->updateAll(); for (int i = 0; i < 2; i++) G.E->smooth(4);
  }
  if (loci > 2 && loci <= 5000) {
    bool same = sc.n == loci && !G.F.sharedClasses; Scheme ls; ls.seg = P.locus; ls.n = loci; Fit f = G.F;
    if (!same) { f.models = {G.F.global}; f.seg.assign(loci, {0, 1.0, G.F.seg[0].alpha}); f.sharedClasses = f.ownExchange = false; }
    if (same && fitAll) locusRefine(G);
    else { Tree t = G.E->T; Stage L; open(L, ls, f, fitPats, t); if (locusRefine(L)) { G.E->setTree(L.E->T); } }
    G.E->updateAll();
  }
  lnl = G.E->smooth(4); return G.E->T;
}
