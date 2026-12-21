#include "engine.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

static constexpr double LN2 = 0.693147180559945309417;
static constexpr double TMIN = 1e-6, TMAX = 12.0;

void View::build(const Patterns& p, const std::vector<std::vector<int>>& sp, const std::vector<std::vector<Block>>& sb) {
  S = p.S; nt = p.nt; ng = 0; totalGroups = 0; segs.clear(); blocks.clear(); chunks.clear(); slotPattern.clear(); maxNb = 1; maxChunk = 0;
  for (size_t s = 0; s < sp.size(); s++) {
    if (sp[s].empty()) continue;
    Seg q; q.id = (int)s; q.g0 = ng; q.ng = (int)((sp[s].size() + 7) / 8); q.b0 = (int)blocks.size(); q.nb = (int)sb[s].size();
    for (auto b : sb[s]) { b.seg = (int)segs.size(); b.off = totalGroups; totalGroups += q.ng; blocks.push_back(b); }
    for (size_t i = 0; i < (size_t)q.ng * 8; i++) slotPattern.push_back(i < sp[s].size() ? sp[s][i] : -1);
    ng += q.ng; segs.push_back(q); maxNb = std::max(maxNb, q.nb);
    int cg = std::max(16, std::min(256, (int)(40960 / (q.nb * S * 32))));
    int parts = (q.ng + cg - 1) / cg;
    for (int c = 0; c < parts; c++) { int a = (int)((int64_t)q.ng * c / parts), b = (int)((int64_t)q.ng * (c + 1) / parts); chunks.push_back({(int)segs.size() - 1, q.g0 + a, b - a}); maxChunk = std::max(maxChunk, b - a); }
  }
  code.resize(nt); high.assign(nt, 0); int gap = gapCode(S);
  for (int t = 0; t < nt; t++) {
    code[t].alloc((size_t)ng * 8 + 32);
    for (size_t i = 0; i < slotPattern.size(); i++) { int c = slotPattern[i] < 0 ? gap : p.code[t][slotPattern[i]]; code[t][i] = (uint8_t)c; if (c >= 8) high[t] = 1; }
  }
  wt.alloc((size_t)ng * 8);
  for (size_t i = 0; i < slotPattern.size(); i++) wt[i] = slotPattern[i] < 0 ? 0.f : p.w[slotPattern[i]];
}

Engine::Engine(const Kernels& kk, Pool& p, const View& v, std::vector<Model>& m) : V(v), M(m), tp(p), K(kk) {
  k = V.S == 4 ? 0 : 1; stride = V.S == 4 ? 64 : 576;
  cl = V.totalGroups * 8 * V.S; sl = V.totalGroups * 8;
  size_t in = V.nt > 2 ? 3 * (size_t)(V.nt - 2) : 0;
  clv.alloc(cl * in); sc.alloc(sl * in);
  for (int i = 0; i < tp.size(); i++) scr.emplace_back(new Scratch());
  double cyc = (double)V.totalGroups * (V.S == 4 ? 45 : 450);
  setScreening((size_t)1 << 40);
  parOK = tp.size() > 1 && cyc > 80000 && V.chunks.size() > 1;
}

Ref Engine::ref(int v, int to) const {
  if (v < T.n) return {nullptr, nullptr, V.code[v].data(), V.high[v] != 0};
  size_t i = 3 * (size_t)(v - T.n) + T.slot(v, to);
  return {clv.data() + i * cl, sc.data() + i * sl, nullptr, false};
}
Side Engine::side(const Ref& r, const Block& b, int g, int absg) const {
  Side s; if (r.code) { s.code = r.code + 8 * (size_t)absg; s.high = r.high; } else { s.clv = r.clv + (b.off + g) * 8 * V.S; s.sc = r.sc + (b.off + g) * 8; }
  return s;
}
// Sums matrix columns over the states compatible with each tip code.
static void tipTable(int S, const float* P, float* o, bool high = true) {
  if (S == 4) {
    for (int s = 0; s < 4; s++) {
      const float* p = P + 4 * s; float* q = o + s * TIPW4; float ag = p[0] + p[2], ct = p[1] + p[3];
      q[0] = p[0]; q[1] = p[1]; q[2] = p[2]; q[3] = p[3]; q[4] = ag + ct; q[5] = ag; q[6] = ct; q[7] = p[1] + p[2];
      if (high) { q[8] = p[0] + p[3]; q[9] = p[2] + p[3]; q[10] = p[0] + p[1]; q[11] = p[1] + p[2] + p[3]; q[12] = ag + p[3]; q[13] = ct + p[0]; q[14] = ag + p[1]; q[15] = ag + ct; }
      else for (int c = 8; c < 16; c++) q[c] = 0;
    }
  } else {
    for (int c = 0; c < 20; c++) { float* q = o + c * TIPW20; for (int s = 0; s < 20; s++) q[s] = P[s * 20 + c]; q[20] = q[21] = q[22] = q[23] = 0; }
    static const uint32_t mk[4] = {codeMask(20, 20), codeMask(20, 21), codeMask(20, 22), codeMask(20, 23)};
    for (int c = 20; c < NCODE20; c++) { uint32_t m = mk[c - 20]; float* q = o + c * TIPW20; for (int s = 0; s < 24; s++) q[s] = 0; for (int j = 0; j < 20; j++) if (m >> j & 1) for (int s = 0; s < 20; s++) q[s] += P[s * 20 + j]; }
  }
}
void Engine::mat(const Model& m, double t, bool tip, float* out) const {
  if (!tip) { K.pmat[k](m.lam, m.L, m.R, t, out); return; }
  float P[400]; K.pmat[k](m.lam, m.L, m.R, t, P); tipTable(V.S, P, out);
}

void Engine::nvChunk(const Chunk& c, float* out, int32_t* so, const Ref& A, double ta, const Ref& B, double tb, float* mats) const {
  const Seg& s = V.segs[c.seg]; int g = c.g - s.g0;
  for (int i = 0; i < s.nb; i++) {
    const Block& b = V.blocks[s.b0 + i];
    mat(M[b.model], ta * b.rate, A.code, mats); mat(M[b.model], tb * b.rate, B.code, mats + stride);
    K.nv[k](c.ng, out + (b.off + g) * 8 * V.S, so + (b.off + g) * 8, side(A, b, g, c.g), mats, side(B, b, g, c.g), mats + stride);
  }
}
void Engine::nv(float* out, int32_t* so, const Ref& A, double ta, const Ref& B, double tb, Scratch& s, bool par) {
  if (par && parOK) { tp.run((int)V.chunks.size(), [&](int i, int tid) { Scratch& q = *scr[tid]; ensure(q, 0); nvChunk(V.chunks[i], out, so, A, ta, B, tb, q.mats.data()); }); return; }
  ensure(s, 0); if (s.use) { for (int i : *s.use) nvChunk(V.chunks[i], out, so, A, ta, B, tb, s.mats.data()); return; }
  for (auto& c : V.chunks) nvChunk(c, out, so, A, ta, B, tb, s.mats.data());
}

void Engine::ensure(Scratch& s, int depth) {
  size_t cg = (size_t)V.maxChunk * 8, nb = V.maxNb;
  if (s.F.n == 0) {
    s.F.alloc(cg * (nb * 2 + 3)); s.isc.alloc(cg * (nb + 1)); s.mats.resize(6 * stride);
    s.tmp.alloc(cg * V.S * nb); s.tmp2.alloc(cg * V.S * nb); s.tmp3.alloc(cg * V.S * nb);
  }
  (void)depth;
}

void Engine::order(int root) {
  rootTip = root; up.clear(); down.clear(); partRoot.clear(); int r = T.nb[root][0];
  std::vector<std::pair<int, int>> pre; pre.push_back({r, root});
  for (size_t i = 0; i < pre.size(); i++) { auto [v, u] = pre[i]; if (v < T.n) continue; for (int j = 0; j < 3; j++) if (T.nb[v][j] != u) pre.push_back({T.nb[v][j], v}); }
  for (size_t i = pre.size(); i-- > 0;) {
    auto [v, u] = pre[i]; if (v < T.n) continue; int ku = T.slot(v, u), a = (ku + 1) % 3, b = (ku + 2) % 3;
    up.push_back({v, ku, T.nb[v][a], T.nb[v][b], T.len[v][a], T.len[v][b]});
  }
  for (auto [v, u] : pre) {
    if (v < T.n) continue;
    int ku = T.slot(v, u);
    for (int j = 1; j < 3; j++) { int kc = (ku + j) % 3, ko = (ku + 3 - j) % 3; down.push_back({v, kc, u, T.nb[v][ko], T.len[v][ku], T.len[v][ko]}); }
  }
  byTree = T.n >= knob("TREEPAR", 160) && V.chunks.size() < 24; part.assign(T.nodes(), -1); if (!byTree) return;
  std::vector<int> size(T.nodes(), 0); for (size_t i = pre.size(); i-- > 0;) { auto [v, u] = pre[i]; size[v] += 1; size[u] += size[v]; }
  int lim = std::max(8, T.nodes() / 48); pUp.clear(); pDown.clear(); cUp.clear(); cDown.clear();
  for (auto [v, u] : pre) { if (part[u] >= 0) part[v] = part[u]; else if (v >= T.n && size[v] <= lim) { part[v] = (int)partRoot.size(); partRoot.push_back({v, u}); } }
  pUp.resize(partRoot.size()); pDown.resize(partRoot.size());
  for (auto& o : up) (part[o.v] >= 0 ? pUp[part[o.v]] : cUp).push_back(o);
  for (auto& o : down) (part[o.v] >= 0 ? pDown[part[o.v]] : cDown).push_back(o);
}

// Runs the op lists produced by order(), by site chunks or by subtrees.
void Engine::execute(bool withDown) {
  auto run = [&](const Op& o, const Chunk& c, float* mats) { size_t i = 3 * (size_t)(o.v - T.n) + o.k; nvChunk(c, clv.data() + i * cl, sc.data() + i * sl, ref(o.a, o.v), o.ta, ref(o.b, o.v), o.tb, mats); };
  if (!byTree) {
    tp.run((int)V.chunks.size(), [&](int ci, int tid) {
      Scratch& q = *scr[tid]; ensure(q, 0); for (const Op& o : up) run(o, V.chunks[ci], q.mats.data());
      if (withDown) for (const Op& o : down) run(o, V.chunks[ci], q.mats.data());
    });
    return;
  }
  int np = (int)partRoot.size(); Scratch& s0 = *scr[0]; ensure(s0, 0);
  auto list = [&](const std::vector<Op>& v, Scratch& q) { ensure(q, 0); for (auto& c : V.chunks) for (const Op& o : v) run(o, c, q.mats.data()); };
  tp.run(np, [&](int p, int tid) { list(pUp[p], *scr[tid]); });
  list(cUp, s0); if (!withDown) return;
  list(cDown, s0); tp.run(np, [&](int p, int tid) { list(pDown[p], *scr[tid]); });
}

double Engine::combine(const Chunk& c, float* F, int32_t* s, bool scaled) const {
  int nb = V.segs[c.seg].nb, st = V.maxChunk * 8, n = c.ng * 8; const float* w = V.wt.data() + 8 * (size_t)c.g;
  if (nb == 1) return K.lnl(c.ng, F, scaled ? s : nullptr, w);
  float ww[64]; std::vector<float> big; float* wp = ww; if (nb > 64) { big.resize(nb); wp = big.data(); }
  for (int i = 0; i < nb; i++) wp[i] = (float)V.blocks[V.segs[c.seg].b0 + i].w;
  float* fac = F + (size_t)nb * st; int32_t* mx = s + (size_t)V.maxNb * st;
  K.relscale(n, nb, st, s, wp, fac, mx); K.mix(n, nb, st, F, fac);
  return K.lnl(c.ng, F, mx, w);
}

std::vector<double> Engine::posteriorRates() { std::vector<double> r((size_t)V.ng * 8, 1.0); rootLnl(rootTip, T.nb[rootTip][0], nullptr, &r); return r; }
double Engine::rootLnl(int u, int v, std::vector<double>* per, std::vector<double>* rates) {
  Ref X = ref(u, v), Y = ref(v, u); double t = T.length(u, v); size_t nc = V.chunks.size(); std::vector<double> part(nc);
  int S = V.S, st = V.maxChunk * 8;
  tp.run((int)nc, [&](int ci, int tid) {
    Scratch& q = *scr[tid]; ensure(q, 0); const Chunk& c = V.chunks[ci]; const Seg& s = V.segs[c.seg]; int g = c.g - s.g0;
    for (int i = 0; i < s.nb; i++) {
      const Block& b = V.blocks[s.b0 + i]; const Model& m = M[b.model]; float P[400], I[400] = {0}; K.pmat[k](m.lam, m.L, m.R, t * b.rate, P);
      for (int a = 0; a < S; a++) { I[a * S + a] = 1; for (int d = 0; d < S; d++) P[a * S + d] *= (float)m.pi[a]; }
      Side sx = side(X, b, g, c.g), sy = side(Y, b, g, c.g); float* mt = q.mats.data();
      const float* A = I; const float* B = P; if (sx.code) { tipTable(S, I, mt); A = mt; } if (sy.code) { tipTable(S, P, mt + stride); B = mt + stride; }
      K.mul[k](c.ng, q.tmp.data(), sx, A); K.mul[k](c.ng, q.tmp2.data(), sy, B); K.dot2[k](c.ng, q.F.data() + (size_t)i * st, q.tmp.data(), q.tmp2.data());
      int32_t* o = q.isc.data() + (size_t)i * st; for (int j = 0; j < c.ng * 8; j++) o[j] = (sx.sc ? sx.sc[j] : 0) + (sy.sc ? sy.sc[j] : 0);
    }
    std::vector<float> keep; if (rates) keep.assign(q.F.data(), q.F.data() + (size_t)s.nb * st);
    part[ci] = combine(c, q.F.data(), q.isc.data(), true);
    if (rates && s.nb > 1) for (int j = 0; j < c.ng * 8; j++) {
      double a = 0, z = 0; for (int i = 0; i < s.nb; i++) { double x = (double)keep[(size_t)i * st + j] * q.F[(size_t)(s.nb + i) * st + j]; z += x; a += x * V.blocks[s.b0 + i].rate; }
      (*rates)[(size_t)c.g * 8 + j] = z > 0 ? a / z : 1.0;
    }
    if (rates && s.nb == 1) for (int j = 0; j < c.ng * 8; j++) (*rates)[(size_t)c.g * 8 + j] = V.blocks[s.b0].rate;
    if (per) { const int32_t* mx = q.isc.data() + (s.nb > 1 ? (size_t)V.maxNb * st : 0); for (int j = 0; j < c.ng * 8; j++) (*per)[(size_t)c.g * 8 + j] = std::log(std::max(q.F[j], 1e-37f)) + LN2 * mx[j]; }
  });
  chunkLnl = part; double l = 0; segLnl.assign(V.segs.back().id + 1, 0.0); for (size_t i = 0; i < nc; i++) { l += part[i]; segLnl[V.segs[V.chunks[i].seg].id] += part[i]; } return l;
}
double Engine::siteLik(std::vector<double>& per) { per.assign((size_t)V.ng * 8, 0.0); return rootLnl(rootTip, T.nb[rootTip][0], &per); }
double Engine::edgeLnl(int u, int v) { return rootLnl(u, v, nullptr); }

double Engine::updateAll() { order(0); execute(true); return rootLnl(0, T.nb[0][0], nullptr); }
double Engine::likelihoodOnly() { order(0); execute(false); return rootLnl(0, T.nb[0][0], nullptr); }

void Engine::edgeBuild(const Ref& X, const Ref& Y, Scratch& s, bool par) {
  par = par && parOK; const int S = V.S, nc = (int)V.chunks.size(), st = V.maxChunk * 8;
  s.table.alloc(cl); ensure(s, 0); s.cs.assign(nc, 0.0); s.r0.resize(nc); s.r1.resize(nc); s.r2.resize(nc);
  int nm = (int)M.size(); thread_local std::vector<float> ex, ey; const bool tx = X.code, ty = Y.code;
  ex.resize((size_t)nm * stride); ey.resize((size_t)nm * stride);
  for (int m = 0; m < nm; m++) {
    if (tx) tipTable(S, M[m].E, &ex[(size_t)m * stride]); else std::memcpy(&ex[(size_t)m * stride], M[m].E, sizeof(float) * S * S);
    if (ty) tipTable(S, M[m].E, &ey[(size_t)m * stride]); else std::memcpy(&ey[(size_t)m * stride], M[m].E, sizeof(float) * S * S);
  }
  const float *exp_ = ex.data(), *eyp = ey.data();
  auto build = [&](int ci, Scratch& q) {
    ensure(q, 0); const Chunk& c = V.chunks[ci]; const Seg& sg = V.segs[c.seg]; int g = c.g - sg.g0, n = c.ng * 8;
    for (int i = 0; i < sg.nb; i++) {
      const Block& b = V.blocks[sg.b0 + i]; Side sx = side(X, b, g, c.g), sy = side(Y, b, g, c.g);
      K.prod[k](c.ng, s.table.data() + (b.off + g) * 8 * S, sx, exp_ + (size_t)b.model * stride, sy, eyp + (size_t)b.model * stride);
      int32_t* o = q.isc.data() + (size_t)i * st;
      if (sx.sc && sy.sc) for (int j = 0; j < n; j++) o[j] = sx.sc[j] + sy.sc[j]; else if (sx.sc) std::memcpy(o, sx.sc, 4 * n); else if (sy.sc) std::memcpy(o, sy.sc, 4 * n); else std::memset(o, 0, 4 * n);
    }
    const int32_t* mx = q.isc.data(); const float* w = V.wt.data() + 8 * (size_t)c.g;
    if (sg.nb > 1) {
      float ww[64]; for (int i = 0; i < sg.nb; i++) ww[i] = (float)V.blocks[sg.b0 + i].w;
      float* fac = q.F.data() + (size_t)V.maxNb * st; int32_t* m2 = q.isc.data() + (size_t)V.maxNb * st;
      K.relscale(n, sg.nb, st, q.isc.data(), ww, fac, m2); mx = m2;
      for (int i = 0; i < sg.nb; i++) K.scale[k](c.ng, s.table.data() + (V.blocks[sg.b0 + i].off + g) * 8 * S, fac + (size_t)i * st);
    }
    double a = 0; for (int j = 0; j < n; j++) a += (double)mx[j] * w[j];
    s.cs[ci] = a * LN2;
  };
  if (par) tp.run(nc, [&](int i, int tid) { build(i, *scr[tid]); }); else if (s.use) for (int i : *s.use) build(i, s); else for (int i = 0; i < nc; i++) build(i, s);
}

double Engine::edgeEval(double tt, Scratch& s, bool par, double* d1, double* d2) {
  par = par && parOK; const int S = V.S, nc = (int)V.chunks.size(), st = V.maxChunk * 8;
  auto eval = [&](int ci, Scratch& q) {
    const Chunk& c = V.chunks[ci]; const Seg& sg = V.segs[c.seg]; int g = c.g - sg.g0, n = c.ng * 8;
    float *f0 = q.F.data(), *f1 = f0 + st, *f2 = f1 + st; std::memset(f0, 0, 4 * n); if (d1) { std::memset(f1, 0, 4 * n); std::memset(f2, 0, 4 * n); }
    for (int i = 0; i < sg.nb; i++) {
      const Block& b = V.blocks[sg.b0 + i]; const Model& m = M[b.model]; float e[60];
      for (int a = 0; a < S; a++) { double l = m.lam[a] * b.rate, x = std::exp(l * tt); e[a] = (float)x; e[S + a] = (float)(l * x); e[2 * S + a] = (float)(l * l * x); }
      const float* tb = s.table.data() + (b.off + g) * 8 * S; if (d1) K.deriv[k](c.ng, tb, e, f0, f1, f2); else K.value[k](c.ng, tb, e, f0);
    }
    const float* w = V.wt.data() + 8 * (size_t)c.g; double d[2] = {0, 0};
    s.r0[ci] = K.lnl(c.ng, f0, nullptr, w); if (d1) { K.d12(c.ng, f0, f1, f2, w, d); s.r1[ci] = d[0]; s.r2[ci] = d[1]; }
  };
  if (par) tp.run(nc, [&](int i, int tid) { eval(i, *scr[tid]); }); else if (s.use) for (int i : *s.use) eval(i, s); else for (int i = 0; i < nc; i++) eval(i, s);
  const int nu = s.use ? (int)s.use->size() : nc; double l = 0, a = 0, b = 0; for (int x = 0; x < nu; x++) { const int i = s.use ? (*s.use)[x] : x; l += s.r0[i] + s.cs[i]; if (d1) { a += s.r1[i]; b += s.r2[i]; } }
  if (d1) { *d1 = a; *d2 = b; } return l;
}

double Engine::optEdge(const Ref& X, const Ref& Y, double& t, int iters, Scratch& s, bool par) {
  edgeBuild(X, Y, s, par);
  double lo = TMIN, hi = TMAX, x = std::min(std::max(t, TMIN), TMAX), l, a, b, best = -1e300, bt = x;
  for (int it = 0;; it++) {
    l = edgeEval(x, s, par, &a, &b);
    if (l > best) { best = l; bt = x; }
    if (it >= iters) break;
    if (a > 0) lo = x; else hi = x;
    double nx = b < 0 ? x - a / b : (a > 0 ? x * 3 : x / 3);
    nx = std::max(x / 20, std::min(x * 8, nx));
    if (nx <= lo) nx = lo == x ? x : (lo + x) * 0.5;
    if (nx >= hi) nx = hi == x ? x : (hi + x) * 0.5;
    if ((x <= TMIN * 1.0001 && a <= 0) || (x >= TMAX * 0.9999 && a >= 0)) break;
    double dx = nx - x;
    if (std::fabs(dx) < 1e-3 * x + 1e-6 || std::fabs(a * dx) < 1e-3) { double p = l + a * dx + 0.5 * b * dx * dx; if (b < 0 && p >= best) { best = p; bt = nx; } break; }
    x = nx;
  }
  t = bt; return best;
}

// lnL of ((A,B),(C,D)), ((A,C),(B,D)) and ((A,D),(C,B)) with central branch t; branch messages are shared.
void Engine::quartet(const Ref r[4], const double len[4], double t, double out[3], Scratch& s, double* perSeg) {
  const int S = V.S, st = V.maxChunk * 8; ensure(s, 0); size_t bs = (size_t)V.maxChunk * 8 * S; s.q4.alloc(bs * 4); out[0] = out[1] = out[2] = 0;
  s.q3.alloc((size_t)3 * st * V.maxNb); alignas(32) float W[400];
  for (const Chunk& c : V.chunks) {
    const Seg& sg = V.segs[c.seg]; int g = c.g - sg.g0, n = c.ng * 8;
    for (int i = 0; i < sg.nb; i++) {
      const Block& b = V.blocks[sg.b0 + i]; const Model& m = M[b.model]; int32_t* o = s.isc.data() + (size_t)i * st; std::memset(o, 0, 4 * n);
      for (int x = 0; x < 4; x++) {
        Side sd = side(r[x], b, g, c.g); mat(m, len[x] * b.rate, r[x].code, s.mats.data()); K.mul[k](c.ng, s.q4.data() + x * bs, sd, s.mats.data());
        if (sd.sc) for (int j = 0; j < n; j++) o[j] += sd.sc[j];
      }
      K.pmat[k](m.lam, m.L, m.R, t * b.rate, W); for (int x = 0; x < S; x++) for (int y = 0; y < S; y++) W[x * S + y] *= (float)m.pi[x];
      const float *A = s.q4.data(), *B = A + bs, *C = B + bs, *D = C + bs; float* f = s.q3.data() + (size_t)i * st; size_t ts = (size_t)st * V.maxNb;
      K.quart[k](c.ng, f, A, B, C, D, W); K.quart[k](c.ng, f + ts, A, C, B, D, W); K.quart[k](c.ng, f + 2 * ts, A, D, C, B, W);
    }
    for (int x = 0; x < 3; x++) { std::memcpy(s.F.data(), s.q3.data() + (size_t)x * st * V.maxNb, sizeof(float) * st * sg.nb); double l = combine(c, s.F.data(), s.isc.data(), true); out[x] += l; if (perSeg) perSeg[3 * sg.id + x] += l; }
  }
}

void Engine::refreshSlot(int v, int kk, Scratch& s, bool par) {
  int a = (kk + 1) % 3, b = (kk + 2) % 3; size_t i = 3 * (size_t)(v - T.n) + kk;
  nv(clv.data() + i * cl, sc.data() + i * sl, ref(T.nb[v][a], v), T.len[v][a], ref(T.nb[v][b], v), T.len[v][b], s, par);
}

// Depth-first Gauss-Seidel pass below branch (v,u). Stays inside part `owner`; from the core
// (owner -1) a part is entered only for the branch leading to it.
void Engine::smoothFrom(int v0, int u0, int iters, Scratch& s, int owner) {
  struct Fr { int v, u, st; }; std::vector<Fr> stk; stk.push_back({v0, u0, 0}); const bool par = !byTree;
  while (!stk.empty()) {
    Fr& f = stk.back(); int v = f.v, u = f.u;
    if (f.st == 0) {
      double t = T.length(v, u); optEdge(ref(v, u), ref(u, v), t, iters, s, par); T.setLength(v, u, t);
      if (v < T.n || (byTree && part[v] != owner)) { stk.pop_back(); continue; }
    }
    int ku = T.slot(v, u);
    if (f.st < 2) { int kc = (ku + 1 + f.st) % 3; f.st++; refreshSlot(v, kc, s, par); stk.push_back({T.nb[v][kc], v, 0}); continue; }
    refreshSlot(v, ku, s, par); stk.pop_back();
  }
}

double Engine::smooth(int iters) {
  if (byTree) tp.run((int)partRoot.size(), [&](int p, int tid) { smoothFrom(partRoot[p].first, partRoot[p].second, iters, *scr[tid], p); });
  smoothFrom(T.nb[0][0], 0, iters, *scr[0], -1);
  return updateAll();
}

void Engine::collectCounts(std::vector<CountBins>& per, std::vector<double>& mass) {
  int S = V.S, nm = (int)M.size(), nc = (int)V.chunks.size(), st = V.maxChunk * 8, pc = std::min(nc, 16), pe = std::max(1, std::min(16 / pc, 16)), np = pc * pe;
  std::vector<std::vector<CountBins>> acc(np, std::vector<CountBins>(nm)); std::vector<std::vector<double>> ms(np, std::vector<double>(V.blocks.size(), 0.0));
  std::vector<std::pair<int, int>> ed; for (int v = 0; v < T.nodes(); v++) for (int j = 0; j < (v < T.n ? 1 : 3); j++) if (T.nb[v][j] > v) ed.push_back({v, T.nb[v][j]});
  tp.run(np, [&](int part, int tid) {
    const int cp = part / pe, ep = part % pe; Scratch& q = *scr[tid]; ensure(q, 0); std::vector<double> cnt(S * S); size_t bst = (size_t)V.maxChunk * 8 * S;
    for (int ci = (int)((int64_t)nc * cp / pc); ci < (int)((int64_t)nc * (cp + 1) / pc); ci++) {
      const Chunk& c = V.chunks[ci]; const Seg& sg = V.segs[c.seg]; int g = c.g - sg.g0, n = c.ng * 8; const float* w = V.wt.data() + 8 * (size_t)c.g;
      std::vector<float> P((size_t)sg.nb * S * S), ww(sg.nb), gg(n + 8); float* G = (float*)(((uintptr_t)gg.data() + 31) & ~(uintptr_t)31);
      for (size_t e = ed.size() * ep / pe; e < ed.size() * (ep + 1) / pe; e++) {
        auto [u, v] = ed[e]; double t = T.length(u, v); Ref X = ref(u, v), Y = ref(v, u); float* mt = q.mats.data(); float I[400] = {0}; for (int a = 0; a < S; a++) I[a * S + a] = 1;
        for (int i = 0; i < sg.nb; i++) {
          const Block& b = V.blocks[sg.b0 + i]; const Model& m = M[b.model]; float* p = &P[(size_t)i * S * S]; K.pmat[k](m.lam, m.L, m.R, t * b.rate, p); ww[i] = (float)b.w;
          for (int a = 0; a < S; a++) for (int d = 0; d < S; d++) p[a * S + d] *= (float)m.pi[a];
          Side sx = side(X, b, g, c.g), sy = side(Y, b, g, c.g); const float* B = p; 
          tipTable(S, I, mt); if (sy.code) { tipTable(S, p, mt + stride); B = mt + stride; }
          K.mul[k](c.ng, q.tmp.data() + i * bst, sx, sx.code ? mt : I); K.mul[k](c.ng, q.tmp3.data() + i * bst, sy, B); K.mul[k](c.ng, q.tmp2.data() + i * bst, sy, sy.code ? mt : I);
          K.dot2[k](c.ng, q.F.data() + (size_t)i * st, q.tmp.data() + i * bst, q.tmp3.data() + i * bst);
          int32_t* o = q.isc.data() + (size_t)i * st; for (int j = 0; j < n; j++) o[j] = (sx.sc ? sx.sc[j] : 0) + (sy.sc ? sy.sc[j] : 0);
        }
        float* fac = q.F.data() + (size_t)V.maxNb * st; K.relscale(n, sg.nb, st, q.isc.data(), ww.data(), fac, q.isc.data() + (size_t)V.maxNb * st);
        std::vector<float> tot(n, 0.f); for (int i = 0; i < sg.nb; i++) for (int j = 0; j < n; j++) tot[j] += q.F[(size_t)i * st + j] * fac[(size_t)i * st + j];
        for (int i = 0; i < sg.nb; i++) {
          const Block& b = V.blocks[sg.b0 + i]; double sm = 0;
          for (int j = 0; j < n; j++) { G[j] = w[j] * fac[(size_t)i * st + j] / std::max(tot[j], 1e-37f); if (e == 0) sm += G[j] * q.F[(size_t)i * st + j]; }
          if (e == 0) ms[part][sg.b0 + i] += sm;
          std::fill(cnt.begin(), cnt.end(), 0.0); K.counts[k](c.ng, q.tmp.data() + i * bst, q.tmp2.data() + i * bst, G, cnt.data());
          CountBins& cb = acc[part][b.model]; if (cb.c.empty()) cb.init(S); double* o = &cb.c[(size_t)CountBins::bin(t * b.rate) * S * S]; const float* p = &P[(size_t)i * S * S];
          for (int a = 0; a < S * S; a++) o[a] += cnt[a] * p[a];
        }
      }
    }
  });
  per.assign(nm, {}); for (auto& p : per) p.init(S); mass.assign(V.blocks.size(), 0.0);
  for (int p = 0; p < np; p++) { for (int m = 0; m < nm; m++) if (!acc[p][m].c.empty()) for (size_t i = 0; i < per[m].c.size(); i++) per[m].c[i] += acc[p][m].c[i]; for (size_t i = 0; i < mass.size(); i++) mass[i] += ms[p][i]; }
}

void Engine::arrivals(std::vector<float>& out) {
  const int S = V.S, st = V.maxChunk * 8; out.assign((size_t)V.ng * 8 * S, 0.f); std::vector<std::pair<int, int>> ed;
  for (int v = 0; v < T.nodes(); v++) for (int j = 0; j < (v < T.n ? 1 : 3); j++) if (T.nb[v][j] > v) ed.push_back({v, T.nb[v][j]});
  tp.run((int)V.chunks.size(), [&](int ci, int tid) {
    Scratch& q = *scr[tid]; ensure(q, 0); const Chunk& c = V.chunks[ci]; const Seg& sg = V.segs[c.seg]; int g = c.g - sg.g0, n = c.ng * 8; size_t bs = (size_t)V.maxChunk * 8 * S;
    q.q4.alloc(bs * 4 * sg.nb); std::vector<float> ww(sg.nb), dg((size_t)sg.nb * S), tot(n); alignas(32) float I[400] = {0}, P[400]; for (int a = 0; a < S; a++) I[a * S + a] = 1;
    float* mt = q.mats.data(); float* acc = &out[(size_t)c.g * 8 * S];
    for (size_t e = 0; e < ed.size(); e++) {
      auto [u, v] = ed[e]; double t = T.length(u, v); Ref X = ref(u, v), Y = ref(v, u);
      for (int i = 0; i < sg.nb; i++) {
        const Block& b = V.blocks[sg.b0 + i]; const Model& m = M[b.model]; K.pmat[k](m.lam, m.L, m.R, t * b.rate, P); ww[i] = (float)b.w;
        for (int a = 0; a < S; a++) { for (int d = 0; d < S; d++) P[a * S + d] *= (float)m.pi[a]; dg[(size_t)i * S + a] = P[a * S + a]; }
        Side sx = side(X, b, g, c.g), sy = side(Y, b, g, c.g); float* z = q.q4.data() + i * bs * 4;
        tipTable(S, I, mt); tipTable(S, P, mt + stride);
        K.mul[k](c.ng, z, sx, sx.code ? mt : I); K.mul[k](c.ng, z + bs, sy, sy.code ? mt : I);
        K.mul[k](c.ng, z + 2 * bs, sy, sy.code ? mt + stride : P); K.mul[k](c.ng, z + 3 * bs, sx, sx.code ? mt + stride : P);
        K.dot2[k](c.ng, q.F.data() + (size_t)i * st, z, z + 2 * bs);
        int32_t* o = q.isc.data() + (size_t)i * st; for (int j = 0; j < n; j++) o[j] = (sx.sc ? sx.sc[j] : 0) + (sy.sc ? sy.sc[j] : 0);
      }
      float* fac = q.F.data() + (size_t)V.maxNb * st; K.relscale(n, sg.nb, st, q.isc.data(), ww.data(), fac, q.isc.data() + (size_t)V.maxNb * st);
      std::fill(tot.begin(), tot.end(), 0.f); for (int i = 0; i < sg.nb; i++) for (int j = 0; j < n; j++) tot[j] += q.F[(size_t)i * st + j] * fac[(size_t)i * st + j];
      for (int i = 0; i < sg.nb; i++) {
        const float *x = q.q4.data() + i * bs * 4, *y = x + bs, *U = y + bs, *W = U + bs; const float* fc = fac + (size_t)i * st;
        for (int h = 0; h < c.ng; h++) for (int s = 0; s < S; s++) for (int l = 0; l < 8; l++) {
          size_t o = ((size_t)h * S + s) * 8 + l; float gg = fc[h * 8 + l] / std::max(tot[h * 8 + l], 1e-37f), d = dg[(size_t)i * S + s] * x[o] * y[o];
          float ar = 0.5f * gg * (x[o] * U[o] + y[o] * W[o]) - gg * d; if (e == 0) ar += gg * x[o] * U[o];  // plus one draw for the root state
          acc[(size_t)(h * 8 + l) * S + s] += std::max(ar, 0.f);
        }
      }
    }
  });
}

void Engine::precomputeMatrices() {
  size_t nb = V.blocks.size(), ne = 0; pmIndex.assign(3 * (size_t)T.nodes(), -1); std::vector<std::pair<int, int>> ed;
  for (int v = 0; v < T.nodes(); v++) for (int j = 0; j < (v < T.n ? 1 : 3); j++) { int u = T.nb[v][j]; if (u > v) { pmIndex[3 * (size_t)v + j] = pmIndex[3 * (size_t)u + T.slot(u, v)] = (int)ne++; ed.push_back({v, u}); } }
  havePm = ne * nb * 3 * stride <= (size_t)knob("PMCACHE", 100000000); if (!havePm) return;
  pm.resize(ne * nb * 3 * stride);
  tp.run((int)ne, [&](int e, int) {
    auto [v, u] = ed[e]; double t = T.length(v, u); bool tip = v < T.n;
    for (size_t b = 0; b < nb; b++) { const Block& B = V.blocks[b]; const Model& m = M[B.model]; float* o = &pm[((size_t)e * nb + b) * 3 * stride]; mat(m, t * B.rate, tip, o); K.pmat[k](m.lam, m.L, m.R, t * B.rate * 0.5, o + stride); if (tip) tipTable(V.S, o + stride, o + 2 * stride); }
  });
}

void Engine::setScreening(size_t maxPatterns) {
  screen.clear(); size_t tot = (size_t)V.ng * 8; int nc = (int)V.chunks.size();
  if (tot <= maxPatterns * 3 / 2) { for (int i = 0; i < nc; i++) screen.push_back(i); return; }
  // Systematic sample over chunks ordered by rate, so every rate class stays represented.
  std::vector<int> ord(nc); for (int i = 0; i < nc; i++) ord[i] = i;
  auto rate = [&](int c) { return V.blocks[V.segs[V.chunks[c].seg].b0].rate; };
  std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return rate(a) < rate(b); });
  double step = (double)tot / maxPatterns, acc = 0, next = step * 0.5;
  for (int i : ord) { double w = V.chunks[i].ng * 8.0; if (acc + w > next) { screen.push_back(i); next = std::max(next, acc) + step * w; } acc += w; }
  if (screen.empty()) screen.push_back(ord[nc / 2]);
  std::sort(screen.begin(), screen.end());
}

// Lazy subtree-prune-regraft scan: subtree s hanging from p is removed and every
// edge within `radius` is scored with fixed lengths; the best few are optimised.
Move Engine::scan(int p, int s, int radius, int thorough, double Lcur, int tid) {
  Move best; best.p = p; best.s = s; best.gain = -1e300;
  int a = -1, b = -1; for (int j = 0; j < 3; j++) if (T.nb[p][j] != s) (a < 0 ? a : b) = T.nb[p][j];
  if (a < T.n && b < T.n) return best;
  Scratch& q = *scr[tid]; ensure(q, 0); const int S = V.S; size_t nbAll = V.blocks.size();
  Ref RA = ref(a, p), RB = ref(b, p), RS = ref(s, p); double tm = T.length(p, a) + T.length(p, b), ts0 = T.length(p, s);
  if (screen.size() < V.chunks.size()) q.use = &screen;
  optEdge(RA, RB, tm, 3, q, false); q.use = nullptr;
  struct Tg { int u, v, par, dep, sib; }; thread_local std::vector<Tg> tg; tg.clear();
  auto grow = [&](int from, int at, int parent, int dep, auto&& self) -> void {  // `at` entered from `from`
    if (at < T.n || dep >= radius) return;
    int c[2], n = 0; for (int j = 0; j < 3; j++) if (T.nb[at][j] != from) c[n++] = T.nb[at][j];
    for (int j = 0; j < 2; j++) { int id = (int)tg.size(); tg.push_back({at, c[j], parent, dep, c[1 - j]}); self(at, c[j], id, dep + 1, self); }
  };
  grow(p, a, -1, 0, grow); grow(p, b, -2, 0, grow);
  int nt = (int)tg.size(); if (!nt) return best;
  thread_local std::vector<double> sco; sco.assign(nt, 0.0); int maxDep = 0; for (auto& t : tg) maxDep = std::max(maxDep, t.dep);
  size_t bs = (size_t)V.maxChunk * 8 * S, ss = (size_t)V.maxChunk * 8, lvl = bs * V.maxNb, sll = ss * V.maxNb;
  thread_local ABuf<float> D; thread_local ABuf<int32_t> Ds; D.alloc(lvl * (maxDep + 2)); Ds.alloc(sll * (maxDep + 2));
  thread_local std::vector<float> mm; mm.resize(nbAll * 3 * stride); float loc[4 * 576];
  for (size_t i = 0; i < nbAll; i++) {
    const Block& B = V.blocks[i]; const Model& m = M[B.model]; float* o = &mm[i * 3 * stride];
    mat(m, tm * B.rate, RA.code, o); mat(m, tm * B.rate, RB.code, o + stride);
    float P[400]; K.pmat[k](m.lam, m.L, m.R, ts0 * B.rate, P); for (int x = 0; x < S; x++) for (int y = 0; y < S; y++) P[x * S + y] *= (float)m.pi[x];
    if (RS.code) tipTable(S, P, o + 2 * stride); else std::memcpy(o + 2 * stride, P, sizeof(float) * S * S);
  }
  for (int sci : screen) {
    const Chunk& c = V.chunks[sci]; const Seg& sg = V.segs[c.seg]; int g = c.g - sg.g0, n = c.ng * 8;
    for (int i = 0; i < sg.nb; i++) { const Block& B = V.blocks[sg.b0 + i]; K.mul[k](c.ng, q.tmp.data() + i * bs, side(RS, B, g, c.g), &mm[(size_t)(sg.b0 + i) * 3 * stride + 2 * stride]); }
    for (int ti = 0; ti < nt; ti++) {
      const Tg& t = tg[ti]; Ref sib = ref(t.sib, t.u), C = ref(t.v, t.u); int ku = T.slot(t.u, t.v), ks = T.slot(t.u, t.sib);
      for (int i = 0; i < sg.nb; i++) {
        const Block& B = V.blocks[sg.b0 + i]; Side par; const float* mp;
        if (t.par < 0) { par = side(t.par == -1 ? RB : RA, B, g, c.g); mp = &mm[(size_t)(sg.b0 + i) * 3 * stride + (t.par == -1 ? stride : 0)]; }
        else { par.clv = D.data() + lvl * (t.dep - 1) + i * bs; par.sc = Ds.data() + sll * (t.dep - 1) + i * ss; mp = nullptr; }
        const float *ms, *h1, *h2; const Side sC = side(C, B, g, c.g);
        if (havePm) {
          size_t bi = sg.b0 + i; auto at = [&](int e) { return &pm[((size_t)e * nbAll + bi) * 3 * stride]; };
          if (!mp) mp = at(pmIndex[3 * (size_t)t.u + T.slot(t.u, tg[t.par].u)]);
          ms = at(pmIndex[3 * (size_t)t.u + ks]); const float* h = at(pmIndex[3 * (size_t)t.u + ku]); h1 = h + stride; h2 = sC.code ? h + 2 * stride : h1;
        } else {
          const Model& m = M[B.model]; if (!mp) { K.pmat[k](m.lam, m.L, m.R, T.length(t.u, tg[t.par].u) * B.rate, loc); mp = loc; }
          mat(m, T.len[t.u][ks] * B.rate, sib.code, loc + stride); ms = loc + stride; K.pmat[k](m.lam, m.L, m.R, T.len[t.u][ku] * B.rate * 0.5, loc + 2 * stride); h1 = h2 = loc + 2 * stride;
          if (sC.code) { tipTable(S, h1, loc + 3 * stride); h2 = loc + 3 * stride; }
        }
        float* d = D.data() + lvl * t.dep + i * bs; int32_t* dsc = Ds.data() + sll * t.dep + i * ss;
        K.nv[k](c.ng, d, dsc, par, mp, side(sib, B, g, c.g), ms);
        Side sd; sd.clv = d; sd.sc = dsc; K.dot3[k](c.ng, q.F.data() + i * ss, sd, h1, sC, h2, q.tmp.data() + i * bs);
        int32_t* o = q.isc.data() + i * ss; const int32_t* sS = RS.code ? nullptr : RS.sc + (B.off + g) * 8;
        for (int j = 0; j < n; j++) o[j] = dsc[j]; if (sC.sc) for (int j = 0; j < n; j++) o[j] += sC.sc[j]; if (sS) for (int j = 0; j < n; j++) o[j] += sS[j];
      }
      sco[ti] += combine(c, q.F.data(), q.isc.data(), true);
    }
  }
  std::vector<int> idx(nt); for (int i = 0; i < nt; i++) idx[i] = i; int kt = std::min(nt, thorough);
  std::partial_sort(idx.begin(), idx.begin() + kt, idx.end(), [&](int x, int y) { return sco[x] != sco[y] ? sco[x] > sco[y] : x < y; });
  if (q.clv.size() < 3) { q.clv.resize(3); q.sc.resize(3); for (int i = 0; i < 3; i++) { q.clv[i].alloc(cl); q.sc[i].alloc(sl); } }
  double base = 0; for (int c : screen) base += chunkLnl[c];  // current tree on the screened patterns
  best.tm = tm; best.gain = -1e299; best.u = -1; const bool subset = screen.size() < V.chunks.size();
  // Optimises the three branches around the insertion point; stops early when it cannot beat `need`.
  auto refine = [&](int ti, double& tu, double& tv, double& ts, double need, double slack, int rounds) {
    std::vector<int> path; for (int x = ti;; x = tg[x].par) { path.push_back(x); if (tg[x].par < 0) break; }
    int cur = 0; Ref R = tg[path.back()].par == -1 ? RB : RA; double tr = tm;
    for (size_t i = path.size(); i-- > 0;) { const Tg& t = tg[path[i]]; nv(q.clv[cur].data(), q.sc[cur].data(), R, tr, ref(t.sib, t.u), T.length(t.u, t.sib), q, false); R = {q.clv[cur].data(), q.sc[cur].data(), nullptr, false}; tr = T.length(t.u, t.v); cur ^= 1; }
    const Tg& t = tg[ti]; Ref C = ref(t.v, t.u); double l = -1e300; float* X = q.clv[2].data(); int32_t* Xs = q.sc[2].data(); Ref RX = {X, Xs, nullptr, false};
    if (tu < 0) { tu = tv = tr * 0.5; ts = ts0; }
    for (int it = 0; it < rounds; it++) {
      double l0 = l;
      nv(X, Xs, R, tu, C, tv, q, false); optEdge(RX, RS, ts, 4, q, false);
      nv(X, Xs, R, tu, RS, ts, q, false); optEdge(RX, C, tv, 4, q, false);
      nv(X, Xs, C, tv, RS, ts, q, false); l = optEdge(RX, R, tu, 4, q, false);
      if (l - l0 < 0.05 || l < need - slack) break;
    }
    return l;
  };
  for (int c = 0; c < kt; c++) {
    int ti = idx[c]; if (c && sco[ti] < sco[idx[0]] - 30) break;  // hopeless relative to the best
    double tu = -1, tv = -1, ts = -1;
    if (subset) { q.use = &screen; double ls = refine(ti, tu, tv, ts, base, 60, 2); q.use = nullptr; if (ls < base - 20) continue; }
    double l = refine(ti, tu, tv, ts, std::max(Lcur - 5, best.gain), 5, subset ? 2 : 3); const Tg& t = tg[ti];
    if (l > best.gain) { best.gain = l; best.u = t.u; best.v = t.v; best.tu = tu; best.tv = tv; best.ts = ts; }
  }
  return best;  // gain holds the absolute lnL of the rearranged tree
}
