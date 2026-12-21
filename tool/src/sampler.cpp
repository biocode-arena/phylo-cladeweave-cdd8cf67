#include "sampler.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <mutex>

std::vector<uint64_t> tipKeys(int n) { Rng r(0x5eed1234); std::vector<uint64_t> k(n); for (auto& x : k) x = r.next(); return k; }

// Pre-order list of (node, parent) rooted at tip 0.
static std::vector<std::pair<int, int>> preorder(const Tree& t) {
  std::vector<std::pair<int, int>> o; o.push_back({t.nb[0][0], 0});
  for (size_t i = 0; i < o.size(); i++) { auto [v, u] = o[i]; if (v < t.n) continue; for (int j = 0; j < 3; j++) if (t.nb[v][j] != u) o.push_back({t.nb[v][j], v}); }
  return o;
}

void SplitTable::add(const Tree& t, double w, const std::vector<uint64_t>& key) {
  auto o = preorder(t); std::vector<uint64_t> h(t.nodes(), 0); std::vector<int> sz(t.nodes(), 0); total += w; std::vector<int> fresh;
  for (size_t i = o.size(); i-- > 0;) {
    auto [v, u] = o[i]; if (v < t.n) { h[v] = key[v]; sz[v] = 1; }
    if (v >= t.n && u != 0) { auto it = m.find(h[v]); if (it != m.end()) it->second.count += w; else { m[h[v]].count = w; fresh.push_back(v); } }
    if (u != 0) { h[u] ^= h[v]; sz[u] += sz[v]; }
  }
  if (fresh.empty()) return;
  size_t W = (t.n + 63) / 64; std::vector<int> par(t.nodes(), -1); for (auto [v, u] : o) par[v] = u;
  for (int v : fresh) {
    auto& b = m[h[v]].bits; b.assign(W, 0); std::vector<int> st{v};
    while (!st.empty()) { int x = st.back(); st.pop_back(); if (x < t.n) { b[x >> 6] |= 1ull << (x & 63); continue; } for (int j = 0; j < 3; j++) if (t.nb[x][j] != par[x]) st.push_back(t.nb[x][j]); }
  }
}
void SplitTable::merge(const SplitTable& o) {
  total += o.total; for (auto& kv : o.m) { auto it = m.find(kv.first); if (it == m.end()) m.emplace(kv.first, kv.second); else it->second.count += kv.second.count; }
}

// Splits enter in order of posterior weight when compatible with those already accepted.
// The growing multifurcating tree is rooted at tip 0; a cluster is compatible exactly when
// its maximal covered subtrees are siblings, which costs time linear in the cluster size.
Tree greedyConsensus(const SplitTable& s, const Tree& fb) {
  int n = fb.n; size_t W = (n + 63) / 64; SplitTable f; f.add(fb, 1, tipKeys(n));
  struct C { double c; uint64_t h; const std::vector<uint64_t>* b; }; std::vector<C> v;
  for (auto& kv : s.m) v.push_back({kv.second.count + (f.m.count(kv.first) ? 1e-3 : 0), kv.first, &kv.second.bits});
  for (auto& kv : f.m) if (!s.m.count(kv.first)) v.push_back({1e-3, kv.first, &kv.second.bits});
  std::sort(v.begin(), v.end(), [](const C& a, const C& b) { return a.c != b.c ? a.c > b.c : a.h < b.h; });
  int root = n, next = n + 1, taken = 0; std::vector<int> par(2 * n + 2, root), nc(2 * n + 2, 0), cnt(2 * n + 2, 0); nc[root] = n - 1; par[root] = -1;
  std::vector<int> st, seen, top;
  for (auto& c : v) {
    if (taken == n - 3) break;
    st.clear(); seen.clear(); top.clear(); for (size_t w = 0; w < W; w++) for (uint64_t x = (*c.b)[w]; x; x &= x - 1) st.push_back((int)(w * 64) + __builtin_ctzll(x));
    if (st.size() < 2 || (int)st.size() > n - 2) continue;
    std::vector<int> inside = st; bool ok = true;
    for (size_t i = 0; i < inside.size(); i++) { int p = par[inside[i]]; if (cnt[p]++ == 0) seen.push_back(p); if (cnt[p] == nc[p] && p != root) inside.push_back(p); }
    int anchor = -1; for (int p : seen) if (cnt[p] < nc[p] || p == root) { if (anchor < 0) anchor = p; else ok = false; }
    if (anchor < 0) ok = false;
    if (ok) for (int x : inside) if (par[x] == anchor) top.push_back(x);
    if (ok && ((int)top.size() == nc[anchor] || top.size() < 2)) ok = false;
    if (ok) { int u = next++; par[u] = anchor; nc[u] = (int)top.size(); nc[anchor] -= (int)top.size() - 1; for (int x : top) par[x] = u; taken++; }
    for (int p : seen) cnt[p] = 0;
  }
  // convert to a binary tree, resolving leftover polytomies in index order
  std::vector<std::vector<int>> kids(next); for (int x = 1; x < next; x++) if (x != root) kids[par[x]].push_back(x);
  Tree t; t.init(n); std::vector<int> used(2 * n, 0), made(next, -1); int nx = n;
  auto join = [&](int a, int b) { int u = nx++; t.link(a, used[a]++, u, used[u]++, 0.05); t.link(b, used[b]++, u, used[u]++, 0.05); return u; };
  std::vector<int> order; order.push_back(root); for (size_t i = 0; i < order.size(); i++) for (int k : kids[order[i]]) if (k > n) order.push_back(k);
  for (int i = 0; i < n; i++) made[i] = i;
  for (size_t i = order.size(); i-- > 0;) { auto& k = kids[order[i]]; int a = made[k[0]]; for (size_t j = 1; j < k.size(); j++) a = join(a, made[k[j]]); made[order[i]] = a; }
  int r = made[root]; t.link(0, 0, r, used[r]++, 0.05);
  // branch lengths: reuse those of shared splits, otherwise a short default
  auto key = tipKeys(n); auto lens = [&](const Tree& q, std::unordered_map<uint64_t, double>* put) {
    auto o = preorder(q); std::vector<uint64_t> h(q.nodes(), 0);
    for (size_t i = o.size(); i-- > 0;) { auto [x, u] = o[i]; if (x < q.n) h[x] = key[x]; if (put) (*put)[h[x]] = q.length(x, u); if (u) h[u] ^= h[x]; }
    return h;
  };
  std::unordered_map<uint64_t, double> L; lens(fb, &L); auto h = lens(t, nullptr);
  for (auto [x, u] : preorder(t)) { auto it = L.find(h[x]); t.setLength(x, u, it == L.end() ? 0.02 : it->second); }
  return t;
}

namespace {
struct Chain {
  Engine E; Rng rng; double lam, beta; long acc = 0, tried = 0;
  Chain(const Kernels& K, Pool& one, const View& V, std::vector<Model>& M, const Tree& t, uint64_t seed, double beta_) : E(K, one, V, M), rng(seed), beta(beta_) {
    E.setTree(t); double s = 0; int c = 0; for (int v = 0; v < t.nodes(); v++) for (int j = 0; j < (v < t.n ? 1 : 3); j++) { s += t.len[v][j]; c++; } lam = c / std::max(s, 1e-6);
    E.updateAll();
  }
  void visit(int v, int u, Scratch& s) {  // branch (u,v), u nearer the root tip
    Tree& T = E.T; double t = T.length(v, u); E.edgeBuild(E.ref(v, u), E.ref(u, v), s, false); double l = E.edgeEval(t, s, false, nullptr, nullptr);
    for (int r = 0; r < 2; r++) {  // multiplier proposals for the branch length
      double m = std::exp((rng.unit() - 0.5) * (r ? 0.8 : 2.4)), t2 = std::min(std::max(t * m, 1e-6), 12.0), l2 = E.edgeEval(t2, s, false, nullptr, nullptr);
      if (std::log(rng.unit() + 1e-300) < beta * (l2 - l) - lam * (t2 - t) + std::log(t2 / t)) { t = t2; l = l2; }
    }
    T.setLength(v, u, t); if (v < T.n || u < T.n) return;
    // Gibbs choice among the three resolutions around the branch, lengths held fixed
    int kv = T.slot(v, u), ku = T.slot(u, v), up = parent[u] , ka = T.slot(u, up), kb = 3 - ku - ka, k1 = (kv + 1) % 3, k2 = (kv + 2) % 3;
    int A = T.nb[u][ka], B = T.nb[u][kb], C = T.nb[v][k1], D = T.nb[v][k2]; double a = T.len[u][ka], b = T.len[u][kb], c = T.len[v][k1], d = T.len[v][k2];
    tried++; Ref r[4] = {E.ref(A, u), E.ref(B, u), E.ref(C, v), E.ref(D, v)}; double ln[4] = {a, b, c, d}, q[3]; E.quartet(r, ln, t, q, s);
    l = q[0]; double l1 = q[1], l2 = q[2], mx = std::max(l, std::max(l1, l2));
    double p0 = std::exp(beta * (l - mx)), p1 = std::exp(beta * (l1 - mx)), p2 = std::exp(beta * (l2 - mx)), z = p0 + p1 + p2, x = rng.unit() * z;
    if (sink) { credit(C, D, p0 / z); credit(B, D, p1 / z); credit(C, B, p2 / z); }
    if (x < p0) return;
    acc++; int kc = x < p0 + p1 ? k1 : k2, Z = x < p0 + p1 ? C : D; double w = x < p0 + p1 ? c : d;
    T.link(u, kb, Z, T.slot(Z, v), w); T.link(v, kc, B, T.slot(B, u), b); parent[Z] = u; parent[B] = v;
    if (sink) { int o = kc == k1 ? D : C; hash[v] = hash[B] ^ hash[o]; for (size_t i = 0; i < W; i++) bits[v * W + i] = bits[B * W + i] | bits[o * W + i]; }
    E.refreshSlot(u, ku, s, false); E.refreshSlot(v, kv, s, false);
  }
  // Rao-Blackwellised split weights: each visit credits all three resolutions.
  SplitTable* sink = nullptr; std::vector<uint64_t> hash, bits; size_t W = 1;
  void indexSubtrees(const std::vector<uint64_t>& key) {
    const Tree& T = E.T; W = (T.n + 63) / 64; hash.assign(T.nodes(), 0); bits.assign(W * T.nodes(), 0); auto o = preorder(T);
    for (size_t i = o.size(); i-- > 0;) {
      auto [v, u] = o[i]; if (v < T.n) { hash[v] = key[v]; bits[v * W + (v >> 6)] |= 1ull << (v & 63); }
      if (u) { hash[u] ^= hash[v]; for (size_t w = 0; w < W; w++) bits[u * W + w] |= bits[v * W + w]; }
    }
  }
  void credit(int a, int b, double p) {
    if (p < 1e-3) return;
    auto& it = sink->m[hash[a] ^ hash[b]]; it.count += p;
    if (it.bits.empty()) { it.bits.resize(W); for (size_t w = 0; w < W; w++) it.bits[w] = bits[a * W + w] | bits[b * W + w]; }
  }
  std::vector<int> parent;
  void sweep() {
    Tree& T = E.T; Scratch& s = E.scratch(0); parent.assign(T.nodes(), -1); for (auto [v, u] : preorder(T)) parent[v] = u;
    struct Fr { int v, st; }; std::vector<Fr> stk; stk.push_back({T.nb[0][0], 0});
    while (!stk.empty()) {
      Fr& f = stk.back(); int v = f.v;
      if (f.st == 0) { visit(v, parent[v], s); if (v < T.n) { stk.pop_back(); continue; } }
      int ku = T.slot(v, parent[v]);
      if (f.st < 2) { int kc = (ku + 1 + f.st) % 3; f.st++; E.refreshSlot(v, kc, s, false); int c = T.nb[v][kc]; stk.push_back({c, 0}); continue; }
      E.refreshSlot(v, ku, s, false); stk.pop_back();
    }
  }
};
}  // namespace

SplitTable samplePosterior(const Kernels& K, Pool& tp, const View& V, std::vector<Model>& M, const Tree& start, int chains, int sweeps, int burn, double beta, bool verbose) {
  std::vector<SplitTable> part(chains); auto key = tipKeys(start.n); std::vector<double> rate(chains);
  tp.run(chains, [&](int c, int) {
    Pool one(1); Chain ch(K, one, V, M, start, 0xC0FFEEull * (c + 1) + 17 + 7919ull * knob("SEED", 0), beta);
    for (int i = 0; i < burn + sweeps; i++) { if (i == burn) { ch.sink = &part[c]; ch.indexSubtrees(key); } ch.sweep(); }
    part[c].total = sweeps;
    rate[c] = ch.tried ? (double)ch.acc / ch.tried : 0;
  });
  for (int c = 1; c < chains; c++) part[0].merge(part[c]);
  if (verbose) fprintf(stderr, "[%.2fs] sampled %d x %d sweeps, NNI acceptance %.3f, %zu distinct splits\n", now(), chains, sweeps, rate[0], part[0].m.size());
  return part[0];
}
