// Unrooted binary tree. Tips are 0..n-1, inner nodes n..2n-3.
#pragma once
#include <array>
#include <string>
#include <vector>

struct Tree {
  int n = 0;
  std::vector<std::array<int, 3>> nb;     // neighbours (tips use slot 0 only)
  std::vector<std::array<double, 3>> len; // matching branch lengths
  void init(int nt) { n = nt; nb.assign(2 * nt - 2, {-1, -1, -1}); len.assign(2 * nt - 2, {0, 0, 0}); }
  int nodes() const { return (int)nb.size(); }
  int slot(int v, int u) const { return nb[v][0] == u ? 0 : nb[v][1] == u ? 1 : 2; }
  double length(int v, int u) const { return len[v][slot(v, u)]; }
  void setLength(int v, int u, double t) { len[v][slot(v, u)] = t; len[u][slot(u, v)] = t; }
  void link(int v, int sv, int u, int su, double t) { nb[v][sv] = u; nb[u][su] = v; len[v][sv] = len[u][su] = t; }
  // Replace neighbour a of v by b.
  void relink(int v, int a, int b, double t) { int s = slot(v, a); nb[v][s] = b; len[v][s] = t; }
  // Detach p (carrying subtree s) and reinsert it in edge (u,v).
  void spr(int p, int s, int u, int v, double merged, double tu, double tv, double ts) {
    int a = -1, b = -1; for (int k = 0; k < 3; k++) if (nb[p][k] != s) (a < 0 ? a : b) = nb[p][k];
    relink(a, p, b, merged); relink(b, p, a, merged);
    relink(u, v, p, tu); relink(v, u, p, tv);
    nb[p] = {s, u, v}; len[p] = {ts, tu, tv}; len[s][slot(s, p)] = ts;
  }
  std::string newick(const std::vector<std::string>& label, bool lengths) const;
};
