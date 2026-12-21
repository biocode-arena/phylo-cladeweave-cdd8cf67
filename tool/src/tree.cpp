#include "tree.h"
#include <cstdio>
std::string Tree::newick(const std::vector<std::string>& label, bool lengths) const {
  std::string o; char b[40];
  if (n == 1) return label[0] + ";\n";
  if (n == 2) return "(" + label[0] + "," + label[1] + ");\n";
  auto put = [&](double t) { if (lengths) { std::snprintf(b, sizeof b, ":%.6g", t); o += b; } };
  struct F { int v, u, i; }; std::vector<F> st; int r = nb[0][0]; st.push_back({r, -1, 0}); o = "(";
  while (!st.empty()) {
    F& f = st.back();
    if (f.i == 3) { int v = f.v, u = f.u; st.pop_back(); o += ")"; if (u >= 0) put(length(v, u)); continue; }
    int c = nb[f.v][f.i++]; if (c == f.u) continue;
    if (o.back() != '(') o += ",";
    if (c < n) { o += label[c]; put(length(c, f.v)); } else { o += "("; int v = f.v; st.push_back({c, v, 0}); }
  }
  return o + ";\n";
}
