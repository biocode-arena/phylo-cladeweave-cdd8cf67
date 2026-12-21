#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include "pipeline.h"

static std::string quoteLabel(const std::string& s) {
  bool plain = !s.empty(); for (unsigned char c : s) if (!(std::isalnum(c) || c == '_' || c == '.' || c == '|' || c == '-' || c == '/' || c == '+' || c == '*' || c == '@' || c == '#')) plain = false;
  if (plain) return s;
  std::string o = "'"; for (char c : s) { o += c; if (c == '\'') o += '\''; } return o + "'";
}
static void writeOut(const std::string& path, const std::string& s) { std::ofstream f(path, std::ios::binary); f << s; f.close(); if (!f) throw std::runtime_error("cannot write " + path); }

int main(int argc, char** argv) {
  try {
    if (argc < 4) { fprintf(stderr, "usage: %s msa.fasta out.nwk threads\n", argv[0]); return 2; }
    now(); int threads = std::max(1, std::atoi(argv[3])); const char* ev = std::getenv("PHYLO_VERBOSE"); bool verbose = ev && *ev == '1';
    const char* ft = std::getenv("PHYLO_SEQTYPE"); int force = ft ? (!std::strcmp(ft, "protein") ? 2 : !std::strcmp(ft, "dna") ? 1 : 0) : 0;
    Alignment A; std::string in = argv[1]; readFasta(in, A, force);
    size_t sl = in.rfind('/'); readLoci((sl == std::string::npos ? std::string() : in.substr(0, sl + 1)) + "loci.tsv", A);
    std::vector<std::string> lab; for (size_t i = 0; i < A.uniq.size(); i++) {  // identical sequences become a zero-length ladder
      std::string s = quoteLabel(A.names[A.uniq[i]]); for (int d : A.dups[i]) s = "(" + s + ":0," + quoteLabel(A.names[d]) + ":0)"; lab.push_back(s);
    }
    int n = (int)A.uniq.size();
    if (n <= 3) { std::string o = n == 1 ? lab[0] : "("; if (n > 1) { for (int i = 0; i < n; i++) o += (i ? "," : "") + lab[i]; o += ")"; } writeOut(argv[2], o + ";\n"); return 0; }
    __builtin_cpu_init(); const Kernels& K = !knob("GENERIC", 0) && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") ? kernelsAvx2() : kernelsGeneric();
    Pool tp(threads); Patterns P = compress(A); int S = P.S;
    size_t cap = std::max<size_t>(1000, (size_t)20e9 / (3 * (size_t)n * (S + 1) * 4));  // patterns whose CLVs fit in 20 GB
    if (int c = knob("PATCAP", 0)) cap = c;
    if ((size_t)P.np > cap) {
      Patterns q; q.S = S; q.nt = n; q.np = (int)cap; q.site = std::move(P.site); q.code.resize(n);
      for (size_t i = 0; i < cap; i++) { int k = (int)((unsigned __int128)i * P.np / cap); q.w.push_back(P.w[k]); q.locus.push_back(P.locus[k]); for (int t = 0; t < n; t++) q.code[t].push_back(P.code[t][k]); }
      P = std::move(q);
    }
    if (verbose) fprintf(stderr, "[%.2fs] %d taxa, %d patterns, %s, %zu loci\n", now(), n, P.np, S == 4 ? "DNA" : "protein", A.loci.size());
    std::vector<double> pi(S, 1.0); double tot = S; for (int t = 0; t < n; t++) for (int i = 0; i < P.np; i++) if (P.code[t][i] < S) { pi[P.code[t][i]] += P.w[i]; tot += P.w[i]; }
    for (double& x : pi) x = std::max(x / tot, 1e-4); double ps = std::accumulate(pi.begin(), pi.end(), 0.0); for (double& x : pi) x /= ps;
    Model prior = initialModel(S, pi.data());
    Tree T = bionj(simpleDistances(P, K, tp, 1.0), n, K, tp);
    if (verbose) fprintf(stderr, "[%.2fs] BIONJ done\n", now());
    Pipeline pl(P, K, tp, verbose); Tree out = pl.run(T, pi, prior, (int)std::max<size_t>(1, A.loci.size()));
    writeOut(argv[2], out.newick(lab, true));
    if (verbose) fprintf(stderr, "[%.2fs] done, lnL %.4f\n", now(), pl.lnl);
    return 0;
  } catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
}
