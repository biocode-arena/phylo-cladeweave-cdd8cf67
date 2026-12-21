// Analysis strategy: model fitting, coarse and fine search, site classes, consensus.
#pragma once
#include "sampler.h"
#include "search.h"

struct Scheme { std::vector<int> seg; int n = 1; };  // pattern -> parameter segment

class Pipeline {
 public:
  Pipeline(const Patterns& p, const Kernels& k, Pool& t, bool v) : P(p), K(k), tp(t), log(v) {}
  Tree run(const Tree& start, const std::vector<double>& pi, const Model& prior, int loci);
  double lnl = 0;
 private:
  struct Stage { View V; Fit F; std::unique_ptr<Engine> E; std::unique_ptr<Search> Q; };
  void open(Stage& s, const Scheme& sc, const Fit& f, const std::vector<int>& pats, const Tree& t);
  std::vector<double> patternRates(const Scheme& sc, const Fit& f, const Tree& t, Stage* whole);
  void rateView(View& R, const Scheme& sc, const Fit& f, const std::vector<double>& rate, int bins);
  bool siteClasses(Stage& base, Scheme& sc, Fit& f, const Tree& t);
  int locusRefine(Stage& L);
  double scanSeconds(const Tree& t, int radius, int thorough, double cats) const;
  size_t batchSize(size_t bytes) const;
  const Patterns& P; const Kernels& K; Pool& tp; bool log;
  std::vector<int> fitPats; bool fitAll = true;
};
