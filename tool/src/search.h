// Model fitting and topology search on top of the likelihood engine.
#pragma once
#include "engine.h"
#include "start.h"

struct SegPar { int model = 0; double rate = 1, alpha = 1; };
struct Fit {                 // substitution and rate parameters; one entry of `seg` per View segment
  std::vector<Model> models; Model prior, global; std::vector<SegPar> seg; double sigma = 1.0;
  std::vector<std::vector<double>> ownPi;  // empirical frequencies per model (partitioned runs)
  bool sharedClasses = false;  // site-class profiles with one jointly fitted exchangeability matrix
  bool ownExchange = false;  // per-model exchangeabilities, shrunk towards `global`
};

void applyFit(View& V, const Fit& F);  // writes model ids and rates into a gamma view

class Search {
 public:
  Search(const Kernels& k, Pool& p, Engine& e, Fit& f, bool verbose) : K(k), tp(p), E(e), F(f), log(verbose) {}
  double fitModel(int rounds, double eps);   // branch lengths, exchangeabilities, rates, alpha
  double spr(int radius, int thorough, double eps, int maxRounds);
  void init() { applyRates(); L = E.updateAll(); }
  double L = -1e300;
 private:
  void selectFrequencies();
  void applyRates();
  void optRates(bool alpha, double h);
  const Kernels& K; Pool& tp; Engine& E; Fit& F; bool log;
};
