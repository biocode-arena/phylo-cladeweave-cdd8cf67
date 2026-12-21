// Reversible substitution models, discrete rate categories and their estimation.
#pragma once
#include <functional>
#include <vector>
#include <cmath>

struct Model {
  int S = 4;
  double pi[20], ex[400];           // stationary frequencies, symmetric exchangeabilities
  alignas(32) double lam[20], L[400], R[400];   // P(t) = L diag(exp(lam t)) R
  float E[400];                     // E[k*S+i] : projection of a CLV into the eigenbasis
  void normaliseAndDecompose();     // scales ex to one expected change per unit time
  double meanRate() const;
  void P(double t, float* out) const;                 // S x S, row = parent state
};

void jacobiEigen(int n, std::vector<double> a, double* val, double* vec);  // vec columns
std::vector<double> gammaRates(double alpha, int k);                       // mean-of-bin rates
Model initialModel(int S, const double* pi);

// Expected joint state counts binned by evolutionary time.
struct CountBins {
  int S = 4; std::vector<double> c;
  static constexpr int NB = 170;
  static int bin(double t); static double mid(int b);
  void init(int s) { S = s; c.assign((size_t)NB * S * S, 0.0); }
};
// Maximises expected log-likelihood of the binned counts plus a Gaussian prior on
// log exchangeabilities. Returns the factor by which branch lengths should be scaled.
double fitExchangeabilities(Model& m, const Model& prior, double sigma, const CountBins& cb, int iters);
// Joint fit of one exchangeability matrix shared by models with different frequencies; the
// per-model normalisation constant is absorbed by the segment rates (returned factor is 1).
double fitShared(std::vector<Model>& ms, Model& global, const Model& prior, double sigma, const std::vector<CountBins>& cb, int iters,
                 const std::function<void(int, const std::function<void(int, int)>&)>& parallel);
