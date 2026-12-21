// Likelihood kernels: conditional-likelihood vectors (CLVs) are stored in
// groups of 8 alignment patterns, laid out [group][state][8 lanes].
#pragma once
#include <cstdint>
#include <cstddef>

struct Side {
  const float* clv = nullptr;     // inner node vector, or
  const uint8_t* code = nullptr;  // tip state codes
  const int32_t* sc = nullptr;    // per-pattern power-of-two scaler (inner only)
  bool high = false;              // DNA tip uses codes >= 8
};

struct Kernels {
  // out = (PA*A) o (PB*B), rescaled by powers of two when small
  void (*nv[2])(int ng, float* out, int32_t* so, const Side& A, const float* PA, const Side& B, const float* PB);
  // same product without scaling (used to build eigen-space tables)
  void (*prod[2])(int ng, float* out, const Side& A, const float* PA, const Side& B, const float* PB);
  // out = PA*A
  void (*mul[2])(int ng, float* out, const Side& A, const float* PA);
  // f = sum_s (PA*A)_s (PB*B)_s M_s ; so = summed scalers
  void (*dot3[2])(int ng, float* f, const Side& A, const float* PA, const Side& B, const float* PB, const float* M);
  // f += w * sum_s X_s M_s
  void (*dot2[2])(int ng, float* f, const float* X, const float* M);
  // accumulate value and two derivatives from an eigen-space table
  void (*deriv[2])(int ng, const float* st, const float* e, float* f0, float* f1, float* f2);
  // accumulate value only
  void (*value[2])(int ng, const float* st, const float* e, float* f0);
  // multiply table groups by a per-lane factor
  void (*scale[2])(int ng, float* st, const float* fac);
  // cnt[i*S+j] += sum_sites (XP_i) * Y_j * g   (expected joint state counts)
  void (*counts[2])(int ng, const float* X, const float* Y, const float* g, double* cnt);
  // P(t) = L diag(exp(lam t)) R ; f = sum_s A_s C_s sum_j W_sj B_j D_j
  void (*pmat[2])(const double* lam, const double* L, const double* R, double t, float* out);
  void (*quart[2])(int ng, float* f, const float* A, const float* C, const float* B, const float* D, const float* W);
  double (*lnl)(int ng, const float* f, const int32_t* s, const float* wt);
  void (*d12)(int ng, const float* f0, const float* f1, const float* f2, const float* wt, double* out);
  // sum of |i-j| style work for neighbour joining: q = d*k - r ; returns min and index
  void (*njrow)(const float* d, const float* r, float ri, float k, int n, float& best, int& idx);
  // per-lane relative block factors w_b*2^(s_b-max) and the maximum scaler; arrays have the given stride
  void (*relscale)(int n, int nb, int stride, const int32_t* s, const float* w, float* fac, int32_t* smax);
  // F[0] = sum_b fac_b * F_b
  void (*mix)(int n, int nb, int stride, float* F, const float* fac);
  // out[0]=comparable sites, out[1]=mismatches, out[2]=mismatches with xor==2 (DNA transitions)
  void (*cmp)(const uint8_t* a, const uint8_t* b, int64_t n, int lim, int64_t* out);
};

constexpr int TIPW4 = 16;   // tip table stride, DNA:    tab[state*16+code]
constexpr int TIPW20 = 24;  // tip table stride, protein: tab[code*24+state]
constexpr int NCODE20 = 24;

const Kernels& kernelsGeneric();
const Kernels& kernelsAvx2();
