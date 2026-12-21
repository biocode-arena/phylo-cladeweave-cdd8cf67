// Shared kernel source, compiled once per instruction set (see build.sh).
#include "kernels.h"
#include <cmath>
#include <cstring>
#include <algorithm>
namespace {
typedef float vf __attribute__((vector_size(32)));
typedef int32_t vi __attribute__((vector_size(32)));
typedef double vd __attribute__((vector_size(32)));
typedef float vf4 __attribute__((vector_size(16)));
typedef uint8_t vb8 __attribute__((vector_size(8)));
#define INL inline __attribute__((always_inline))

INL vf ld(const float* p) { return *(const vf*)p; }
INL void st(float* p, vf v) { *(vf*)p = v; }
INL vf set1(float x) { return vf{x, x, x, x, x, x, x, x}; }
INL vf vmaxf(vf a, vf b) { return a > b ? a : b; }
INL double hsumd(vf v) {
  vf4 lo = __builtin_shufflevector(v, v, 0, 1, 2, 3), hi = __builtin_shufflevector(v, v, 4, 5, 6, 7);
  vd s = __builtin_convertvector(lo, vd) + __builtin_convertvector(hi, vd);
  return (s[0] + s[1]) + (s[2] + s[3]);
}
INL vf vlog(vf x) {
  vi b = (vi)x;
  vi e = ((b >> 23) & 255) - 127;
  vf m = (vf)((b & 0x7fffff) | 0x3f800000);
  vi big = m > set1(1.41421356f);
  m = big ? m * 0.5f : m;
  e = e - big;  // big is -1 where true
  vf z = (m - 1.0f) / (m + 1.0f), z2 = z * z;
  vf p = (((set1(1.f / 9) * z2 + 1.f / 7) * z2 + 1.f / 5) * z2 + 1.f / 3) * z2 + 1.f;
  return 2.0f * z * p + __builtin_convertvector(e, vf) * 0.69314718056f;
}

INL void transpose8(const vf r[8], vf o[8]) {
  vf t0 = __builtin_shufflevector(r[0], r[1], 0, 8, 1, 9, 4, 12, 5, 13), t1 = __builtin_shufflevector(r[0], r[1], 2, 10, 3, 11, 6, 14, 7, 15);
  vf t2 = __builtin_shufflevector(r[2], r[3], 0, 8, 1, 9, 4, 12, 5, 13), t3 = __builtin_shufflevector(r[2], r[3], 2, 10, 3, 11, 6, 14, 7, 15);
  vf t4 = __builtin_shufflevector(r[4], r[5], 0, 8, 1, 9, 4, 12, 5, 13), t5 = __builtin_shufflevector(r[4], r[5], 2, 10, 3, 11, 6, 14, 7, 15);
  vf t6 = __builtin_shufflevector(r[6], r[7], 0, 8, 1, 9, 4, 12, 5, 13), t7 = __builtin_shufflevector(r[6], r[7], 2, 10, 3, 11, 6, 14, 7, 15);
  vf u0 = __builtin_shufflevector(t0, t2, 0, 1, 8, 9, 4, 5, 12, 13), u1 = __builtin_shufflevector(t0, t2, 2, 3, 10, 11, 6, 7, 14, 15);
  vf u2 = __builtin_shufflevector(t1, t3, 0, 1, 8, 9, 4, 5, 12, 13), u3 = __builtin_shufflevector(t1, t3, 2, 3, 10, 11, 6, 7, 14, 15);
  vf u4 = __builtin_shufflevector(t4, t6, 0, 1, 8, 9, 4, 5, 12, 13), u5 = __builtin_shufflevector(t4, t6, 2, 3, 10, 11, 6, 7, 14, 15);
  vf u6 = __builtin_shufflevector(t5, t7, 0, 1, 8, 9, 4, 5, 12, 13), u7 = __builtin_shufflevector(t5, t7, 2, 3, 10, 11, 6, 7, 14, 15);
  o[0] = __builtin_shufflevector(u0, u4, 0, 1, 2, 3, 8, 9, 10, 11); o[4] = __builtin_shufflevector(u0, u4, 4, 5, 6, 7, 12, 13, 14, 15);
  o[1] = __builtin_shufflevector(u1, u5, 0, 1, 2, 3, 8, 9, 10, 11); o[5] = __builtin_shufflevector(u1, u5, 4, 5, 6, 7, 12, 13, 14, 15);
  o[2] = __builtin_shufflevector(u2, u6, 0, 1, 2, 3, 8, 9, 10, 11); o[6] = __builtin_shufflevector(u2, u6, 4, 5, 6, 7, 12, 13, 14, 15);
  o[3] = __builtin_shufflevector(u3, u7, 0, 1, 2, 3, 8, 9, 10, 11); o[7] = __builtin_shufflevector(u3, u7, 4, 5, 6, 7, 12, 13, 14, 15);
}

// A prepared operand: PA is either a full matrix or a tip lookup table.
template <int S> struct Op;
template <> struct Op<4> {
  vf P[16]; const float* clv; const uint8_t* code; bool high;
  INL Op(const Side& A, const float* PA) : clv(A.clv), code(A.code), high(A.high) {
    if (clv) for (int i = 0; i < 16; i++) P[i] = set1(PA[i]);
    else for (int s = 0; s < 4; s++) { memcpy(&P[2 * s], PA + s * TIPW4, 64); }
  }
  template <bool TIP> INL void get(int g, vf* o) const {
    if (TIP) {
      vb8 c; memcpy(&c, code + 8 * (size_t)g, 8);
      vi ix = __builtin_convertvector(c, vi);
      if (high) for (int s = 0; s < 4; s++) o[s] = __builtin_shuffle(P[2 * s], P[2 * s + 1], ix);
      else for (int s = 0; s < 4; s++) o[s] = __builtin_shuffle(P[2 * s], ix);
    } else {
      const float* x = clv + 32 * (size_t)g;
      vf a = ld(x), b = ld(x + 8), c = ld(x + 16), d = ld(x + 24);
      for (int s = 0; s < 4; s++) o[s] = P[4 * s] * a + P[4 * s + 1] * b + P[4 * s + 2] * c + P[4 * s + 3] * d;
    }
  }
};
template <> struct Op<20> {
  const float* P; const float* clv; const uint8_t* code;
  INL Op(const Side& A, const float* PA) : P(PA), clv(A.clv), code(A.code) {}
  template <bool TIP> INL void get(int g, vf* o) const {
    if (TIP) {
      const uint8_t* c = code + 8 * (size_t)g;
      for (int h = 0; h < 3; h++) {
        vf r[8], q[8];
        for (int l = 0; l < 8; l++) memcpy(&r[l], P + c[l] * TIPW20 + 8 * h, 32);
        transpose8(r, q);
        for (int l = 0; l < (h < 2 ? 8 : 4); l++) o[8 * h + l] = q[l];
      }
    } else {
      const float* x = clv + 160 * (size_t)g;
      for (int s = 0; s < 20; s += 10) {
        vf a0{}, a1{}, a2{}, a3{}, a4{}, a5{}, a6{}, a7{}, a8{}, a9{};
        for (int k = 0; k < 20; k++) {
          vf v = ld(x + 8 * k); const float* p = P + s * 20 + k;
          a0 += set1(p[0]) * v; a1 += set1(p[20]) * v; a2 += set1(p[40]) * v; a3 += set1(p[60]) * v; a4 += set1(p[80]) * v;
          a5 += set1(p[100]) * v; a6 += set1(p[120]) * v; a7 += set1(p[140]) * v; a8 += set1(p[160]) * v; a9 += set1(p[180]) * v;
        }
        o[s] = a0; o[s + 1] = a1; o[s + 2] = a2; o[s + 3] = a3; o[s + 4] = a4;
        o[s + 5] = a5; o[s + 6] = a6; o[s + 7] = a7; o[s + 8] = a8; o[s + 9] = a9;
      }
    }
  }
};

INL bool anyLess(vf a, float t) {
  vi m = a < set1(t);
#ifdef __AVX2__
  return __builtin_ia32_movmskps256((vf)m) != 0;
#else
  typedef int64_t vl __attribute__((vector_size(32)));
  vl q = (vl)m; return (q[0] | q[1] | q[2] | q[3]) != 0;
#endif
}

template <int S, bool TA, bool TB, bool SC>
void nvImpl(int ng, float* out, int32_t* so, const Side& A, const float* PA, const Side& B, const float* PB) {
  Op<S> a(A, PA), b(B, PB);
  for (int g = 0; g < ng; g++) {
    vf x[S], y[S];
    a.template get<TA>(g, x); b.template get<TB>(g, y);
    float* o = out + (size_t)g * S * 8;
    if (!SC) { for (int s = 0; s < S; s++) st(o + 8 * s, x[s] * y[s]); continue; }
    vf m = x[0] * y[0]; st(o, m);
    for (int s = 1; s < S; s++) { vf z = x[s] * y[s]; st(o + 8 * s, z); m = vmaxf(m, z); }
    vi sc{};
    if (!TA) sc += *(const vi*)(A.sc + 8 * (size_t)g);
    if (!TB) sc += *(const vi*)(B.sc + 8 * (size_t)g);
    if (__builtin_expect(anyLess(m, 1.0f / 1048576), 0)) {
      vi e = (((vi)m) >> 23) - 127;
      vi lo = m < set1(1.0f / 1048576);
      e = lo ? e : e * 0;
      vf fac = (vf)((127 - e) << 23);
      for (int s = 0; s < S; s++) st(o + 8 * s, ld(o + 8 * s) * fac);
      sc += e;
    }
    *(vi*)(so + 8 * (size_t)g) = sc;
  }
}
template <int S> void nvD(int ng, float* out, int32_t* so, const Side& A, const float* PA, const Side& B, const float* PB) {
  if (A.code) { if (B.code) nvImpl<S, true, true, true>(ng, out, so, A, PA, B, PB); else nvImpl<S, true, false, true>(ng, out, so, A, PA, B, PB); }
  else { if (B.code) nvImpl<S, false, true, true>(ng, out, so, A, PA, B, PB); else nvImpl<S, false, false, true>(ng, out, so, A, PA, B, PB); }
}
template <int S> void prodD(int ng, float* out, const Side& A, const float* PA, const Side& B, const float* PB) {
  if (A.code) { if (B.code) nvImpl<S, true, true, false>(ng, out, 0, A, PA, B, PB); else nvImpl<S, true, false, false>(ng, out, 0, A, PA, B, PB); }
  else { if (B.code) nvImpl<S, false, true, false>(ng, out, 0, A, PA, B, PB); else nvImpl<S, false, false, false>(ng, out, 0, A, PA, B, PB); }
}
template <int S> void mulD(int ng, float* out, const Side& A, const float* PA) {
  Op<S> a(A, PA);
  if (A.code) for (int g = 0; g < ng; g++) { vf x[S]; a.template get<true>(g, x); for (int s = 0; s < S; s++) st(out + ((size_t)g * S + s) * 8, x[s]); }
  else for (int g = 0; g < ng; g++) { vf x[S]; a.template get<false>(g, x); for (int s = 0; s < S; s++) st(out + ((size_t)g * S + s) * 8, x[s]); }
}
template <int S, bool TA, bool TB> void dot3Impl(int ng, float* f, const Side& A, const float* PA, const Side& B, const float* PB, const float* M) {
  Op<S> a(A, PA), b(B, PB);
  for (int g = 0; g < ng; g++) {
    vf x[S], y[S];
    a.template get<TA>(g, x); b.template get<TB>(g, y);
    const float* m = M + (size_t)g * S * 8;
    vf t = x[0] * y[0] * ld(m);
    for (int s = 1; s < S; s++) t += x[s] * y[s] * ld(m + 8 * s);
    st(f + 8 * (size_t)g, t);
  }
}
template <int S> void dot3D(int ng, float* f, const Side& A, const float* PA, const Side& B, const float* PB, const float* M) {
  if (A.code) { if (B.code) dot3Impl<S, true, true>(ng, f, A, PA, B, PB, M); else dot3Impl<S, true, false>(ng, f, A, PA, B, PB, M); }
  else { if (B.code) dot3Impl<S, false, true>(ng, f, A, PA, B, PB, M); else dot3Impl<S, false, false>(ng, f, A, PA, B, PB, M); }
}
template <int S> void dot2D(int ng, float* f, const float* X, const float* M) {
  for (int g = 0; g < ng; g++) {
    const float *x = X + (size_t)g * S * 8, *m = M + (size_t)g * S * 8;
    vf t = ld(x) * ld(m);
    for (int s = 1; s < S; s++) t += ld(x + 8 * s) * ld(m + 8 * s);
    st(f + 8 * (size_t)g, t);
  }
}
template <int S> void derivD(int ng, const float* T, const float* e, float* f0, float* f1, float* f2) {
  for (int g = 0; g < ng; g++) {
    const float* c = T + (size_t)g * S * 8;
    vf a{}, b{}, d{};
    for (int s = 0; s < S; s++) { vf v = ld(c + 8 * s); a += v * set1(e[s]); b += v * set1(e[S + s]); d += v * set1(e[2 * S + s]); }
    st(f0 + 8 * (size_t)g, ld(f0 + 8 * (size_t)g) + a);
    st(f1 + 8 * (size_t)g, ld(f1 + 8 * (size_t)g) + b);
    st(f2 + 8 * (size_t)g, ld(f2 + 8 * (size_t)g) + d);
  }
}
template <int S> void valueD(int ng, const float* T, const float* e, float* f0) {
  for (int g = 0; g < ng; g++) {
    const float* c = T + (size_t)g * S * 8; vf a = ld(f0 + 8 * (size_t)g);
    for (int s = 0; s < S; s++) a += ld(c + 8 * s) * set1(e[s]);
    st(f0 + 8 * (size_t)g, a);
  }
}
template <int S> void scaleD(int ng, float* T, const float* fac) {
  for (int g = 0; g < ng; g++) { vf f = ld(fac + 8 * (size_t)g); float* c = T + (size_t)g * S * 8; for (int s = 0; s < S; s++) st(c + 8 * s, ld(c + 8 * s) * f); }
}
template <int S> void countsD(int ng, const float* X, const float* Y, const float* g_, double* cnt) {
  // blocks of 32 groups in float, flushed to double
  for (int g0 = 0; g0 < ng; g0 += 32) {
    int g1 = std::min(ng, g0 + 32);
    for (int i = 0; i < S; i++) {
      vf acc[S]; for (int j = 0; j < S; j++) acc[j] = vf{};
      for (int g = g0; g < g1; g++) {
        vf xi = ld(X + ((size_t)g * S + i) * 8) * ld(g_ + 8 * (size_t)g);
        const float* y = Y + (size_t)g * S * 8;
        for (int j = 0; j < S; j++) acc[j] += xi * ld(y + 8 * j);
      }
      for (int j = 0; j < S; j++) cnt[i * S + j] += hsumd(acc[j]);
    }
  }
}
typedef int64_t vl4 __attribute__((vector_size(32)));
INL vd vexp4(vd x) {  // exp for x <= 0, relative error about 1e-13
  vd lim = vd{} - 600.0; x = x < lim ? lim : x;
  const double magic = 6755399441055744.0;
  vd k = x * 1.4426950408889634 + magic; vl4 e = (vl4)k; vd n = k - magic;
  vd r = x - n * 0.693147180369123816490; r = r - n * 1.90821492927058770002e-10;
  vd p = vd{} + 1.0 / 39916800;
  for (double c : {1.0 / 3628800, 1.0 / 362880, 1.0 / 40320, 1.0 / 5040, 1.0 / 720, 1.0 / 120, 1.0 / 24, 1.0 / 6, 0.5, 1.0, 1.0}) p = p * r + c;
  return (vd)((vl4)p + (e << 52));
}
template <int S> void pmatD(const double* lam, const double* L, const double* R, double t, float* out) {
  constexpr int Q = S / 4; vd e[Q];
  for (int q = 0; q < Q; q++) { vd l; memcpy(&l, lam + 4 * q, 32); e[q] = vexp4(l * t); }
  double ev[S]; memcpy(ev, e, sizeof ev);
  for (int i = 0; i < S; i++) {
    vd row[Q]; for (int q = 0; q < Q; q++) row[q] = vd{};
    for (int k = 0; k < S; k++) { vd c = vd{} + L[i * S + k] * ev[k]; for (int q = 0; q < Q; q++) { vd r; memcpy(&r, R + k * S + 4 * q, 32); row[q] += c * r; } }
    for (int q = 0; q < Q; q++) { vd lo = vd{} + 1e-9; vf4 f = __builtin_convertvector(row[q] > lo ? row[q] : lo, vf4); memcpy(out + i * S + 4 * q, &f, 16); }
  }
}
template <int S> void quartD(int ng, float* f, const float* A, const float* C, const float* B, const float* D, const float* W) {
  for (int g = 0; g < ng; g++) {
    size_t o = (size_t)g * S * 8; vf y[S], t{};
    for (int j = 0; j < S; j++) y[j] = ld(B + o + 8 * j) * ld(D + o + 8 * j);
    for (int s = 0; s < S; s++) { vf z = y[0] * set1(W[s * S]); for (int j = 1; j < S; j++) z += y[j] * set1(W[s * S + j]); t += z * ld(A + o + 8 * s) * ld(C + o + 8 * s); }
    st(f + 8 * (size_t)g, t);
  }
}
double lnlD(int ng, const float* f, const int32_t* s, const float* wt) {
  double tot = 0;
  for (int g0 = 0; g0 < ng; g0 += 16) {
    int g1 = std::min(ng, g0 + 16); vf acc{};
    for (int g = g0; g < g1; g++) {
      vf l = vlog(vmaxf(ld(f + 8 * (size_t)g), set1(1e-37f)));
      if (s) l += __builtin_convertvector(*(const vi*)(s + 8 * (size_t)g), vf) * 0.69314718056f;
      acc += l * ld(wt + 8 * (size_t)g);
    }
    tot += hsumd(acc);
  }
  return tot;
}
void d12D(int ng, const float* f0, const float* f1, const float* f2, const float* wt, double* out) {
  double a = 0, b = 0;
  for (int g0 = 0; g0 < ng; g0 += 16) {
    int g1 = std::min(ng, g0 + 16); vf x{}, y{};
    for (int g = g0; g < g1; g++) {
      vf inv = 1.0f / vmaxf(ld(f0 + 8 * (size_t)g), set1(1e-30f)), w = ld(wt + 8 * (size_t)g);
      vf r = ld(f1 + 8 * (size_t)g) * inv, q = ld(f2 + 8 * (size_t)g) * inv;
      x += w * r; y += w * (q - r * r);
    }
    a += hsumd(x); b += hsumd(y);
  }
  out[0] += a; out[1] += b;
}
void njrowD(const float* d, const float* r, float ri, float k, int n, float& best, int& idx) {
  // minimise k*d[j]-r[j]-ri over j<n ; first index wins ties
  float m = best; int n8 = n & ~7;
  vf vm = set1(1e30f), vk = set1(k);
  for (int j = 0; j < n8; j += 8) { vf dd, rr; memcpy(&dd, d + j, 32); memcpy(&rr, r + j, 32); vf q = vk * dd - rr; vm = q < vm ? q : vm; }
  float lo = 1e30f; for (int l = 0; l < 8; l++) lo = std::min(lo, vm[l]);
  for (int j = n8; j < n; j++) { float q = k * d[j] - r[j]; if (q < lo) lo = q; }
  if (lo - ri < m) {
    int at = -1; float bv = 1e30f;
    for (int j = 0; j < n; j++) { float q = k * d[j] - r[j]; if (q < bv) { bv = q; at = j; } }
    best = bv - ri; idx = at;
  }
}
typedef uint8_t vb __attribute__((vector_size(32)));
typedef uint64_t vq __attribute__((vector_size(32)));
INL int64_t sumBytes(vb v) {
#ifdef __AVX2__
  typedef char vc __attribute__((vector_size(32)));
  vq q = (vq)__builtin_ia32_psadbw256((vc)v, vc{}); return q[0] + q[1] + q[2] + q[3];
#else
  int64_t t = 0; for (int i = 0; i < 32; i++) t += v[i]; return t;
#endif
}
void cmpD(const uint8_t* a, const uint8_t* b, int64_t n, int lim, int64_t* out) {
  int64_t c = 0, m = 0, t = 0, i = 0;
  vb L = vb{} + (uint8_t)lim, two = vb{} + (uint8_t)2;
  while (i + 32 <= n) {
    vb x{}, y{}, z{};
    for (int r = 0; r < 255 && i + 32 <= n; r++, i += 32) {
      vb p, q; memcpy(&p, a + i, 32); memcpy(&q, b + i, 32);
      vb ok = (vb)((p < L) & (q < L)), d = (vb)(p != q) & ok, s = (vb)((p ^ q) == two) & ok;
      x -= ok; y -= d; z -= s;
    }
    c += sumBytes(x); m += sumBytes(y); t += sumBytes(z);
  }
  for (; i < n; i++) if (a[i] < lim && b[i] < lim) { c++; if (a[i] != b[i]) { m++; if ((a[i] ^ b[i]) == 2) t++; } }
  out[0] = c; out[1] = m; out[2] = t;
}
void relscaleD(int n, int nb, int stride, const int32_t* s, const float* w, float* fac, int32_t* mx) {
  for (int i = 0; i < n; i += 8) {
    vi m = *(const vi*)(s + i);
    for (int b = 1; b < nb; b++) { vi x = *(const vi*)(s + (size_t)b * stride + i); m = x > m ? x : m; }
    *(vi*)(mx + i) = m;
    for (int b = 0; b < nb; b++) {
      vi e = *(const vi*)(s + (size_t)b * stride + i) - m; vi lo = e < -120; e = lo ? vi{} - 120 : e;
      st(fac + (size_t)b * stride + i, (vf)((e + 127) << 23) * w[b]);
    }
  }
}
void mixD(int n, int nb, int stride, float* F, const float* fac) {
  for (int i = 0; i < n; i += 8) {
    vf t{}; for (int b = 0; b < nb; b++) t += ld(F + (size_t)b * stride + i) * ld(fac + (size_t)b * stride + i);
    st(F + i, t);
  }
}
const Kernels table = {{nvD<4>, nvD<20>}, {prodD<4>, prodD<20>}, {mulD<4>, mulD<20>}, {dot3D<4>, dot3D<20>}, {dot2D<4>, dot2D<20>},
  {derivD<4>, derivD<20>}, {valueD<4>, valueD<20>}, {scaleD<4>, scaleD<20>}, {countsD<4>, countsD<20>}, {pmatD<4>, pmatD<20>}, {quartD<4>, quartD<20>}, lnlD, d12D, njrowD, relscaleD, mixD, cmpD};
}  // namespace
