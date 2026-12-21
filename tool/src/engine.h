// Site-parallel and tree-parallel likelihood engine.
#pragma once
#include <memory>
#include "align.h"
#include "kernels.h"
#include "model.h"
#include "tree.h"
#include "util.h"

struct Block { int seg, model; double rate, w; size_t off, soff; };  // offsets in groups
struct Seg { int g0, ng, b0, nb, id; };                                 // consecutive pattern groups sharing blocks
struct Chunk { int seg, g, ng; };

// Patterns arranged into segments, each evaluated under one or more rate/model blocks.
struct View {
  int S = 4, nt = 0, ng = 0; size_t totalGroups = 0;
  std::vector<ABuf<uint8_t>> code; std::vector<char> high;
  ABuf<float> wt; std::vector<int> slotPattern;
  std::vector<Seg> segs; std::vector<Block> blocks; std::vector<Chunk> chunks; int maxChunk = 0, maxNb = 1;
  void build(const Patterns& p, const std::vector<std::vector<int>>& segPats, const std::vector<std::vector<Block>>& segBlocks);
};

struct Ref { const float* clv; const int32_t* sc; const uint8_t* code; bool high; };

struct Move { double gain = -1e300; int p = -1, s = -1, u = -1, v = -1; double tm = 0, tu = 0, tv = 0, ts = 0; };

struct Scratch {
  ABuf<float> table, F, tmp, tmp2, tmp3, q4, q3; ABuf<int32_t> isc; std::vector<ABuf<float>> clv; std::vector<ABuf<int32_t>> sc; std::vector<float> mats; std::vector<double> cs, r0, r1, r2;
  const std::vector<int>* use = nullptr;  // restricts serial evaluations to these chunks
};

class Engine {
 public:
  Engine(const Kernels& k, Pool& p, const View& v, std::vector<Model>& m);
  void setTree(const Tree& t) { T = t; }
  double updateAll();                       // all directed CLVs; returns lnL
  double likelihoodOnly();                  // post-order pass; returns lnL
  std::vector<double> chunkLnl;             // same, per chunk
  std::vector<double> segLnl;               // per-segment lnL of the latest root evaluation
  double smooth(int newtonIters);           // one Gauss-Seidel pass over all branches; returns lnL after refresh
  void collectCounts(std::vector<CountBins>& perModel, std::vector<double>& blockMass);
  Move scan(int p, int s, int radius, int thorough, double Lcur, int tid);
  void setScreening(size_t maxPatterns);    // limits the patterns used for the first, coarse scan
  double siteLik(std::vector<double>& perSlot);  // ln L per pattern slot at the root edge
  double edgeLnl(int u, int v);
  void arrivals(std::vector<float>& cnt);     // expected state arrivals, [slot*S+state], CLVs must be current
  std::vector<double> posteriorRates();      // posterior mean rate per pattern slot (CLVs must be current)
  size_t clvBytes() const { return V.totalGroups * 8 * (V.S + 1) * 4; }
  Tree T; const View& V; std::vector<Model>& M; Pool& tp; const Kernels& K;
  void edgeBuild(const Ref& X, const Ref& Y, Scratch& s, bool par);          // eigen-space table for one branch
  double edgeEval(double t, Scratch& s, bool par, double* d1, double* d2);    // lnL (and derivatives) at length t
  Ref slotRef(int v, int kk) const { size_t i = 3 * (size_t)(v - T.n) + kk; return {clv.data() + i * cl, sc.data() + i * sl, nullptr, false}; }
  void quartet(const Ref r[4], const double len[4], double t, double out[3], Scratch& s, double* perSeg = nullptr);
  void refreshSlot(int v, int kk, Scratch& s, bool par);
  size_t clvLen() const { return cl; } size_t scLen() const { return sl; }
  double optEdge(const Ref& X, const Ref& Y, double& t, int iters, Scratch& s, bool par);
  void nv(float* out, int32_t* so, const Ref& A, double ta, const Ref& B, double tb, Scratch& s, bool par);
  Ref ref(int v, int toward) const;
  Scratch& scratch(int tid) { return *scr[tid]; }
  bool wide() const { return parOK; }
  void precomputeMatrices();

 private:
  void order(int root);
  void ensure(Scratch& s, int depth);
  void nvChunk(const Chunk& c, float* out, int32_t* so, const Ref& A, double ta, const Ref& B, double tb, float* mats) const;
  Side side(const Ref& r, const Block& b, int g, int absg) const;
  void mat(const Model& m, double t, bool tip, float* out) const;
  double combine(const Chunk& c, float* F, int32_t* sc, bool scaled) const;
  double rootLnl(int u, int v, std::vector<double>* perSlot, std::vector<double>* rates = nullptr);
  int k, stride; bool parOK = false; std::vector<int> screen;
  ABuf<float> clv; ABuf<int32_t> sc; size_t cl, sl;
  std::vector<std::unique_ptr<Scratch>> scr;
  struct Op { int v, k; int a, b; double ta, tb; }; std::vector<Op> up, down; int rootTip = 0;
  // Fixed decomposition of the rooted tree into subtrees ("parts") plus a connecting core,
  // used to run traversals in parallel when the alignment is short. Independent of thread count.
  std::vector<int> part; std::vector<std::pair<int, int>> partRoot; std::vector<std::vector<Op>> pUp, pDown; std::vector<Op> cUp, cDown; bool byTree = false;
  void execute(bool withDown); void smoothFrom(int v, int u, int iters, Scratch& s, int owner);
  std::vector<float> pm; std::vector<int> pmIndex; bool havePm = false;   // cached P(t), P(t/2) per directed slot
};
