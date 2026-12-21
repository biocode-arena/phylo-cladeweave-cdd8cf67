// Posterior sampling of topologies around the ML tree and split consensus.
#pragma once
#include "engine.h"
#include <cstdint>
#include <unordered_map>

struct SplitTable {  // splits keyed by XOR hashes; side never contains tip 0
  struct Item { double count; std::vector<uint64_t> bits; };
  std::unordered_map<uint64_t, Item> m; double total = 0;
  void add(const Tree& t, double w, const std::vector<uint64_t>& key);
  void merge(const SplitTable& o);
};
std::vector<uint64_t> tipKeys(int n);
Tree greedyConsensus(const SplitTable& s, const Tree& fallback);  // fully resolved
// Runs `chains` independent chains of `sweeps` sweeps each from the engine's tree.
SplitTable samplePosterior(const Kernels& K, Pool& tp, const View& V, std::vector<Model>& M, const Tree& start, int chains, int sweeps, int burn, double temper, bool verbose);
