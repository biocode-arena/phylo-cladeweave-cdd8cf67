// Alignment input, state encoding, duplicate removal and pattern compression.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct Alignment {
  std::vector<std::string> names;           // all input names
  std::vector<std::string> seqs;            // upper-cased sequences of unique taxa
  std::vector<int> uniq;                    // unique taxon -> input index
  std::vector<std::vector<int>> dups;       // unique taxon -> additional identical inputs
  bool protein = false;
  int64_t len = 0;
  std::vector<std::pair<int64_t, int64_t>> loci;  // zero-based half-open; empty when absent
};
struct Patterns {
  int S = 4, nt = 0, np = 0;
  std::vector<std::vector<uint8_t>> code;   // [taxon][pattern]
  std::vector<float> w; std::vector<int> locus;
  std::vector<std::vector<uint8_t>> site;   // [taxon][site], encoded alignment
};
void readFasta(const std::string& path, Alignment& a, int forceType);  // 0 auto, 1 DNA, 2 protein
void readLoci(const std::string& path, Alignment& a);
Patterns compress(const Alignment& a);
uint32_t codeMask(int S, int code);  // set of states a code is compatible with
constexpr int gapCode(int S) { return S == 4 ? 4 : 20; }
