#include "align.h"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

static const char* AA = "ACDEFGHIKLMNPQRSTVWY";
uint32_t codeMask(int S, int c) {
  if (S == 4) {
    static const uint32_t m[16] = {1, 2, 4, 8, 15, 5, 10, 6, 9, 12, 3, 14, 13, 11, 7, 15};  // R Y S W K M B D H V
    return m[c];
  }
  if (c < 20) return 1u << c;
  auto b = [](char x) { return 1u << (std::strchr(AA, x) - AA); };
  if (c == 21) return b('D') | b('N');
  if (c == 22) return b('E') | b('Q');
  if (c == 23) return b('I') | b('L');
  return (1u << 20) - 1;
}
static void encodeTable(int S, uint8_t* t) {
  std::memset(t, gapCode(S), 256);
  if (S == 4) {
    const char* o = "ACGT"; for (int i = 0; i < 4; i++) t[(int)o[i]] = i; t['U'] = 3;
    const char* amb = "RYSWKMBDHV"; for (int i = 0; i < 10; i++) t[(int)amb[i]] = 5 + i;
  } else {
    for (int i = 0; i < 20; i++) t[(int)AA[i]] = i;
    t['B'] = 21; t['Z'] = 22; t['J'] = 23; t['U'] = (uint8_t)(std::strchr(AA, 'C') - AA); t['O'] = (uint8_t)(std::strchr(AA, 'K') - AA);
  }
}

void readFasta(const std::string& path, Alignment& a, int force) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::string buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  std::vector<std::string> sq; size_t i = 0, n = buf.size();
  while (i < n) {
    size_t e = buf.find('\n', i); if (e == std::string::npos) e = n;
    if (buf[i] == '>') {
      size_t s = i + 1; while (s < e && std::isspace((unsigned char)buf[s])) s++;
      size_t f = s; while (f < e && !std::isspace((unsigned char)buf[f])) f++;
      a.names.push_back(buf.substr(s, f - s)); sq.emplace_back();
    } else if (!sq.empty()) {
      auto& t = sq.back(); for (size_t k = i; k < e; k++) if (!std::isspace((unsigned char)buf[k])) t.push_back((char)std::toupper((unsigned char)buf[k]));
    }
    i = e + 1;
  }
  if (sq.empty()) throw std::runtime_error("no sequences");
  a.len = (int64_t)sq[0].size();
  for (auto& s : sq) if ((int64_t)s.size() != a.len) throw std::runtime_error("sequences are not aligned");
  int64_t nuc = 0, tot = 0;
  for (auto& s : sq) for (char c : s) if (std::isalpha((unsigned char)c) && c != 'N' && c != 'X') { tot++; nuc += std::strchr("ACGTU", c) != nullptr; }
  a.protein = force ? force == 2 : nuc < 0.85 * tot;
  std::unordered_map<std::string, int> seen;
  for (size_t k = 0; k < sq.size(); k++) {
    auto it = seen.find(sq[k]);
    if (it != seen.end()) { a.dups[it->second].push_back((int)k); continue; }
    seen.emplace(sq[k], (int)a.seqs.size()); a.uniq.push_back((int)k); a.dups.emplace_back(); a.seqs.push_back(sq[k]);
  }
}

void readLoci(const std::string& path, Alignment& a) {
  std::ifstream in(path); if (!in) return;
  std::string line; std::getline(in, line); int64_t stop = 0; std::vector<std::pair<int64_t, int64_t>> l;
  while (std::getline(in, line)) {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
    if (line.empty()) continue;
    size_t p = line.rfind('\t'); if (p == std::string::npos) return; size_t q = line.rfind('\t', p - 1); if (q == std::string::npos) return;
    int64_t s = std::atoll(line.c_str() + q + 1), e = std::atoll(line.c_str() + p + 1);
    if (s != stop + 1 || e < s || e > a.len) return;  // malformed table: fall back to one locus
    l.push_back({s - 1, e}); stop = e;
  }
  if (stop == a.len && l.size() > 1) a.loci = l;
}

Patterns compress(const Alignment& a) {
  Patterns p; p.S = a.protein ? 20 : 4; p.nt = (int)a.seqs.size();
  uint8_t tab[256]; encodeTable(p.S, tab); const int gap = gapCode(p.S); int64_t L = a.len; int n = p.nt;
  p.site.assign(n, {}); for (int t = 0; t < n; t++) { p.site[t].resize(L); for (int64_t i = 0; i < L; i++) p.site[t][i] = tab[(unsigned char)a.seqs[t][i]]; }
  std::vector<std::string> col; std::vector<int> loc; 
  auto loci = a.loci; if (loci.empty()) loci.push_back({0, L});
  p.code.assign(n, {});
  std::string c(n, 0);
  for (size_t l = 0; l < loci.size(); l++) {
    std::unordered_map<std::string, int> idx; int base = p.np;
    for (int64_t i = loci[l].first; i < loci[l].second; i++) {
      int obs = 0; for (int t = 0; t < n; t++) { c[t] = (char)p.site[t][i]; obs += p.site[t][i] != gap; }
      if (obs < 2) continue;  // uninformative for the tree
      auto it = idx.find(c);
      if (it != idx.end()) { p.w[it->second] += 1; continue; }
      idx.emplace(c, p.np); p.w.push_back(1); p.locus.push_back((int)l);
      for (int t = 0; t < n; t++) p.code[t].push_back(p.site[t][i]);
      p.np++;
    }
    (void)base;
  }
  return p;
}
