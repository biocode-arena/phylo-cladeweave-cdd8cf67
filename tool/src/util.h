// Thread pool, aligned memory and timing helpers.
#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <new>
#include <thread>
#include <vector>
#include <immintrin.h>
#include <sys/mman.h>

inline double now() {
  static const auto t0 = std::chrono::steady_clock::now();
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

template <class T> struct ABuf {  // 64-byte aligned, uninitialised, move-only buffer
  T* p = nullptr; size_t n = 0;
  ABuf() {}
  explicit ABuf(size_t m) { alloc(m); }
  ABuf(ABuf&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
  ABuf& operator=(ABuf&& o) noexcept { std::swap(p, o.p); std::swap(n, o.n); return *this; }
  ABuf(const ABuf&) = delete;
  ~ABuf() { free(p); }
  void alloc(size_t m) {
    if (m <= n) return;
    free(p); size_t by = (m * sizeof(T) + 127) & ~size_t(63);
    bool big = by > (4u << 20);
    if (big) by = (by + (2u << 20) - 1) & ~size_t((2u << 20) - 1);
    p = (T*)aligned_alloc(big ? (2u << 20) : 64, by); n = m;
    if (!p) throw std::bad_alloc();
    if (big) madvise(p, by, MADV_HUGEPAGE);
  }
  T* data() { return p; }
  const T* data() const { return p; }
  T& operator[](size_t i) { return p[i]; }
  const T& operator[](size_t i) const { return p[i]; }
};

class Pool {
 public:
  explicit Pool(int n) : nth(n < 1 ? 1 : n) {
    for (int i = 1; i < nth; i++) th.emplace_back([this, i] { worker(i); });
  }
  ~Pool() {
    { std::lock_guard<std::mutex> l(mu); stop = true; gen.fetch_add(1); }
    cv.notify_all();
    for (auto& t : th) t.join();
  }
  int size() const { return nth; }
  // Runs f(i, thread) for i in [0,n); dynamic scheduling, caller participates.
  void run(int n, const std::function<void(int, int)>& f) {
    if (n <= 0) return;
    if (nth == 1 || n == 1) { for (int i = 0; i < n; i++) f(i, 0); return; }
    fn = &f; total = n; next.store(0, std::memory_order_relaxed); left.store(nth - 1, std::memory_order_relaxed);
    { std::lock_guard<std::mutex> l(mu); gen.fetch_add(1, std::memory_order_release); }
    if (sleepers.load() > 0) cv.notify_all();
    work(0);
    int k = 0;
    while (left.load(std::memory_order_acquire) != 0) { if (++k < 20000) _mm_pause(); else std::this_thread::yield(); }
  }

 private:
  void work(int id) { for (;;) { int i = next.fetch_add(1, std::memory_order_relaxed); if (i >= total) break; (*fn)(i, id); } }
  void worker(int id) {
    unsigned seen = 0;
    for (;;) {
      int k = 0;
      while (gen.load(std::memory_order_acquire) == seen && ++k < 4000) _mm_pause();
      if (gen.load(std::memory_order_acquire) == seen) {
        std::unique_lock<std::mutex> l(mu); sleepers.fetch_add(1);
        cv.wait(l, [&] { return gen.load() != seen; }); sleepers.fetch_sub(1);
      }
      seen++;
      if (stop) return;
      work(id); left.fetch_sub(1, std::memory_order_release);
    }
  }
  int nth; std::vector<std::thread> th;
  std::mutex mu; std::condition_variable cv;
  std::atomic<unsigned> gen{0}; std::atomic<int> next{0}, left{0}, sleepers{0};
  const std::function<void(int, int)>* fn = nullptr; int total = 0; bool stop = false;
};

struct Rng {  // splitmix64
  uint64_t s; explicit Rng(uint64_t x) : s(x) {}
  uint64_t next() { uint64_t z = (s += 0x9e3779b97f4a7c15ull); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
  int below(int n) { return (int)(next() % (uint64_t)n); }
  double unit() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

// Diagnostic overrides; release builds always use the built-in value.
inline int knob(const char* name, int value) {
#ifdef DIAG
  const char* e = std::getenv(name); if (e) return std::atoi(e);
#endif
  (void)name; return value;
}
