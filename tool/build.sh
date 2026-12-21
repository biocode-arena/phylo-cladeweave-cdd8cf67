#!/usr/bin/env bash
# Compiles the tool into ./bin next to this script.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
CXX_BIN="${CXX:-}"
if [ -z "$CXX_BIN" ]; then
  if [ -x /opt/nbb-agent-env/bin/g++ ]; then CXX_BIN=/opt/nbb-agent-env/bin/g++; else CXX_BIN=g++; fi
fi
FLAGS="-O3 -std=c++17 -pthread -fno-math-errno"
mkdir -p bin/obj
pids=()
"$CXX_BIN" $FLAGS -mavx2 -mfma -c src/kernels_avx2.cpp -o bin/obj/kernels_avx2.o & pids+=($!)
"$CXX_BIN" $FLAGS -msse4.2 -Wno-psabi -c src/kernels_generic.cpp -o bin/obj/kernels_generic.o & pids+=($!)
for f in align model engine start tree search sampler pipeline main; do
  "$CXX_BIN" $FLAGS -c "src/$f.cpp" -o "bin/obj/$f.o" & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
"$CXX_BIN" -pthread -static-libstdc++ -static-libgcc bin/obj/*.o -o bin/phylo
rm -rf bin/obj
