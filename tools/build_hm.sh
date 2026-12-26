#!/usr/bin/env bash
# Build two HM 18.0 decoders:
#   third_party/HM      unmodified reference decoder (conformance check)
#   third_party/HM-cd   decoder with the compressed domain statistics patch
# usage: tools/build_hm.sh [target dir]   (default: ./third_party)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/third_party}"
mkdir -p "$OUT"
cd "$OUT"

if [ ! -d HM ]; then
  git clone --depth 1 --branch HM-18.0 https://vcgit.hhi.fraunhofer.de/jvet/HM.git HM
fi
if [ ! -d HM-cd ]; then
  cp -r HM HM-cd
  # The patch adds CdStats.h/.cpp and three hooks. It also drops "warnings-as-errors"
  # from the build file, because newer GCC versions warn about unrelated HM code.
  (cd HM-cd && git apply "$ROOT/hm_patch/hm18_cdstats.patch")
fi
# Same build file change for the reference copy. The decoder source stays untouched.
sed -i.bak 's/^bb_enable_warnings( gcc warnings-as-errors -Wno-sign-compare -Wno-class-memaccess)/bb_enable_warnings( gcc -Wno-sign-compare -Wno-class-memaccess)/' HM/CMakeLists.txt

for d in HM HM-cd; do
  mkdir -p "$d/build"
  (cd "$d/build" && cmake .. -DCMAKE_BUILD_TYPE=Release > cmake.log 2>&1 && make -j"$(nproc)" TAppDecoder > make.log 2>&1) \
    || { echo "build of $d failed, see $OUT/$d/build/make.log"; exit 1; }
  ls -la "$d/bin/TAppDecoderStatic"
done
echo "reference decoder: $OUT/HM/bin/TAppDecoderStatic"
echo "patched decoder:   $OUT/HM-cd/bin/TAppDecoderStatic"
