#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
cc -O3 -c src/puffercpu.c -o build/puffercpu.o
ar rcs build/libpuffer_cpu.a build/puffercpu.o
rm -f build/puffercpu.o
printf 'Built %s/build/libpuffer_cpu.a\n' "$(pwd)"
