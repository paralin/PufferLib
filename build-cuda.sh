#!/usr/bin/env bash
set -euo pipefail

# Linux/CUDA: ./build-cuda.sh cartpole [--cu] [--lib] [extra nvcc flags...]
# Requires CUDA toolkit (nvcc, cublas, curand, cusolver, nvml), NCCL, and raylib 5.5.
# Run ./build/cuda/puffer train|eval|match|sweep with the usual CLI options.
# With --lib, compiles src/pufferl.cu without main() into build/cuda/libpuffer_cuda.a.
cd "$(dirname "$0")"
env=${1:?usage: build-cuda.sh ENV [--cu] [--lib] [extra nvcc flags...]}
shift
suffix=h
lib_mode=0
while [[ ${1:-} == --cu || ${1:-} == --lib ]]; do
    if [[ $1 == --cu ]]; then suffix=cu; fi
    if [[ $1 == --lib ]]; then lib_mode=1; fi
    shift
done

raylib=${RAYLIB_PATH:-raylib-5.5_linux_amd64}
build=build/cuda
[[ -f ocean/$env/$env.$suffix ]] || { echo "Missing ocean/$env/$env.$suffix" >&2; exit 1; }
if [[ ! -f $raylib/lib/libraylib.a ]]; then
    url="https://github.com/raysan5/raylib/releases/download/5.5/raylib-5.5_linux_amd64.tar.gz"
    echo "Downloading $raylib..."
    curl -fsSL "$url" | tar -xz
fi

cuda_home=${CUDA_HOME:-${CUDA_PATH:-$(dirname "$(dirname "$(command -v nvcc)")")}}
nvcc="$cuda_home/bin/nvcc"
arch=${NVCC_ARCH:-native}

nccl_iflag=()
nccl_lflag=()
for dir in /usr/include /usr/local/cuda/include; do
    if [[ -f $dir/nccl.h ]]; then nccl_iflag=(-I"$dir"); break; fi
done
for dir in /usr/lib/x86_64-linux-gnu /usr/local/cuda/lib64; do
    if [[ -f $dir/libnccl.so || -f $dir/libnccl.so.2 ]]; then nccl_lflag=(-L"$dir"); break; fi
done
if (( ${#nccl_iflag[@]} == 0 )); then
    nccl_inc=$(python3 -c "import nvidia.nccl, os; print(os.path.join(nvidia.nccl.__path__[0], 'include'))" 2>/dev/null || true)
    [[ -n $nccl_inc ]] && nccl_iflag=(-I"$nccl_inc")
fi
if (( ${#nccl_lflag[@]} == 0 )); then
    nccl_lib=$(python3 -c "import nvidia.nccl, os; print(os.path.join(nvidia.nccl.__path__[0], 'lib'))" 2>/dev/null || true)
    [[ -n $nccl_lib ]] && nccl_lflag=(-L"$nccl_lib" -Xlinker=-rpath,"$nccl_lib")
fi

simd_flags=()
if [[ $(uname -m) == x86_64 ]]; then
    simd_flags=(-Xcompiler=-mavx2 -Xcompiler=-mfma)
fi

gl_flag=(-lGL)
if ! ldconfig -p | grep -q 'libGL\.so '; then
    gl_so=$(ldconfig -p | awk '/libGL\.so\.1/{print $NF; exit}')
    [[ -n $gl_so ]] && gl_flag=(-Xlinker="$gl_so")
fi

env_macro=$(printf '%s' "$env" | tr '[:lower:]-' '[:upper:]_')
mkdir -p "$build"

if (( lib_mode == 1 )); then
    "$nvcc" -O2 --threads 0 -arch="$arch" -std=c++17 -dc \
        -I. -Isrc -I"ocean/$env" -Ivendor -I"$raylib/include" \
        -I"$cuda_home/include" -I"$cuda_home/include/cccl" "${nccl_iflag[@]}" \
        -DENV_HEADER=\"ocean/$env/$env.$suffix\" -DENV_NAME="$env" \
        -DPUFFER_ENV_NAME=\"$env\" -DPUFFER_"$env_macro" \
        -Xcompiler=-fPIC -Xcompiler=-DPLATFORM_DESKTOP -Xcompiler=-fopenmp "${simd_flags[@]}" \
        -Xcompiler=-Wno-narrowing -Xcompiler=-Wno-unreachable-code \
        --diag-suppress=2361 --diag-suppress=111 --diag-suppress=128 \
        src/pufferl.cu "$@" -o "$build/pufferl.o"
    ar rcs "$build/libpuffer_cuda.a" "$build/pufferl.o"
    rm -f "$build/pufferl.o"
    printf 'Built %s/libpuffer_cuda.a\n' "$build"
    exit 0
fi

"$nvcc" -O2 --threads 0 -arch="$arch" -std=c++17 \
    -I. -Isrc -I"ocean/$env" -Ivendor -I"$raylib/include" \
    -I"$cuda_home/include" -I"$cuda_home/include/cccl" "${nccl_iflag[@]}" \
    -DENV_HEADER=\"ocean/$env/$env.$suffix\" -DENV_NAME="$env" \
    -DPUFFER_ENV_NAME=\"$env\" -DPUFFER_"$env_macro" -DPUFFERLIB_BUILD_MAIN \
    -Xcompiler=-DPLATFORM_DESKTOP -Xcompiler=-fopenmp "${simd_flags[@]}" \
    -Xcompiler=-Wno-narrowing -Xcompiler=-Wno-unreachable-code \
    --diag-suppress=2361 --diag-suppress=111 --diag-suppress=128 \
    src/pufferl.cu "$raylib/lib/libraylib.a" \
    -L"$cuda_home/lib64" "${nccl_lflag[@]}" \
    -lcudart -lnccl -lnvidia-ml -lcublas -lcusolver -lcurand \
    "${gl_flag[@]}" -lm -Xlinker=-lpthread -lgomp \
    "$@" -o "$build/puffer"
printf 'Built %s/puffer\n' "$build"
