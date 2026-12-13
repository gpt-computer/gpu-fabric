# C/C++ build worker

`gpu-fabric build cpp` configures and builds a CMake project using Ninja. Commands are argv arrays, never a shell.

```bash
gpu-fabric build cpp -S . -B build --build-type Release
gpu-fabric build cpp -S . -B build --target my_app --parallel 4
gpu-fabric build cpp -S . -B build --compiler clang --sanitizer address --sanitizer undefined
gpu-fabric build cpp -S . -B build --test --ccache
gpu-fabric build cpp -S . -B build --dry-run
```

## Behaviour

- `cmake -S <src> -B <build> -G Ninja -DCMAKE_BUILD_TYPE=...`
- Optional `CMAKE_C_COMPILER`/`CMAKE_CXX_COMPILER`.
- Optional ccache launchers when `ccache` is present.
- Sanitizers are mapped to `-fsanitize=<list>` for C and C++.
- `--test` runs `ctest --output-on-failure --parallel 2`.
- Bounded by `--timeout-minutes` (default 60).

## Setup (Ubuntu/Debian)

```bash
sudo apt-get install -y build-essential clang cmake ninja-build ccache
```

On macOS use Homebrew (`brew install cmake ninja ccache llvm`). Verify with `gpu-fabric doctor`.

## CI

`.github/workflows/cpp-build.yml` builds on Linux, Windows, and Intel macOS. Hosted runners are CPU-only.
