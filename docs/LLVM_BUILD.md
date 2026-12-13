# LLVM build worker

`gpu-fabric build llvm` orchestrates a resource-aware LLVM source build. LLVM is large; use a machine with ample RAM, disk, and time, or a provider runtime authorized for it.

```bash
# Dry-run the plan first
gpu-fabric build llvm --source llvm-project --profile clang-lld --dry-run

# Clone, configure, build, test, package
gpu-fabric build llvm --clone --configure --build --test --package --version 19.1.7
```

## Profiles

| Profile | Projects | Targets |
| --- | --- | --- |
| `minimal` | clang | X86 |
| `clang-lld` | clang, lld | X86, AArch64 |
| `full` | clang, lld, compiler-rt, libcxx, libcxxabi | X86, AArch64, ARM, WebAssembly |

## Resource awareness

`default_parallel_jobs` picks a conservative job count from CPU count and total memory (about 3 GiB per compiler job, capped at 64). `LLVM_PARALLEL_LINK_JOBS=1` reduces peak linker memory. Override with `--jobs`.

## Flags

- `--version` (release tag `llvmorg-<version>`) or `--revision` (specific commit).
- `--clone/--configure/--build/--test/--package` select stages; none means a safe default sequence.
- `--dry-run` prints the prescription without executing.
- `--timeout-minutes` default 1440.

## Setup

```bash
scripts/install-llvm.sh
```

Installs clang/lld/llvm-dev/CMake/Ninja on Ubuntu or via Homebrew on macOS. `llvm-config` should be on `PATH` for system LLVM; building from source does not require a preinstalled LLVM.

## CI

`.github/workflows/llvm-build.yml` compiles a minimal profile with a bounded timeout. Full builds are intended for manual/self-hosted runs.
