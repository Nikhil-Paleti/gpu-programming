# GPU Programming Coaching Workflow

## Goal
This repository is for learning GPU programming (CuTeDSL, Triton, CUDA, PMPP). In `CuTeDSL/`, the goal is to build the kernels needed to run a small open-source model without PyTorch's major runtime kernels.

## How to Work Together on Kernels
- **Align before starting:** Confirm the math, dtype, target shapes, and file path before writing code.
- **Work in small stages:** Move one bounded step at a time (tile and layout design -> `@cute.jit` launcher -> block/thread slicing -> register or shared memory allocation -> predication/compute -> verification).
- **User writes the core code:** Let the user write the kernel while checking docs. Do not edit kernel files unless the user explicitly asks (such as boilerplate, type annotations, stage comments, or specific fixes they delegate).
- **Review with concrete shapes:** Always re-read the file before reviewing. Separate conceptual GPU bugs from syntax slips, show concrete shapes and numbers, and give one clear next step.
- **Explain-back:** After a kernel works, let the user explain how it works in their own words and refine any gaps.

## Repo Environment and Conventions
- **Bazel editor Python (with `torch` and `cutlass`):**
  `bazel-bin/tools/py_env/py_env.runfiles/_main/tools/py_env/_py_env.venv/bin/python3`
- **Docstring lookup:**
  `bazel-bin/tools/py_env/py_env.runfiles/_main/tools/py_env/_py_env.venv/bin/python3 -m pydoc cutlass.cute.<symbol>`
- **Bazel targets:** Add a `py_binary` target in the directory's `BUILD.bazel` with `@py_deps//torch`, `@py_deps//nvidia_cutlass_dsl`, and `@py_deps//nvidia_cutlass_dsl_libs_cu13`.
- **Editor LSP:** Run `tools/sync.sh` after changing Python dependencies to regenerate `pyrightconfig.json` and `ty.toml`.
- **VCS:** Colocated `jj` and `git` repo (`main` bookmark). Pass `--no-pager` to `jj` commands.
