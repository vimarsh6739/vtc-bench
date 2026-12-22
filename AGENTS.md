# Working on VTC benchmarks

Each library has two pinned submodules. Keep `<name>-ref` frozen. Make
implementation changes in `<name>-vtc` and keep the shared comparison in
`benchmarks/<name>/`.

## Translating a library

1. Read the library's contribution instructions. Check the submodule's
   status and switch to the fork's `vtc` branch before editing.
2. Work on one operator at a time. Use `vtc.autodiff` with the default
   reverse pipeline and preserve Triton autotuning.
3. Run the operator's existing correctness tests before committing it.
   Record skipped operators and any changes to the forward or saved tensors.
4. Fix integration mistakes locally. Report a VTC bug only after reproducing
   it without the library.
5. Push the tested commits to the fork before updating the submodule pin
   in this repository. Check the pins with `git diff --submodule=log`.

## Comparing implementations

Run each checkout in a separate process with the same inputs, seeds and
software environment. Exclude compilation and autotuning from timings.
Start with a single operator when checking the runner.
