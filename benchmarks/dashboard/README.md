# Benchmark dashboard

[Open the public dashboard](https://enzymead.github.io/vtc/benchmarks/) or
[download the self-contained HTML](https://github.com/EnzymeAD/vtc/tree/benchmark-results).
The first page follows the [Enzyme-JAX charts](https://enzymead.github.io/Enzyme-JAX/benchmarks/).
Each group shows handwritten and VTC time in seconds over up to 20 comparable
VTC commits. Hover or focus a point for both times and the speedup.
Click to open the compiler commit. Each group links to the reference
and VTC benchmark sources. Toggle a legend entry to hide a series.

Select [Speedups](https://enzymead.github.io/vtc/benchmarks/#speedups) for the
latest nine-case figure. **Download PNG** exports it at 3,480 pixels wide
with the compiler SHA, benchmark SHA, VTC version, GPU and CUDA version.
Click a point or a case name to see both latencies and speedup over time.
On a web server, copy the URL to link directly to that view. A snapshot
link identifies a particular run. A history link follows one case as new
measurements arrive. A link to an expired run displays a warning.
The latest [figure](https://enzymead.github.io/vtc/benchmarks/speedups.png)
and [data](https://enzymead.github.io/vtc/benchmarks/state.json) also have stable URLs.

## Collect and view a run

Start in a clean vtc-bench checkout with a full Git history, the pinned
[VTC environment](../../README.md#artifact-evaluation), CUPTI and one idle
GPU. Use a fresh directory for every invocation. To inspect the commands
without touching CUDA, append `--plan`.

```sh
git submodule update --init --jobs 4 -- liger-ref liger-vtc nemo-ref nemo-vtc fla-ref fla-vtc \
    reward-hacking-propensity-ref reward-hacking-propensity-vtc
python -m pip install -r benchmarks/nemo/requirements.txt -r benchmarks/fla/requirements.txt
export CUDA_VISIBLE_DEVICES=0  # choose the dedicated GPU
python benchmarks/dashboard/collect.py quick --out results/first
python benchmarks/dashboard/build.py results/first/run.json --site results/site
```

Open `results/site/index.html`. To measure just one suite, use
`quick --suite liger` or `full --suite nemo`. A single-suite run is labeled as
a sample and cannot replace the full sweep.

For a full sweep, initialize all pinned modules with
`git submodule update --init --jobs 4`. Install the requirements under
[fla](../fla/requirements.txt), [nemo](../nemo/requirements.txt),
[flaggems](../flaggems/requirements.txt), [equitriton](../equitriton/requirements.txt)
and [generative-recommenders](../generative-recommenders/requirements.txt)
in the same CUDA environment. Keep the paired libraries uninstalled.
For the [Mamba comparisons](../mamba/) use the Transformers and
einops versions from FLA in this shared environment. The Mamba
standalone requirements pin the versions used for its original checks.

```sh
python benchmarks/dashboard/collect.py full --out results/sweep
python benchmarks/dashboard/build.py results/sweep/run.json --site results/site
```

Building the HTML and running the CPU tests require only Python 3.11+.
For an automatic `speedups.png` next to the HTML, install Playwright
(`python -m pip install playwright`) and Chrome or Chromium
(`python -m playwright install chromium`), then add `--png` to the build.
The export uses the same drawing code as the browser button.

## Reading the figure

Speedup is median handwritten time divided by median VTC time. **2×**
means VTC uses half the time. **0.5×** means it takes twice as long.
Dots show configurations on a log scale. Large single-suite plots rank
the cases by speedup. A win counts a lower measured time and says
nothing about statistical significance. Use repeated, isolated runs
when a small change matters.

The all-suite overview uses one point per configuration. It prefers an
isolated kernel, including a joint value and gradient or a JVP, when the
runner reports one. Otherwise it uses the measured operation. Rows
separate timing scopes and suites. Select a scope for the complete set
of measurements at that boundary, including whole operations with an
isolated kernel. Each reported geometric mean weights configurations
equally within its group. There is no pooled mean across libraries.
Searching and sorting the table never changes the exported population.

The quick selection covers Liger GEGLU, LayerNorm, RMSNorm and softmax,
the QGDN preprocessing JVP, NeMo's symmetric RNN-T KL case and three
[FLA workloads](https://enzymead.github.io/vtc/benchmarks/#benchmark-fla).
The [FLA figure](https://enzymead.github.io/vtc/benchmarks/#suite=fla&scope=overview)
includes Based attention's complete normalized backward pass and the
cross-entropy and GRPO backward kernels. Both implementations are checked
against FP64. Based checks seeds 100–111 and times seed 100 using 57
batches of 12 replays. The two loss cases use the median of three trial
medians from the central 17 of 59 kernel launches per trial.

The full profile follows the paired cases in [the comparison drivers](../../run-benchmark.py).
It uses every named configuration for NeMo and paired Generative Recommenders
backwards. Other suites use one default profile per entry.
Mamba records both the full backward GPU step and the sum of
Triton backward launches for each of its 12 operators. FlagGems uses
the tail configuration and its default dispatch precision. Its
`--kernel-only` run sums the declared Triton launches per replay.
The backward kernel series requires a single derivative kernel on each side
with no replay of the primal. Other backwards appear under backward Triton
launches. Joint value and gradient or JVP measurements include the forward
kernels. These scopes exclude setup, allocations and gradient initialization.
The full profile excludes unpaired checks, model studies and parameter sweeps. EquiTriton controls
have a separate scope. In the full sweep, FLA measures a training call and checks finiteness
only. Run its numerical tests before citing those results.

## Provenance and failure handling

The collector runs the existing drivers sequentially. They isolate the
two implementations, warm compilation and autotuning, and run their own
checks. The quick suite always collects fresh timings. The adapters validate
the native ratios, convert the full FLA sweep from milliseconds to microseconds, and reject missing,
cached, skipped, failed or nonpositive timings. Raw reports remain under
`--out`. A failed command or incomplete inventory prevents the final
`run.json` from being written.

Rebuild in the same site directory to append history. `state.json` keeps
the latest full sweep plus up to 50 quick or sample runs. Retries replace
the same benchmark SHA, VTC build, Enzyme wheel and device. Use `--compiler /path/to/vtc` with a clean
editable checkout to order by VTC first-parent depth and record both commits.
Otherwise the local driver checks `requirements.txt` and uses benchmark history. History separates
different devices, CUDA drivers, PyTorch and Triton versions, timing scopes
and reference pins. It uses input fingerprints where the driver provides
them. FLA's quick cases fingerprint the inputs and cotangents. Its full
sweep supplies only the shape. The full figure keeps its actual SHA
when quick results are newer.

To test the reporting code without a GPU, run
`python -m unittest discover -s benchmarks/dashboard`. With the optional
browser dependencies, run `python benchmarks/dashboard/check_browser.py`
to test navigation, history matching, mobile layout and the PNG download.

## CI on Modal

The [EnzymeAD/vtc workflow](https://github.com/EnzymeAD/vtc/blob/main/.github/workflows/benchmarks.yml)
queues the quick suite on each push to its `main` branch. It measures the pushed
tip, including when a push contains several commits. Each job resolves
`vimarsh6739/vtc-bench` main once and uses the pinned submodules for the quick suite. This
repository's [workflow](../../.github/workflows/benchmarks.yml) runs CPU
checks only. Full sweeps are local and there is no nightly GPU schedule.

1. The Actions runner checks out both repositories. It sends a Git pack
   containing just the tracked Git tips, with no credentials or previous commits.
2. Modal authenticates the proxy token for the dedicated restricted
   `vim-vtc-bench` environment. The HTTP function also verifies a fresh
   GitHub Actions identity token for the expected repository, workflow,
   environment, revision and run attempt. GitHub confirms the authenticated
   identity with Modal before uploading source. A repeated request in the
   same attempt reuses the existing call.
3. A CPU function reads the Enzyme dependency and wheel tag from the
   pushed compiler commit. It looks up the wheel by Enzyme-JAX revision and
   version in the `vtc-enzyme-wheels` volume. On a miss, a separate CPU
   function clones the public tag, verifies its commit and builds `//:wheel`
   using the read-only Bazel public cache. The build has at most 16 cores,
   64 GiB and two hours, including any restarts. It receives no private
   source or cache credentials. A pin mismatch or build failure stops the
   job before GPU allocation.
4. A single-use H100 container has networking and Modal API access disabled.
   It installs VTC from the pushed source in editable mode, checks the Enzyme
   pin and uses CUDA 13.2 with Triton's bundled CUDA 13.5 assembler. The
   worker times out after six minutes. Modal assigns GPUs from a pool. History
   matches the model and software versions. The individual device fingerprint
   is recorded separately. Treat small changes as candidates for a repeat run.
5. The GitHub job recomputes the medians from the native reports. It checks
   all 15 timing pairs across nine cases, both source SHAs and the wheel pin.
   A missing kernel or whole-step measurement stops publication.
   Reports include the exact Enzyme-JAX build revision and wheel SHA-256.
   The latest 50 runs are stored on [the results branch](https://github.com/EnzymeAD/vtc/tree/benchmark-results).
   A fresh measurement with the same source pair replaces the prior one.
   Native reports and diagnostics are Actions artifacts for 30 days. Save
   those files and cite the immutable results commit for a paper.
6. [pages.py](pages.py) exports the H100 series, source links and
   reproducibility metadata into `site/docs/benchmarks/`. It omits private
   notes, machine identifiers, commit messages and raw reports. Earlier
   [archived studies](https://github.com/vimarsh6739/vtc-bench/tree/benchmark-results)
   stay separate. A second job saves the results branch, publishes the
   Pages artifact and checks all three public files without credentials.

### Actions runners

Public VTC pushes use GitHub's `ubuntu-latest` automatically. A private
repository can use the same runner when GitHub-hosted minutes are available
by clearing the VTC repository variable `VTC_BENCH_RUNNER`.

While VTC is private and `VTC_BENCH_RUNNER=vtc-modal-private`, the push
queues the workflow and a maintainer needs to start the CPU runners.
There is no always-on listener. The command below selects the oldest queued
[VTC benchmark run](https://github.com/EnzymeAD/vtc/actions/workflows/benchmarks.yml).
From this checkout, use an authenticated GitHub CLI with VTC repository
admin access and a Modal account with access to `vim-vtc-bench`.

```sh
cd benchmarks/dashboard
uvx --from modal==1.7.1 modal run --env vim-vtc-bench runner_app.py
```

Keep this command open through publication. To resume a partially completed
run, append `--run-id` and its numeric ID. The command requests a fresh
[single-job registration](https://docs.github.com/en/actions/reference/security/secure-use#using-just-in-time-runners)
from GitHub for each queued job. The operator's GitHub credentials stay local.
Each job gets a clean CPU container. A pre-job hook rejects any other
workflow, run or attempt before checkout. The Modal gateway also checks the
private run's SHA, run ID and attempt against the runner authorization.
The H100 is allocated only for measurements.

### Operations

Use **Run workflow → auth** on VTC main to verify checkout access, the Modal
proxy, GitHub's signed identity and GitHub Pages access. This checks
access without submitting a build, allocating a GPU or writing results.
Use **quick** to measure again or **refresh** to rebuild and retry publication
without using a GPU. Set the VTC repository
variable `VTC_BENCHMARKS` to `enabled` to run measurements. Clear it to
pause them. GitHub's [concurrency queue](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax#concurrency)
keeps pending push tips in order.

The workflow runs only on VTC `main`.
`benchmark-source` holds separate read-only deploy keys for this repository
(`VTC_BENCH_READ_KEY`) and the private FLA fork (`VTC_FLA_READ_KEY`).
Both FLA checkouts use the pinned revisions from the resolved vtc-bench
commit. The `auth` profile verifies both checkouts.
`VTC_MODAL_PROXY` combines the dedicated proxy ID and secret with a period.
It is scoped to the benchmark environment only
and has no scheduled expiry. GitHub mints a fresh short-lived OIDC token
for each request, including each poll during long builds.
If a credential is revoked, replace only that environment secret. The
`github-pages` job publishes with the built-in GitHub token and OIDC.
It requires no separate website password or personal access token.

VTC source, Enzyme wheel pins and benchmark updates are picked up by the
next run. The worker checks the cached wheel digest before installing it
offline. A different Triton or CUDA version requires a change to the base
image in [modal_image.py](modal_image.py). Place the matching Triton wheel
in a local wheelhouse and deploy the image with a contributor account in
the benchmark environment. A change to the deployed worker, auth policy
or source unpacker also needs a deployment.

```sh
cd benchmarks/dashboard
export VTC_WHEELS=/absolute/path/to/wheelhouse
uvx --from modal==1.7.1 modal deploy --env vim-vtc-bench modal_app.py
```

Confirm the returned URL matches `HOST` in [ci.py](ci.py). Only the maintainer
deploying the worker or starting private runners needs a Modal login.
