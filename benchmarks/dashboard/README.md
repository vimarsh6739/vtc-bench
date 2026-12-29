# Benchmark dashboard

Open `index.html` directly in a browser. The charts, table and measurements are
in that file. The **Download PNG** button exports just the current figure at
3,480 pixels wide, including its benchmark revision, VTC version and GPU.
Click a point or a case name to see both latencies and speedup over time.
On a web server, copy the URL to link directly to that view. A snapshot
link identifies a particular run. A history link follows one case as new
measurements arrive. A link to an expired run displays a warning.

## Collect and view a run

Start in a clean vtc-bench checkout with a full Git history, the pinned
[VTC environment](../../README.md#artifact-evaluation), CUPTI and one idle
GPU. Use a fresh directory for every invocation. To inspect the commands
without touching CUDA, append `--plan`.

```sh
git submodule update --init --jobs 4 -- liger-ref liger-vtc nemo-ref nemo-vtc \
    reward-hacking-propensity-ref reward-hacking-propensity-vtc
python -m pip install -r benchmarks/nemo/requirements.txt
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
the QGDN preprocessing JVP and NeMo's symmetric RNN-T KL case.
The full profile follows the paired cases in [the comparison drivers](../../run-benchmark.py).
It uses every named configuration for NeMo and paired Generative Recommenders
backwards. Other suites use one default profile per entry. FlagGems uses
the tail configuration and its default dispatch precision. This excludes
unpaired checks, model studies and parameter sweeps. EquiTriton controls
have a separate scope. FLA measures a training call and checks finiteness
only. Run its numerical tests before citing those results.

## Provenance and failure handling

The collector runs the existing drivers sequentially. They isolate the
two implementations, warm compilation and autotuning, and run their own
checks. Liger and JVP use fresh timings. The adapters validate the native
ratios, convert FLA milliseconds to microseconds, and reject missing,
cached, skipped, failed or nonpositive timings. Raw reports remain under
`--out`. A failed command or incomplete inventory prevents the final
`run.json` from being written.

Rebuild in the same site directory to append history. `state.json` keeps
the latest full sweep plus up to 50 quick or sample runs. Retries replace
the same benchmark SHA, VTC build, Enzyme wheel and device. The benchmark
checkout supplies the ordering by first-parent depth. History separates
different devices, CUDA drivers, PyTorch and Triton versions, timing scopes
and reference pins. It uses input fingerprints where the driver provides
them. FLA supplies only the shape. The full figure keeps its actual SHA
when quick results are newer.

To test the reporting code without a GPU, run
`python -m unittest discover -s benchmarks/dashboard`. With the optional
browser dependencies, run `python benchmarks/dashboard/check_browser.py`
to test navigation, history matching, mobile layout and the PNG download.

## Running on GitHub Actions

The [workflow](../../.github/workflows/benchmarks.yml) runs on trusted
`main` revisions. The hosted job tests the dashboard and publishes
measurements to the [private site](https://vtc-bench.modal-2150.chatgpt.site).
The site is owner-only. Repository readers can use the
[figure and downloadable HTML](https://github.com/vimarsh6739/vtc-bench/tree/benchmark-results).
Without a GPU runner, pushes refresh the existing measurements and
retain their original dates and commits. The initial data consists of
ten separately labeled samples across seven suites. History keeps
archived timings separate from new measurements.

| Trigger | Work |
| --- | --- |
| Push to `main` | Run the six quick cases when a GPU runner is configured. A push containing several commits records one point. |
| Nightly at 05:23 UTC | Measure the latest `main` once. Skip a superseded revision or a SHA with a successful full sweep. |
| Manual on `main` | Use **refresh** to rebuild from stored data. Choose **quick** or **full** for new measurements with a GPU runner. |

At `1ffcf5b` the full profile requests 1,301 configurations. This includes
1,009 FlagGems cases, 121 Generative Recommenders cases, 58 NeMo cases,
46 FLA cases, 37 Liger cases, 16 EquiTriton cases and 14 JVPs. The collector
checks the inventory at the measured revision. The 12-hour GPU timeout is
a starting budget. Measure the first full sweep before choosing a cadence.

1. Register a dedicated Linux x64 self-hosted Actions runner with an extra
   label such as `vtc-5090`. Restrict the machine to trusted code. Provide
   Git, jq, `nvidia-smi`, CUPTI tracing and a CUDA GPU suitable for all
   kernels, including TMA. Use one fixed idle device for the entire series.
2. In the runner service environment, set `CUDA_VISIBLE_DEVICES`,
   `VTC_PYTHON` (absolute Python path with CUDA PyTorch, pinned Triton and
   the suite dependencies above) and `VTC_WHEELS` (absolute wheel directory
   containing the pinned VTC and matching enzyme-ad wheels). Leave VTC and
   enzyme-ad out of the base environment. Each job installs the pinned pair
   offline in a temporary environment. For Blackwell, set
   `TRITON_PTXAS_PATH` and `TRITON_PTXAS_BLACKWELL_PATH` if needed.
3. For a full run, set the repository Actions secret `BENCH_READ_TOKEN` to a
   fine-grained token with read-only contents access to this repository
   and its private submodules, including `flash-linear-attention`. The quick
   profile uses the built-in token and public submodules only.
4. Allow the GitHub-hosted rendering job to write the `benchmark-results`
   branch with its built-in token. Set the Actions repository variable
   `VTC_BENCH_RUNNER` to the runner's extra label to enable measurement.
   In **Actions → VTC benchmarks → Run workflow**, choose `main` and
   `quick` to check the setup. Then run `full` to seed the overview.

The workflow uses GitHub's [`queue: max`](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax#concurrency)
to keep up to 100 pending runs. Older versions of actionlint may report
the `queue` field as unknown. Removing it allows a later push to cancel
a waiting measurement.

### Viewing and retaining results

The GPU job saves raw reports and failure diagnostics as Actions artifacts
for 30 days. Only a successful measurement reaches the separate rendering
job on GitHub's Ubuntu runner. Its summary links to the dashboard artifact
and the **benchmark-results** branch. The branch README displays the
latest figure directly in GitHub. To retrieve the self-contained HTML
even after an artifact expires, run

```sh
git fetch origin benchmark-results
mkdir -p results
git show FETCH_HEAD:index.html > results/dashboard.html
```

The `benchmark-dashboard` deployment environment accepts only `main`.
It holds the site-specific `VTC_SITE_TOKEN` and `VTC_PUBLISH_KEY`
secrets. The final step sends only `state.json` to the private site and
compares the data read back with the local bytes. If that request fails,
the results branch and artifact remain available. Run **refresh** to retry.
The installed site uses its own HTML template. A data upload does not
replace its code. The downloadable HTML uses the template from this repo.
GitHub Pages publication is off.

For a paper, archive the raw reports before they expire and cite the
specific results-branch commit alongside the benchmark revision and
compiler versions. A later run may move the branch tip.
