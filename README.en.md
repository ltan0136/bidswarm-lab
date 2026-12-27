<p align="center"><a href="README.md">简体中文</a> · <strong>English</strong></p>

<h1 align="center">
  <img src="assets/bidswarm-lab-wordmark.png" width="525" alt="BidSwarm Lab — An octopus holds up two bidding tokens">
</h1>

BidSwarm Lab studies how multiple search workers can improve the automated bidding strategy of **a single advertiser** through experiments, experience sharing, memory, and resource allocation.

- **The swarm searches for strategies.** Workers propose candidate strategies, spend an evaluation budget on experiments, and refine their proposals based on the results.
- **Bid execution stays simple and predictable.** A numerical bidding function (`bid = λ_t × cpa_target × p_adj`) depends only on NumPy. It runs at each time step inside AuctionNet’s Python 3.9 process through the integrated online simulation backend.

Version 0.1 provides **the experiment framework and a reproducible independent-search control**. It also includes a minimal experience-sharing mode, `cooperative`, which passes the best candidates around a ring. LLM proposers and memory are still future work. The experiment does not assume that search will outperform the baselines.

## Capabilities and limitations

| Implemented and tested | Limitations and planned work |
|---|---|
| The built-in toy environment matches the input shapes of all eight arguments to AuctionNet’s `bidding()`, uses common random numbers (CRN), and charges only for impressions, as AuctionNet does. | AuctionNet integration covers **online simulation** (`integration_status=integrated_online`). Offline evaluation requires about 80 GB of data and is not integrated. |
| The AuctionNet online simulator runs a pinned upstream commit in a separate Python 3.9 process. Its output matches upstream `run_test` byte for byte. See [docs/AUCTIONNET_INTEGRATION.md](docs/AUCTIONNET_INTEGRATION.md). | Each delivery period takes about 45–50 seconds, and each process uses 2.7 GB of memory. Running experiments at the scale used for the toy backend is impractical on a four-core machine. **No AuctionNet search experiment has run yet.** |
| Two strategy templates, FixedRate (one dimension) and DualControl (eight dimensions), run on a portable kernel compatible with Python 3.9. | The only exchange mechanism sends each worker’s best candidate so far around a ring. Fully connected and randomly paired topologies are unavailable. Workers do not share unsuccessful regions of the search space or step sizes. |
| Candidate proposers include (1+λ)-ES, CMA-ES, and random sampling. Search modes include `single`, `independent`, and `cooperative`. | No LLM proposer, memory, or dynamic budget allocation. |
| The coordinator runs synchronous rounds, tracks a fixed budget, records candidate lineage, and supports parallel execution with a process pool using spawn. | Soft timeouts flag a process without terminating it. There are no hard timeouts or retries. |
| Training is followed by selection on a validation set and a separate test evaluation. Reports include paired bootstrap confidence intervals, permutation tests, and Holm correction. | No HTML reports or database. |
| The power analysis covers A/A calibration, minimum detectable effects, and positive controls (`scripts/power_analysis.py`). | On the toy backend, R = 20 replicates can detect effects of at least 3.6 points. Comparing migration effects requires R = 100, with a minimum detectable effect (MDE) of about 1.4 points. |
| The scoring formula reproduces AuctionNet PlayerAnalysis from the NeurIPS competition. Its numerical output has been checked against upstream. | Toy results **do not establish AuctionNet performance**. AuctionNet results **do not establish real-world advertising returns**. |

## Installation

Python 3.11 or later is required for `tomllib`. Install dependencies in a virtual environment and keep the global Python installation unchanged.

```bash
python3.11 -m venv .venv
```

```bash
.venv/bin/pip install -e ".[dev]"
```

The only runtime dependency is NumPy. The only development dependency is pytest. On Windows, replace `.venv/bin/` with `.venv\Scripts\`.

## Commands

```bash
.venv/bin/python -m bidswarm doctor
```

```bash
.venv/bin/python -m bidswarm run --config configs/toy_smoke.toml
```

```bash
.venv/bin/python -m bidswarm evaluate --run-dir runs/<name>-<UTC-timestamp>
```

```bash
.venv/bin/python -m bidswarm report --run-dir runs/<name>-<UTC-timestamp>
```

- `doctor` prints the Python and NumPy versions, the kernel’s Python 3.9 syntax check result, AuctionNet’s `integration_status`, the pinned upstream commit, and known limitations. It installs nothing.
- `run --config <path> [--serial] [--max-workers N] [--out runs]` searches for strategies and selects them on the validation set. **It leaves the test set untouched.**
- `evaluate --run-dir <dir> [--serial] [--max-workers N] [--force]` loads the frozen selections and evaluates them alongside two untuned baselines on the test scenarios. It writes `test_episodes.jsonl` and refreshes the report. If test results already exist, use `--force` to rerun the evaluation.
- `report --run-dir <dir>` rebuilds `report.md` solely from existing artifacts.

All three modes use the same training episode budget. The `single` mode uses one search worker. The `independent` mode uses N workers that never communicate. The `cooperative` mode uses the same N, budget, and random number streams as `independent`. Every `exchange_interval` rounds (default 1), each worker sends its best candidate so far to the next worker in the ring w0 → w1 → … → w0. A better incoming candidate replaces the parent in ES while σ stays unchanged. In CMA-ES, the incoming candidate becomes the mean for the next generation. Migration consumes no episodes and does not run after the final round.

The report includes two paired comparisons. `independent − single` isolates the effect of the number of workers. `cooperative − independent` isolates the effect of migration.

### Configuration files in `configs/`

| Configuration | Purpose |
|---|---|
| `toy_smoke.toml` | Smoke test with R = 3, a budget of 96, and all three modes. Running `run` and `evaluate` takes about 13 seconds serially or 5 seconds with four processes. |
| `toy_experiment.toml` | Three-mode comparison on the toy backend with R = 20 and a budget of 192. This design can detect effects of at least 3.6 points. |
| `toy_experiment_random.toml` | Random-sampling A/A control for the preceding experiment. All modes have equivalent distributions. |
| `toy_cooperative.toml` | Same as `toy_experiment.toml` with R = 100 to compare migration effects. Takes about 5 minutes with four processes. |
| `toy_cooperative_random.toml` | Random-sampling A/A control for the preceding experiment. |
| `toy_cooperative_cmaes.toml` | Same as `toy_cooperative.toml` with a CMA-ES proposer for a paired comparison with ES by replicate. See Section 6 of [docs/TOY_RESULTS.md](docs/TOY_RESULTS.md). |
| `power/*.toml` | Data pools with R = 100 for power analysis. ES and random sampling use a budget of 192. Additional ES runs use budgets of 96 and 32. |
| `auctionnet_smoke.toml` | End-to-end AuctionNet smoke test with R = 1 and 32 delivery periods. Takes about 8 minutes with four processes. First follow [docs/AUCTIONNET_INTEGRATION.md](docs/AUCTIONNET_INTEGRATION.md) to prepare the upstream environment and set `BIDSWARM_AUCTIONNET_REPO` and `BIDSWARM_AUCTIONNET_PYTHON`. |
| `auctionnet_pilot.toml` | Initial three-mode AuctionNet experiment design with R = 10 and about 3,760 periods. Estimated time with four processes is 13–14 hours. **This experiment has yet to run.** |
| `auctionnet.example.toml` | Annotated example of the configuration fields. The placeholder `repo_path` raises `AuctionNetSetupError` at runtime. There is no fallback to the toy backend. |

Power analysis reads existing artifacts without modifying them. See [docs/POWER_ANALYSIS.md](docs/POWER_ANALYSIS.md) for all parameters.

```bash
.venv/bin/python scripts/power_analysis.py --aa runs/power/power_random_b192-<timestamp> --es runs/power/power_es_b192-<timestamp>
```

For two runs that share seeds and scenarios, such as runs with different proposers, compare test scores and the best training fitness so far by pairing results by replicate and mode.

```bash
.venv/bin/python scripts/compare_runs.py runs/toy_cooperative_cmaes-<timestamp> runs/toy_cooperative-<timestamp>
```

## Run artifacts

Each `run` writes to a separate directory, `runs/<name>-<UTC-timestamp>/`. The `.gitignore` file excludes `runs/`.

| File | Contents |
|---|---|
| `manifest.json` | Configuration snapshot, Git commit if available, Python and NumPy versions, backend, integration_status, and budget conversions |
| `scenarios.json` | Training, validation, and test scenarios for each replicate, including IDs, seeds, and advertiser budget, cost per acquisition (CPA), and category |
| `candidates.jsonl` | Candidate lineage and training fitness, including parent_id, operator, params, normalized, sigma, and info_sources |
| `episodes.jsonl` | Every training and validation episode |
| `anytime.jsonl` | Best candidate so far and training episodes consumed at the end of each round, for each worker and for the mode as a whole |
| `exchanges.jsonl` | Each migration in `cooperative` mode, including the round, sender, recipient, candidate ID, and fitness. The file is empty for the other modes. |
| `budget.json` | Budget ledger with planned, used, failed, timeouts, and retries |
| `selected/<replicate>_<mode>.json` | Frozen strategy selection, including spec, spec_hash, shortlisted candidates and validation scores, and the selection rule |
| `summary.csv` | One row for each combination of replicate and search mode or baseline |
| `test_episodes.jsonl` | Created only after `evaluate` |
| `report.md` | Generated entirely from the artifacts above |

All JSON output uses strict serialization with `json.dumps(allow_nan=False)`. Nonfinite values are written as `null`. All toy outputs carry the tags `backend=toy`, `purpose=framework_smoke_test`, and `score_formula=auctionnet_neurips_replica`. AuctionNet outputs carry `backend=auctionnet` and `purpose=auctionnet_online_simulation`, together with the upstream commit, player position, and episode index.

## Tests

```bash
.venv/bin/python -m pytest
```

The core tests take about 10 seconds. A stub runner (`tests/auctionnet_stub_runner.py`) tests the AuctionNet backend protocol and failure handling without upstream code.

Two tests in `test_kernel_compat.py` compile the kernel with a real `python3.9` interpreter. They run only when `python3.9` is on PATH.

The test in `tests/test_auctionnet_integration.py` runs three periods on the real AuctionNet simulator (about 3 minutes). It runs only when both `BIDSWARM_AUCTIONNET_REPO` and `BIDSWARM_AUCTIONNET_PYTHON` are set. See `scripts/auctionnet_smoke.py` for the byte-for-byte comparison with upstream `run_test`.

## Directory structure

```
src/bidswarm/
  cli.py, config.py, types.py, experiment.py, diagnostics.py
  kernel/        Portable strategy kernel (Python 3.9, NumPy + standard library) — spec.py, policies.py, registry.py
  environments/  base.py, toy.py, auctionnet.py (client), auctionnet_runner.py (runs in upstream Python 3.9)
  search/        proposers.py, worker.py, coordinator.py, exchange.py
  evaluation/    metrics.py, splits.py, budget.py, runner.py, selection.py
  artifacts/     store.py, report.py
configs/  configs/power/  scripts/power_analysis.py  scripts/compare_runs.py  scripts/auctionnet_probe.py  scripts/auctionnet_smoke.py  tests/  docs/
```

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) covers the separation of strategy search and execution, module boundaries, round scheduling, and the toy environment.
- [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md) covers budgets, paired design, selection rules, test isolation, statistical methods, and the choice of R.
- [docs/POWER_ANALYSIS.md](docs/POWER_ANALYSIS.md) covers A/A calibration, minimum detectable effects, and positive controls.
- [docs/TOY_RESULTS.md](docs/TOY_RESULTS.md) records completed toy experiments and key figures.
- [docs/AUCTIONNET_INTEGRATION.md](docs/AUCTIONNET_INTEGRATION.md) lists verified upstream details, open questions, and integration plans.
- [docs/ROADMAP.md](docs/ROADMAP.md) outlines future directions.
