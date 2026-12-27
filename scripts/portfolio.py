"""Allocate whole bidding episodes across finalists without feeding back test outcomes."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from typing import Any

from bidswarm.artifacts.store import EPISODES, MANIFEST, SCENARIOS, TEST_EPISODES, RunStore
from bidswarm.types import MODES, USABLE_STATUSES, ArtifactError


def summarize(matrix: dict, allocation: dict[str, int]) -> dict[str, float]:
    """Expected outcome under random assignment, conditional on each market scenario."""
    scores = []
    breach = []
    for bids in matrix.values():
        scores.append(math.fsum(n * bids[mode][0] for mode, n in allocation.items()) / 10)
        breach.append(sum(n * int(bids[mode][1]) for mode, n in allocation.items()))
    return {
        "mean_score": math.fsum(scores) / len(scores),
        "worst_market_mean": min(scores),
        "breach_probability": sum(breach) / (10 * len(scores)),
    }


def optimize(matrix: dict, modes: list[str], max_breach: float) -> dict | None:
    """Maximize the weakest market's conditional mean at a fixed CPA risk limit."""
    if not 0 <= max_breach <= 1 or not matrix:
        raise ValueError("provide validation scenarios and a breach limit in [0, 1]")
    best = None
    for units in product(range(11), repeat=len(modes)):
        if sum(units) != 10:
            continue
        weights = {m: n for m, n in zip(modes, units, strict=True) if n}
        stats = summarize(matrix, weights)
        if stats["breach_probability"] > max_breach:
            continue
        key = (stats["worst_market_mean"], stats["mean_score"],
               -stats["breach_probability"], -len(weights), units)
        if best is None or key > best[0]:
            best = key, {"tenths": weights, "validation": stats}
    return best[1] if best else None


def _matrix(rows: list[dict], scenarios: list[dict], finalists: dict, metric: str,
            phase: str) -> dict:
    ids = [s["scenario_id"] for s in scenarios]
    if not ids or len(set(ids)) != len(ids) or any(s["split"] != phase for s in scenarios):
        raise ArtifactError(f"inconsistent {phase} scenarios")
    matrix: dict[str, dict] = {sid: {} for sid in ids}
    expected = metric == "score_expected"
    for row in rows:
        mode = row["group"].removeprefix("selected:") if phase == "test" else row["group"]
        if mode not in finalists:
            continue
        choice = finalists[mode]
        if phase == "validation" and row["candidate_id"] != choice["candidate_id"]:
            continue
        sid = row["scenario_id"]
        if (row["phase"] != phase or row["split"] != phase or sid not in matrix
                or mode in matrix[sid] or row["spec_hash"] != choice["spec_hash"]
                or row["candidate_id"] != choice["candidate_id"]
                or (phase == "test" and row["group"] != f"selected:{mode}")):
            raise ArtifactError(f"unpaired or duplicate {phase} episode")
        score = row[metric]
        ok = row["cpa_expected_ok" if expected else "cpa_ok"]
        defined = row["cpa_expected_defined" if expected else "cpa_defined"]
        if (row["status"] not in USABLE_STATUSES or type(score) not in (float, int)
                or not math.isfinite(score) or type(ok) is not bool or type(defined) is not bool):
            raise ArtifactError(f"unusable {phase} episode")
        matrix[sid][mode] = (score, not defined or not ok)
    if any(set(group) != set(finalists) for group in matrix.values()):
        raise ArtifactError(f"missing {phase} episode")
    return matrix


def portfolio(run_dir: Path, max_breach: float, *, audit: bool = False) -> dict[str, Any]:
    store = RunStore.open(run_dir)
    manifest = store.read_json(MANIFEST)
    search = manifest["config"]["search"]
    metric = search["fitness_metric"]
    modes = [m for m in MODES if m in search["modes"]]
    splits = store.read_json(SCENARIOS)["replicates"]
    if (not modes or not splits or len(splits) != len(manifest["master_seeds"])
            or metric not in ("score_expected", "score_realized")):
        raise ArtifactError("incomplete experiment")
    selected = defaultdict(dict)
    for path in store.selected_files():
        rec = store.read_json(path)
        r, mode = rec["replicate"], rec["mode"]
        if mode in selected[r] or rec["status"] != "selected" or not rec["spec_hash"]:
            raise ArtifactError("missing or duplicate finalist")
        selected[r][mode] = rec
    if set(selected) != set(range(len(splits))):
        raise ArtifactError("unexpected finalist replicate")
    validation = defaultdict(list)
    for row in store.read_jsonl(EPISODES):
        if row["phase"] == "validation":
            validation[row["replicate"]].append(row)

    plans = []
    for r, split in enumerate(splits):
        if (split["replicate"] != r or set(selected[r]) != set(modes)
                or split["master_seed"] != manifest["master_seeds"][r]):
            raise ArtifactError("replicate mismatch")
        ids = [s["scenario_id"] for s in split["validation"]]
        if (len(ids) != manifest["config"]["splits"]["validation"]
                or any(rec["validation_scenario_ids"] != ids or rec["fitness_metric"] != metric
                       or rec["master_seed"] != split["master_seed"] for rec in selected[r].values())):
            raise ArtifactError("finalist does not match validation plan")
        matrix = _matrix(validation[r], split["validation"], selected[r], metric, "validation")
        choice = optimize(matrix, modes, max_breach)
        plans.append({"replicate": r, "choice": choice,
                      "policies": {m: selected[r][m]["spec_hash"] for m in modes}})

    # All weights are frozen before the first access to test outcomes.
    if audit:
        test = defaultdict(list)
        for row in store.read_jsonl(TEST_EPISODES):
            if row["group"].startswith("selected:"):
                test[row["replicate"]].append(row)
        for r, plan in enumerate(plans):
            split = splits[r]
            if len(split["test"]) != manifest["config"]["splits"]["test"]:
                raise ArtifactError("test plan size mismatch")
            if {s["scenario_id"] for s in split["test"]} & {
                s["scenario_id"] for s in split["validation"]
            }:
                raise ArtifactError("validation and test overlap")
            matrix = _matrix(test[r], split["test"], selected[r], metric, "test")
            choice = plan["choice"]
            plan["test"] = summarize(matrix, choice["tenths"]) if choice else None
            plan["test_by_mode"] = {m: summarize(matrix, {m: 10}) for m in modes}
    return {
        "purpose": manifest["purpose"], "backend": manifest["backend"], "metric": metric,
        "max_breach": max_breach, "replicates": plans,
        "pooled_training_episodes_per_replicate": search["train_episode_budget"] * len(modes),
        "abstentions": sum(p["choice"] is None for p in plans),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--max-breach", type=float, required=True)
    parser.add_argument("--audit", action="store_true", help="also score the frozen plan on test")
    args = parser.parse_args()
    print(json.dumps(portfolio(args.run_dir, args.max_breach, audit=args.audit),
                     allow_nan=False, indent=2))
