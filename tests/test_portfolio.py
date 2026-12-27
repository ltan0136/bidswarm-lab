"""Read-only portfolio decisions on an already completed search."""

import json
import subprocess
import sys

import pytest

from .conftest import REPO_ROOT, read_jsonl


def plan(path, audit=False):
    command = [sys.executable, str(REPO_ROOT / "scripts" / "portfolio.py"), str(path),
               "--max-breach", "1"]
    return subprocess.run(command + (["--audit"] if audit else []),
                          capture_output=True, text=True, check=False)


def test_freeze_without_test_and_replay(small_run_dir, evaluated_run_dir):
    before = plan(small_run_dir)
    after = plan(evaluated_run_dir, audit=True)
    assert before.returncode == after.returncode == 0, before.stderr + after.stderr
    result = json.loads(after.stdout)
    assert result["pooled_training_episodes_per_replicate"] == 32
    for a, b in zip(json.loads(before.stdout)["replicates"], result["replicates"], strict=True):
        assert a["choice"] == b["choice"]
        assert sum(b["choice"]["tenths"].values()) == 10
        assert b["test"]["mean_score"] == pytest.approx(sum(
            n / 10 * b["test_by_mode"][m]["mean_score"] for m, n in b["choice"]["tenths"].items()
        ))


def test_validation_only_immune_to_broken_test_ledger(run_copy):
    path = run_copy / "test_episodes.jsonl"
    rows = read_jsonl(path)
    rows.append(next(row for row in rows if row["group"].startswith("selected:")))
    path.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
    assert plan(run_copy).returncode == 0
    assert "duplicate test" in plan(run_copy, audit=True).stderr


def test_complementary_markets_and_risk_limit():
    import runpy
    optimize = runpy.run_path(str(REPO_ROOT / "scripts" / "portfolio.py"))["optimize"]
    matrix = {"one": {"a": (10, True), "b": (0, False)},
              "two": {"a": (0, False), "b": (10, False)}}
    assert optimize(matrix, ["a", "b"], 0.25)["tenths"] == {"a": 5, "b": 5}
    assert optimize(matrix, ["a", "b"], 0.1)["tenths"] == {"a": 2, "b": 8}
    assert optimize(matrix, ["a"], 0) is None
    with pytest.raises(ValueError):
        optimize(matrix, ["a"], float("nan"))
