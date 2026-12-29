"""Verify the curated morning archive; not a rerun of raw market data."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parent
B3 = ROOT / "03_2026-12-29_CSI1000_LowWeight_200"
B4 = ROOT / "04_2026-12-29_Ashare_MicroSmall_Liquidity_200"
B5 = ROOT / "05_2026-12-29_Ashare_MicroSmall_Frequency_200"

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def near(a, b, tol=1e-10):
    assert math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol), (a, b)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    listing = {}
    for line in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        assert name not in listing
        assert sha(ROOT / name) == digest, name
        listing[name] = digest
    assert set(listing) == {file.relative_to(ROOT).as_posix() for file in ROOT.rglob("*") if file.is_file() and file.name != "SHA256SUMS.txt"}
    for item in load(ROOT / "SOURCE_PROVENANCE.json")["artifacts"]:
        assert item["published"] in listing
        assert len(item["source_sha256"]) == 64
        if item["transformation"].startswith("byte-for-byte"):
            assert listing[item["published"]] == item["source_sha256"], item["published"]
    for b, status, evaluated, base_count in (
        (B3, "TEST_CRITERIA_FAILED", True, 8),
        (B4, "NO_VALIDATION_CANDIDATE", False, 0),
    ):
        universe = read(b / "universe_membership.csv")
        assert len(universe) == len({r["symbol"] for r in universe}) == 200
        assert load(b / "run_manifest.json")["research_outcome"] == status
        sm = load(b / "strategy_metadata.json")
        assert sm["status"] == status and sm["test_evaluated"] is evaluated
        model_meta = load(b / "model_metadata.json")
        assert model_meta["test_used_in_fit"] is False
        factor_meta = load(b / "factor_metadata.json")
        assert factor_meta["selection_split"] == "train"
        assert factor_meta["candidate_count"] == len(read(b / "single_factor_report.csv")) == 177
        assert factor_meta["selected_count"] == len(read(b / "selected_factors.csv")) == 12
        assert factor_meta["fundamental_candidate_count"] == 0
        assert {r["model"] for r in read(b / "model_comparison.csv")} == {"nnls", "ridge", "lightgbm", "random_forest"}
        candidates = read(b / "validation_comparison.csv")
        assert len(candidates) == len({r["policy_id"] for r in candidates}) == 32
        assert sum(r["validation_pass"] == "True" for r in candidates) == base_count
        for r in candidates:
            near(float(r["net_return"]) - float(r["benchmark_return"]), r["excess_return"])
            near(float(r["gross_pnl"]) - float(r["total_cost"]), r["net_pnl"], 1e-6)
        stress = read(b / "validation_cost_stress.csv")
        assert sum(r["pass"] == "True" for r in stress) == int(evaluated)
    frozen = load(B3 / "frozen_policy.json")
    assert frozen["selection_split"] == "valid"
    assert frozen["policy"]["model"] == "ridge"
    v = frozen["validation_metrics"]
    near(v["net_return"] - v["benchmark_return"], v["excess_return"])
    costs = read(B3 / "test_cost_sensitivity.csv")
    assert {float(r["multiplier"]) for r in costs} == {0., 1., 1.5, 2.}
    for r in costs:
        assert float(r["net_return"]) < float(r["benchmark_return"]) < 0
    groups = read(B4 / "universe_membership.csv")
    assert Counter((r["size"], r["liq"]) for r in groups) == {("micro","high"):50,("micro","low"):50,("small","high"):50,("small","low"):50}
    gm = read(B4 / "group_metrics.csv")
    assert len(gm) == 16
    assert len(read(B4 / "validation_cost_stress.csv")) == 0
    assert not (B4 / "frozen_policy.json").exists()
    assert not (B4 / "test_cost_sensitivity.csv").exists()
    for r in gm:
        near(float(r["net"]) - float(r["terminal_stale_value"]) / 250000,
             r["zero_stale_net"])
        if r["split"] == "valid":
            assert float(r["net"]) < 0
    boot = read(B4 / "paired_block_bootstrap.csv")
    assert len(boot) == 24
    for r in boot:
        p = B4 / ("contrast_%s_%dx_%s.csv" % (r["split"], int(float(r["multiplier"])), r["metric"]))
        d = read(p)
        assert len(d) == int(r["n"]) and len({x["date"] for x in d}) == len(d)
        for x in d:
            near(x["mean"], (float(x["micro"])+float(x["small"]))/2)
        a = np.array([float(x[r["size"]]) for x in d])
        n = len(a)
        indices = np.random.default_rng(20261229).integers(0,n,size=(10000,(n+19)//20))
        indices = ((indices[:,:,None]+np.arange(20)) % n).reshape(10000,-1)[:,:n]
        values = a[indices].mean(axis=1)*252
        low, high = np.quantile(values,[.025,.975])
        near(r["annualized_mean_diff"],float(a.mean()*252))
        near(r["ci_low"],float(low));near(r["ci_high"],float(high))
    primary = next(r for r in boot if (r["split"],r["multiplier"],r["metric"],r["size"]) == ("test","2.0","zero_stale_recovery_net_return","mean"))
    assert float(primary["ci_low"]) < 0 < float(primary["ci_high"])
    status = load(B5 / "status.json")
    dates = load(B5 / "date_manifest.json")
    scheduled = [dates["formation"]] + dates["liquidity_dates"][::-1]
    progress = read(B5 / "formation_progress.csv")
    assert len(scheduled) == 61
    assert len(progress) == status["saved_snapshots"] == 34
    assert [r["snapshot_date"] for r in progress] == scheduled[:34]
    assert status["expected_snapshots"] == 61 and status["remaining_snapshots"] == 27
    assert not status["frozen_universe"] and not status["postformation_returns_read"] and not status["model_started"]
    assert not (B5 / "universe_membership.csv").exists()
    assert not (B5 / "model_comparison.csv").exists()
    print(f"PASS: {len(listing)} SHA-256 checks, 2 frozen runs, 64 validation candidates, 24 recomputed bootstrap intervals, 34/61 formation snapshots. No validated alpha.")

if __name__ == "__main__":
    main()
