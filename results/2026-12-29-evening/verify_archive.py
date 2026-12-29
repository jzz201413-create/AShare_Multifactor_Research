"""Check evening public aggregate archive and run the frozen synthetic unit tests."""
from pathlib import Path
import csv, hashlib, json, math, os, subprocess, sys
ROOT=Path(__file__).resolve().parent
B5=ROOT/"05_2026-12-29_Ashare_MicroSmall_Frequency_200"
B6=ROOT/"06_2026-12-29_Ashare_MicroSmall_BreakoutPullback_200"
def load(p):return json.loads(p.read_text(encoding="utf-8"))
def csvrows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def near(a,b,tol=1e-10):assert math.isclose(float(a),float(b),rel_tol=tol,abs_tol=tol),(a,b)
def main():
    hashes={}
    for line in (ROOT/"SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest,path=line.split("  ",1)
        assert path not in hashes and sha(ROOT/path)==digest,path
        hashes[path]=digest
    assert set(hashes)=={p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file() and p.name!="SHA256SUMS.txt" and "__pycache__" not in p.parts}
    for x in load(ROOT/"SOURCE_PROVENANCE.json")["artifacts"]:
        assert hashes[x["public_file"]]==x["public_sha256"]
        if x["transformation"].startswith("exact"):
            assert x["source_sha256"]==x["public_sha256"]
    for b,n in ((B5,22),(B6,20)):
        f=load(b/"frozen_pool_summary.json")
        assert f["n"]==200 and f["matched_sectors"]==n and sum(f["quotas"].values())==50
    m=csvrows(B5/"frequency_metrics.csv");assert len(m)==8
    assert {(r["split"],r["multiplier"],r["frequency"]) for r in m}=={(s,c,f) for s in ("valid","test") for c in ("1.0","2.0") for f in ("10","20")}
    assert load(B5/"run_manifest.json")["research_outcome"]=="TEST_CRITERIA_FAILED"
    assert load(B5/"model_metadata.json")["test_used_in_fit"] is False
    assert load(B5/"factor_metadata.json")["selection_split"]=="train"
    for r in m:
        near(float(r["net_return"])-float(r["benchmark_return"]),r["excess_return"])
        near(float(r["gross_pnl"])-float(r["total_cost"]),r["net_pnl"],1e-6)
        near(float(r["net_return"])-float(r["terminal_residual"])/1e6,r["zero_residual_net"])
        assert (r["gate_pass"]=="True")==(r["split"]=="valid")
        if r["split"]=="test":assert float(r["net_return"])<float(r["benchmark_return"])<0 and float(r["max_drawdown"])<-.25
    test=next(r for r in m if (r["split"],r["frequency"],r["multiplier"])==("test","10","1.0"))
    near(test["max_drawdown"],-.4938759262039262)
    bs=csvrows(B5/"paired_block_bootstrap.csv");assert len(bs)==8
    assert all(float(r["ci_low"])<0<float(r["ci_high"]) for r in bs)
    audit=csvrows(B5/"execution_summary.csv");assert len(audit)==8
    assert all(r["cash_nav_ok"]=="True" for r in audit)
    assert sum(int(r["post_public_delist_buy"]) for r in audit)==8
    hist=load(B6/"data_quality_summary.json");assert hist["n_stocks"]==200 and hist["rows_per_layer"]==200*791
    counts=load(B6/"event_coverage.json")["counts"]
    assert len(counts)==9 and not any(r["min_events_and_days"] for r in counts)
    main_counts=[r for r in counts if r["comparison"]=="non_event"]
    assert sum(r["signal_events"] for r in main_counts)==77
    assert [(r["signal_events"],r["signal_days"]) for r in main_counts]==[(13,13),(29,25),(35,29)]
    d=csvrows(B6/"descriptive_summary.csv");assert len(d)==486
    assert len({(r["year"],r["comparison"],r["hold"],r["multiplier"],r["variant"],r["metric"]) for r in d})==486
    assert all(r["signal_gate_pass"]=="False" for r in d)
    p=[r for r in d if r["comparison"]=="non_event" and r["variant"]=="main" and r["hold"]=="10" and r["metric"]=="pair_net"]
    assert len(p)==6 and all(float(r["ci_low"])<0<float(r["ci_high"]) for r in p)
    assert [int(r["n_pairs"]) for r in p]==[11,11,24,24,35,35]
    assert [int(r["n_dates"]) for r in p]==[11,11,21,21,29,29]
    for r,wanted in zip(p,[-.004138147592066607,-.004053997298099645,.018018641920107763,.018272941333125924,.02245566182802741,.022025273274126622]):near(r["mean_day_equal"],wanted)
    for file in ("breakout_forward_unit_1902.py","matched_event_unit_1932.py","execution_costs_unit_2032.py"):
        subprocess.run([sys.executable,"-B",str(B6/"reproduction"/file)],check=True)
    print(f"PASS: {len(hashes)} hashes, 8 frequency variants and confidence intervals, 486 aggregate event rows, 77 signals; 30 synthetic unit tests. Neither batch confirms alpha.")
if __name__=="__main__":main()
