from strategy.config import BacktestConfig
from strategy.data_loader import load_universe, load_predictions, load_price_panels, load_benchmark
from strategy.backtester import run_all

def main():
    cfg = BacktestConfig()
    print("=" * 68)
    print("AKShare_Quant | Ridge Long-only Strategy Backtest v0.1")
    print("=" * 68)
    print("Project root:", cfg.project_root)

    universe = load_universe(cfg.universe_path)
    print(f"Universe: {len(universe)} stocks")

    predictions = load_predictions(
        cfg.predictions_path, universe, cfg.start_date, cfg.end_date
    )
    print(f"Predictions: {len(predictions):,} rows; "
          f"{predictions['date'].nunique()} signal dates")

    raw, qfq = load_price_panels(
        universe, cfg.raw_path, cfg.qfq_path, cfg.start_date, cfg.end_date
    )
    print(f"Raw panels: {len(raw)}; QFQ panels: {len(qfq)}")

    benchmark = load_benchmark(cfg.benchmark_path)
    benchmark = benchmark.loc[
        (benchmark.index >= cfg.start_date) &
        (benchmark.index <= cfg.end_date)
    ]
    print(f"Benchmark sessions: {len(benchmark)}")

    summary = run_all(predictions, raw, qfq, benchmark, cfg)
    print("\n========== STRATEGY COMPARISON ==========")
    print(summary.to_string(index=False))
    print("\nResults:", cfg.results_path)

if __name__ == "__main__":
    main()
