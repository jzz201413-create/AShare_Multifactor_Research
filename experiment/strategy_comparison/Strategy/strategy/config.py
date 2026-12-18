from dataclasses import dataclass, field
from pathlib import Path

@dataclass
class BacktestConfig:
    project_root: Path = Path(__file__).resolve().parents[4]
    prediction_file: Path = Path("Research/FactorMining/MultiFactor_Models/Ridge/ridge_test_predictions.csv")
    universe_file: Path = Path("representative_100.csv")
    raw_dir: Path = Path("Data/Raw/Stock_Daily")
    qfq_dir: Path = Path("Data/QFQ/Stock_Daily")
    benchmark_file: Path = Path("Data/Benchmark/Raw/SH000300.csv")
    output_dir: Path = Path("Research/FactorMining/Strategy/Results")

    start_date: str = "2025-01-02"
    end_date: str = "2026-11-25"
    initial_capital: float = 1_000_000.0
    top_ks: tuple = (10, 20, 30, 50)

    # Explicit baseline assumptions; change these in run_backtest.py/config.
    commission_rate: float = 0.0003       # 3 bps per side
    minimum_commission: float = 5.0       # RMB per order
    stamp_duty_rate: float = 0.0005       # sell side only
    transfer_fee_rate: float = 0.00001    # both sides; simplified market-wide assumption
    slippage_rate: float = 0.001          # 10 bps per side
    lot_size: int = 100
    use_lot_rounding: bool = True

    # Conservative price-limit lock heuristic. Uses vendor change_pct and
    # high==low; this is not an exchange-grade limit-price reconstruction.
    limit_lock_tolerance_pct: float = 0.35
    limit_thresholds_pct: tuple = (9.5, 19.5, 29.5)

    def resolve(self, value):
        p = Path(value)
        return p if p.is_absolute() else self.project_root / p

    @property
    def predictions_path(self): return self.resolve(self.prediction_file)
    @property
    def universe_path(self): return self.resolve(self.universe_file)
    @property
    def raw_path(self): return self.resolve(self.raw_dir)
    @property
    def qfq_path(self): return self.resolve(self.qfq_dir)
    @property
    def benchmark_path(self): return self.resolve(self.benchmark_file)
    @property
    def results_path(self): return self.resolve(self.output_dir)
