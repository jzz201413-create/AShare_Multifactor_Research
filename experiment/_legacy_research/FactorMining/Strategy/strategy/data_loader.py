from pathlib import Path
import re
import pandas as pd
import numpy as np

def normalize_code(value):
    s = str(value).strip().upper()
    s = re.sub(r"^(SH|SZ|BJ)\.", "", s)
    if s.endswith(".0"): s = s[:-2]
    digits = re.sub(r"\D", "", s)
    return digits.zfill(6) if digits else None

def normalize_instrument(value):
    return normalize_code(value)

def read_csv_flexible(path):
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path)

def load_universe(path):
    df = read_csv_flexible(path)
    col = next((c for c in ("code", "symbol", "stock_code", "股票代码", "代码") if c in df.columns), None)
    if col is None:
        raise ValueError(f"股票池文件缺少代码列: {path}; columns={df.columns.tolist()}")
    codes = sorted({normalize_code(x) for x in df[col].dropna() if normalize_code(x)})
    if not codes:
        raise ValueError("股票池为空")
    return codes

def load_predictions(path, universe, start_date=None, end_date=None):
    df = read_csv_flexible(path)
    required = {"datetime", "instrument", "prediction"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"预测文件缺少字段: {missing}")
    df["date"] = pd.to_datetime(df["datetime"], errors="coerce").dt.normalize()
    df["symbol"] = df["instrument"].map(normalize_instrument)
    df["prediction"] = pd.to_numeric(df["prediction"], errors="coerce")
    df = df.dropna(subset=["date", "symbol", "prediction"])
    df = df[df["symbol"].isin(universe)]
    if start_date: df = df[df["date"] >= pd.Timestamp(start_date)]
    if end_date: df = df[df["date"] <= pd.Timestamp(end_date)]
    if df.duplicated(["date", "symbol"]).any():
        raise ValueError("预测文件存在重复的 date-symbol 记录")
    return df[["date", "symbol", "prediction"]].sort_values(["date", "symbol"]).reset_index(drop=True)

def _standardize_price(df, date_col="trade_date"):
    df = df.copy()
    if date_col not in df.columns:
        raise ValueError(f"行情缺少日期列 {date_col}")
    df["date"] = pd.to_datetime(df[date_col], errors="coerce").dt.normalize()
    for c in ("open", "high", "low", "close", "change_pct", "volume", "amount"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["date"]).drop_duplicates("date", keep="last")
    return df.set_index("date").sort_index()

def load_price_panels(codes, raw_dir, qfq_dir, start_date, end_date):
    raw, qfq = {}, {}
    missing_raw, missing_qfq = [], []
    for code in codes:
        rp = Path(raw_dir) / f"{code}.parquet"
        qp = Path(qfq_dir) / f"{code}.parquet"
        if not rp.exists():
            missing_raw.append(code); continue
        if not qp.exists():
            missing_qfq.append(code); continue
        raw_df = _standardize_price(pd.read_parquet(rp))
        qfq_df = _standardize_price(pd.read_parquet(qp))
        lo = pd.Timestamp(start_date) - pd.Timedelta(days=10)
        # Include enough post-period observations for the longest forward horizon
        # (20 trading sessions plus calendar gaps and holidays).
        hi = pd.Timestamp(end_date) + pd.Timedelta(days=45)
        raw[code] = raw_df.loc[(raw_df.index >= lo) & (raw_df.index <= hi)]
        qfq[code] = qfq_df.loc[(qfq_df.index >= lo) & (qfq_df.index <= hi)]
    if missing_raw or missing_qfq:
        print(f"[WARN] 缺失 Raw 文件 {len(missing_raw)} 只: {missing_raw[:15]}")
        print(f"[WARN] 缺失 QFQ 文件 {len(missing_qfq)} 只: {missing_qfq[:15]}")
    return raw, qfq

def load_benchmark(path):
    df = read_csv_flexible(path)
    if "date" not in df.columns or "close" not in df.columns:
        raise ValueError("基准文件必须包含 date、close")
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["date", "close"]).drop_duplicates("date").sort_values("date")
    return df.set_index("date")["close"]
