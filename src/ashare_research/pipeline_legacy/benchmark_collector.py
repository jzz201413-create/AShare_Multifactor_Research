
"""
============================================================
AShare_Quant - 指数数据采集与补齐模块
文件名：benchmark_collector.py

数据源：BaoStock
接口：query_history_k_data_plus

数据口径：
- 日线
- 不复权（adjustflag=3）
- OHLCV + Amount

功能：
1. 选择内置指数或自定义指数
2. 获取指数历史日线
3. BaoStock 登录、查询、登出
4. 数据清洗与质量验证
5. 合并 Qlib 交易日历
6. 使用官方 dump_bin.py 转换
7. 独立维护 benchmark_indices.txt
8. 更新 Qlib 全局证券清单
9. 验证 Qlib 数据读取
10. 备份原有证券清单和交易日历
11. 保护原有股票池

注意：
本版本用于首次添加尚未存在于 Provider 的指数。
不覆盖已经存在的指数。
============================================================
"""

from __future__ import annotations

import sys
import json
import time
import shutil
import hashlib
import subprocess
import traceback

from pathlib import Path
from datetime import datetime

import pandas as pd
import baostock as bs


# ============================================================
# 1. 路径与参数配置
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

PROVIDER_DIR = (
    PROJECT_ROOT
    / "Data"
    / "Qlib"
    / "pipeline"
    / "qfq"
    / "e4c25c78959e9c45583d0e1a5216f987138e5f77e4db2d39b209181a15c70e98"
)

BENCHMARK_ROOT = PROJECT_ROOT / "Data" / "Benchmark"

RAW_DIR = BENCHMARK_ROOT / "Raw"
NORMALIZED_DIR = BENCHMARK_ROOT / "Normalized"
WORK_DIR = BENCHMARK_ROOT / "Work"
REPORT_DIR = BENCHMARK_ROOT / "Reports"
BACKUP_DIR = BENCHMARK_ROOT / "Backups"

INSTRUMENT_DIR = PROVIDER_DIR / "instruments"

ALL_INSTRUMENTS_FILE = INSTRUMENT_DIR / "all.txt"

INDEX_LIST_FILE = (
    INSTRUMENT_DIR / "benchmark_indices.txt"
)

START_DATE = "2016-12-01"
END_DATE = "2026-12-01"

# 请求重试
MAX_RETRIES = 3
RETRY_INTERVAL = 5

# BaoStock 原始字段
BAOSTOCK_FIELDS = (
    "date,code,open,high,low,close,volume,amount"
)

# Qlib字段
QLIB_FIELDS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
]


# ============================================================
# 2. 指数清单
# ============================================================

INDEX_UNIVERSE = {
    "1": {
        "name": "上证指数",
        "symbol": "SH000001",
    },
    "2": {
        "name": "沪深300",
        "symbol": "SH000300",
    },
    "3": {
        "name": "上证50",
        "symbol": "SH000016",
    },
    "4": {
        "name": "中证500",
        "symbol": "SH000905",
    },
    "5": {
        "name": "中证1000",
        "symbol": "SH000852",
    },
    "6": {
        "name": "创业板指",
        "symbol": "SZ399006",
    },
    "7": {
        "name": "深证成指",
        "symbol": "SZ399001",
    },
    "8": {
        "name": "科创50",
        "symbol": "SH000688",
    },
}


# ============================================================
# 3. 基础工具
# ============================================================

def print_title(title):

    print("\n" + "=" * 65)
    print(title.center(45))
    print("=" * 65)


def ensure_directories():

    directories = [
        RAW_DIR,
        NORMALIZED_DIR,
        WORK_DIR,
        REPORT_DIR,
        BACKUP_DIR,
        INSTRUMENT_DIR,
    ]

    for directory in directories:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )


def calculate_file_hash(path):

    if not path.exists():
        return None

    sha256 = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def find_dump_bin():

    candidates = [
        PROJECT_ROOT / "Qlib" / "scripts" / "dump_bin.py",
        PROJECT_ROOT / "qlib" / "scripts" / "dump_bin.py",
        PROJECT_ROOT / "qlib_official" / "scripts" / "dump_bin.py",
        PROJECT_ROOT / "Qlib_Source" / "scripts" / "dump_bin.py",
    ]

    for path in candidates:

        if path.is_file():
            return path

    excluded = {
        ".git",
        ".venv",
        "venv",
        "Data",
        "Research",
        "__pycache__",
    }

    for path in PROJECT_ROOT.rglob("dump_bin.py"):

        if any(part in excluded for part in path.parts):
            continue

        if path.parent.name == "scripts":
            return path

    raise FileNotFoundError(
        "未找到 Qlib 官方 dump_bin.py。\n"
        "请检查本地 Qlib 源码目录。"
    )


def normalize_symbol(symbol):

    symbol = str(symbol).strip().upper()

    if (
        len(symbol) != 8
        or symbol[:2] not in ("SH", "SZ")
        or not symbol[2:].isdigit()
    ):
        raise ValueError(
            f"指数代码格式错误：{symbol}"
        )

    return symbol


def to_baostock_symbol(symbol):

    symbol = normalize_symbol(symbol)

    return (
        symbol[:2].lower()
        + "."
        + symbol[2:]
    )


def load_existing_instruments():

    if not ALL_INSTRUMENTS_FILE.exists():

        raise FileNotFoundError(
            f"Qlib证券清单不存在：{ALL_INSTRUMENTS_FILE}"
        )

    df = pd.read_csv(
        ALL_INSTRUMENTS_FILE,
        sep=r"\s+",
        header=None,
        names=["symbol", "start", "end"],
        dtype=str,
    )

    return set(
        df["symbol"].str.upper()
    )


# ============================================================
# 4. 指数选择
# ============================================================

class IndexUniverse:

    @staticmethod
    def show_menu():

        print_title("指数数据采集")

        print("  1. 上证指数       SH000001")
        print("  2. 沪深300        SH000300")
        print("  3. 上证50         SH000016")
        print("  4. 中证500        SH000905")
        print("  5. 中证1000       SH000852")
        print("  6. 创业板指       SZ399006")
        print("  7. 深证成指       SZ399001")
        print("  8. 科创50         SH000688")

        print("-" * 65)

        print("  9. 采集以上全部指数")
        print("  0. 输入自定义指数代码")

        print("=" * 65)

    @staticmethod
    def select():

        IndexUniverse.show_menu()

        choice = input(
            "\n请选择指数（多个选项用英文逗号分隔）："
        ).strip()

        selected = []

        if choice == "9":

            selected = list(
                INDEX_UNIVERSE.values()
            )

        elif choice == "0":

            custom = input(
                "请输入指数代码，例如 SH000300 或 SZ399006："
            ).strip().upper()

            symbol = normalize_symbol(custom)

            selected.append({
                "name": "自定义指数",
                "symbol": symbol,
            })

        else:

            choices = [
                x.strip()
                for x in choice.split(",")
                if x.strip()
            ]

            for key in choices:

                if key not in INDEX_UNIVERSE:

                    raise ValueError(
                        f"无效选项：{key}"
                    )

                selected.append(
                    INDEX_UNIVERSE[key]
                )

        unique = {}

        for item in selected:

            unique[item["symbol"]] = item

        if not unique:

            raise ValueError(
                "没有选择任何指数。"
            )

        return list(unique.values())


# ============================================================
# 5. BaoStock 登录与数据采集
# ============================================================

class IndexCollector:

    def __init__(
        self,
        start_date=START_DATE,
        end_date=END_DATE,
    ):

        self.start_date = start_date
        self.end_date = end_date

        self.logged_in = False

    def login(self):

        print("\n正在连接 BaoStock...")

        result = bs.login()

        if result.error_code != "0":

            raise RuntimeError(
                "BaoStock登录失败："
                + result.error_msg
            )

        self.logged_in = True

        print("BaoStock登录成功。")

    def logout(self):

        if self.logged_in:

            try:

                result = bs.logout()

                if result.error_code == "0":
                    print("BaoStock已正常登出。")

            except Exception as exc:

                print(
                    f"登出时出现异常：{exc}"
                )

            finally:

                self.logged_in = False

    def _fetch_once(self, index_info):

        symbol = index_info["symbol"]

        bs_symbol = to_baostock_symbol(
            symbol
        )

        rs = bs.query_history_k_data_plus(
            code=bs_symbol,
            fields=BAOSTOCK_FIELDS,
            start_date=self.start_date,
            end_date=self.end_date,
            frequency="d",
            adjustflag="3",
        )

        if rs.error_code != "0":

            raise RuntimeError(
                f"BaoStock查询失败："
                f"{rs.error_code} - {rs.error_msg}"
            )

        records = []

        while rs.error_code == "0" and rs.next():

            records.append(
                rs.get_row_data()
            )

        if not records:

            raise RuntimeError(
                f"{symbol}没有返回任何历史数据。"
            )

        df = pd.DataFrame(
            records,
            columns=rs.fields,
        )

        return df

    def collect(self, index_info):

        symbol = index_info["symbol"]

        print("\n" + "-" * 65)

        print(
            f"正在采集：{index_info['name']}（{symbol}）"
        )

        print("数据来源：BaoStock")
        print("价格口径：不复权")

        print("-" * 65)

        df = None
        last_error = None

        for attempt in range(
            1,
            MAX_RETRIES + 1,
        ):

            try:

                print(
                    f"请求进度：第 {attempt}/{MAX_RETRIES} 次"
                )

                df = self._fetch_once(
                    index_info
                )

                break

            except Exception as exc:

                last_error = exc

                print(
                    f"请求失败：{exc}"
                )

                if attempt < MAX_RETRIES:

                    print(
                        f"{RETRY_INTERVAL} 秒后重试..."
                    )

                    time.sleep(
                        RETRY_INTERVAL
                    )

        if df is None or df.empty:

            raise RuntimeError(
                f"{symbol}采集失败。\n"
                f"最后错误：{last_error}"
            )

        required = [
            "date",
            "code",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "amount",
        ]

        missing = [
            col for col in required
            if col not in df.columns
        ]

        if missing:

            raise ValueError(
                f"返回字段不完整：{missing}"
            )

        df = df[required].copy()

        df["date"] = pd.to_datetime(
            df["date"],
            errors="coerce",
        )

        numeric_fields = [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "amount",
        ]

        for field in numeric_fields:

            df[field] = pd.to_numeric(
                df[field],
                errors="coerce",
            )

        df = df.dropna(
            subset=[
                "date",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "amount",
            ]
        )

        df = df.sort_values("date")

        df = df.drop_duplicates(
            subset=["date"],
            keep="last",
        )

        df = df[
            (df["date"] >= pd.Timestamp(self.start_date))
            & (df["date"] <= pd.Timestamp(self.end_date))
        ]

        if df.empty:

            raise RuntimeError(
                f"{symbol}指定日期范围内没有有效数据。"
            )

        df = df.drop(
            columns=["code"]
        )

        df.insert(
            0,
            "symbol",
            symbol,
        )

        print(
            f"采集成功：{len(df)} 条记录"
        )

        print(
            f"最早日期：{df['date'].min().date()}"
        )

        print(
            f"最晚日期：{df['date'].max().date()}"
        )

        return df


# ============================================================
# 6. 数据验证
# ============================================================

class IndexValidator:

    @staticmethod
    def validate(df, symbol):

        errors = []

        if df.empty:
            errors.append("数据为空。")

        if df["date"].duplicated().any():
            errors.append("存在重复日期。")

        if not df["date"].is_monotonic_increasing:
            errors.append("日期没有正确排序。")

        for field in [
            "open",
            "high",
            "low",
            "close",
        ]:

            if (df[field] <= 0).any():

                errors.append(
                    f"{field}存在非正价格。"
                )

        invalid_ohlc = (
            (df["high"] < df["low"])
            | (df["high"] < df["open"])
            | (df["high"] < df["close"])
            | (df["low"] > df["open"])
            | (df["low"] > df["close"])
        )

        if invalid_ohlc.any():

            errors.append(
                "OHLC价格关系异常。"
            )

        for field in [
            "volume",
            "amount",
        ]:

            if df[field].isna().any():

                errors.append(
                    f"{field}存在缺失值。"
                )

            if (df[field] < 0).any():

                errors.append(
                    f"{field}存在负数。"
                )

        if errors:

            raise ValueError(
                f"{symbol}数据验证失败：\n"
                + "\n".join(errors)
            )

        print(
            f"{symbol}：数据验证通过。"
        )

    @staticmethod
    def validate_calendar(df):

        calendar_file = (
            PROVIDER_DIR
            / "calendars"
            / "day.txt"
        )

        if not calendar_file.exists():

            raise FileNotFoundError(
                "Qlib交易日历不存在。"
            )

        # 读取原有 Qlib 交易日历。
        # read_csv(...).iloc[:, 0] 返回 Series，日期归一化需使用 .dt.normalize()。
        calendar = pd.to_datetime(
            pd.read_csv(
                calendar_file,
                header=None,
            ).iloc[:, 0]
        ).dt.normalize()

        provider_dates = set(calendar)

        # 获取本次指数数据中的全部交易日期。
        index_dates = set(
            pd.to_datetime(
                df["date"]
            ).dt.normalize()
        )

        # 将指数日期并入 Provider 日历，保留原有日期并去重排序。
        new_dates = index_dates - provider_dates
        merged_dates = sorted(provider_dates | index_dates)

        if new_dates:

            pd.Series(merged_dates).dt.strftime(
                "%Y-%m-%d"
            ).to_csv(
                calendar_file,
                index=False,
                header=False,
                encoding="utf-8",
            )

            print(
                f"Qlib交易日历已补充 {len(new_dates)} 个指数交易日："
            )

            for date in sorted(new_dates)[:10]:
                print(f"  - {date.strftime('%Y-%m-%d')}")

            if len(new_dates) > 10:
                print(
                    f"  ... 另有 {len(new_dates) - 10} 个日期"
                )

        else:

            print(
                "指数日期均已存在于 Qlib 交易日历中，无需补充。"
            )

        print(
            "交易日历合并检查通过。"
        )


# ============================================================
# 7. Qlib格式转换
# ============================================================

class IndexConverter:

    def __init__(self):

        self.dump_script = find_dump_bin()

    def convert(self, work_dir):

        print_title("Qlib格式转换")

        print(
            "转换程序：",
            self.dump_script,
        )

        command = [
            sys.executable,
            str(self.dump_script),
            "dump_fix",
            "--data_path",
            str(work_dir),
            "--qlib_dir",
            str(PROVIDER_DIR),
            "--freq",
            "day",
            "--max_workers",
            "1",
            "--date_field_name",
            "date",
            "--symbol_field_name",
            "symbol",
            "--include_fields",
            ",".join(QLIB_FIELDS),
        ]

        result = subprocess.run(
            command,
            cwd=str(
                self.dump_script.parent.parent
            ),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        if result.stdout:
            print(result.stdout)

        if result.stderr:
            print(result.stderr)

        if result.returncode != 0:

            raise RuntimeError(
                "Qlib格式转换失败，"
                f"退出代码：{result.returncode}"
            )

        print(
            "Qlib格式转换完成。"
        )


# ============================================================
# 8. Qlib证券清单管理
# ============================================================

class InstrumentUpdater:

    @staticmethod
    def update_all(index_infos, dataframes):

        df = pd.read_csv(
            ALL_INSTRUMENTS_FILE,
            sep=r"\s+",
            header=None,
            names=[
                "symbol",
                "start",
                "end",
            ],
            dtype=str,
        )

        existing = set(
            df["symbol"].str.upper()
        )

        new_rows = []

        for info in index_infos:

            symbol = info["symbol"]

            if symbol in existing:

                raise RuntimeError(
                    f"{symbol}已经存在于all.txt。"
                )

            data = dataframes[symbol]

            new_rows.append({
                "symbol": symbol.lower(),
                "start": data["date"].min().strftime(
                    "%Y-%m-%d"
                ),
                "end": data["date"].max().strftime(
                    "%Y-%m-%d"
                ),
            })

        new_df = pd.DataFrame(
            new_rows
        )

        df = pd.concat(
            [df, new_df],
            ignore_index=True,
        )

        df = df.sort_values(
            "symbol"
        )

        df.to_csv(
            ALL_INSTRUMENTS_FILE,
            sep="\t",
            index=False,
            header=False,
        )

        print(
            "Qlib全局证券清单更新完成。"
        )

    @staticmethod
    def update_benchmark_catalog(
        index_infos,
        dataframes,
    ):

        existing = {}

        if INDEX_LIST_FILE.exists():

            for line in INDEX_LIST_FILE.read_text(
                encoding="utf-8"
            ).splitlines():

                parts = line.split()

                if len(parts) >= 3:

                    existing[parts[0].upper()] = line

        for info in index_infos:

            symbol = info["symbol"]

            df = dataframes[symbol]

            start = df["date"].min().strftime(
                "%Y-%m-%d"
            )

            end = df["date"].max().strftime(
                "%Y-%m-%d"
            )

            existing[symbol] = (
                f"{symbol.lower()}\t{start}\t{end}"
            )

        INDEX_LIST_FILE.write_text(
            "\n".join(existing.values()) + "\n",
            encoding="utf-8",
        )

        print(
            "独立指数清单更新完成。"
        )


# ============================================================
# 9. Qlib读取验证
# ============================================================

class QlibVerifier:

    @staticmethod
    def verify(index_infos):

        import qlib

        from qlib.constant import REG_CN
        from qlib.data import D

        print_title("Qlib数据读取验证")

        qlib.init(
            provider_uri=str(PROVIDER_DIR),
            region=REG_CN,
        )

        for info in index_infos:

            symbol = info["symbol"].lower()

            result = D.features(
                [symbol],
                ["$close"],
                start_time=START_DATE,
                end_time=END_DATE,
                freq="day",
            )

            if result is None or result.empty:

                raise RuntimeError(
                    f"{symbol}无法从Qlib读取。"
                )

            valid = result["$close"].dropna()

            if valid.empty:

                raise RuntimeError(
                    f"{symbol}收盘价数据为空。"
                )

            print(
                f"{symbol}：读取成功，"
                f"有效记录 {len(valid)} 条。"
            )


# ============================================================
# 10. 主控制器
# ============================================================

class BenchmarkCollector:

    def __init__(self):

        self.collector = IndexCollector()

        self.validator = IndexValidator()

        self.converter = IndexConverter()

        self.run_id = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        self.work_dir = (
            WORK_DIR / self.run_id
        )

        self.dataframes = {}

        self.index_infos = []

        self.backup_path = None

        self.original_hashes = {}

    def check_environment(self):

        if not PROVIDER_DIR.exists():

            raise FileNotFoundError(
                f"Qlib数据目录不存在：{PROVIDER_DIR}"
            )

        required = [
            ALL_INSTRUMENTS_FILE,
            PROVIDER_DIR / "calendars" / "day.txt",
        ]

        for path in required:

            if not path.exists():

                raise FileNotFoundError(
                    f"必要文件不存在：{path}"
                )

    def check_existing_indices(self):

        existing = load_existing_instruments()

        conflicts = [
            info["symbol"].lower()
            for info in self.index_infos
            if info["symbol"].lower() in {
                x.lower() for x in existing
            }
        ]

        if conflicts:

            raise RuntimeError(
                "以下指数已经存在于Qlib Provider：\n"
                + ", ".join(conflicts)
                + "\n为防止重复覆盖，已停止操作。"
            )

    def backup_provider(self):

        self.backup_path = (
            BACKUP_DIR / self.run_id
        )

        self.backup_path.mkdir(
            parents=True,
            exist_ok=False,
        )

        shutil.copy2(
            ALL_INSTRUMENTS_FILE,
            self.backup_path / "all.txt",
        )

        # 交易日历会在指数采集时扩展，先备份原始版本。
        shutil.copy2(
            PROVIDER_DIR / "calendars" / "day.txt",
            self.backup_path / "day.txt",
        )

        if INDEX_LIST_FILE.exists():

            shutil.copy2(
                INDEX_LIST_FILE,
                self.backup_path / "benchmark_indices.txt",
            )

        else:

            (self.backup_path / "benchmark_indices.txt").write_text(
                "",
                encoding="utf-8",
            )

        pool_files = list(
            INSTRUMENT_DIR.glob("*stock*pool*.txt")
        )

        for path in pool_files:

            shutil.copy2(
                path,
                self.backup_path / path.name,
            )

            self.original_hashes[path.name] = (
                calculate_file_hash(path)
            )

        print(
            "Provider清单备份完成：",
            self.backup_path,
        )

    def collect_all(self):

        print_title("开始采集指数数据")

        self.collector.login()

        try:

            for info in self.index_infos:

                symbol = info["symbol"]

                df = self.collector.collect(
                    info
                )

                self.validator.validate(
                    df,
                    symbol,
                )

                self.validator.validate_calendar(
                    df
                )

                self.dataframes[symbol] = df

                # 原始数据
                df.to_csv(
                    RAW_DIR / f"{symbol}.csv",
                    index=False,
                    encoding="utf-8-sig",
                )

                # 标准化数据
                normalized = df[
                    ["symbol", "date"] + QLIB_FIELDS
                ].copy()

                normalized["date"] = (
                    normalized["date"].dt.strftime(
                        "%Y-%m-%d"
                    )
                )

                normalized.to_csv(
                    NORMALIZED_DIR / f"{symbol}.csv",
                    index=False,
                    encoding="utf-8-sig",
                )

                # Qlib转换数据
                normalized.to_csv(
                    self.work_dir / f"{symbol}.csv",
                    index=False,
                    encoding="utf-8-sig",
                )

        finally:

            self.collector.logout()

    def verify_stock_pool_unchanged(self):

        for name, original_hash in self.original_hashes.items():

            path = INSTRUMENT_DIR / name

            if calculate_file_hash(path) != original_hash:

                raise RuntimeError(
                    f"原有股票池文件发生变化：{name}"
                )

        print(
            "原有股票池文件保持不变。"
        )

    def generate_report(self):

        report = {
            "run_id": self.run_id,
            "status": "SUCCESS",
            "data_source": "BaoStock",
            "adjustment": "Unadjusted",
            "frequency": "Daily",
            "provider": str(PROVIDER_DIR),
            "start_date": START_DATE,
            "end_date": END_DATE,
            "indices": {},
        }

        for info in self.index_infos:

            symbol = info["symbol"]

            df = self.dataframes[symbol]

            report["indices"][symbol] = {
                "name": info["name"],
                "records": len(df),
                "start": str(
                    df["date"].min().date()
                ),
                "end": str(
                    df["date"].max().date()
                ),
                "source": "BaoStock",
                "adjustflag": "3",
            }

        report_file = (
            REPORT_DIR
            / f"benchmark_{self.run_id}.json"
        )

        report_file.write_text(
            json.dumps(
                report,
                indent=4,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        return report_file

    def run(self):

        ensure_directories()

        self.check_environment()

        print_title(
            "AShare_Quant - 指数数据采集模块"
        )

        print("数据来源：BaoStock")

        print("数据频率：日线")

        print("复权方式：不复权")

        print("Qlib数据目录：", PROVIDER_DIR)

        print(
            "采集日期：",
            START_DATE,
            "至",
            END_DATE,
        )

        print("任务编号：", self.run_id)

        self.index_infos = IndexUniverse.select()

        print("\n本次选择的指数：")

        for info in self.index_infos:

            print(
                f"- {info['name']}（{info['symbol']}）"
            )

        # 防止重复添加
        self.check_existing_indices()

        # 建立临时目录
        self.work_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        # 备份
        self.backup_provider()

        # 获取数据
        self.collect_all()

        # 转换
        self.converter.convert(
            self.work_dir
        )

        # 更新全局证券清单
        InstrumentUpdater.update_all(
            self.index_infos,
            self.dataframes,
        )

        # 更新独立指数清单
        InstrumentUpdater.update_benchmark_catalog(
            self.index_infos,
            self.dataframes,
        )

        # 检查股票池
        self.verify_stock_pool_unchanged()

        # 验证Qlib
        QlibVerifier.verify(
            self.index_infos
        )

        # 报告
        report_file = self.generate_report()

        print_title("指数数据采集完成")

        print(
            "采集指数数量：",
            len(self.index_infos),
        )

        print(
            "数据报告：",
            report_file,
        )

        print(
            "Provider：",
            PROVIDER_DIR,
        )

        print("\n所有指数均已通过Qlib读取验证。")

        return {
            "status": "SUCCESS",
            "run_id": self.run_id,
            "report": str(report_file),
        }


# ============================================================
# 11. 独立运行入口
# ============================================================

if __name__ == "__main__":

    try:

        app = BenchmarkCollector()

        app.run()

    except KeyboardInterrupt:

        print("\n用户取消了操作。")

        sys.exit(1)

    except Exception as exc:

        print_title("指数数据采集失败")

        print("错误原因：", str(exc))

        print("\n详细错误信息：")

        traceback.print_exc()

        sys.exit(1)
