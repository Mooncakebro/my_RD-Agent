"""Build the modern Qlib binary snapshot + factor-coder data sources.

Outputs
-------
- ~/.qlib/qlib_data/cn_data_modern/            qlib binary repo (post-adjusted daily bars)
- git_ignore_folder/modern_factor_data/        daily_pv.h5 (10 cols), README.md, daily_event_digest.parquet
- git_ignore_folder/modern_factor_data_debug/  daily_pv.h5 (last 2 years, <=50 stocks), README.md
- git_ignore_folder/modern_data_raw/           network caches (universe CSV, baostock parquet, cls news)
"""

from __future__ import annotations

import argparse
import bisect
import datetime as dt
import json
import re
import shutil
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "git_ignore_folder" / "modern_data_raw"
BS_CACHE_DIR = RAW_DIR / "baostock"
FACTOR_DIR = REPO_ROOT / "git_ignore_folder" / "modern_factor_data"
FACTOR_DEBUG_DIR = REPO_ROOT / "git_ignore_folder" / "modern_factor_data_debug"
QLIB_DIR = Path("~/.qlib/qlib_data/cn_data_modern").expanduser()

UNIVERSE_CACHE = RAW_DIR / "csi300_constituents.csv"
CLS_NEWS_CACHE = RAW_DIR / "cls_news.parquet"
ALERT_EVENTS_PATH = RAW_DIR / "alert_events_pit.parquet"

BENCHMARK = "SH000300"
BENCHMARK_BS = "sh.000300"

H5_COLUMNS = [
    "$open", "$high", "$low", "$close", "$volume", "$factor",
    "$amount", "$turnover", "$retail_crowding", "$social_alert_score",
]
BIN_FIELDS = ["open", "high", "low", "close", "volume", "amount", "turnover", "change", "factor"]

CROWDING_WINDOW = 20
CROWDING_MIN_PERIODS = 5
SOCIAL_HALF_LIFE_DAYS = 5.0
SOCIAL_MARKET_SCALE = 0.2

TZ_SHANGHAI = ZoneInfo("Asia/Shanghai")
# (hour, minute, second) at/after which a news item rolls to the next trading day
AFTER_CLOSE_CUTOFF = (15, 0, 0)

METADATA_PATH = FACTOR_DIR / "metadata.json"
PENDING_DIGEST_PATH = FACTOR_DIR / "pending_event_digest.parquet"
DIGEST_COLUMNS = ["trade_date", "source", "title", "summary"]

SUSPENSION_MASK_FIELDS = ["open", "high", "low", "close", "volume", "amount", "turn", "change"]
ZERO_NAN_COLUMNS = ["$amount", "$turnover", "$retail_crowding", "$social_alert_score"]
PRICE_NULLABLE_COLUMNS = ["$open", "$high", "$low", "$close", "$volume", "$factor"]


def to_qlib_code(raw: object) -> str | None:
    """6-digit A-share code -> SHxxxxxx / SZxxxxxx; BSE & non-A-share -> None."""
    code = str(raw).strip().upper()
    if len(code) != 6 or not code.isdigit():
        return None
    if code[0] == "6":
        return f"SH{code}"
    if code[0] in "03":
        return f"SZ{code}"
    return None


def to_bs_code(qlib_code: str) -> str:
    return f"{qlib_code[:2].lower()}.{qlib_code[2:]}"


# --------------------------------------------------------------------------- #
# network / cache layer
# --------------------------------------------------------------------------- #
def fetch_csi300_codes(skip_network: bool = False) -> list[str]:
    cached: list[str] | None = None
    if UNIVERSE_CACHE.exists():
        df_cache = pd.read_csv(UNIVERSE_CACHE, dtype=str)
        cached = [c for c in df_cache["qlib_code"].dropna().tolist() if c]
    if skip_network and cached:
        print(f"[info] universe from cache: {len(cached)} codes")
        return cached

    try:
        import akshare as ak

        df = ak.index_stock_cons_csindex(symbol="000300")
        raw = df["成分券代码"].astype(str).str.zfill(6)
        pairs = [(r, to_qlib_code(r)) for r in raw]
        keep = [(r, q) for r, q in pairs if q is not None]
        codes = list(dict.fromkeys(q for _, q in keep))
        pd.DataFrame(keep, columns=["raw_code", "qlib_code"]).to_csv(UNIVERSE_CACHE, index=False)
        print(f"[info] universe fetched: {len(codes)} SH/SZ codes (from {len(raw)} rows)")
        return codes
    except Exception as exc:  # noqa: BLE001
        if cached:
            print(f"[warn] universe fetch failed ({type(exc).__name__}: {exc}); using cache")
            return cached
        raise


def _bs_query_rows(rs) -> list[list[str]]:
    rows: list[list[str]] = []
    if rs.error_code != "0":
        return rows
    while rs.next():
        rows.append(rs.get_row_data())
    return rows


def _fetch_k_data(bs, bs_code: str, start: str, end: str) -> pd.DataFrame:
    fields = "date,open,high,low,close,volume,amount,turn,tradestatus"
    rs = bs.query_history_k_data_plus(
        bs_code, fields, start_date=start, end_date=end, frequency="d", adjustflag="1"
    )
    if rs.error_code != "0":
        raise RuntimeError(f"baostock k-data failed for {bs_code}: {rs.error_code} {rs.error_msg}")
    rows = _bs_query_rows(rs)
    df = pd.DataFrame(rows, columns=rs.fields)
    for col in ["open", "high", "low", "close", "volume", "amount", "turn"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan
    df["tradestatus"] = df["tradestatus"].astype(str).str.strip() if "tradestatus" in df.columns else "1"
    return df


def _fetch_adjust_factor(bs, bs_code: str, end: str) -> pd.DataFrame:
    rs = bs.query_adjust_factor(code=bs_code, start_date="1990-01-01", end_date=end)
    rows = _bs_query_rows(rs)
    if not rows:
        return pd.DataFrame(columns=["dividOperateDate", "backAdjustFactor"])
    df = pd.DataFrame(rows, columns=rs.fields)[["dividOperateDate", "backAdjustFactor"]]
    df["backAdjustFactor"] = pd.to_numeric(df["backAdjustFactor"], errors="coerce")
    return df.dropna().sort_values("dividOperateDate")


def _apply_factor(df: pd.DataFrame, factor_df: pd.DataFrame) -> pd.Series:
    if factor_df.empty:
        return pd.Series(1.0, index=df.index, dtype="float64")
    left = pd.DataFrame({"d": pd.to_datetime(df["date"])}).sort_values("d")
    right = pd.DataFrame(
        {
            "d": pd.to_datetime(factor_df["dividOperateDate"]),
            "factor": factor_df["backAdjustFactor"].to_numpy(dtype="float64"),
        }
    ).sort_values("d")
    merged = pd.merge_asof(left, right, on="d", direction="backward")
    merged = merged.set_index(left.index).sort_index()
    return merged["factor"].fillna(1.0).astype("float64")


def load_stock_bars(
    bs,
    qlib_code: str,
    start: str,
    end: str,
    skip_network: bool = False,
) -> pd.DataFrame:
    """Load daily bars (adjustflag=1 post-adjusted) with backAdjustFactor, cached per stock."""
    cache_path = BS_CACHE_DIR / f"{qlib_code.lower()}.parquet"
    if cache_path.exists():
        cached = pd.read_parquet(cache_path)
        has_status = "tradestatus" in cached.columns
        if skip_network:
            if not has_status:
                raise ValueError(
                    f"legacy cache for {qlib_code} lacks the 'tradestatus' column "
                    f"({cache_path}); refusing to build without suspension masks. "
                    "Re-run without --skip-network to refresh the cache."
                )
            return cached
        if has_status and len(cached):
            covered_end = pd.Timestamp(cached["date"].max()) >= pd.Timestamp(end) - pd.Timedelta(days=7)
            if cached["date"].min() <= start and covered_end:
                return cached
        else:
            print(f"[info] refetching {qlib_code}: legacy cache without tradestatus")

    if skip_network:
        raise RuntimeError(f"--skip-network but no cache for {qlib_code} ({cache_path})")

    bs_code = to_bs_code(qlib_code)
    raw = _fetch_k_data(bs, bs_code, start, end)
    if raw.empty:
        return raw
    raw = raw[(raw["date"] >= start) & (raw["date"] <= end)]
    raw = raw.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    raw["factor"] = _apply_factor(raw, _fetch_adjust_factor(bs, bs_code, end))
    raw["change"] = raw["close"].pct_change()
    out = raw[
        ["date", "open", "high", "low", "close", "volume", "amount", "turn", "factor", "change", "tradestatus"]
    ].copy()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache_path, index=False)
    return out


def fetch_cls_news(skip_network: bool = False) -> pd.DataFrame:
    empty = pd.DataFrame(columns=["标题", "内容", "发布日期", "发布时间"])
    cached = pd.read_parquet(CLS_NEWS_CACHE) if CLS_NEWS_CACHE.exists() else None
    if skip_network:
        return cached if cached is not None else empty
    try:
        import akshare as ak

        df = ak.stock_info_global_cls(symbol="全部")
        df.to_parquet(CLS_NEWS_CACHE, index=False)
        return df
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] cls news fetch failed ({type(exc).__name__}: {exc}); falling back")
        return cached if cached is not None else empty


# --------------------------------------------------------------------------- #
# qlib binary writer
# --------------------------------------------------------------------------- #
def _write_bin(path: Path, start_index: int, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.empty(len(values) + 1, dtype="<f4")
    arr[0] = np.float32(start_index)
    arr[1:] = np.asarray(values, dtype="f8").astype("f4")
    arr.tofile(path)


def apply_suspension_mask(df: pd.DataFrame) -> pd.DataFrame:
    """Null out price/volume fields on non-trading days (`tradestatus != "1"`).

    Suspended days keep NaN instead of fake 0 prices; `factor` is preserved.
    Fails fast when `tradestatus` is absent: masking cannot be inferred safely.
    """
    if "tradestatus" not in df.columns:
        raise ValueError(
            "tradestatus column is required for suspension masking; "
            f"got columns={list(df.columns)}"
        )
    out = df.copy()
    suspended = out["tradestatus"].astype(str).str.strip() != "1"
    if suspended.any():
        for col in SUSPENSION_MASK_FIELDS:
            if col in out.columns:
                out.loc[suspended, col] = np.nan
    return out


def write_qlib_binary(
    cal: list[str],
    benchmarks: dict[str, pd.DataFrame],
    stock_frames: dict[str, pd.DataFrame],
    out_dir: Path = QLIB_DIR,
) -> None:
    """Rewrite the qlib binary repo (default ~/.qlib/qlib_data/cn_data_modern) from scratch."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "calendars").mkdir(parents=True, exist_ok=True)
    (out_dir / "instruments").mkdir(parents=True, exist_ok=True)
    (out_dir / "features").mkdir(parents=True, exist_ok=True)

    (out_dir / "calendars" / "day.txt").write_text("\n".join(cal) + "\n", encoding="utf-8")

    cal_pos = {d: i for i, d in enumerate(cal)}
    spans: dict[str, tuple[str, str]] = {}

    for code, df in {**stock_frames, **benchmarks}.items():
        d = df[df["date"].isin(cal_pos)].drop_duplicates("date").sort_values("date")
        if d.empty:
            continue
        first, last = d["date"].iloc[0], d["date"].iloc[-1]
        start_idx = cal_pos[first]
        sub = d.set_index("date").reindex(cal[start_idx:])
        field_map = {
            "open": "open", "high": "high", "low": "low", "close": "close",
            "volume": "volume", "amount": "amount", "turnover": "turn",
            "change": "change", "factor": "factor",
        }
        for field, col in field_map.items():
            values = sub[col].to_numpy(dtype="f8") if col in sub.columns else np.full(len(sub), np.nan)
            _write_bin(out_dir / "features" / code.lower() / f"{field}.day.bin", start_idx, values)
        spans[code] = (first, last)

    all_lines = []
    for code in list(stock_frames) + list(benchmarks):
        if code in spans:
            all_lines.append(f"{code}\t{spans[code][0]}\t{spans[code][1]}")
    (out_dir / "instruments" / "all.txt").write_text("\n".join(all_lines) + "\n", encoding="utf-8")

    stock_lines = [
        f"{code}\t{spans[code][0]}\t{spans[code][1]}" for code in stock_frames if code in spans
    ]
    (out_dir / "instruments" / "csi300.txt").write_text("\n".join(stock_lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# factor features
# --------------------------------------------------------------------------- #
def compute_retail_crowding(
    turnover: pd.Series, window: int = CROWDING_WINDOW, min_periods: int = CROWDING_MIN_PERIODS
) -> pd.Series:
    """Strictly causal retail-crowding score, clipped to [-3, 3], NaN -> 0.0.

    Equal-weight blend of (a) per-instrument trailing rolling z-score of turnover and
    (b) same-day cross-sectional turnover percentile.  No forward-looking information.
    """
    s = turnover.astype("float64")
    s_sorted = s.sort_index(level=[1, 0])
    grouped = s_sorted.groupby(level=1, group_keys=False)
    roll_mean = grouped.transform(lambda x: x.rolling(window, min_periods=min_periods).mean())
    roll_std = grouped.transform(lambda x: x.rolling(window, min_periods=min_periods).std())
    z = (s_sorted - roll_mean) / roll_std.replace(0.0, np.nan)
    pct = s_sorted.groupby(level=0).rank(pct=True)
    score = 0.5 * z + 0.5 * pct
    score = score.clip(-3.0, 3.0).fillna(0.0)
    return score.reindex(s.index)


def _normalize_share_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [v for v in value.replace("[", "").replace("]", "").replace("'", "").split(",") if v.strip()]
    try:
        return [str(v) for v in value]  # list / ndarray / tuple
    except TypeError:
        return []


def compute_social_alert_score(
    cal: list[str],
    instruments: list[str],
    events: pd.DataFrame,
    half_life_days: float = SOCIAL_HALF_LIFE_DAYS,
    market_scale: float = SOCIAL_MARKET_SCALE,
) -> pd.Series:
    """Strict PIT social alert score.

    An event dated `d` is mapped to the first trading day strictly after `d` (>= T+1),
    so an intraday/after-close note can never leak into day `d` itself.  Mapped A-share
    names receive (i1 - i0) / 100; events without a mapped name are broadcast to the whole
    universe as market_scale * (i1 - i0) / 100.  Contributions decay forward with a
    5-trading-day half-life; all other cells are 0.0.
    """
    n = len(cal)
    inst_pos = {c: i for i, c in enumerate(instruments)}
    mat = np.zeros((len(instruments), n), dtype="float64")
    if n == 0 or not instruments:
        return pd.Series(dtype="float64")

    for row in events.itertuples(index=False):
        event_date = str(getattr(row, "event_date"))[:10]
        pos = bisect.bisect_right(cal, event_date)
        if pos >= n:
            continue
        try:
            delta = float(row.i1) - float(row.i0)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(delta) or delta == 0.0:
            continue
        profile = (delta / 100.0) * np.power(0.5, np.arange(n - pos) / half_life_days)
        mapped = [inst_pos[c] for c in _normalize_share_list(row.mapped_a_shares) if c in inst_pos]
        if mapped:
            for i in mapped:
                mat[i, pos:] += profile
        else:
            mat[:, pos:] += market_scale * profile

    mi = pd.MultiIndex.from_product(
        [pd.to_datetime(cal), instruments], names=["datetime", "instrument"]
    )
    return pd.Series(mat.T.reshape(-1), index=mi, name="$social_alert_score")


def build_stock_panel(frames: dict[str, pd.DataFrame], cal: list[str]) -> pd.DataFrame:
    cal_set = set(cal)
    cal_ts = pd.to_datetime(cal)
    cal_pos = {d: i for i, d in enumerate(cal)}
    parts = []
    for code, df in frames.items():
        d = df[df["date"].isin(cal_set)].drop_duplicates("date").sort_values("date")
        if d.empty:
            continue
        start_idx = cal_pos[d["date"].iloc[0]]
        sub = d.set_index("date").reindex(cal[start_idx:])
        sub.index = pd.MultiIndex.from_product(
            [cal_ts[start_idx:], [code]], names=["datetime", "instrument"]
        )
        parts.append(sub)
    if not parts:
        raise RuntimeError("no stock bars available to build the factor panel")
    return pd.concat(parts).sort_index()


def build_daily_pv(
    panel: pd.DataFrame,
    cal: list[str],
    events: pd.DataFrame,
    include_alerts: bool = False,
) -> pd.DataFrame:
    instruments = list(dict.fromkeys(panel.index.get_level_values("instrument")))
    retail = compute_retail_crowding(panel["turn"])
    if include_alerts:
        social = compute_social_alert_score(cal, instruments, events).reindex(panel.index)
    else:
        social = pd.Series(0.0, index=panel.index, dtype="float64")
    out = pd.DataFrame(index=panel.index)
    out["$open"] = panel["open"].astype("float64")
    out["$high"] = panel["high"].astype("float64")
    out["$low"] = panel["low"].astype("float64")
    out["$close"] = panel["close"].astype("float64")
    out["$volume"] = panel["volume"].astype("float64")
    out["$factor"] = panel["factor"].astype("float64")
    out["$amount"] = panel["amount"].astype("float64").fillna(0.0)
    out["$turnover"] = panel["turn"].astype("float64").fillna(0.0)
    out["$retail_crowding"] = retail.reindex(panel.index).fillna(0.0)
    out["$social_alert_score"] = social.fillna(0.0)
    return out[H5_COLUMNS]


def write_factor_readme(directory: Path) -> None:
    text = """# modern_factor_data

数据来源：`modern_data_raw/`（Baostock 后复权日线 + 换手率；预警站点 PIT 事件）。
读取方式：

```python
import pandas as pd
df = pd.read_hdf("daily_pv.h5", key="data")   # MultiIndex (datetime, instrument)
```

- `daily_pv.h5`：仅纯个股（不含基准 SH000300），索引 `(datetime, instrument)`，共 10 列。
- `daily_event_digest.parquet`（仅全量目录）：`trade_date, source, title, summary`；发布时间按
  `Asia/Shanghai` 解析，`>= 15:00:00`（含整点）或无具体时分秒顺延到严格大于该日的首个交易日；
  日历内无下一交易日的记录不进入主表，改写 `pending_event_digest.parquet`。
- `metadata.json`：`universe_mode / survivorship_bias_warning / include_unverified_alert /
  calendar_start / calendar_end / n_instruments`。

## 列说明（10 列）

| 列名 | 含义 |
| --- | --- |
| `$open` | 后复权开盘价（Baostock adjustflag=1）；停牌日（tradestatus!=1）为 NaN |
| `$high` | 后复权最高价；停牌日为 NaN |
| `$low` | 后复权最低价；停牌日为 NaN |
| `$close` | 后复权收盘价；停牌日为 NaN |
| `$volume` | 成交量（股，原始口径）；停牌日为 NaN |
| `$factor` | 后复权因子 `backAdjustFactor`（按交易日 forward-fill，缺失填 1.0） |
| `$amount` | 成交额（元；停牌/缺失填 0.0，零 NaN） |
| `$turnover` | 换手率（%，原字段 `turn`；停牌/缺失填 0.0，零 NaN） |
| `$retail_crowding` | 散户拥挤度：个股 20 日滚动换手率 z-score（min_periods=5）与当日截面换手率分位数的等权组合，clip 到 [-3, 3]，严格因果、NaN 填 0.0 |
| `$social_alert_score` | 社交热度预警分（严格 PIT）：默认严格模式全为 0.0；仅当显式 `--include-unverified-alert` 时，事件日 d 保守映射到严格大于 d 的首个交易日（>=T+1），对映射 A 股注入 (i1-i0)/100，未映射到个股的事件按 0.2*(i1-i0)/100 作为市场弱信号全市场广播，之后按 5 交易日半衰期衰减 |

> Debug 目录 `modern_factor_data_debug/daily_pv.h5`：字段与上表完全一致，仅保留近 2 年、
> 最多 50 只个股，供 Factor Coder 调试使用。
"""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "README.md").write_text(text, encoding="utf-8")


# --------------------------------------------------------------------------- #
# event digest
# --------------------------------------------------------------------------- #
def _next_trading_day(cal: list[str], day: str) -> str | None:
    """First trading day strictly after `day`; None when the calendar has no such day."""
    if not day:
        return None
    pos = bisect.bisect_right(cal, day)
    return cal[pos] if pos < len(cal) else None


_CLOCK_RE = re.compile(r"(?<!\d)\d{1,2}:\d{2}(?::\d{2})?(?!\d)")
_CAL_DATE_RE = re.compile(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}")


def _clean_text(value: object) -> str:
    if value is None:
        return ""
    raw = str(value).strip()
    return "" if raw in ("", "nan", "NaT", "None", "NaN") else raw


def has_explicit_time(*values: object) -> bool:
    """True only when some input carries an explicit clock time (HH:MM / HH:MM:SS)."""
    return any(_CLOCK_RE.search(_clean_text(v)) for v in values)


def _to_shanghai_timestamp(day: str, time_obj: object) -> pd.Timestamp | None:
    """Build a tz-aware Asia/Shanghai timestamp, or None when no explicit clock time exists.

    Inputs without a clock component are NEVER defaulted to 00:00:00 of the given date.
    """
    for raw in (_clean_text(time_obj), _clean_text(day)):
        if not raw or not _CLOCK_RE.search(raw):
            continue
        try:
            parsed = pd.Timestamp(raw)
        except Exception:  # noqa: BLE001
            continue
        if pd.isna(parsed):
            continue
        if parsed.tzinfo is not None:
            return parsed.tz_convert(TZ_SHANGHAI)
        if _CAL_DATE_RE.search(raw):
            return parsed.tz_localize(TZ_SHANGHAI)
        # clock-only value (e.g. "09:30:00"): attach the explicitly supplied date
        day_raw = _clean_text(day)
        try:
            base_date = pd.Timestamp(day_raw).date()
        except Exception:  # noqa: BLE001
            continue
        return pd.Timestamp.combine(base_date, parsed.time()).tz_localize(TZ_SHANGHAI)
    return None


def resolve_news_trade_date(cal: list[str], day: str, time_obj: object) -> str | None:
    """Resolve the trading day of a news item under the Asia/Shanghai 15:00:00 cutoff.

    * no explicit clock time (date-only string or empty time) -> strictly next trading day;
      never treated as 00:00:00 of the given date
    * explicit time is normalized to Asia/Shanghai and BOTH the converted Shanghai date and
      Shanghai clock time drive the alignment (`>= 15:00:00` rolls to the next trading day)
    * None -> no such trading day exists in `cal`; the record MUST be dropped (never back-dated)
    """
    cal_set = set(cal)
    ts_sh = _to_shanghai_timestamp(day, time_obj)
    if ts_sh is None:
        day_raw = _clean_text(day)
        if not day_raw:
            return None
        try:
            base_day = pd.Timestamp(day_raw).strftime("%Y-%m-%d")
        except Exception:  # noqa: BLE001
            base_day = day_raw[:10]
        return _next_trading_day(cal, base_day)

    sh_day = ts_sh.strftime("%Y-%m-%d")
    if (ts_sh.hour, ts_sh.minute, ts_sh.second) >= AFTER_CLOSE_CUTOFF:
        return _next_trading_day(cal, sh_day)
    if sh_day in cal_set:
        return sh_day
    return _next_trading_day(cal, sh_day)


def _normalize_publish_fields(raw_date: object, raw_time: object) -> tuple[str, object]:
    """Split a publish record into (date_text, time_value).

    A midnight timestamp in the date column carries no intraday information and is reduced
    to a date-only string; a date column holding an explicit non-midnight clock time is
    promoted to the time value so the clock survives normalization.
    """
    date_text = _clean_text(raw_date)
    time_value = _clean_text(raw_time) or None
    if not date_text:
        return "", time_value

    ts = None
    try:
        ts = pd.Timestamp(date_text)
    except Exception:  # noqa: BLE001
        ts = None

    if ts is not None and pd.notna(ts):
        tz = ts.tzinfo
        t_local = ts.tz_convert(TZ_SHANGHAI) if tz is not None else ts
        has_clock = t_local.time() != dt.time(0, 0, 0)
        if time_value is None and has_clock and _CLOCK_RE.search(date_text):
            time_value = date_text
        return t_local.strftime("%Y-%m-%d"), time_value
    return date_text[:10], time_value


def build_event_digest(
    cal: list[str],
    events: pd.DataFrame,
    news: pd.DataFrame,
    include_alerts: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (main_digest, pending_digest).

    Records whose resolved trade date falls outside the calendar are moved to the pending
    table and never back-dated into the main digest.
    """
    rows: list[dict] = []
    pending: list[dict] = []

    def _add(item: dict) -> None:
        (rows if item["trade_date"] is not None else pending).append(item)

    if include_alerts:
        for ev in events.itertuples(index=False):
            mapped = _normalize_share_list(ev.mapped_a_shares)
            _add(
                {
                    # alert snapshots carry no intraday time -> always strict T+1
                    "trade_date": _next_trading_day(cal, str(ev.event_date)[:10]),
                    "source": "alert_site",
                    "title": f"{getattr(ev, 'asset_name', '')} 社交热度预警",
                    "summary": f"{ev.desc} | A股映射: {','.join(mapped) if mapped else '无'}",
                }
            )

    for row in news.itertuples(index=False):
        payload = row._asdict() if hasattr(row, "_asdict") else {}
        title = str(payload.get("标题", "")).strip()
        if not title:
            continue
        pub_date = payload.get("发布日期")
        if pub_date is None or pd.isna(pub_date):
            continue
        day, time_value = _normalize_publish_fields(pub_date, payload.get("发布时间"))
        if not day:
            continue
        _add(
            {
                "trade_date": resolve_news_trade_date(cal, day, time_value),
                "source": "akshare_cls",
                "title": title[:120],
                "summary": str(payload.get("内容", ""))[:300],
            }
        )

    return (
        pd.DataFrame(rows, columns=DIGEST_COLUMNS),
        pd.DataFrame(pending, columns=DIGEST_COLUMNS),
    )


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start-date", default="2018-01-01")
    parser.add_argument("--end-date", default=dt.date.today().isoformat())
    parser.add_argument("--limit", type=int, default=0, help="0 = full CSI300; >0 = first N stocks")
    parser.add_argument("--skip-network", action="store_true")
    parser.add_argument(
        "--include-unverified-alert",
        action="store_true",
        help="inject the static/unverified alert snapshot into $social_alert_score and the event digest "
        "(default: strict mode, alerts are ignored)",
    )
    args = parser.parse_args(argv)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    BS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    FACTOR_DIR.mkdir(parents=True, exist_ok=True)
    FACTOR_DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    if not ALERT_EVENTS_PATH.exists():
        raise FileNotFoundError(
            f"{ALERT_EVENTS_PATH} missing; run scripts/modern_data/parse_alert_site.py first"
        )
    events = pd.read_parquet(ALERT_EVENTS_PATH)
    print(f"[info] alert events loaded: {len(events)} rows")

    codes = fetch_csi300_codes(skip_network=args.skip_network)
    stocks = codes[: args.limit] if args.limit and args.limit > 0 else codes
    print(f"[info] stock universe: {len(stocks)} (limit={args.limit})")

    bs = None
    if not args.skip_network:
        import baostock as bs_mod

        lg = bs_mod.login()
        if lg.error_code != "0":
            raise RuntimeError(f"baostock login failed: {lg.error_code} {lg.error_msg}")
        bs = bs_mod

    frames: dict[str, pd.DataFrame] = {}
    masked_days = 0
    try:
        for code in stocks:
            df = load_stock_bars(bs, code, args.start_date, args.end_date, skip_network=args.skip_network)
            if df.empty:
                print(f"[warn] no bars for {code}, skipped")
                continue
            if "tradestatus" in df.columns:
                masked_days += int((df["tradestatus"].astype(str).str.strip() != "1").sum())
            frames[code] = apply_suspension_mask(df)
        benchmark = load_stock_bars(
            bs, BENCHMARK, args.start_date, args.end_date, skip_network=args.skip_network
        )
        benchmark = apply_suspension_mask(benchmark)
    finally:
        if bs is not None:
            bs.logout()

    if benchmark.empty:
        raise RuntimeError("benchmark SH000300 bars are empty; cannot build the calendar")
    cal = sorted(benchmark["date"].unique().tolist())
    print(f"[info] calendar: {len(cal)} days, {cal[0]} .. {cal[-1]}")
    print(f"[info] bars fetched for {len(frames)} stocks; suspension-masked stock-days={masked_days}")

    write_qlib_binary(cal, {BENCHMARK: benchmark}, frames)
    print(f"[info] qlib binary written to {QLIB_DIR}")

    panel = build_stock_panel(frames, cal)
    daily_pv = build_daily_pv(panel, cal, events, include_alerts=args.include_unverified_alert)

    zero_nan_bad = daily_pv[ZERO_NAN_COLUMNS].isna().sum()
    bad_cols = zero_nan_bad[zero_nan_bad > 0]
    assert bad_cols.empty, f"NaN found in zero-NaN columns: {bad_cols.to_dict()}"
    price_nan = {c: int(daily_pv[c].isna().sum()) for c in PRICE_NULLABLE_COLUMNS}
    print(f"[info] assert passed: {ZERO_NAN_COLUMNS} have zero NaN")
    print(f"[info] nullable NaN counts (suspension preserved): {price_nan}")

    daily_pv.to_hdf(FACTOR_DIR / "daily_pv.h5", key="data", mode="w")
    print(f"[info] full daily_pv.h5: shape={daily_pv.shape} cols={list(daily_pv.columns)}")

    cut_ts = pd.Timestamp(cal[-1]) - pd.DateOffset(years=2)
    dbg = daily_pv[daily_pv.index.get_level_values("datetime") >= cut_ts]
    inst_order = list(dict.fromkeys(daily_pv.index.get_level_values("instrument")))
    dbg = dbg[dbg.index.get_level_values("instrument").isin(inst_order[:50])]
    dbg.to_hdf(FACTOR_DEBUG_DIR / "daily_pv.h5", key="data", mode="w")
    print(f"[info] debug daily_pv.h5: shape={dbg.shape} instruments={len(inst_order[:50])}")

    write_factor_readme(FACTOR_DIR)
    write_factor_readme(FACTOR_DEBUG_DIR)

    news = fetch_cls_news(skip_network=args.skip_network)
    digest, pending_digest = build_event_digest(
        cal, events, news, include_alerts=args.include_unverified_alert
    )
    digest.to_parquet(FACTOR_DIR / "daily_event_digest.parquet", index=False)
    pending_digest.to_parquet(PENDING_DIGEST_PATH, index=False)
    print(
        f"[info] daily_event_digest.parquet: rows={len(digest)} "
        f"sources={digest['source'].value_counts().to_dict()} "
        f"| pending(dropped, out-of-calendar)={len(pending_digest)} "
        f"| include_unverified_alert={args.include_unverified_alert}"
    )

    metadata = {
        "universe_mode": "current_csi300_static",
        "survivorship_bias_warning": True,
        "include_unverified_alert": bool(args.include_unverified_alert),
        "calendar_start": cal[0],
        "calendar_end": cal[-1],
        "n_instruments": len(frames),
    }
    METADATA_PATH.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[info] metadata written to {METADATA_PATH}: {metadata}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
