"""PIT / qlib-binary integrity tests for the modern data pipeline."""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.modern_data import build_modern_qlib as bmq  # noqa: E402
from scripts.modern_data.build_modern_qlib import (  # noqa: E402
    BENCHMARK,
    BS_CACHE_DIR,
    FACTOR_DIR,
    H5_COLUMNS,
    RAW_DIR,
    apply_suspension_mask,
    build_daily_pv,
    build_event_digest,
    compute_retail_crowding,
    compute_social_alert_score,
    fetch_cls_news,
    resolve_news_trade_date,
    write_qlib_binary,
)

QLIB_URI = "~/.qlib/qlib_data/cn_data_modern"
QLIB_DIR = Path(QLIB_URI).expanduser()
ALERT_EVENTS = RAW_DIR / "alert_events_pit.parquet"
H5_PATH = FACTOR_DIR / "daily_pv.h5"
METADATA_PATH = FACTOR_DIR / "metadata.json"
EXPOST_FIELDS = {"lag", "ret", "verdict", "why"}
PIT_COLUMNS = [
    "event_date", "asset_id", "asset_name", "desc", "i0", "i1", "mapped_a_shares",
    "snapshot_at", "pit_verified", "source_note",
]
ZERO_NAN_COLUMNS = ["$amount", "$turnover", "$retail_crowding", "$social_alert_score"]


def _read_h5() -> pd.DataFrame:
    assert H5_PATH.exists(), f"{H5_PATH} missing; run the smoke build first"
    return pd.read_hdf(H5_PATH, key="data")


def _read_instruments(name: str) -> list[str]:
    path = QLIB_DIR / "instruments" / name
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [ln.split("\t")[0] for ln in lines]


def test_alert_pit_no_expost_fields() -> None:
    assert ALERT_EVENTS.exists(), f"{ALERT_EVENTS} missing; run parse_alert_site.py first"
    events = pd.read_parquet(ALERT_EVENTS)
    leaked = set(events.columns).intersection(EXPOST_FIELDS)
    assert not leaked, f"ex-post fields present: {sorted(leaked)}"
    assert list(events.columns) == PIT_COLUMNS
    assert len(events) > 0
    for col in ["event_date", "asset_id", "i0", "i1"]:
        assert events[col].notna().any()
    # provenance columns
    assert bool((events["pit_verified"] == False).all())  # noqa: E712
    assert set(events["source_note"]) == {"static_snapshot_unverified_pit"}
    assert events["snapshot_at"].notna().any()


def test_qlib_bin_roundtrip() -> None:
    import qlib
    from qlib.data import D

    qlib.init(provider_uri=QLIB_URI, region="cn")

    codes = _read_instruments("csi300.txt")
    assert codes, "csi300.txt is empty"
    code = codes[0]
    cache_path = BS_CACHE_DIR / f"{code.lower()}.parquet"
    assert cache_path.exists(), f"missing raw cache for {code}: {cache_path}"
    cache = pd.read_parquet(cache_path)
    cache["date"] = pd.to_datetime(cache["date"])
    cache = cache.drop_duplicates("date").set_index("date").sort_index()

    fields = ["$close", "$amount", "$turnover", "$factor"]
    fetched = D.features([code], fields, freq="day")
    assert not fetched.empty, f"qlib returned nothing for {code}"
    if fetched.index.nlevels == 2:
        fetched = fetched.droplevel(0)
    fetched.index = pd.to_datetime(fetched.index)
    fetched = fetched.sort_index()

    col_map = {"$close": "close", "$amount": "amount", "$turnover": "turn", "$factor": "factor"}
    compared_rows = 0
    for qfield, ccol in col_map.items():
        aligned = cache[ccol].reindex(fetched.index)
        mask = aligned.notna() & fetched[qfield].notna()
        compared_rows = max(compared_rows, int(mask.sum()))
        assert int(mask.sum()) > 0, f"no overlapping rows for {code} {qfield}"
        a = fetched.loc[mask, qfield].to_numpy(dtype="float64")
        b = aligned[mask].to_numpy(dtype="float64")
        assert np.allclose(a, b, rtol=1e-4, atol=1e-3), (
            f"{qfield} mismatch for {code}: max_abs={np.max(np.abs(a - b)):.6g}, "
            f"max_rel={np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b))):.6g}"
        )
    assert compared_rows >= 0.9 * len(cache), "qlib coverage unexpectedly small"


def test_no_index_in_universe_and_h5() -> None:
    assert QLIB_DIR.exists(), f"{QLIB_DIR} missing; run the build first"
    csi = _read_instruments("csi300.txt")
    all_inst = _read_instruments("all.txt")
    assert BENCHMARK not in csi, "benchmark leaked into csi300.txt"
    assert BENCHMARK in all_inst, "benchmark missing from all.txt"

    daily = _read_h5()
    insts = set(daily.index.get_level_values("instrument"))
    assert BENCHMARK not in insts, "benchmark leaked into daily_pv.h5"
    assert set(csi).issubset(insts)


def test_crowding_causality() -> None:
    daily = _read_h5()
    insts = list(dict.fromkeys(daily.index.get_level_values("instrument")))
    target = sorted(insts)[0]
    dates = daily.xs(target, level="instrument").index
    t0 = dates[len(dates) // 2]
    assert isinstance(t0, pd.Timestamp)

    tampered = daily.copy()
    inst_level = tampered.index.get_level_values("instrument")
    date_level = tampered.index.get_level_values("datetime")
    mask = (inst_level == target) & (date_level > t0)
    assert mask.any(), "no rows after t0 to tamper with"
    tampered.loc[mask, "$turnover"] = 1e6

    base_score = compute_retail_crowding(daily["$turnover"])
    new_score = compute_retail_crowding(tampered["$turnover"])

    left_mask = date_level <= t0
    diff = (base_score[left_mask] - new_score[left_mask]).abs()
    assert float(diff.max()) == 0.0, f"future turnover leaked into <= t0 crowding: {float(diff.max())}"

    changed = (base_score[mask] - new_score[mask]).abs()
    assert float(changed.max()) > 0.0, "tampering had no effect; causality test would be vacuous"


def test_social_alert_pit_and_no_nan() -> None:
    daily = _read_h5()
    for col in ["$amount", "$turnover", "$retail_crowding", "$social_alert_score"]:
        assert daily[col].isna().mean() == 0.0, f"{col} contains NaN"

    cal = [
        pd.Timestamp(d).strftime("%Y-%m-%d")
        for d in sorted(set(daily.index.get_level_values("datetime")))
    ]
    insts = sorted(set(daily.index.get_level_values("instrument")))
    event_day = cal[len(cal) // 2]
    target = insts[0]

    events = pd.DataFrame(
        [
            {
                "event_date": event_day,
                "asset_id": "virtual",
                "asset_name": "虚拟事件",
                "desc": "unit-test virtual event",
                "i0": 40,
                "i1": 90,
                "mapped_a_shares": [target],
            }
        ]
    )
    score = compute_social_alert_score(cal, insts, events)
    assert int(score.isna().sum()) == 0

    per_stock = score.xs(target, level="instrument")
    dates = pd.to_datetime(cal)
    event_ts = pd.Timestamp(event_day)
    le = dates <= event_ts
    gt = dates > event_ts

    assert (per_stock[le].to_numpy() == 0.0).all(), "event leaked into days <= event date"
    assert per_stock[gt].iloc[0] > 0.0, "event did not take effect after event date"
    expected_first = (90 - 40) / 100.0
    assert per_stock[gt].iloc[0] == pytest.approx(expected_first, rel=1e-12)
    if len(per_stock[gt]) > 1:
        decayed_expected = expected_first * 0.5 ** (1.0 / 5.0)
        assert per_stock[gt].iloc[1] == pytest.approx(decayed_expected, rel=1e-12)
    assert H5_COLUMNS == list(daily.columns)


def test_time_prefix_invariance_and_cutoff() -> None:
    """(a) future quotes/events must not alter past features and digest rows;
    (b) Asia/Shanghai 15:00:00 cutoff boundary on the calendar's last day."""
    daily = _read_h5()
    cal = [
        pd.Timestamp(d).strftime("%Y-%m-%d")
        for d in sorted(set(daily.index.get_level_values("datetime")))
    ]
    insts = sorted(set(daily.index.get_level_values("instrument")))
    t0 = cal[-1]

    future_days = pd.bdate_range(pd.Timestamp(t0) + pd.Timedelta(days=1), periods=5).strftime("%Y-%m-%d").tolist()
    assert min(future_days) > t0
    ext_cal = cal + future_days

    # ---- (a) append future quotes -> crowding on existing dates unchanged ----
    extra_index = pd.MultiIndex.from_product(
        [pd.to_datetime(future_days), insts], names=["datetime", "instrument"]
    )
    extra_turnover = pd.Series(1e6, index=extra_index)
    base_crowd = compute_retail_crowding(daily["$turnover"])
    ext_crowd = compute_retail_crowding(pd.concat([daily["$turnover"], extra_turnover]))
    assert float((base_crowd - ext_crowd.reindex(base_crowd.index)).abs().max()) == 0.0

    # ---- (a) append future events -> social score on existing dates unchanged ----
    events = pd.read_parquet(ALERT_EVENTS)
    base_social = compute_social_alert_score(cal, insts, events)
    future_events = pd.DataFrame(
        [
            {
                "event_date": future_days[0], "asset_id": "future", "asset_name": "未来事件",
                "desc": "future-dated", "i0": 10, "i1": 90, "mapped_a_shares": [insts[0]],
            },
            {
                "event_date": t0, "asset_id": "late", "asset_name": "末日盘后",
                "desc": "after close on last calendar day", "i0": 10, "i1": 90,
                "mapped_a_shares": [insts[0]],
            },
        ]
    )
    ext_events = pd.concat([events, future_events], ignore_index=True)
    ext_social = compute_social_alert_score(ext_cal, insts, ext_events)
    assert float((base_social - ext_social.reindex(base_social.index)).abs().max()) == 0.0
    # the t0 after-close event only shows up strictly after t0
    assert ext_social.xs(insts[0], level="instrument")[pd.Timestamp(future_days[0])] > 0.0
    # the t0 after-close event must not leak into the base calendar (no back-dating)
    late_only = future_events[future_events["asset_id"] == "late"]
    base_with_late = compute_social_alert_score(
        cal, insts, pd.concat([events, late_only], ignore_index=True)
    )
    assert float((base_social - base_with_late).abs().max()) == 0.0, "t0 after-close event leaked into <= t0"

    # ---- (a) digest rows on existing dates unchanged ----
    news = fetch_cls_news(skip_network=True)
    base_digest, base_pending = build_event_digest(cal, events, news, include_alerts=True)
    past_digest, past_pending = build_event_digest(cal, ext_events, news, include_alerts=True)
    ext_digest, _ = build_event_digest(ext_cal, ext_events, news, include_alerts=True)
    cols = ["trade_date", "source", "title", "summary"]
    base_past = (
        base_digest[base_digest["trade_date"] <= t0][cols]
        .sort_values(cols).reset_index(drop=True)
    )
    past_past = (
        past_digest[past_digest["trade_date"] <= t0][cols]
        .sort_values(cols).reset_index(drop=True)
    )
    ext_past = (
        ext_digest[ext_digest["trade_date"] <= t0][cols]
        .sort_values(cols).reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(base_past, past_past)
    pd.testing.assert_frame_equal(base_past, ext_past)
    # out-of-calendar items are moved to pending, never back-dated
    assert base_pending["trade_date"].isna().all()
    assert past_pending["trade_date"].isna().all()
    assert {"未来事件 社交热度预警", "末日盘后 社交热度预警"}.issubset(set(past_pending["title"]))

    # ---- (b) explicit cutoff cases on the last calendar day ----
    last_day = cal[-1]
    prev_day = cal[-2]
    assert resolve_news_trade_date(cal, last_day, dt.time(14, 59, 59)) == last_day
    assert resolve_news_trade_date(cal, last_day, dt.time(15, 0, 0)) is None
    assert resolve_news_trade_date(cal, last_day, dt.time(15, 1, 0)) is None
    assert resolve_news_trade_date(cal, last_day, None) is None
    assert resolve_news_trade_date(cal, prev_day, dt.time(15, 0, 0)) == last_day
    assert resolve_news_trade_date(cal, prev_day, dt.time(14, 59, 59)) == prev_day

    last_date = pd.Timestamp(last_day).date()
    synth_news = pd.DataFrame(
        [
            {"标题": "t_145959", "内容": "x", "发布日期": last_date, "发布时间": dt.time(14, 59, 59)},
            {"标题": "t_150000", "内容": "x", "发布日期": last_date, "发布时间": dt.time(15, 0, 0)},
            {"标题": "t_150100", "内容": "x", "发布日期": last_date, "发布时间": dt.time(15, 1, 0)},
            {"标题": "t_no_time", "内容": "x", "发布日期": last_date, "发布时间": None},
        ]
    )
    main_df, pending_df = build_event_digest(cal, events.iloc[0:0], synth_news, include_alerts=True)
    assert list(main_df["title"]) == ["t_145959"]
    assert main_df.iloc[0]["trade_date"] == last_day
    assert set(pending_df["title"]) == {"t_150000", "t_150100", "t_no_time"}
    assert pending_df["trade_date"].isna().all()

    # ---- (c) date-only string on the last day -> roll to next trading day -> dropped/pending ----
    assert resolve_news_trade_date(cal, last_day, "") is None
    assert resolve_news_trade_date(cal, last_day, None) is None
    assert resolve_news_trade_date(cal, prev_day, "") == last_day  # never same-day midnight bleed
    date_only_news = pd.DataFrame(
        [
            {"标题": "t_date_only", "内容": "x", "发布日期": last_day, "发布时间": ""},
            {"标题": "t_absent_time", "内容": "x", "发布日期": last_day},
        ]
    )
    date_only_main, date_only_pending = build_event_digest(
        cal, events.iloc[0:0], date_only_news, include_alerts=True
    )
    assert date_only_main.empty, f"date-only rows leaked into main digest: {date_only_main}"
    assert set(date_only_pending["title"]) == {"t_date_only", "t_absent_time"}
    assert date_only_pending["trade_date"].isna().all()

    # ---- (d) cross-day UTC timestamp -> Shanghai date/time drive the alignment ----
    # 2026-12-23T18:00:00Z == 2026-12-24 02:00:00 Asia/Shanghai (< 15:00) -> must be 2026-12-24
    utc_cross_day = "2026-12-23T18:00:00Z"
    utc_shanghai_day = "2026-12-24"
    assert utc_shanghai_day in cal, "expected 2026-12-24 in the calendar for the UTC cross-day test"
    assert resolve_news_trade_date(cal, "2026-12-23", utc_cross_day) == utc_shanghai_day
    assert resolve_news_trade_date(cal, utc_cross_day, None) == utc_shanghai_day
    assert resolve_news_trade_date(cal, "2026-12-23", utc_cross_day) != "2026-12-23"
    # 06:59:59Z == 14:59:59 Asia/Shanghai -> stays on the Shanghai date
    assert resolve_news_trade_date(cal, "2026-12-23", "2026-12-24T06:59:59Z") == utc_shanghai_day
    # 07:00:00Z == 15:00:00 Asia/Shanghai (cutoff inclusive) -> rolls forward
    assert resolve_news_trade_date(cal, "2026-12-23", "2026-12-24T07:00:00Z") is None

    utc_news = pd.DataFrame(
        [{"标题": "t_utc_cross_day", "内容": "x", "发布日期": "2026-12-23", "发布时间": utc_cross_day}]
    )
    utc_main, utc_pending = build_event_digest(cal, events.iloc[0:0], utc_news, include_alerts=True)
    assert list(utc_main["title"]) == ["t_utc_cross_day"]
    assert utc_main.iloc[0]["trade_date"] == utc_shanghai_day
    assert utc_pending.empty


def test_legacy_cache_missing_tradestatus_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Caches without `tradestatus` must fail fast, never build silently unmasked."""
    legacy_cols = {
        "date": ["2024-01-02"], "open": [10.0], "high": [10.5], "low": [9.9],
        "close": [10.2], "volume": [1000.0], "amount": [1e4], "turn": [1.0],
        "factor": [1.0], "change": [0.0],
    }
    legacy = pd.DataFrame(legacy_cols)
    assert "tradestatus" not in legacy.columns

    with pytest.raises(ValueError, match="tradestatus"):
        apply_suspension_mask(legacy)

    cache_dir = tmp_path / "baostock"
    cache_dir.mkdir()
    legacy.to_parquet(cache_dir / "sz000001.parquet", index=False)
    monkeypatch.setattr(bmq, "BS_CACHE_DIR", cache_dir)

    with pytest.raises(ValueError, match="tradestatus"):
        bmq.load_stock_bars(None, "SZ000001", "2018-01-01", "2026-12-24", skip_network=True)

    # a cache that carries the column is accepted under --skip-network
    ok = legacy.copy()
    ok["tradestatus"] = "1"
    ok.to_parquet(cache_dir / "sz000002.parquet", index=False)
    loaded = bmq.load_stock_bars(None, "SZ000002", "2018-01-01", "2026-12-24", skip_network=True)
    assert "tradestatus" in loaded.columns
    assert apply_suspension_mask(loaded)["close"].notna().all()


def test_suspension_masking_and_downstream_retention(tmp_path: Path) -> None:
    """Suspended days stay NaN in the qlib bins; h5 keeps the contract & stays usable downstream."""
    cal = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]
    bench = pd.DataFrame(
        {
            "date": cal, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
            "volume": 1e6, "amount": 1e6, "turn": 1.0, "factor": 1.0, "change": 0.0,
            "tradestatus": "1",
        }
    )
    # synthetic stock: lists mid-way (2024-01-04), source still has a price row on its
    # suspension day (tradestatus="0"), and has no row at all on the last calendar day.
    stock = pd.DataFrame(
        {
            "date": ["2024-01-04", "2024-01-05"],
            "open": [10.0, 11.0], "high": [10.5, 11.5], "low": [9.9, 10.9],
            "close": [10.2, 11.2], "volume": [1000.0, 2000.0], "amount": [1e4, 2e4],
            "turn": [1.0, 2.0], "factor": [1.0, 1.0], "change": [0.01, 0.098],
            "tradestatus": ["0", "1"],
        }
    )
    code = "SZ300001"
    masked = apply_suspension_mask(stock)
    assert pd.isna(masked.loc[masked["date"] == "2024-01-04", "close"]).all()
    assert masked.loc[masked["date"] == "2024-01-04", "volume"].isna().all()
    assert masked.loc[masked["date"] == "2024-01-04", "factor"].iloc[0] == 1.0
    assert masked.loc[masked["date"] == "2024-01-05", "close"].iloc[0] == 11.2

    # a second, healthy stock covering the whole calendar for control
    healthy_code = "SZ300002"
    healthy = pd.DataFrame(
        {
            "date": cal,
            "open": [20.0] * len(cal), "high": [20.5] * len(cal), "low": [19.5] * len(cal),
            "close": [20.0] * len(cal), "volume": [5000.0] * len(cal),
            "amount": [1e5] * len(cal), "turn": [1.5] * len(cal), "factor": [1.0] * len(cal),
            "change": [0.0] * len(cal), "tradestatus": ["1"] * len(cal),
        }
    )
    masked_healthy = apply_suspension_mask(healthy)

    qlib_dir = tmp_path / "cn_data_modern"
    write_qlib_binary(
        cal, {BENCHMARK: bench}, {code: masked, healthy_code: masked_healthy}, out_dir=qlib_dir
    )
    bin_path = qlib_dir / "features" / code.lower() / "close.day.bin"
    assert bin_path.exists()

    import qlib

    qlib.init(provider_uri=str(qlib_dir), region="cn")
    from qlib.data.storage.file_storage import FileFeatureStorage

    storage = FileFeatureStorage(instrument=code, field="close", freq="day")
    assert storage.start_index == 2  # stock lists on calendar index 2 (2024-01-04)
    values = storage.data
    assert len(values) == len(cal) - 2
    assert np.isnan(values.loc[2]), "suspended day must read back as NaN"
    assert values.loc[3] == pytest.approx(11.2, rel=1e-6)
    assert np.isnan(values.loc[4]), "missing trading day must read back as NaN"

    healthy_storage = FileFeatureStorage(instrument=healthy_code, field="close", freq="day")
    assert healthy_storage.start_index == 0
    healthy_values = healthy_storage.data
    assert len(healthy_values) == len(cal)
    assert healthy_values.notna().all()

    # ---- same synthetic sample -> build_daily_pv -> HDF roundtrip ----
    panel = bmq.build_stock_panel({code: masked, healthy_code: masked_healthy}, cal)
    daily_syn = build_daily_pv(panel, cal, pd.read_parquet(ALERT_EVENTS), include_alerts=False)
    for col in ZERO_NAN_COLUMNS:
        assert daily_syn[col].isna().sum() == 0, f"{col} has NaN on synthetic panel"

    h5_syn = tmp_path / "synthetic_daily_pv.h5"
    daily_syn.to_hdf(h5_syn, key="data", mode="w")
    reloaded_syn = pd.read_hdf(h5_syn, key="data")
    assert list(reloaded_syn.index.names) == ["datetime", "instrument"]
    assert list(reloaded_syn.columns) == H5_COLUMNS
    for col in reloaded_syn.columns:
        assert reloaded_syn[col].dtype == np.float64, f"{col} dtype={reloaded_syn[col].dtype}"
    assert pd.isna(reloaded_syn.loc[(pd.Timestamp("2024-01-04"), code), "$close"])

    # ---- downstream: factors built FROM the reloaded HDF + factor_runner-like dropna() ----
    # one factor depends on $close (NaN on suspension), one on $retail_crowding
    new_factors = pd.DataFrame(
        {
            "f_close_dep": reloaded_syn["$close"] * 2.0,
            "f_crowd": reloaded_syn["$retail_crowding"],
        },
        index=reloaded_syn.index,
    )
    combined = pd.concat([reloaded_syn[["$retail_crowding"]], new_factors], axis=1).dropna()
    assert combined.index.is_unique, "combined index contains duplicates"

    expected_index = pd.MultiIndex.from_tuples(
        [
            (pd.Timestamp("2024-01-02"), healthy_code),
            (pd.Timestamp("2024-01-03"), healthy_code),
            (pd.Timestamp("2024-01-04"), healthy_code),
            (pd.Timestamp("2024-01-05"), code),
            (pd.Timestamp("2024-01-05"), healthy_code),
            (pd.Timestamp("2024-01-08"), healthy_code),
        ],
        names=["datetime", "instrument"],
    )
    pd.testing.assert_index_equal(combined.index, expected_index, check_exact=True)
    assert (pd.Timestamp("2024-01-04"), code) not in set(combined.index), "suspended day not excluded"
    assert (pd.Timestamp("2024-01-08"), code) not in set(combined.index), "missing day not excluded"

    qlib.init(provider_uri=QLIB_URI, region="cn")

    # ---- daily_pv.h5 contract ----
    daily = _read_h5()
    assert list(daily.index.names) == ["datetime", "instrument"]
    for col in daily.columns:
        assert daily[col].dtype == np.float64, f"{col} dtype={daily[col].dtype}"
    for col in ZERO_NAN_COLUMNS:
        assert daily[col].isna().mean() == 0.0, f"{col} has NaN"
    # suspended days keep NaN in price columns (never fake zeros)
    assert daily["$close"].isna().any() or daily["$volume"].isna().any()

    # ---- downstream: mimic factor_runner.py concat + dropna() retention ----
    new_factors = pd.DataFrame(
        {
            "f1": daily["$retail_crowding"] - daily["$social_alert_score"],
            "f2": daily["$turnover"].groupby(level="instrument").transform(
                lambda s: s.rolling(5, min_periods=1).mean()
            ),
        },
        index=daily.index,
    )
    combined = pd.concat([daily[["$close"]], new_factors], axis=1).dropna()
    retention = len(combined) / len(daily)
    assert retention > 0.95, f"downstream retention too low: {retention:.4f}"

    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    assert metadata["universe_mode"] == "current_csi300_static"
    assert metadata["survivorship_bias_warning"] is True
    assert metadata["calendar_start"] == cal[0] or metadata["calendar_start"] <= metadata["calendar_end"]

    # ---- alert isolation control: strict (default) vs explicit opt-in ----
    real_cal = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in sorted(set(daily.index.get_level_values("datetime")))]
    events = pd.read_parquet(ALERT_EVENTS)
    panel_real = pd.DataFrame(
        {
            "open": daily["$open"], "high": daily["$high"], "low": daily["$low"],
            "close": daily["$close"], "volume": daily["$volume"], "amount": daily["$amount"],
            "turn": daily["$turnover"], "factor": daily["$factor"], "change": 0.0,
        },
        index=daily.index,
    )
    strict = build_daily_pv(panel_real, real_cal, events, include_alerts=False)
    loose = build_daily_pv(panel_real, real_cal, events, include_alerts=True)
    assert float(strict["$social_alert_score"].abs().max()) == 0.0
    assert bool((strict["$social_alert_score"] == 0.0).all())
    assert float(loose["$social_alert_score"].abs().max()) > 0.0
    for col in ZERO_NAN_COLUMNS:
        assert strict[col].isna().sum() == 0

    news = fetch_cls_news(skip_network=True)
    strict_digest, _ = build_event_digest(real_cal, events, news, include_alerts=False)
    loose_digest, _ = build_event_digest(real_cal, events, news, include_alerts=True)
    assert "alert_site" not in set(strict_digest["source"])
    assert "alert_site" in set(loose_digest["source"])
