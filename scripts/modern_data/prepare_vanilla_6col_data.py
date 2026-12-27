#!/usr/bin/env python
"""Slice the modern factor data down to the ORIGINAL 6 price/volume columns.

The vanilla RD-Agent FactorCoder only understands `$open/$high/$low/$close/$volume/$factor`.
This script copies those 6 columns out of `modern_factor_data` (and its debug twin) into
isolated directories so a vanilla baseline loop can run on the same market snapshot without
ever seeing the M1/M2 extra columns or the event digest.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

VANILLA_COLUMNS = ["$open", "$high", "$low", "$close", "$volume", "$factor"]

VANILLA_README = """# vanilla_6col_factor_data

Isolated 6-column slice of `modern_factor_data/daily_pv.h5` used only by the *vanilla*
RD-Agent baseline loop.  No event digest, no social/retail columns.

Read with:

```python
import pandas as pd
df = pd.read_hdf("daily_pv.h5", key="data")   # MultiIndex (datetime, instrument)
```

| Column | Meaning |
| --- | --- |
| `$open` | post-adjusted open price |
| `$high` | post-adjusted high price |
| `$low` | post-adjusted low price |
| `$close` | post-adjusted close price |
| `$volume` | volume |
| `$factor` | back-adjust factor |
"""


def prepare_vanilla_6col(source_dir: str | Path, debug_source_dir: str | Path,
                         output_dir: str | Path, debug_output_dir: str | Path) -> dict:
    """Write the 6-column h5 + README into both output dirs; return basic stats."""
    stats = {}
    for label, src_dir, out_dir in (
        ("full", Path(source_dir), Path(output_dir)),
        ("debug", Path(debug_source_dir), Path(debug_output_dir)),
    ):
        src = src_dir / "daily_pv.h5"
        if not src.exists():
            raise FileNotFoundError(f"source h5 not found: {src}")
        df = pd.read_hdf(src, key="data")
        missing = [c for c in VANILLA_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"{src} is missing required vanilla columns: {missing}")
        out_dir.mkdir(parents=True, exist_ok=True)
        sliced = df[VANILLA_COLUMNS]
        sliced.to_hdf(out_dir / "daily_pv.h5", key="data", mode="w")
        (out_dir / "README.md").write_text(VANILLA_README, encoding="utf-8")
        # the vanilla loop must never see the event digest
        digest_path = out_dir / "daily_event_digest.parquet"
        if digest_path.exists():
            digest_path.unlink()
        stats[label] = {
            "src": str(src),
            "out": str(out_dir / "daily_pv.h5"),
            "shape": [int(sliced.shape[0]), int(sliced.shape[1])],
            "columns": list(sliced.columns),
        }
    return stats


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source-dir", default="git_ignore_folder/modern_factor_data")
    p.add_argument("--debug-source-dir", default="git_ignore_folder/modern_factor_data_debug")
    p.add_argument("--output-dir", default="git_ignore_folder/vanilla_6col_factor_data")
    p.add_argument("--debug-output-dir", default="git_ignore_folder/vanilla_6col_factor_data_debug")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    stats = prepare_vanilla_6col(
        args.source_dir, args.debug_source_dir, args.output_dir, args.debug_output_dir
    )
    import json

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
