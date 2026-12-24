"""Fetch the alert site, safely parse its inline JS literals and emit PIT-clean artifacts.

Outputs (under git_ignore_folder/modern_data_raw/):
  - alert_site.html                  raw HTML cache
  - alert_events_pit.parquet         strictly point-in-time event table (no ex-post fields)
  - alert_crisis_snapshot.json       CRISIS list snapshot
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "git_ignore_folder" / "modern_data_raw"
SITE_URL = "https://a9dd6e8139c7b9801.app.workbuddy.host/?sharecode=ONUF5O3KBQ"
CACHE_HTML = RAW_DIR / "alert_site.html"

PIT_COLUMNS = [
    "event_date", "asset_id", "asset_name", "desc", "i0", "i1", "mapped_a_shares",
    "snapshot_at", "pit_verified", "source_note",
]
EXPOST_FIELDS = ("lag", "ret", "verdict", "why")
PIT_VERIFIED = False
SOURCE_NOTE = "static_snapshot_unverified_pit"


def to_qlib_code(raw: Any) -> str | None:
    """6-digit A-share code -> qlib code (SHxxxxxx / SZxxxxxx). Others -> None."""
    code = str(raw).strip().upper()
    if len(code) != 6 or not code.isdigit():
        return None
    if code[0] == "6":
        return f"SH{code}"
    if code[0] in "03":
        return f"SZ{code}"
    return None


class _LiteralParser:
    """Minimal recursive-descent parser for the JS literal subset (no eval)."""

    def __init__(self, text: str, pos: int = 0):
        self.s = text
        self.i = pos
        self.n = len(text)

    def _skip(self) -> None:
        while self.i < self.n:
            c = self.s[self.i]
            if c in " \t\r\n\ufeff":
                self.i += 1
            elif self.s.startswith("//", self.i):
                nl = self.s.find("\n", self.i)
                self.i = self.n if nl < 0 else nl + 1
            elif self.s.startswith("/*", self.i):
                end = self.s.find("*/", self.i)
                self.i = self.n if end < 0 else end + 2
            else:
                break

    def parse(self) -> Any:
        return self._value()

    def _value(self) -> Any:
        self._skip()
        if self.i >= self.n:
            raise ValueError("unexpected end of literal")
        c = self.s[self.i]
        if c == "{":
            return self._object()
        if c == "[":
            return self._array()
        if c in "\"'":
            return self._string()
        if c in "-+" or c.isdigit() or c == ".":
            return self._number()
        ident = self._ident()
        if ident == "true":
            return True
        if ident == "false":
            return False
        if ident in ("null", "undefined"):
            return None
        raise ValueError(f"unexpected token {ident!r} at {self.i}")

    def _ident(self) -> str:
        m = re.compile(r"[A-Za-z_$][\w$]*").match(self.s, self.i)
        if not m:
            raise ValueError(f"expected identifier at {self.i}: {self.s[self.i:self.i + 20]!r}")
        self.i = m.end()
        return m.group(0)

    def _number(self) -> float | int:
        m = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?").match(self.s, self.i)
        if not m:
            raise ValueError(f"bad number at {self.i}")
        self.i = m.end()
        raw = m.group(0)
        return float(raw) if any(ch in raw for ch in ".eE") else int(raw)

    def _string(self) -> str:
        quote = self.s[self.i]
        self.i += 1
        out: list[str] = []
        while self.i < self.n:
            c = self.s[self.i]
            if c == quote:
                self.i += 1
                return "".join(out)
            if c == "\\":
                self.i += 1
                if self.i >= self.n:
                    break
                esc = self.s[self.i]
                simple = {
                    "n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", "v": "\v",
                    "/": "/", "\\": "\\", "'": "'", '"': '"', "`": "`", "0": "\0",
                }
                if esc in simple:
                    out.append(simple[esc])
                    self.i += 1
                elif esc == "u":
                    out.append(chr(int(self.s[self.i + 1:self.i + 5], 16)))
                    self.i += 5
                elif esc == "x":
                    out.append(chr(int(self.s[self.i + 1:self.i + 3], 16)))
                    self.i += 3
                elif esc == "\n":
                    self.i += 1
                else:
                    out.append(esc)
                    self.i += 1
                continue
            out.append(c)
            self.i += 1
        raise ValueError("unterminated string literal")

    def _array(self) -> list:
        self.i += 1
        result: list[Any] = []
        while True:
            self._skip()
            if self.i >= self.n:
                raise ValueError("unterminated array")
            if self.s[self.i] == "]":
                self.i += 1
                return result
            result.append(self._value())
            self._skip()
            if self.i < self.n and self.s[self.i] == ",":
                self.i += 1
            elif self.i < self.n and self.s[self.i] == "]":
                continue
            else:
                raise ValueError(f"expected ',' or ']' at {self.i}")

    def _object(self) -> dict:
        self.i += 1
        result: dict[str, Any] = {}
        while True:
            self._skip()
            if self.i >= self.n:
                raise ValueError("unterminated object")
            if self.s[self.i] == "}":
                self.i += 1
                return result
            if self.s[self.i] in "\"'":
                key = self._string()
            else:
                key = self._ident()
            self._skip()
            if self.i >= self.n or self.s[self.i] != ":":
                raise ValueError(f"expected ':' at {self.i}")
            self.i += 1
            result[key] = self._value()
            self._skip()
            if self.i < self.n and self.s[self.i] == ",":
                self.i += 1
            elif self.i < self.n and self.s[self.i] == "}":
                continue
            else:
                raise ValueError(f"expected ',' or '}}' at {self.i}")


def extract_literal(scripts: str, name: str) -> Any:
    """Locate `const|let|var NAME = <literal>` (or bare `NAME =`) and parse it."""
    m = re.search(r"(?:^|[^\w$.])(?:const|let|var)\s+" + re.escape(name) + r"\s*=\s*", scripts)
    if m is None:
        m = re.search(r"(?:^|[^\w$.])" + re.escape(name) + r"\s*=\s*", scripts)
    if m is None:
        raise KeyError(f"variable {name} not found in inline scripts")
    return _LiteralParser(scripts, m.end()).parse()


def split_inline_scripts(html: str) -> str:
    blocks = re.findall(r"<script\b[^>]*>(.*?)</script>", html, flags=re.S | re.I)
    return "\n;\n".join(blocks)


def load_html(html_file: Path | None) -> str:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if html_file is not None:
        return Path(html_file).read_text(encoding="utf-8", errors="replace")

    import requests

    try:
        resp = requests.get(SITE_URL, timeout=30)
        resp.raise_for_status()
        html = resp.content.decode("utf-8", errors="replace")
        CACHE_HTML.write_text(html, encoding="utf-8")
        return html
    except Exception as exc:  # noqa: BLE001 - fall back to cached copy
        if CACHE_HTML.exists():
            print(f"[warn] fetch failed ({type(exc).__name__}: {exc}); using cache {CACHE_HTML}")
            return CACHE_HTML.read_text(encoding="utf-8", errors="replace")
        raise


def build_pit_events(assets: list[dict], events: list[dict], snapshot_at: str = "") -> pd.DataFrame:
    asset_by_id = {str(a.get("id")): a for a in assets}
    rows = []
    for ev in events:
        asset_id = str(ev.get("asset", ""))
        asset = asset_by_id.get(asset_id, {})
        mapped: list[str] = []
        for inst in asset.get("inst", []) or []:
            if str(inst.get("t", "")).strip() != "A股":
                continue
            code = to_qlib_code(inst.get("c"))
            if code is not None:
                mapped.append(code)
        # only allow-listed keys are read: lag/ret/verdict/why are dropped at source
        rows.append(
            {
                "event_date": str(ev.get("date", "")),
                "asset_id": asset_id,
                "asset_name": str(asset.get("name", "")),
                "desc": str(ev.get("desc", "")),
                "i0": ev.get("i0"),
                "i1": ev.get("i1"),
                "mapped_a_shares": sorted(set(mapped)),
                # provenance: a static snapshot is NOT independently PIT-verified
                "snapshot_at": snapshot_at,
                "pit_verified": PIT_VERIFIED,
                "source_note": SOURCE_NOTE,
            }
        )
    df = pd.DataFrame(rows, columns=PIT_COLUMNS)
    leaked = set(df.columns).intersection(EXPOST_FIELDS)
    if leaked:
        raise AssertionError(f"ex-post fields leaked into PIT table: {sorted(leaked)}")
    if not bool((df["pit_verified"] == PIT_VERIFIED).all()):
        raise AssertionError("pit_verified flag must stay False for static snapshots")
    return df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html-file", type=Path, default=None, help="local HTML cache to parse")
    parser.add_argument("--out-dir", type=Path, default=RAW_DIR, help="artifact output directory")
    args = parser.parse_args(argv)

    html = load_html(args.html_file)
    scripts = split_inline_scripts(html)
    print(f"[info] inline script chars: {len(scripts)}")

    data_meta = extract_literal(scripts, "DATA_META")
    assets = extract_literal(scripts, "ASSETS")
    events = extract_literal(scripts, "EVENTS")
    crisis = extract_literal(scripts, "CRISIS")
    snapshot_at = str(data_meta.get("snapshot", "")) if isinstance(data_meta, dict) else ""
    print(f"[info] parsed ASSETS={len(assets)} EVENTS={len(events)} CRISIS={len(crisis)}"
          f" snapshot_at={snapshot_at!r}")

    pit = build_pit_events(assets, events, snapshot_at=snapshot_at)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    events_path = out_dir / "alert_events_pit.parquet"
    pit.to_parquet(events_path, index=False)

    reloaded = pd.read_parquet(events_path)
    leaked = set(reloaded.columns).intersection(EXPOST_FIELDS)
    assert not leaked, f"ex-post fields present after reload: {sorted(leaked)}"
    assert list(reloaded.columns) == PIT_COLUMNS, f"unexpected columns: {list(reloaded.columns)}"

    crisis_path = out_dir / "alert_crisis_snapshot.json"
    crisis_path.write_text(json.dumps(crisis, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[info] wrote {events_path} rows={len(reloaded)} cols={list(reloaded.columns)}")
    print(f"[info] ex-post fields present: none (checked {EXPOST_FIELDS})")
    print(f"[info] wrote {crisis_path} entries={len(crisis)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
