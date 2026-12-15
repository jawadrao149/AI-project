"""
Export the static website's data bundle (`web/data/site_data.json`).

Stdlib-only (no pandas / pyarrow) so it can run in any environment. It reads:

- `app/evidence_numbers.json` (verified against `reports/final_report.md` by tests)
- `reports/final_report.md` markdown tables (per-season RPS, decay, hypotheses)
- `app/data/{meta.json, forward_scores.json, upcoming.csv}` (live 2026/27 snapshot)
- `configs/models.yaml` (Elo hyperparameters, parsed with a focused regex)

and never modifies any source artifact. Run:

    python -m src.live.export_web_data
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
FINAL_REPORT = REPO_ROOT / "reports" / "final_report.md"
EVIDENCE_JSON = REPO_ROOT / "app" / "evidence_numbers.json"
APP_DATA_DIR = REPO_ROOT / "app" / "data"
MODELS_YAML = REPO_ROOT / "configs" / "models.yaml"
OUT_PATH = REPO_ROOT / "web" / "data" / "site_data.json"

SEASONS = [
    "2018/19", "2019/20", "2020/21", "2021/22",
    "2022/23", "2023/24", "2024/25", "2025/26",
]

FEATURE_GROUPS = [
    {"name": "Rolling 5 (all venues)", "n": 21, "note": "pts, gf, ga, shots, shots against, SoT, SoT against \u00d7 home/away/diff"},
    {"name": "Rolling 10 (all venues)", "n": 21, "note": "same 7 signals over a 10-match window"},
    {"name": "Venue rolling 5", "n": 21, "note": "home-only and away-only form"},
    {"name": "EWM (half-life 5 & 10)", "n": 18, "note": "pts, gf, ga \u00d7 home/away/diff"},
    {"name": "Rest days", "n": 6, "note": "capped at 14 plus >14d flags"},
    {"name": "Cold-start", "n": 6, "note": "n_prior_matches and matches_since_reset"},
    {"name": "Promotion flags", "n": 3, "note": "is_promoted home/away/diff"},
    {"name": "Matchweek", "n": 4, "note": "home/away/diff + matchweek"},
]


def _strip_md(cell: str) -> str:
    return cell.replace("**", "").replace("`", "").strip()


def _first_float(cell: str) -> float | None:
    m = re.search(r"-?\d+\.\d+", _strip_md(cell))
    return float(m.group(0)) if m else None


def _first_int(cell: str) -> int:
    m = re.search(r"-?\d+", _strip_md(cell))
    return int(m.group(0)) if m else 0


def _parse_tables(md_text: str) -> list[dict[str, Any]]:
    """Return every markdown table as {'header': [...], 'rows': [[...]]}."""
    lines = md_text.splitlines()
    tables: list[dict[str, Any]] = []
    i = 0
    while i < len(lines) - 1:
        line = lines[i].strip()
        nxt = lines[i + 1].strip()
        if line.startswith("|") and nxt.startswith("|") and set(nxt.replace("|", "").replace(" ", "")) <= set("-:"):
            header = [_strip_md(c) for c in line.strip("|").split("|")]
            rows: list[list[str]] = []
            j = i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                rows.append([c.strip() for c in lines[j].strip().strip("|").split("|")])
                j += 1
            tables.append({"header": header, "rows": rows})
            i = j
        else:
            i += 1
    return tables


def _find_table(tables: list[dict[str, Any]], *must_contain: str) -> dict[str, Any] | None:
    for t in tables:
        joined = " ".join(t["header"]).lower()
        if all(s.lower() in joined for s in must_contain):
            return t
    return None


def parse_season_rps(tables: list[dict[str, Any]]) -> list[dict[str, Any]]:
    t = _find_table(tables, "Method", "Pooled RPS")
    if not t:
        return []
    season_cols = [i for i, h in enumerate(t["header"]) if h in SEASONS]
    pooled_col = t["header"].index("Pooled RPS")
    out = []
    for row in t["rows"]:
        if len(row) <= pooled_col:
            continue
        out.append({
            "method": _strip_md(row[0]),
            "kernel": _strip_md(row[1]),
            "seasons": {SEASONS[k]: _first_float(row[i]) for k, i in enumerate(season_cols)},
            "pooled": _first_float(row[pooled_col]),
        })
    return out


def parse_decay(tables: list[dict[str, Any]]) -> list[dict[str, Any]]:
    t = _find_table(tables, "Model (kernel)", "Frozen RPS")
    if not t:
        return []
    out = []
    for row in t["rows"]:
        if len(row) < 6:
            continue
        m = re.match(r"(\w+)\s*\(`?([\w.]+)`?\)", _strip_md(row[0]).replace("**", ""))
        if not m:
            continue
        h = re.search(r"h\s*=\s*(\d+)", _strip_md(row[1]))
        out.append({
            "model": m.group(1),
            "kernel": m.group(2),
            "horizon": int(h.group(1)) if h else None,
            "season": _strip_md(row[2]),
            "frozen": _first_float(row[3]),
            "retrained": _first_float(row[4]),
            "bet365": _first_float(row[5]),
        })
    return out


def parse_pooled_table(tables: list[dict[str, Any]]) -> list[dict[str, Any]]:
    t = _find_table(tables, "Model Key", "Macro-F1")
    if not t:
        return []
    hdr = t["header"]
    idx = {name: hdr.index(name) for name in hdr}
    out = []
    for row in t["rows"]:
        if len(row) < len(hdr):
            continue
        acc = _strip_md(row[idx["Accuracy"]])
        out.append({
            "method": _strip_md(row[idx["Method"]]),
            "model_key": _strip_md(row[idx["Model Key"]]),
            "kernel": _strip_md(row[idx["Kernel"]]),
            "matches": _first_int(row[idx["Matches"]]),
            "log_loss": _first_float(row[idx["Log Loss"]]),
            "brier": _first_float(row[idx["Brier Score"]]),
            "rps": _first_float(row[idx["RPS (Primary)"]]),
            "accuracy": _first_float(acc),
            "accuracy_display": acc,
            "macro_f1": _first_float(row[idx["Macro-F1"]]),
        })
    return out


def parse_hypotheses(tables: list[dict[str, Any]]) -> list[dict[str, Any]]:
    t = _find_table(tables, "ID", "Programmatic Status")
    if not t:
        return []
    out = []
    for row in t["rows"]:
        if len(row) < 8:
            continue
        out.append({
            "id": _strip_md(row[0]),
            "claim": _strip_md(row[1]),
            "metric": _strip_md(row[2]),
            "direction": _strip_md(row[3]),
            "estimate": _strip_md(row[4]),
            "ci": _strip_md(row[5]),
            "status": _strip_md(row[6]),
            "seasons": _strip_md(row[7]),
        })
    return out


def parse_elo_config() -> dict[str, Any]:
    if not MODELS_YAML.exists():
        return {}
    text = MODELS_YAML.read_text(encoding="utf-8")
    m = re.search(r"^\s*elo:\s*$(.*?)(?=^\S|\Z)", text, re.M | re.S)
    block = m.group(1) if m else ""
    cfg: dict[str, Any] = {}
    for key in ("k_factor", "home_advantage", "season_regression", "initial_rating"):
        km = re.search(rf"{key}:\s*([0-9.]+)", block)
        if km:
            cfg[key] = float(km.group(1))
    return cfg


def load_upcoming() -> list[dict[str, Any]]:
    path = APP_DATA_DIR / "upcoming.csv"
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            def num(key: str, default: float | None = None) -> float | None:
                try:
                    return float(r[key])
                except (KeyError, TypeError, ValueError):
                    return default

            rows.append({
                "match_id": r.get("match_id", ""),
                "date": r.get("date", ""),
                "time": r.get("time", ""),
                "kickoff_uk": r.get("kickoff_uk", ""),
                "home_team": r.get("home_team", ""),
                "away_team": r.get("away_team", ""),
                "ensemble": [num("pH", 0.0), num("pD", 0.0), num("pA", 0.0)],
                "models": {
                    "dixon_coles": [num("dixon_coles_pH", 0.0), num("dixon_coles_pD", 0.0), num("dixon_coles_pA", 0.0)],
                    "elo": [num("elo_pH", 0.0), num("elo_pD", 0.0), num("elo_pA", 0.0)],
                    "logistic_regression": [num("logistic_regression_pH", 0.0), num("logistic_regression_pD", 0.0), num("logistic_regression_pA", 0.0)],
                    "random_forest": [num("random_forest_pH", 0.0), num("random_forest_pD", 0.0), num("random_forest_pA", 0.0)],
                    "lightgbm": [num("lightgbm_pH", 0.0), num("lightgbm_pD", 0.0), num("lightgbm_pA", 0.0)],
                },
                "max_prob": num("max_prob"),
                "disagreement": num("disagreement"),
                "most_likely": r.get("most_likely", ""),
                "confidence_label": r.get("confidence_label", ""),
                "b365": [num("b365_pH"), num("b365_pD"), num("b365_pA")]
                if r.get("b365_pH") not in (None, "", "nan") else None,
            })
    return rows


def build_site_data() -> dict[str, Any]:
    report_text = FINAL_REPORT.read_text(encoding="utf-8") if FINAL_REPORT.exists() else ""
    tables = _parse_tables(report_text)
    evidence = json.loads(EVIDENCE_JSON.read_text(encoding="utf-8")) if EVIDENCE_JSON.exists() else {}
    meta = json.loads((APP_DATA_DIR / "meta.json").read_text(encoding="utf-8")) if (APP_DATA_DIR / "meta.json").exists() else {}
    scores = json.loads((APP_DATA_DIR / "forward_scores.json").read_text(encoding="utf-8")) if (APP_DATA_DIR / "forward_scores.json").exists() else {}

    return {
        "source_report": "reports/final_report.md",
        "evidence": evidence,
        "final_table": parse_pooled_table(tables),
        "season_rps": parse_season_rps(tables),
        "decay": parse_decay(tables),
        "hypotheses": parse_hypotheses(tables),
        "feature_groups": FEATURE_GROUPS,
        "seasons": SEASONS,
        "splits": {
            "tune": {"label": "Pre-development tuning", "range": "2008/09 \u2013 2012/13", "seasons": 5, "matches": 1900},
            "dev": {"label": "Development (selection)", "range": "2013/14 \u2013 2017/18", "seasons": 5, "matches": 1900},
            "final": {"label": "Locked final test", "range": "2018/19 \u2013 2025/26", "seasons": 8, "matches": 3040},
        },
        "elo_config": parse_elo_config(),
        "live": {
            "meta": meta,
            "scores": scores,
            "upcoming": load_upcoming(),
        },
    }


def main() -> None:
    data = build_site_data()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    print(
        f"Wrote {OUT_PATH.relative_to(REPO_ROOT)}: "
        f"{len(data['season_rps'])} season series, {len(data['decay'])} decay rows, "
        f"{len(data['hypotheses'])} hypotheses, {len(data['live']['upcoming'])} live fixtures"
    )


if __name__ == "__main__":
    main()
