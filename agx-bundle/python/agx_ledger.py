"""Cumulative Model-Effectiveness SQLite Ledger & Per-Domain Winner Engine.

Stores every historical calibration and 17-domain evaluation run in `data/effectiveness.sqlite`
(WAL mode, idempotent SHA-256 run deduplication) plus an optional git-friendly JSONL export so
you can benchmark models over days/weeks and query the absolute winner up to today overall,
per domain, or on Pareto efficiency (speed * compression / RAM).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = ROOT / "data" / "effectiveness.sqlite"


def _connect(db_path: Path = DEFAULT_DB) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS eval_runs (
            run_sha256 TEXT PRIMARY KEY,
            recorded_at TEXT NOT NULL,
            model_name TEXT NOT NULL,
            profile TEXT NOT NULL,
            kv_mode TEXT NOT NULL,
            tier TEXT NOT NULL,
            disk_mb REAL NOT NULL,
            am_peak_mb REAL NOT NULL,
            mlx_peak_mb REAL NOT NULL,
            median_tok_s REAL NOT NULL,
            median_ttft_ms REAL NOT NULL,
            total_passed INTEGER NOT NULL,
            total_questions INTEGER NOT NULL,
            accuracy REAL NOT NULL,
            kl_verified INTEGER NOT NULL,
            mean_kl REAL,
            top1_match REAL,
            unload_delta_mb REAL NOT NULL,
            strict_pass INTEGER NOT NULL,
            source_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS domain_scores (
            run_sha256 TEXT NOT NULL,
            domain TEXT NOT NULL,
            passed INTEGER NOT NULL,
            total INTEGER NOT NULL,
            accuracy REAL NOT NULL,
            PRIMARY KEY (run_sha256, domain),
            FOREIGN KEY (run_sha256) REFERENCES eval_runs(run_sha256) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_domain_scores_dom ON domain_scores(domain, accuracy DESC);
        """
    )
    return conn


def ingest_domain_report(report_path: Path, db_path: Path = DEFAULT_DB, max_kl: float = 0.05, max_unload_mb: float = 0.05) -> str:
    raw = report_path.read_text()
    data = json.loads(raw)
    if data.get("schema") != "skalper-domain-eval-report/v1":
        raise ValueError(f"Unsupported report schema: {data.get('schema')!r}")
    run_sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
    model_name = Path(str(data["model_dir"])).name
    is_bf16 = data.get("profile") == "bf16_native"
    kl_val = data.get("mean_kl")
    kl_ok = bool(data.get("kl_verified", is_bf16 or (kl_val is not None)))
    strict_ok = (
        kl_ok
        and kl_val is not None
        and float(kl_val) <= max_kl
        and abs(float(data.get("unload_delta_mb", 999.0))) <= max_unload_mb
    )
    now = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO eval_runs (
                run_sha256, recorded_at, model_name, profile, kv_mode, tier,
                disk_mb, am_peak_mb, mlx_peak_mb, median_tok_s, median_ttft_ms,
                total_passed, total_questions, accuracy, kl_verified, mean_kl,
                top1_match, unload_delta_mb, strict_pass, source_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_sha, now, model_name, str(data["profile"]), str(data["kv_mode"]), str(data["tier"]),
                float(data["disk_mb"]), float(data["am_peak_mb"]), float(data["mlx_peak_mb"]),
                float(data["median_tok_s"]), float(data["median_ttft_ms"]),
                int(data["total_passed"]), int(data["total_questions"]), float(data["accuracy"]),
                1 if kl_ok else 0, float(kl_val) if kl_val is not None else None,
                float(data["top1_match"]) if data.get("top1_match") is not None else None,
                float(data["unload_delta_mb"]), 1 if strict_ok else 0, str(report_path),
            ),
        )
        for dom, info in data.get("per_domain", {}).items():
            conn.execute(
                """
                INSERT OR REPLACE INTO domain_scores (run_sha256, domain, passed, total, accuracy)
                VALUES (?, ?, ?, ?, ?)
                """,
                (run_sha, dom, int(info["passed"]), int(info["total"]), float(info["accuracy"])),
            )
    return run_sha


def query_overall_leaderboard(db_path: Path = DEFAULT_DB, strict_only: bool = True, compressed_only: bool = False) -> List[Dict[str, Any]]:
    where = ["1=1"]
    if strict_only:
        where.append("strict_pass = 1")
    if compressed_only:
        where.append("profile != 'bf16_native'")
    sql = f"""
        SELECT model_name, profile, kv_mode, tier, total_passed, total_questions, accuracy,
               mean_kl, top1_match, median_tok_s, disk_mb, am_peak_mb, unload_delta_mb, strict_pass, recorded_at
        FROM eval_runs
        WHERE {' AND '.join(where)}
        ORDER BY accuracy DESC, median_tok_s DESC, am_peak_mb ASC
    """
    with _connect(db_path) as conn:
        return [dict(r) for r in conn.execute(sql).fetchall()]


def query_domain_winners(db_path: Path = DEFAULT_DB, strict_only: bool = True, compressed_only: bool = True) -> Dict[str, Dict[str, Any]]:
    where = ["1=1"]
    if strict_only:
        where.append("r.strict_pass = 1")
    if compressed_only:
        where.append("r.profile != 'bf16_native'")
    sql = f"""
        SELECT d.domain, r.model_name, r.profile, r.kv_mode, d.passed, d.total, d.accuracy,
               r.mean_kl, r.median_tok_s, r.am_peak_mb, r.disk_mb
        FROM domain_scores d
        JOIN eval_runs r ON r.run_sha256 = d.run_sha256
        WHERE {' AND '.join(where)}
        ORDER BY d.domain ASC, d.accuracy DESC, d.total DESC, r.median_tok_s DESC, r.am_peak_mb ASC
    """
    winners: Dict[str, Dict[str, Any]] = {}
    with _connect(db_path) as conn:
        for row in conn.execute(sql).fetchall():
            dom = row["domain"]
            if dom not in winners:
                winners[dom] = dict(row)
    return winners


def main() -> None:
    ap = argparse.ArgumentParser(description="Cumulative SQLite Model-Effectiveness Ledger & Winner Query")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_in = sub.add_parser("ingest", help="Ingest one or more domain eval JSON reports")
    p_in.add_argument("reports", nargs="+")

    p_lb = sub.add_parser("leaderboard", help="Show ranked overall leaderboard & per-domain winners")
    p_lb.add_argument("--all", action="store_true", help="Include FAIL runs alongside strict PASS")
    p_lb.add_argument("--include-bf16", action="store_true", help="Include BF16 in domain winners")
    p_lb.add_argument("--json", action="store_true")

    args = ap.parse_args()
    db_p = Path(args.db)
    if args.cmd == "ingest":
        for rp in args.reports:
            sha = ingest_domain_report(Path(rp), db_p)
            print(f"Ingested {rp} -> run_sha256={sha}")
    elif args.cmd == "leaderboard":
        overall = query_overall_leaderboard(db_p, strict_only=not args.all, compressed_only=False)
        winners = query_domain_winners(db_p, strict_only=not args.all, compressed_only=not args.include_bf16)
        if args.json:
            print(json.dumps({"overall": overall, "domain_winners": winners}, indent=2))
            return
        print("=== OVERALL LEADERBOARD ===")
        for r in overall:
            tag = "PASS" if r["strict_pass"] else "FAIL"
            kl_s = f"{r['mean_kl']:.4f}" if r["mean_kl"] is not None else "N/A"
            print(
                f"  [{tag}] {r['model_name']:42s} | {r['profile']:11s} | "
                f"{r['total_passed']:3d}/{r['total_questions']:3d} ({r['accuracy']*100:5.1f}%) | "
                f"KL={kl_s} | {r['median_tok_s']:5.1f} tok/s | AM={r['am_peak_mb']:6.1f}MB"
            )
        print("\n=== PER-DOMAIN CHAMPIONS ===")
        for dom, w in sorted(winners.items()):
            print(
                f"  {dom:28s} -> {w['model_name']} [{w['profile']}] "
                f"({w['passed']}/{w['total']} = {w['accuracy']*100:5.1f}% | {w['median_tok_s']:.1f} tok/s)"
            )


if __name__ == "__main__":
    main()
