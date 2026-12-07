"""Validate SQL/Python syntax, local export artifacts, and optionally verify committed PostgreSQL rows."""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path

from backfill import DB_ROOT, PROJECT, load_local_env, normalize_dsn, prepare, prepare_exports, stamp


def _validate_sql_files() -> list[str]:
    sql_files = sorted((DB_ROOT / "sql").glob("*.sql"))
    assert sql_files, "No SQL files found under db/sql/"
    try:
        from pglast import parse_sql
    except ImportError:
        return [f"{p.name} (pglast not installed; syntax parse skipped)" for p in sql_files]

    checked: list[str] = []
    for path in sql_files:
        parse_sql(path.read_text(encoding="utf-8"))
        checked.append(path.name)
    return checked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=PROJECT / "outputs/models")
    parser.add_argument("--export-dir", type=Path, default=PROJECT / "outputs/db_export")
    parser.add_argument("--metrics-dir", type=Path, default=None)
    parser.add_argument("--manifest-path", type=Path, default=None)
    parser.add_argument("--model-version", default="d0_unweighted_v1.0")
    parser.add_argument("--syntax-only", action="store_true", help="Check Python/SQL syntax only without local artifacts")
    parser.add_argument("--database", action="store_true", help="Also verify live database counts and relationships")
    args = parser.parse_args()

    for path in sorted((DB_ROOT / "load").glob("*.py")):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    sql_checked = _validate_sql_files()

    if args.syntax_only:
        print(json.dumps({"validation": "PASS: Python/SQL syntax", "sql_files": sql_checked}, ensure_ascii=False, indent=2))
        return

    complete = all(
        (args.export_dir / f).is_file()
        for f in ("predictions.csv", "alarms.csv", "alarm_causes.csv", "alarm_state_final.csv")
    )
    tables, _ = (
        prepare_exports(
            args.source.resolve(),
            args.model_version,
            args.export_dir.resolve(),
            metrics_dir=args.metrics_dir.resolve() if args.metrics_dir else None,
            manifest_path=args.manifest_path.resolve() if args.manifest_path else None,
        )
        if complete
        else prepare(
            args.source.resolve(),
            args.model_version,
            metrics_dir=args.metrics_dir.resolve() if args.metrics_dir else None,
            manifest_path=args.manifest_path.resolve() if args.manifest_path else None,
        )
    )

    assert len(tables["feature_subsystem_mapping"]) == 18
    assert tables["model_registry"][0]["stage2_status"] == "disabled"
    keys = {(r["tool_id"], r["fired_sec"], r["alarm_tier"]) for r in tables["alarms"]}
    assert len(keys) == len(tables["alarms"])
    source_ids = {r["_source_alarm_id"] for r in tables["alarms"] if "_source_alarm_id" in r}
    for row in tables["alarm_causes"]:
        if "_alarm_key" in row:
            assert row["_alarm_key"] in keys
        else:
            assert row["_source_alarm_id"] in source_ids
        assert row["feature_name"] in tables["model_registry"][0]["features_json"]
        assert 0 <= row["abs_share_pct"] <= 100
        assert 0 <= row["group_abs_share_pct"] <= 100
        assert row["direction"] == (
            "risk" if row["shap_logit"] > 0 else "protective" if row["shap_logit"] < 0 else "neutral"
        )
    for row in tables["alarms"]:
        assert row["fired_ts"] == stamp(row["fired_sec"])
        assert row["active_until"] > row["fired_ts"]
        assert row["is_escalation"] == (row["alarm_tier"] == "P1_escalation")
    assert all(0 <= r["p2_prob"] <= 1 for r in tables["predictions"] if r["p2_prob"] is not None)

    planned = {k: len(v) for k, v in tables.items()}
    result: dict[str, object] = {
        "validation": "PASS: Python/SQL syntax + artifact integrity",
        "sql_files": sql_checked,
        "database_execution": "NOT RUN",
        "planned_counts": planned,
    }

    if args.database:
        import psycopg
        from psycopg import sql

        load_local_env()
        with psycopg.connect(normalize_dsn(os.environ.get("DATABASE_URL"))) as conn:
            with conn.cursor() as cur:
                cur.execute("SHOW server_version")
                result["server_version"] = cur.fetchone()[0]
                cur.execute("SELECT extversion FROM pg_extension WHERE extname='timescaledb'")
                result["timescaledb"] = cur.fetchone()
                actual = {}
                for table in tables:
                    if table == "maintenance_feedback":
                        cur.execute(sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(table)))
                    else:
                        cur.execute(
                            sql.SQL("SELECT count(*) FROM {} WHERE model_version=%s").format(sql.Identifier(table)),
                            (args.model_version,),
                        )
                    actual[table] = cur.fetchone()[0]
                    if table != "maintenance_feedback":
                        assert actual[table] == planned[table], f"{table}: expected {planned[table]}, actual {actual[table]}"

                checks = {
                    "parent_alarm_same_tool_and_model": (
                        "SELECT count(*) FROM alarms a JOIN alarms p ON p.alarm_id=a.parent_alarm_id "
                        "WHERE a.model_version=%s AND (a.tool_id<>p.tool_id OR a.model_version<>p.model_version "
                        "OR p.fired_ts>a.fired_ts)"
                    ),
                    "active_alarm_same_tool_and_model": (
                        "SELECT count(*) FROM alarm_state s JOIN alarms a ON a.alarm_id=s.active_alarm_id "
                        "WHERE s.model_version=%s AND (s.tool_id<>a.tool_id OR s.model_version<>a.model_version)"
                    ),
                    "cause_mapping_consistency": (
                        "SELECT count(*) FROM alarm_causes c JOIN feature_subsystem_mapping f "
                        "USING(model_version,feature_name) WHERE c.model_version=%s "
                        "AND (c.feature_group<>f.feature_group OR c.subsystem<>f.subsystem)"
                    ),
                    "state_matches_latest_prediction": (
                        "SELECT count(*) FROM alarm_state s WHERE s.model_version=%s "
                        "AND s.last_checkpoint_sec IS DISTINCT FROM "
                        "(SELECT max(p.checkpoint_sec) FROM predictions p "
                        "WHERE p.tool_id=s.tool_id AND p.model_version=s.model_version)"
                    ),
                }
                for name, query in checks.items():
                    cur.execute(query, (args.model_version,))
                    assert cur.fetchone()[0] == 0, name
                result.update(
                    database_execution="PASS: committed counts and relationships",
                    actual_counts=actual,
                )

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
