"""Read existing ML artifacts and export CSVs only; never import training/inference scripts."""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

DB_ROOT = Path(__file__).resolve().parents[1]
PROJECT = DB_ROOT.parent
EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)


def stamp(sec: int) -> datetime:
    return EPOCH + timedelta(seconds=int(sec))


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return clean(
        pd.read_csv(path, encoding="utf-8-sig", dtype=str)
        .where(lambda f: f.notna(), None)
        .to_dict("records")
    )


def number(x):
    try:
        val = float(x)
        return val if math.isfinite(val) else None
    except (ValueError, TypeError):
        return None


def boolean(value) -> bool:
    text = str(value).lower()
    if text in ("true", "1"):
        return True
    if text in ("false", "0"):
        return False
    raise ValueError("Expected explicit true/false or 1/0: " + str(value))


def integer(value, nullable: bool = False):
    n = number(value)
    if n is None and nullable:
        return None
    if n is None or not n.is_integer():
        raise ValueError("Expected integer export field")
    return int(n)


def normalize_dsn(dsn: str | None) -> str:
    """Convert SQLAlchemy psycopg URL (postgresql+psycopg://) to libpq/psycopg URI."""
    if not dsn:
        return ""
    if dsn.startswith("postgresql+psycopg://"):
        return "postgresql://" + dsn[len("postgresql+psycopg://") :]
    return dsn


def load_local_env() -> None:
    """Read root or db/.env credentials into process env without printing them."""
    # 1) Repository root .env (docker-compose.yml template: POSTGRES_*, DB_PORT)
    root_env = PROJECT / ".env"
    if root_env.exists():
        root_kv: dict[str, str] = {}
        for line in root_env.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip() or line.lstrip().startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            root_kv[key.strip()] = value.strip().strip("\"'")
        mapping = {
            "POSTGRES_DB": "PGDATABASE",
            "POSTGRES_USER": "PGUSER",
            "POSTGRES_PASSWORD": "PGPASSWORD",
            "DB_PORT": "PGPORT",
        }
        for src_k, dst_k in mapping.items():
            if src_k in root_kv and dst_k not in os.environ:
                os.environ[dst_k] = root_kv[src_k]
        if any(k in root_kv for k in mapping) and "PGHOST" not in os.environ:
            os.environ["PGHOST"] = "localhost"

    # 2) Optional db/.env override (PG* / DATABASE_URL)
    db_env = DB_ROOT / ".env"
    if db_env.exists():
        for line in db_env.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip() or line.lstrip().startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key in ("PGHOST", "PGPORT", "PGDATABASE", "PGUSER", "PGPASSWORD", "DATABASE_URL"):
                os.environ[key] = value.strip().strip("\"'")

    os.environ.setdefault("PGCONNECT_TIMEOUT", "5")


def _resolve_manifest(source: Path) -> Path:
    for cand in (source / "final_ensemble_manifest.json", source / "models/final_ensemble_manifest.json"):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"final_ensemble_manifest.json not found under: {source}")


def _resolve_mapping_csv(source: Path, models_dir: Path) -> Path:
    for cand in (source / "feature_subsystem_mapping_18.csv", models_dir / "feature_subsystem_mapping_18.csv"):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"feature_subsystem_mapping_18.csv not found under: {source}")


def _resolve_interim_manifest(manifest_path: Path | None) -> Path | None:
    if manifest_path is not None:
        return manifest_path if manifest_path.is_file() else None
    for cand in (PROJECT / "ml/data/interim/manifest.json", PROJECT / "data/interim/manifest.json"):
        if cand.is_file():
            return cand
    return None


def _rel_uri(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT.resolve()).as_posix()
    except ValueError:
        return path.name


def prepare(
    source: Path,
    version: str,
    prediction_file: Path | None = None,
    metrics_dir: Path | None = None,
    manifest_path: Path | None = None,
):
    manifest_file = _resolve_manifest(source)
    models_dir = manifest_file.parent
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert len(manifest["features"]) == len(set(manifest["features"])) == 18
    t = manifest["thresholds"]
    tables: dict[str, list[dict]] = {
        name: []
        for name in (
            "model_registry",
            "feature_subsystem_mapping",
            "evaluation_metrics",
            "predictions",
            "alarms",
            "alarm_state",
            "alarm_causes",
            "maintenance_feedback",
        )
    }
    tables["model_registry"].append(
        dict(
            model_version=version,
            model_name=manifest["model_name"],
            config_fingerprint=manifest["config_fingerprint"],
            features_json=manifest["features"],
            imbalance_method=manifest["imbalance_method"],
            es_weighted=manifest["es_weighted"],
            thr_p1=t["thr_p1_cal_0p8_fa_wk"],
            thr_p2=t["thr_p2_cal_1p5_fa_wk"],
            operating_point_preset="FA_1.5_balanced",
            debounce_steps=t["debounce_steps"],
            cooldown_hours=t["cooldown_hours"],
            p1_escalation_enabled=True,
            fold_weights_json=manifest["fold_weights"],
            fam_weights_p1_json=manifest["fam_weights_p1_6h"],
            fam_weights_p2_json=manifest["fam_weights_p2_24h"],
            locked_trees_json={k: v for k, v in manifest.items() if k.startswith("locked_trees")},
            split_spec_json={"folds": manifest["folds"], "cal": [0.55, 0.7], "test": [0.7, 1], "purge_h": 72},
            stage2_status="disabled",
            pressure_high_rules_json=["R2", "R4"],
            artifact_uri=_rel_uri(models_dir),
            is_active=True,
        )
    )

    mapping_csv = _resolve_mapping_csv(source, models_dir)
    mapping = {r["feature"]: r for r in records(mapping_csv)}
    for i, feature in enumerate(manifest["features"]):
        r = mapping[feature]
        tables["feature_subsystem_mapping"].append(
            dict(
                model_version=version,
                feature_name=feature,
                feature_order=i,
                feature_group=r["group"],
                subsystem=r["subsystem"],
                kr_name=r["kr_name"],
                physical_meaning=r["physical_meaning"],
                recommended_action=r["action"],
            )
        )

    op_dir = metrics_dir if metrics_dir is not None else (PROJECT / "outputs/operating_points")
    metric_files = list(source.glob("*.csv"))
    if op_dir.is_dir():
        metric_files += list(op_dir.glob("*.csv"))
    # Only evaluation files: feature summaries and event-level labels have different semantics.
    skip = {
        "feature_subsystem_mapping_18",
        "final_shap_feature_summary",
        "final_shap_subsystem_summary",
        "final_event_classification",
    }
    for path in sorted(metric_files):
        if path.stem in skip:
            continue
        for i, row in enumerate(records(path)):
            context = dict(
                model_version=version,
                eval_suite=path.stem,
                subset=row.get("subset") or "all_20_tools",
                track_or_rule=(
                    row.get("track_key") or row.get("rule") or row.get("track") or row.get("model") or "reference"
                ),
                operating_point=f"row:{i}",
                scenario_tag=row.get("scenario"),
                extra_json={"source": _rel_uri(path), "row": row},
                evaluated_at=datetime.fromtimestamp(path.stat().st_mtime, timezone.utc),
            )
            if row.get("metric") and number(row.get("point")) is not None:
                tables["evaluation_metrics"].append(
                    dict(
                        context,
                        metric_name=row["metric"],
                        metric_value=number(row["point"]),
                        ci_lo=number(row.get("tc_ci_lo")),
                        ci_hi=number(row.get("tc_ci_hi")),
                        ci_method="tool_cluster_b2000",
                    )
                )
            else:
                for key, val in row.items():
                    if number(val) is not None:
                        tables["evaluation_metrics"].append(dict(context, metric_name=key, metric_value=number(val)))

    missing: list[str] = []
    events_path = source / "final_event_classification.csv"
    alarm_map: dict[tuple[str, int, str], dict] = {}
    selected: list[dict] = []
    if events_path.is_file():
        events = records(events_path)
        selected = [r for r in events if r["subset"] == "all_20_tools" and r["track"].startswith("P1 OR P2")]
        for r in selected:
            if int(r["covering_dispatch_id"]) < 0:
                continue  # A missed fault is not an alarm.
            sec_est = float(r["event_time"]) - float(r["dispatch_fire_lead_hours"]) * 3600
            sec = int(round(sec_est / 600) * 600)
            if abs(sec_est - sec) > 18.01:
                raise ValueError("Cannot uniquely recover 600s-grid fire time from rounded lead: " + str(r))
            key = (r["tool"], sec, r["covering_kind"])
            rec = alarm_map.setdefault(
                key,
                dict(
                    tool_id=r["tool"],
                    model_version=version,
                    fired_ts=stamp(sec),
                    fired_sec=sec,
                    active_until=stamp(sec) + timedelta(hours=t["cooldown_hours"]),
                    alarm_domain="cooling_loss",
                    alarm_tier=r["covering_kind"],
                    is_escalation=r["covering_kind"] == "P1_escalation",
                    ops_status="expired",
                    source_dispatch_id=int(r["covering_dispatch_id"]),
                    source_json={
                        "partial_backfill": True,
                        "time_recovery": "unique_600s_grid_from_rounded_lead",
                        "matched_events": [],
                    },
                ),
            )
            rec["source_json"]["matched_events"].append(r)
        tables["alarms"] = list(alarm_map.values())

    cards_path = source / "sample_alert_cards.json"
    if cards_path.is_file() and selected:
        cards = json.loads(cards_path.read_text(encoding="utf-8"))
        for card in cards:
            hits = set()
            for r in selected:
                if (
                    r["tool"] == card["tool"]
                    and r["covering_kind"] == card["covering_kind"]
                    and number(r["dispatch_fire_lead_hours"]) is not None
                    and abs(float(r["dispatch_fire_lead_hours"]) - card["dispatch_fire_lead_hours"]) < 0.006
                    and abs(float(r["lead_hours_effective"]) - card["lead_hours_effective"]) < 0.006
                ):
                    sec = int(round((float(r["event_time"]) - float(r["dispatch_fire_lead_hours"]) * 3600) / 600) * 600)
                    hits.add((r["tool"], sec, r["covering_kind"]))
            if len(hits) != 1:
                missing.append("Ambiguous/unmatched SHAP card: " + card["tool"])
                continue
            key = hits.pop()
            ar = alarm_map[key]
            sh = card["shap_summary"]
            ar.update(
                alarm_prob=card["alarm_prob_pct"] / 100,
                threshold_used=card["alarm_thr_pct"] / 100,
                shap_model_track="P1_6h" if ar["alarm_tier"].startswith("P1") else "P2_24h",
                base_logit=sh["base_logit"],
                history_abs_share_pct=sh["history_abs_share_pct"],
                sensor_abs_share_pct=sh["sensor_abs_share_pct"],
            )
            candidates = {}
            for f in card["history_causes"]["top_features"]:
                candidates[f["feature"]] = (f["shap_logit"], f.get("value"))
            for f in card["sensor_causes"] + card.get("sensor_protective_causes", []):
                if f.get("top_feature"):
                    candidates[f["top_feature"]] = (f["top_feature_shap_logit"], f.get("top_value"))
            ranks = Counter()
            for feat, (value, raw) in sorted(candidates.items(), key=lambda x: -abs(x[1][0])):
                ref = mapping[feat]
                group = ref["group"]
                ranks[group] += 1
                tables["alarm_causes"].append(
                    dict(
                        _alarm_key=key,
                        model_version=version,
                        feature_name=feat,
                        rank_in_group=ranks[group],
                        feature_group=group,
                        subsystem=ref["subsystem"],
                        feature_kr=ref["kr_name"],
                        feature_value=raw,
                        shap_logit=value,
                        direction="risk" if value > 0 else "protective" if value < 0 else "neutral",
                        abs_share_pct=abs(value) / sh["total_abs_shap_logit"] * 100,
                        group_abs_share_pct=(
                            abs(value) / sh[group + "_abs_shap_logit"] * 100 if sh[group + "_abs_shap_logit"] else 0
                        ),
                        recommended_action=ref["action"],
                        shap_method=sh["shap_method"],
                    )
                )

    prediction_file = prediction_file or (source / "predictions.csv")
    if prediction_file.exists():
        frame = pd.read_csv(prediction_file, encoding="utf-8-sig")
        required = {"tool_id", "checkpoint_sec", "is_fresh", "p1_prob", "p2_prob"}
        if not required.issubset(frame.columns):
            raise ValueError("Prediction export must contain: " + ",".join(sorted(required)))
        interim_manifest = _resolve_interim_manifest(manifest_path)
        bounds = json.loads(interim_manifest.read_text(encoding="utf-8")) if interim_manifest is not None else None
        for r in clean(frame.where(frame.notna(), None).to_dict("records")):
            sec_float = float(r["checkpoint_sec"])
            if not math.isfinite(sec_float) or not sec_float.is_integer() or sec_float < 0:
                raise ValueError("checkpoint_sec must be nonnegative integer seconds")
            sec = int(sec_float)
            if bounds is not None and r["tool_id"] in bounds:
                tool = bounds[r["tool_id"]]
                if not tool["time_min"] + 0.7 * (tool["time_max"] - tool["time_min"]) <= sec <= tool["time_max"]:
                    raise ValueError("Prediction row outside test 70~100%: " + str(r["tool_id"]))
            fresh = boolean(r["is_fresh"])
            p1, p2 = number(r["p1_prob"]), number(r["p2_prob"])
            if any(p is not None and not 0 <= p <= 1 for p in (p1, p2)) or (fresh and (p1 is None or p2 is None)):
                raise ValueError("Invalid/missing fresh prediction probability")
            tables["predictions"].append(
                dict(
                    tool_id=r["tool_id"],
                    checkpoint_ts=stamp(sec),
                    checkpoint_sec=sec,
                    model_version=version,
                    is_fresh=fresh,
                    p1_prob=p1,
                    p2_prob=p2,
                    p1_logit=number(r.get("p1_logit")),
                    p2_logit=number(r.get("p2_logit")),
                    r2_triggered=boolean(r.get("r2_triggered", False)),
                    r4_triggered=boolean(r.get("r4_triggered", False)),
                    window_age_minutes=number(r.get("window_age_minutes")),
                )
            )
    else:
        missing.append(
            "predictions.csv missing: run ml/scripts/export_for_db.py and pass --export-dir outputs/db_export."
        )

    missing += [
        "alarms partial: representative covering dispatches only; pass --export-dir for complete alarm backfill.",
        "alarm_state empty: pass --export-dir with alarm_state_final.csv.",
        "alarm_causes partial: pass --export-dir with alarm_causes.csv for full 18-feature SHAP.",
        "maintenance_feedback empty: no real maintenance records supplied.",
    ]
    return tables, missing


def prepare_exports(
    source: Path,
    version: str,
    export_dir: Path,
    metrics_dir: Path | None = None,
    manifest_path: Path | None = None,
):
    """Read the complete four-file export generated by ml/scripts/export_for_db.py."""
    paths = {
        name: export_dir / filename
        for name, filename in {
            "predictions": "predictions.csv",
            "alarms": "alarms.csv",
            "alarm_causes": "alarm_causes.csv",
            "alarm_state": "alarm_state_final.csv",
        }.items()
    }
    for path in paths.values():
        if not path.is_file():
            raise ValueError("Missing export file: " + path.name)

    tables, _ = prepare(source, version, paths["predictions"], metrics_dir=metrics_dir, manifest_path=manifest_path)
    alarm_rows, cause_rows, state_rows = (records(paths[name]) for name in ("alarms", "alarm_causes", "alarm_state"))
    for row in alarm_rows + cause_rows + state_rows:
        if row.get("model_version") != version:
            raise ValueError("Export model_version differs from requested model_version")

    tables["alarms"] = []
    source_ids: set[int] = set()
    natural_keys: set[tuple[str, int, str]] = set()
    for r in alarm_rows:
        src_id = integer(r["alarm_id"])
        key = (r["tool_id"], integer(r["fired_sec"]), r["tier"])
        if src_id in source_ids or key in natural_keys:
            raise ValueError("Duplicate alarm source ID or natural key")
        source_ids.add(src_id)
        natural_keys.add(key)
        rec = dict(
            tool_id=r["tool_id"],
            model_version=version,
            fired_ts=stamp(key[1]),
            fired_sec=key[1],
            active_until=stamp(integer(r["active_until_sec"])),
            alarm_domain=r["alarm_domain"],
            alarm_tier=r["tier"],
            is_escalation=boolean(r["is_escalation"]),
            alarm_prob=number(r["alarm_prob"]),
            threshold_used=number(r["threshold_used"]),
            shap_model_track=r["shap_model_track"],
            base_logit=number(r["base_logit"]),
            history_abs_share_pct=number(r["history_abs_share_pct"]),
            sensor_abs_share_pct=number(r["sensor_abs_share_pct"]),
            eval_match_status=r["eval_match_status"],
            dispatch_fire_lead_hours=number(r["dispatch_fire_lead_hours"]),
            lead_hours_effective=number(r["lead_hours_effective"]),
            ops_status="expired",
            source_dispatch_id=integer(r["source_dispatch_id"], nullable=True),
            source_json={
                "complete_export": True,
                "source_alarm_id": src_id,
                "is_normal_48h_fa": boolean(r["is_normal_48h_fa"]),
            },
            _source_alarm_id=src_id,
            _source_parent_alarm_id=integer(r["parent_alarm_id"], nullable=True),
        )
        tables["alarms"].append(rec)

    mapping = {r["feature_name"] for r in tables["feature_subsystem_mapping"]}
    tables["alarm_causes"] = []
    seen_causes: set[tuple[int, str]] = set()
    for r in cause_rows:
        sid = integer(r["alarm_id"])
        key = (sid, r["feature"])
        if sid not in source_ids or r["feature"] not in mapping or key in seen_causes:
            raise ValueError("Invalid or duplicate exported alarm cause reference")
        seen_causes.add(key)
        rec = {
            k: r[k] for k in ("feature_group", "subsystem", "feature_kr", "direction", "recommended_action", "shap_method")
        }
        rec.update(
            model_version=version,
            feature_name=r["feature"],
            rank_in_group=integer(r["rank_in_group"]),
            _source_alarm_id=sid,
        )
        for k in ("feature_value", "shap_logit", "abs_share_pct", "group_abs_share_pct"):
            rec[k] = number(r[k])
        tables["alarm_causes"].append(rec)

    for r in tables["alarms"]:
        parent = r["_source_parent_alarm_id"]
        if parent is not None and (parent not in source_ids or parent == r["_source_alarm_id"]):
            raise ValueError("Invalid parent alarm reference")

    tables["alarm_state"] = []
    state_keys: set[str] = set()
    for r in state_rows:
        if r["tool_id"] in state_keys:
            raise ValueError("Duplicate exported tool state")
        state_keys.add(r["tool_id"])
        last_sec = integer(r["last_checkpoint_sec"], nullable=True)
        active_id = integer(r["active_alarm_id"], nullable=True)
        if active_id is not None and active_id not in source_ids:
            raise ValueError("Unknown active alarm source ID")
        rec = dict(
            tool_id=r["tool_id"],
            model_version=version,
            last_checkpoint_sec=last_sec,
            last_checkpoint_ts=stamp(last_sec) if last_sec is not None else None,
            p1_consec_count=integer(r["p1_consec_count"]),
            p2_consec_count=integer(r["p2_consec_count"]),
            _source_active_alarm_id=active_id,
        )
        for name in ("p1_active_until", "p2_active_until", "r2_active_until", "r4_active_until"):
            sec = integer(r[name + "_sec"], nullable=True)
            rec[name] = stamp(sec) if sec is not None else None
        tables["alarm_state"].append(rec)

    prediction_keys = {(r["tool_id"], r["checkpoint_sec"]) for r in tables["predictions"]}
    if len(prediction_keys) != len(tables["predictions"]):
        raise ValueError("Duplicate prediction natural key")
    return tables, ["maintenance_feedback empty: no real maintenance records supplied."]


def load(tables: dict[str, list[dict]], dsn: str | None = None) -> None:
    import psycopg
    from psycopg import sql
    from psycopg.types.json import Jsonb

    keys = {
        "model_registry": ["model_version"],
        "feature_subsystem_mapping": ["model_version", "feature_name"],
        "evaluation_metrics": [
            "model_version",
            "eval_suite",
            "subset",
            "track_or_rule",
            "operating_point",
            "metric_name",
        ],
        "predictions": ["tool_id", "checkpoint_ts", "model_version"],
        "alarms": ["tool_id", "fired_ts", "alarm_tier", "model_version"],
        "alarm_causes": ["alarm_id", "feature_name"],
        "alarm_state": ["tool_id", "model_version"],
        "maintenance_feedback": ["feedback_id"],
    }
    ids: dict[tuple[str, int, str], int] = {}
    source_ids: dict[int, int] = {}
    with psycopg.connect(normalize_dsn(dsn)) as conn:
        with conn.cursor() as cur:
            reg = tables["model_registry"][0]
            cur.execute("SELECT config_fingerprint FROM model_registry WHERE model_version=%s", (reg["model_version"],))
            old = cur.fetchone()
            if old and old[0] != reg["config_fingerprint"]:
                raise ValueError("Use a new model_version for a different fingerprint")

            def payload(original: dict) -> dict:
                r = {k: v for k, v in original.items() if not k.startswith("_")}
                if "_alarm_key" in original:
                    r["alarm_id"] = ids[original["_alarm_key"]]
                if "_source_alarm_id" in original and "alarm_tier" not in original:
                    r["alarm_id"] = source_ids[original["_source_alarm_id"]]
                if "_source_active_alarm_id" in original:
                    sid = original["_source_active_alarm_id"]
                    r["active_alarm_id"] = source_ids[sid] if sid is not None else None
                if "alarm_tier" in original:
                    r["parent_alarm_id"] = None  # Resolve globally generated IDs after all alarms exist.
                return r

            def statement(table: str, columns: list[str]):
                updates = [c for c in columns if c not in keys[table]]
                return sql.SQL("INSERT INTO {} ({}) VALUES ({}) ON CONFLICT ({}) DO UPDATE SET {}").format(
                    sql.Identifier(table),
                    sql.SQL(",").join(map(sql.Identifier, columns)),
                    sql.SQL(",").join(sql.Placeholder() for _ in columns),
                    sql.SQL(",").join(map(sql.Identifier, keys[table])),
                    sql.SQL(",").join(
                        sql.SQL("{}=EXCLUDED.{}").format(sql.Identifier(c), sql.Identifier(c)) for c in updates
                    ),
                )

            def values(r: dict, columns: list[str]) -> list:
                return [Jsonb(clean(r[c])) if isinstance(r[c], (dict, list)) else r[c] for c in columns]

            for table, rows in tables.items():
                if not rows:
                    continue
                columns = list(payload(rows[0]))
                stmt = statement(table, columns)
                if table == "alarms":
                    stmt += sql.SQL(" RETURNING alarm_id")
                    for original in rows:
                        r = payload(original)
                        cur.execute(stmt, values(r, columns))
                        alarm_id = cur.fetchone()[0]
                        ids[(r["tool_id"], r["fired_sec"], r["alarm_tier"])] = alarm_id
                        if "_source_alarm_id" in original:
                            source_ids[original["_source_alarm_id"]] = alarm_id
                    parent_updates = [
                        (source_ids[r["_source_parent_alarm_id"]], source_ids[r["_source_alarm_id"]])
                        for r in rows
                        if r.get("_source_parent_alarm_id") is not None
                    ]
                    if parent_updates:
                        cur.executemany("UPDATE alarms SET parent_alarm_id=%s WHERE alarm_id=%s", parent_updates)
                else:
                    cur.executemany(stmt, (values(payload(r), columns) for r in rows))
                print(f"Upserted {table}: {len(rows):,}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=PROJECT / "outputs/models",
        help="Model bundle directory containing final_ensemble_manifest.json and feature_subsystem_mapping_18.csv",
    )
    parser.add_argument("--metrics-dir", type=Path, default=None, help="Optional directory containing evaluation CSVs")
    parser.add_argument("--manifest-path", type=Path, default=None, help="Optional interim manifest.json for 70-100%% bounds")
    parser.add_argument("--model-version", default="d0_unweighted_v1.0")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument(
        "--export-dir",
        type=Path,
        help="Complete predictions/alarms/alarm_causes/alarm_state_final CSV directory",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=PROJECT / "outputs/db_load_report.json",
        help="Output path for dry-run/commit summary JSON (default: gitignored outputs/)",
    )
    parser.add_argument("--load", action="store_true", help="Commit idempotent upserts (default is dry-run)")
    args = parser.parse_args()

    tables, missing = (
        prepare_exports(
            args.source.resolve(),
            args.model_version,
            args.export_dir.resolve(),
            metrics_dir=args.metrics_dir.resolve() if args.metrics_dir else None,
            manifest_path=args.manifest_path.resolve() if args.manifest_path else None,
        )
        if args.export_dir
        else prepare(
            args.source.resolve(),
            args.model_version,
            args.predictions,
            metrics_dir=args.metrics_dir.resolve() if args.metrics_dir else None,
            manifest_path=args.manifest_path.resolve() if args.manifest_path else None,
        )
    )
    if args.load:
        load_local_env()
        load(tables, os.environ.get("DATABASE_URL"))

    report = {
        "mode": "committed" if args.load else "dry_run_no_database",
        "epoch_utc": EPOCH.isoformat(),
        "counts": {k: len(v) for k, v in tables.items()},
        "count_semantics": "unique planned/upserted records; actual database counts are checked separately",
        "missing": missing,
    }
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
