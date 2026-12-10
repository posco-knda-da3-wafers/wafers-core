"""센서 분포 변화(PSI)와 주간 오경보(FA/wk), 입력 품질을 감시한다.

PSI는 기준 데이터와 분포가 달라졌다는 뜻이며, 정확도 저하의 직접 증명은 아니다.
알림·재학습 권고만 만들고 모델을 자동으로 바꾸지는 않는다.
"""
import numpy as np

from .logging_config import get_logger

LOGGER = get_logger(__name__)


def make_reference(frame, columns, bins=10):
    """기준 구간의 분위수로 센서 구간을 고정한다. 빈 구간에도 0.5를 더해 계산을 안정화한다."""
    ref = {}
    for c in columns:
        a = frame[c].to_numpy(dtype=float)
        a = a[np.isfinite(a)]
        if len(a) < 20:
            continue
        inner = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)[1:-1]))
        edges = np.r_[-np.inf, inner, np.inf]
        counts = np.histogram(a, edges)[0].astype(float) + .5
        ref[c] = {"inner_edges": inner.tolist(), "fractions": (counts / counts.sum()).tolist(), "rows": len(a)}
    return ref


def monitor_drift(frame, reference, metrics, valid_ratio, fa_cap=1.5, feedback=None, weekly_fa_history=None, operational_events=()):
    """관측 구간을 기준 분포와 비교하고 정상·주의·재학습 검토 상태를 반환한다."""
    psi = {}
    for c, spec in reference.items():
        if c not in frame:
            continue
        a = frame[c].to_numpy(dtype=float)
        a = a[np.isfinite(a)]
        if not len(a):
            continue
        counts = np.histogram(a, np.r_[-np.inf, spec["inner_edges"], np.inf])[0] + .5
        q = counts / counts.sum()
        p = np.array(spec["fractions"])
        psi[c] = float(np.sum((q - p) * np.log(q / p)))
    reasons, warnings = [], []
    if metrics.get("fa_per_tool_week", 0) > fa_cap:
        warnings.append("fa_budget_exceeded_requires_weekly_persistence_check")
    if valid_ratio < .90:
        warnings.append("input_quality_below_limit_hold_for_remediation")
    history = list(weekly_fa_history or [])
    # 한 주의 초과와 3주 연속 초과를 구분한다. 정비·부품·레시피 변경도 검토 사유로 남긴다.
    if len(history) >= 3 and all(np.isfinite(x) and x > fa_cap for x in history[-3:]):
        reasons.append("three_consecutive_closed_weeks_above_fa_cap")
    peak = max(psi.values(), default=0)
    if peak > .25:
        reasons.append("sensor_distribution_shift")
    triggers = {"major_maintenance", "component_replacement", "new_recipe", "new_equipment"}
    reasons += [f"process_trigger:{event}" for event in operational_events if event in triggers]
    status = "retrain_recommended" if reasons else "warning" if peak >= .10 or warnings else "ok"
    LOGGER.debug("센서 PSI 상위: %s", dict(sorted(psi.items(), key=lambda x: -x[1])[:5]))
    if status == "ok":
        LOGGER.info("운영 감시 정상: PSI 최대 %.3f, 주간 오경보 %s/주 (예산 %s/주)", peak, metrics.get("fa_per_tool_week"), fa_cap)
    else:
        LOGGER.warning("운영 감시 %s: 사유=%s 경고=%s (PSI 최대 %.3f, 주간 오경보 %s/주, 유효 비율 %.3f)",
                       status, reasons or "-", warnings or "-", peak, metrics.get("fa_per_tool_week"), valid_ratio)
    if feedback is not None and not isinstance(feedback, dict):
        import pandas as pd
        records = pd.DataFrame(feedback)
        feedback = {"records": len(records), "finding_counts": records.finding_code.value_counts().to_dict() if "finding_code" in records else {},
                    "mean_downtime_minutes": float(records.downtime_minutes.mean()) if "downtime_minutes" in records and records.downtime_minutes.notna().any() else None}
    from .policy import OPERATIONAL_POLICY
    return {"status": status, "reasons": reasons, "warnings": warnings, "operational_policy": OPERATIONAL_POLICY, "closed_weekly_fa_history": history, "fa_cap_per_week": fa_cap, "fa_per_week": metrics.get("fa_per_tool_week"),
            "dispatches_per_day": metrics.get("total_dispatches_per_day"), "valid_record_ratio": valid_ratio,
            "sensor_psi": dict(sorted(psi.items(), key=lambda x: -x[1])), "maintenance_feedback": feedback or {},
            "label_note": "FA uses matured retrospective labels in this simulation; production waits for the feedback watermark"}
