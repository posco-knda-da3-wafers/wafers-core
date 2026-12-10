"""후보를 활성화해도 되는지 판정한다. 하나라도 미충족이면 현재 모델을 유지한다(hold).

거절 사유(reason)는 실패한 지표만, 운영 모델 값 → 후보 값과 함께 적는다.
  예: "20대 재현율 퇴행(63.5% → 57.7%), 20대 F2 퇴행(0.556 → 0.538)"
"""
import math

from .logging_config import get_logger

LOGGER = get_logger(__name__)

CHECK_LABELS = {
    "integrated_fa_cap": "오경보 예산 초과",
    "twenty_tool_recall_f2": "20대 재현율·F2 퇴행",
    "nineteen_tool_recall_f2": "19대 재현율·F2 퇴행",
    "pipeline_integrity": "파이프라인 무결성 실패",
    "minimum_evaluated_events": "평가 고장 수 부족",
}
GROUPS = {"20_tools": "20대", "19_tools": "19대"}
METRICS = {"event_coverage_rate": "재현율", "f2": "F2"}   # 퇴행 비교 지표 (높을수록 좋음)


def _finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _fmt(metric, v):
    if not _finite(v):
        return "값 없음"
    return f"{v * 100:.1f}%" if metric == "event_coverage_rate" else f"{v:.3f}"


def failure_text(f: dict) -> str:
    """지표별 실패 1건 → 화면·DB 에 남길 문장."""
    group = GROUPS.get(f.get("group"), f.get("group") or "")
    if f["check"] in ("twenty_tool_recall_f2", "nineteen_tool_recall_f2"):
        m = f["metric"]
        return f"{group} {METRICS[m]} 퇴행({_fmt(m, f['active'])} → {_fmt(m, f['candidate'])})"
    if f["check"] == "integrated_fa_cap":
        cand = f"{f['candidate']:.2f}/주" if _finite(f["candidate"]) else "값 없음"
        return f"{group} 오경보 예산 초과({cand} > {f['limit']:g})"
    if f["check"] == "minimum_evaluated_events":
        got = f"{int(f['candidate'])}건" if _finite(f["candidate"]) else "값 없음"
        return f"평가 고장 수 부족({got} < {f['limit']})"
    if f["check"] == "pipeline_integrity":
        return f"파이프라인 무결성 실패({', '.join(f['items']) or '검사 결과 없음'})"
    return CHECK_LABELS.get(f["check"], f["check"])


def promotion_gate(active, candidate, integrity, fa_cap=2.0, min_events=None):
    """20대·19대의 오경보 예산, 두 집단의 재현율/F2, 파이프라인 무결성을 함께 확인한다.

    fa_cap: 기준 모델이 보정된 주간 오경보 목표 (cycles.bundle_fa_cap, 3h12h = 2.0/주).
    min_events 를 주면 평가 구간의 관측 고장 수(20대 기준)가 그보다 적을 때 hold 한다.
    고장이 적으면 재현율 차이가 우연일 수 있어 승격 근거로 쓰지 않는다.
    checks 는 묶음 단위(호환용), failures 는 실패한 지표 하나하나(사유 문장의 근거).
    """
    failures = []
    for subset in ("20_tools", "19_tools"):
        v = candidate[subset].get("fa_per_tool_week")
        if not (_finite(v) and v <= fa_cap):
            failures.append({"check": "integrated_fa_cap", "group": subset, "metric": "fa_per_tool_week",
                             "candidate": v, "limit": fa_cap})
    # 특정 장비를 제외했을 때 성적이 나빠지는 후보도 통과시키지 않는다.
    for check, subset in (("twenty_tool_recall_f2", "20_tools"), ("nineteen_tool_recall_f2", "19_tools")):
        a, c = active[subset], candidate[subset]
        for metric in METRICS:
            av, cv = a.get(metric), c.get(metric)
            if not (_finite(av) and _finite(cv) and cv + 1e-12 >= av):
                failures.append({"check": check, "group": subset, "metric": metric, "active": av, "candidate": cv})
    bad = [k for k, v in (integrity or {}).items() if v is not True]
    if not integrity or bad:
        failures.append({"check": "pipeline_integrity", "items": bad})
    if min_events is not None:
        events = candidate["20_tools"].get("observable_events")
        if not (_finite(events) and events >= min_events):
            failures.append({"check": "minimum_evaluated_events", "group": "20_tools", "metric": "observable_events",
                             "candidate": events, "limit": min_events})

    failed = {f["check"] for f in failures}
    checks = {k: k not in failed for k in ("integrated_fa_cap", "twenty_tool_recall_f2", "nineteen_tool_recall_f2",
                                          "pipeline_integrity")}
    if min_events is not None:
        checks["minimum_evaluated_events"] = "minimum_evaluated_events" not in failed
    verdict = "promote" if not failures else "hold"
    reason = "모든 승격 조건 충족" if not failures else ", ".join(failure_text(f) for f in failures)
    LOGGER.debug("승격 게이트 점검: %s (fa_cap=%s, min_events=%s)", checks, fa_cap, min_events)
    if failures:
        LOGGER.warning("승격 게이트 hold: %s", reason)
    else:
        LOGGER.info("승격 게이트 promote: %s", reason)
    return {"verdict": verdict, "checks": checks, "failures": failures, "integrity": integrity, "fa_cap": fa_cap,
            "min_events": min_events, "reason": reason}
