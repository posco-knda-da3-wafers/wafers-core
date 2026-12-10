"""후보를 활성화해도 되는지 판정한다. 하나라도 미충족이면 현재 모델을 유지한다(hold)."""
import math

from .logging_config import get_logger

LOGGER = get_logger(__name__)

CHECK_LABELS = {
    "integrated_fa_cap": "오경보 예산 초과",
    "twenty_tool_recall_f2": "20대 재현율·F2 중 하나 이상 퇴행",
    "nineteen_tool_recall_f2": "19대 재현율·F2 중 하나 이상 퇴행",
    "pipeline_integrity": "파이프라인 무결성 실패",
    "minimum_evaluated_events": "평가 고장 수 부족",
}


def promotion_gate(active, candidate, integrity, fa_cap=1.5, min_events=None):
    """20대·19대의 오경보 예산, 두 집단의 재현율/F2, 파이프라인 무결성을 함께 확인한다.

    min_events 를 주면 평가 구간의 관측 고장 수(20대 기준)가 그보다 적을 때 hold 한다.
    고장이 적으면 재현율 차이가 우연일 수 있어 승격 근거로 쓰지 않는다.
    """
    def finite(v):
        return isinstance(v, (int, float)) and math.isfinite(v)

    def non_reg(subset):
        a, c = active[subset], candidate[subset]
        keys = ("event_coverage_rate", "f2")
        return all(finite(a.get(k)) and finite(c.get(k)) and c[k] + 1e-12 >= a[k] for k in keys)

    checks = {
        # 특정 장비를 제외했을 때 성적이 나빠지는 후보도 통과시키지 않는다.
        "integrated_fa_cap": all(finite(candidate[s].get("fa_per_tool_week")) and candidate[s]["fa_per_tool_week"] <= fa_cap for s in ("20_tools", "19_tools")),
        "twenty_tool_recall_f2": non_reg("20_tools"),
        "nineteen_tool_recall_f2": non_reg("19_tools"),
        "pipeline_integrity": bool(integrity) and all(v is True for v in integrity.values()),
    }
    if min_events is not None:
        events = candidate["20_tools"].get("observable_events")
        checks["minimum_evaluated_events"] = finite(events) and events >= min_events
    failed = [k for k, ok in checks.items() if not ok]
    verdict = "promote" if not failed else "hold"
    reason = "모든 승격 조건 충족" if not failed else ", ".join(CHECK_LABELS[k] for k in failed)
    LOGGER.debug("승격 게이트 점검: %s (fa_cap=%s, min_events=%s)", checks, fa_cap, min_events)
    if failed:
        LOGGER.warning("승격 게이트 hold: %s", reason)
    else:
        LOGGER.info("승격 게이트 promote: %s", reason)
    return {"verdict": verdict, "checks": checks, "integrity": integrity, "fa_cap": fa_cap,
            "min_events": min_events, "reason": reason}
