"""후보를 활성화해도 되는지 4대 조건으로 판단한다. 하나라도 미충족이면 현재 모델을 유지한다."""
import math


def promotion_gate(active, candidate, integrity, fa_cap=1.5):
    """20대·19대의 오경보 예산, 두 집단의 재현율/F2, 파이프라인 무결성을 함께 확인한다."""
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
    return {"verdict": "promote" if all(checks.values()) else "hold", "checks": checks, "integrity": integrity, "fa_cap": fa_cap}
