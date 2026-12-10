"""모델 가중치를 다시 학습하지 않고 두 경보 임계값만 조정하는 가벼운 대응 단계."""
import numpy as np
from scipy.special import expit, logit
from .evaluation import alarm_run, integrated_fa
from .logging_config import get_logger

LOGGER = get_logger(__name__)


def recalibrate_thresholds(frame, predictions, initial=(.081336, .127950), fa_cap=2.0):
    """주어진 운영 구간에서 오경보 예산을 만족하는 임계값 후보를 찾는다. 승격은 별도다."""
    # 두 임계값을 같은 로짓 이동량으로 바꾸는 사전 고정 경로다. 미래 평가로 고르지 않는다.
    shifts = np.linspace(-2., 5., 43)
    candidates = []
    for shift in shifts:
        thresholds = expit(logit(np.clip(initial, 1e-8, 1 - 1e-8)) + shift)
        metrics = integrated_fa(frame, alarm_run(frame, predictions, thresholds))
        candidates.append({"thresholds": thresholds.tolist(), "logit_shift": float(shift), **metrics})
    candidates.append({"thresholds": [1., 1.], "logit_shift": None, **integrated_fa(frame, alarm_run(frame, predictions, (1., 1.)))})
    eligible = [r for r in candidates if r["fa_per_tool_week"] is not None and r["fa_per_tool_week"] <= fa_cap]
    if not eligible:
        LOGGER.warning("임계값 재보정 hold: 오경보 예산 %s/주 이하 후보 없음 (기존 임계값 유지)", fa_cap)
        return {"decision": "hold", "thresholds": list(initial), "reason": "No usable normal exposure", "candidates": candidates}
    best = max(eligible, key=lambda r: (r["fa_per_tool_week"], -sum(r["thresholds"])))
    LOGGER.info("임계값 재보정 후보: %s (logit_shift=%s, 주간 오경보 %.3f/주, 예산 %s/주)",
                [round(t, 6) for t in best["thresholds"]], best["logit_shift"], best["fa_per_tool_week"], fa_cap)
    return {"decision": "candidate", **best, "fa_cap": fa_cap, "normal_label_min_hours": 48, "candidates": candidates}
