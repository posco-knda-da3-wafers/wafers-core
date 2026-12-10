"""필수 열·무한대·시각 순서·유효 비율을 확인하는 입력 품질 관문.

검사를 통과하지 못하면 hold로 보류한다. 기록 공백을 임의 보간해 통과시키지 않는다.
"""
import numpy as np
import pandas as pd

from .logging_config import get_logger

LOGGER = get_logger(__name__)


def validate_input(frame, required_columns, critical_columns=(), min_valid_ratio=0.90, audit_path=None):
    """입력을 수정하지 않고 검사 보고서를 만든다. audit_path가 있으면 JSON 사본도 저장한다."""
    missing = sorted(set(required_columns) - set(frame.columns))
    errors = [f"missing_columns:{','.join(missing)}"] if missing else []
    numeric = frame.select_dtypes(include=[np.number])
    inf_counts = {c: int(np.isinf(numeric[c].to_numpy(dtype=float)).sum()) for c in numeric}
    nan_counts = {c: int(frame[c].isna().sum()) for c in frame}
    if any(inf_counts.values()):
        errors.append("infinite_values")
    monotonic = True
    if {"tool", "checkpoint_time"}.issubset(frame.columns):
        monotonic = all(g["checkpoint_time"].notna().all() and g["checkpoint_time"].is_monotonic_increasing and not g["checkpoint_time"].duplicated().any() for _, g in frame.groupby("tool", sort=False))
        if not monotonic:
            errors.append("non_monotonic_or_duplicate_checkpoint")
    valid = np.ones(len(frame), dtype=bool)
    for c in critical_columns:
        valid &= frame[c].notna().to_numpy() if c in frame else False
    if "window_age_minutes" in frame:
        age = frame["window_age_minutes"].to_numpy(dtype=float)
        # 비가동 기록 자체는 오류가 아니다. 데이터 유효성과 모델 판단 가능 여부는 별개다.
        valid &= np.isfinite(age) | frame.get("is_inactive", pd.Series(False, index=frame.index)).to_numpy(dtype=bool)
        if np.any(np.isfinite(age) & (age < 0)):
            errors.append("negative_window_age")
    ratio = float(valid.mean()) if len(valid) else 0.0
    if ratio < min_valid_ratio:
        errors.append("valid_record_ratio_below_limit")
    report = {"decision": "hold" if errors else "pass", "rows": len(frame), "valid_record_ratio": ratio,
              "required_missing": missing, "nan_counts": nan_counts, "inf_counts": inf_counts,
              "timestamps_monotonic": bool(monotonic), "errors": errors,
              "structural_nan_policy": "Allowed outside critical columns; model eligibility also requires last etch <=30 minutes"}
    if errors:
        LOGGER.warning("입력 품질 hold: %s (행 %d, 유효 비율 %.3f, 기준 %.2f)", ", ".join(errors), len(frame), ratio, min_valid_ratio)
    else:
        LOGGER.debug("입력 품질 통과: 행 %d, 유효 비율 %.3f", len(frame), ratio)
    if audit_path:
        from pathlib import Path
        from .storage import FileStorageAdapter
        p = Path(audit_path)
        FileStorageAdapter(p.parent).write_json(p.name, report)
    return report
