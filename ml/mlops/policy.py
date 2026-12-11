"""Operator-configurable starting policy; percentages are simulation boundaries."""
OPERATIONAL_POLICY = {
    "lightweight_response": {"cadence": "2 weeks to 1 month", "actions": ["threshold recalibration", "versioned normalization-reference review"],
                             "safety": "Never overwrite active preprocessors; validate revised normalization as a separate shadow candidate"},
    "periodic_full_retraining": {"cadence": "1 to 3 months", "prerequisites": ["sufficient confirmed fault examples", "matured labels", "causal validation and promotion gates"]},
    "conditional_retraining": {"triggers": ["FA exceeds its cap for 3 consecutive closed weeks", "sensor PSI > 0.25", "major maintenance", "component replacement", "new recipe", "new equipment"],
                               "safety": "Immediate review or candidate training; serving promotion still requires every gate"},
    "simulation_window": {"description": "Offline operational-quarter scenario, approximately 1 to 3 months per window; not a percentage-based update cadence", "operations": [.70, .80], "future_evaluation": [.80, 1.]},
    "scope": "Starting operating policy requested for this package; adapt intervals to each fab's process and approval controls",
}


def offline_benchmark(horizons_hours=(3, 12)):
    """3h·12h 모델의 고정 오프라인 성적이다. 운영 재생 성적과 구분한다."""
    windows = tuple(horizons_hours)
    if windows != (3, 12):
        raise ValueError(f"Unsupported benchmark horizons: {windows}")
    recall, f2, fa, count = .731, .562, 1.68, 171
    return {"range": [.70, 1.], "horizons_hours": list(windows), "recall": recall, "f2": f2,
            "fa_per_week": fa, "observable_window_hours": windows[1], "observable_events": count}


def benchmark_for_report(report, horizons_hours=None):
    """명시 구간을 우선하고, 없으면 3h·12h 기준을 쓴다."""
    windows = horizons_hours or report.get("horizons_hours") or report.get("benchmark_scope", {}).get("horizons_hours") or (3, 12)
    return offline_benchmark(windows)


def benchmark_label(benchmark):
    """보고서·대시보드가 같은 분모·구간·기준 수치를 표시하게 한다."""
    p1, p2 = benchmark["horizons_hours"]
    return (f"고정 오프라인 기준(70~100%, {p1}h·{p2}h): 재현율 {benchmark['recall']:.1%} · "
            f"F2 {benchmark['f2']:.3f} · 오경보 {benchmark['fa_per_week']:.2f}/주 · "
            f"{benchmark['observable_window_hours']}h 관측 {benchmark['observable_events']}건")
