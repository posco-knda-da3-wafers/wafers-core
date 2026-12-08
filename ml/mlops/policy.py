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
