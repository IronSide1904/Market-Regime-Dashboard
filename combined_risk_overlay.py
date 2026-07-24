from __future__ import annotations

import copy
import math


DEFAULT_COMBINED_RISK_OVERLAY_CONFIG = {
    "enabled": True,
    "core_conviction_weights": {
        "mr1_score": 0.30,
        "clean_relative_trend_score": 0.30,
        "volume_confirmation": 0.25,
        "swing_score": 0.15,
    },
    "volatility_modifier": {
        "neutral_score": 50,
        "max_positive_adjustment": 10,
        "max_negative_adjustment": -10,
        "severe_risk_threshold": 25,
    },
    "hard_gates": {
        "mr1_weak_threshold": 40,
        "mr1_score_cap": 55,
        "relative_trend_weak_threshold": 40,
        "relative_trend_score_cap": 60,
        "volume_unconfirmed_threshold": 35,
        "volatility_severe_threshold": 25,
        "volatility_score_cap": 55,
        "weak_core_threshold": 40,
        "weak_core_count_for_watchlist": 2,
        "high_conviction_threshold": 70,
    },
    "labels": {
        "high_conviction": 80,
        "strong_confirmed": 70,
        "constructive": 60,
        "watchlist": 50,
        "weak": 40,
    },
    "base_exposure": {
        "high_conviction": 1.00,
        "strong_confirmed": 0.80,
        "strong_not_confirmed": 0.65,
        "constructive": 0.50,
        "watchlist": 0.30,
        "weak": 0.15,
        "avoid": 0.05,
    },
    "position_size_multiplier": {
        "high_conviction": 1.00,
        "strong_confirmed": 0.75,
        "strong_not_confirmed": 0.60,
        "constructive": 0.45,
        "watchlist": 0.25,
        "weak": 0.10,
        "avoid": 0.00,
    },
    "risk_caps": {
        "defensive_mr1_max_exposure": 0.30,
        "risk_off_max_exposure": 0.15,
        "panic_volume_max_exposure": 0.20,
        "distribution_volume_max_exposure": 0.40,
        "high_volatility_max_position_multiplier": 0.50,
        "weak_clean_trend_threshold": 40,
    },
}

try:
    from config import COMBINED_RISK_OVERLAY_CONFIG as PROJECT_COMBINED_RISK_OVERLAY_CONFIG
except Exception:
    PROJECT_COMBINED_RISK_OVERLAY_CONFIG = DEFAULT_COMBINED_RISK_OVERLAY_CONFIG

COMBINED_RISK_OVERLAY_CONFIG = PROJECT_COMBINED_RISK_OVERLAY_CONFIG

CORE_COMPONENT_LABELS = {
    "mr1_score": "MR-1 Final Score",
    "clean_relative_trend_score": "Clean Relative Trend",
    "volume_confirmation": "Volume Confirmation",
    "swing_score": "Swing Score",
}

ALL_COMPONENT_LABELS = {
    **CORE_COMPONENT_LABELS,
    "swing_volatility": "Swing Volatility",
}


def normalize_volume_context_to_score(volume_context: dict | None) -> float | None:
    if not volume_context:
        return None
    direct_score = _number(_get(volume_context, "score", "volume_score", "Volume Score"))
    if direct_score is not None:
        return _clip(direct_score)

    context = _text(_get(volume_context, "context", "volume_context", "Volume Context"))
    adjustment = _number(_get(volume_context, "adjustment", "volume_adjustment", "Volume Adjustment"))
    rvol = _number(_get(volume_context, "rvol_medium", "rvol_20d", "RVOL Medium", "RVOL 20D"))
    percentile = _number(_get(volume_context, "volume_percentile", "volume_percentile_1y", "Volume Percentile", "Volume Percentile 1Y"))

    if context in {"Accumulation", "Breakout Confirmation"}:
        score = 90
    elif context == "Neutral":
        score = 55
    elif context == "Weak Participation":
        score = 40
    elif context == "Distribution":
        score = 20
    elif context == "Panic / Liquidation":
        score = 5
    elif context == "Unavailable":
        return None
    else:
        score = 50

    if adjustment is not None:
        score += max(-15, min(15, adjustment * 2))
    if rvol is not None and rvol >= 1.25 and context not in {"Distribution", "Panic / Liquidation"}:
        score += 5
    if percentile is not None and percentile >= 80 and context not in {"Distribution", "Panic / Liquidation"}:
        score += 5
    return _clip(score)


def normalize_swing_volatility_to_score(swing_volatility_context: dict | None) -> float | None:
    if not swing_volatility_context:
        return None
    direct_score = _number(_get(swing_volatility_context, "score", "volatility_score", "Swing Volatility Score"))
    if direct_score is not None:
        return _clip(direct_score)
    if not swing_volatility_context.get("available", False):
        return None

    status = _text(swing_volatility_context.get("volatility_status"))
    if status == "Low":
        return 85
    if status == "Normal":
        return 75
    if status in {"Elevated", "High"}:
        return 45
    if status == "Extreme":
        return 15
    return 55


def validate_core_conviction_weights(config: dict | None = None) -> None:
    settings = _settings(config)
    weights = settings["core_conviction_weights"]
    total = sum(float(weight) for weight in weights.values())
    if not math.isclose(total, 1.0, abs_tol=0.0001):
        raise ValueError(f"Core Conviction weights must sum to 1.00; got {total:.4f}.")


def calculate_base_overlay_score(
    mr1_score: float,
    clean_relative_trend_score: float | None,
    swing_score: float | None,
    volume_context: dict | None,
    swing_volatility_context: dict | None,
    config: dict | None = None,
) -> dict:
    settings = _settings(config)
    validate_core_conviction_weights(settings)
    weights = settings["core_conviction_weights"]
    components = {
        "mr1_score": _number(mr1_score),
        "clean_relative_trend_score": _number(clean_relative_trend_score),
        "volume_confirmation": normalize_volume_context_to_score(volume_context),
        "swing_score": _number(swing_score),
        "swing_volatility": normalize_swing_volatility_to_score(swing_volatility_context),
    }
    missing = [name for name, value in components.items() if value is None]
    if components["mr1_score"] is None:
        return {
            "available": False,
            "overlay_score": 0,
            "component_scores": components,
            "component_contributions": {},
            "component_details": _component_details(
                components=components,
                contributions={},
                weights=weights,
                volatility_adjustment=None,
                volume_context=volume_context,
                swing_volatility_context=swing_volatility_context,
                settings=settings,
            ),
            "missing_components": missing,
            "warnings": ["MR-1 score is unavailable, so Combined Risk Overlay cannot be calculated."],
        }

    contributions: dict[str, float] = {}
    weighted_sum = 0.0
    used_weight = 0.0
    for name, weight in weights.items():
        value = components.get(name)
        if value is None:
            continue
        contribution = float(value) * float(weight)
        contributions[name] = contribution
        weighted_sum += contribution
        used_weight += float(weight)

    core_score = weighted_sum / used_weight if used_weight and not math.isclose(used_weight, 1.0) else weighted_sum
    volatility_adjustment = calculate_volatility_adjustment(components["swing_volatility"], settings)
    pre_gate_overlay = _clip(core_score + volatility_adjustment)
    warnings = []
    if missing:
        warnings.append("Some overlay inputs are unavailable, so Core Conviction uses available components only.")
    if components["swing_volatility"] is None:
        warnings.append("Swing Volatility is unavailable, so volatility adjustment is treated as 0.")

    return {
        "available": True,
        "overlay_score": int(round(pre_gate_overlay)),
        "core_conviction_score": float(core_score),
        "volatility_adjustment": float(volatility_adjustment),
        "pre_gate_overlay": float(pre_gate_overlay),
        "component_scores": components,
        "component_contributions": contributions,
        "component_details": _component_details(
            components=components,
            contributions=contributions,
            weights=weights,
            volatility_adjustment=volatility_adjustment,
            volume_context=volume_context,
            swing_volatility_context=swing_volatility_context,
            settings=settings,
        ),
        "missing_components": missing,
        "warnings": warnings,
    }


def calculate_volatility_adjustment(volatility_score: float | None, config: dict | None = None) -> float:
    if volatility_score is None:
        return 0.0
    settings = _settings(config)
    modifier = settings["volatility_modifier"]
    neutral = float(modifier["neutral_score"])
    if neutral == 0:
        return 0.0
    raw = ((float(volatility_score) - neutral) / neutral) * float(modifier["max_positive_adjustment"])
    return max(float(modifier["max_negative_adjustment"]), min(float(modifier["max_positive_adjustment"]), raw))


def apply_risk_caps(
    base_overlay: dict,
    mr1_regime: str,
    volume_context: dict | None,
    swing_volatility_context: dict | None,
    clean_relative_trend_score: float | None,
    benchmark_trend_status: str | None,
    config: dict | None = None,
) -> dict:
    settings = _settings(config)
    hard_gates = settings["hard_gates"]
    caps = settings["risk_caps"]
    scores = base_overlay.get("component_scores", {}) or {}
    final_score = int(round(_clip(base_overlay.get("pre_gate_overlay", base_overlay.get("overlay_score", 0)))))
    active_hard_gates = _active_hard_gates(scores=scores, hard_gates=hard_gates)
    score_caps = [gate["score_cap"] for gate in active_hard_gates if gate.get("score_cap") is not None]
    if score_caps:
        final_score = min(final_score, int(min(score_caps)))

    weak_core_count = _weak_core_count(scores=scores, threshold=float(hard_gates["weak_core_threshold"]))
    max_watchlist = weak_core_count >= int(hard_gates["weak_core_count_for_watchlist"])
    volume_score = scores.get("volume_confirmation")
    volume_confirmed = volume_score is None or float(volume_score) >= float(hard_gates["volume_unconfirmed_threshold"])
    high_conviction_eligible = _high_conviction_eligible(
        scores=scores,
        hard_gates=hard_gates,
        active_hard_gates=active_hard_gates,
        weak_core_count=weak_core_count,
    )
    label_key, label = _label_for_score(
        final_score,
        settings,
        high_conviction_eligible=high_conviction_eligible,
        volume_confirmed=volume_confirmed,
        max_watchlist=max_watchlist,
    )
    recommendation = _recommendation_for_label(label_key)
    exposure = float(settings["base_exposure"][label_key])
    multiplier = float(settings["position_size_multiplier"][label_key])
    risk_cap_applied = bool(active_hard_gates)
    cap_reasons: list[str] = [gate["name"] for gate in active_hard_gates]
    warnings: list[str] = [*base_overlay.get("warnings", []), *[gate["warning"] for gate in active_hard_gates]]
    allow_buy = True

    regime = _text(mr1_regime)
    volume = _text(_get(volume_context or {}, "context", "volume_context", "Volume Context"))
    volatility = _text((swing_volatility_context or {}).get("volatility_status"))
    clean_score = _number(clean_relative_trend_score)
    benchmark_status = _text(benchmark_trend_status)

    if regime == "Defensive":
        exposure, recommendation = _cap_exposure(exposure, caps["defensive_mr1_max_exposure"], "REDUCE / AVOID")
        risk_cap_applied = True
        cap_reasons.append("MR-1 regime is Defensive")
        warnings.append("Defensive MR-1 regime caps exposure.")
        allow_buy = False
    if regime in {"Risk-Off", "Crisis"}:
        exposure, recommendation = _cap_exposure(exposure, caps["risk_off_max_exposure"], "AVOID")
        risk_cap_applied = True
        cap_reasons.append("Risk-off or crisis regime")
        warnings.append("Risk-off conditions override otherwise positive signals.")
        allow_buy = False
    if volume == "Panic / Liquidation":
        exposure, recommendation = _cap_exposure(exposure, caps["panic_volume_max_exposure"], "AVOID / REDUCE")
        risk_cap_applied = True
        cap_reasons.append("Panic volume is active")
        warnings.append("Panic / Liquidation volume caps risk.")
        allow_buy = False
    elif volume == "Distribution":
        exposure, recommendation = _cap_exposure(exposure, caps["distribution_volume_max_exposure"], "REDUCE")
        risk_cap_applied = True
        cap_reasons.append("Distribution volume is active")
        warnings.append("Distribution volume reduces confidence in the setup.")
        allow_buy = False
    if volatility in {"High", "Elevated", "Extreme"}:
        multiplier = min(multiplier, caps["high_volatility_max_position_multiplier"])
        risk_cap_applied = True
        cap_reasons.append("Swing volatility is elevated" if volatility != "Extreme" else "Swing volatility is extreme")
        warnings.append("Swing volatility limits position size.")
    if clean_score is not None and clean_score < caps["weak_clean_trend_threshold"]:
        recommendation = _more_conservative_recommendation(recommendation, "HOLD / AVOID")
        risk_cap_applied = True
        cap_reasons.append("Clean Relative Trend is weak")
        warnings.append("Weak Clean Relative Trend prevents a clean buy signal.")
        allow_buy = False
    if benchmark_status == "Bearish":
        recommendation = _more_conservative_recommendation(recommendation, "HOLD / SELECTIVE ONLY")
        risk_cap_applied = True
        cap_reasons.append("Benchmark trend is bearish")
        warnings.append("Weak benchmark trend limits new risk.")

    if not allow_buy and recommendation.startswith("BUY"):
        recommendation = "HOLD / AVOID"

    return {
        "overlay_score": final_score,
        "overlay_label": label,
        "label_key": label_key,
        "final_recommendation": recommendation,
        "suggested_exposure": float(max(0, min(1, exposure))),
        "position_size_multiplier": float(max(0, min(1, multiplier))),
        "risk_cap_applied": risk_cap_applied,
        "risk_cap_reason": "; ".join(_dedupe(cap_reasons)) if cap_reasons else "None",
        "active_hard_gates": [gate["name"] for gate in active_hard_gates],
        "hard_gate_details": active_hard_gates,
        "volume_confirmed": volume_confirmed,
        "high_conviction_eligible": high_conviction_eligible,
        "weak_core_count": weak_core_count,
        "warnings": _dedupe(warnings),
    }


def calculate_combined_risk_overlay(
    mr1_score: float,
    mr1_regime: str,
    clean_relative_trend_score: float | None,
    swing_score: float | None,
    volume_context: dict | None,
    swing_volatility_context: dict | None,
    benchmark_trend_status: str | None,
    data_quality: dict | None = None,
    config: dict | None = None,
) -> dict:
    settings = _settings(config)
    if not settings.get("enabled", True):
        return _unavailable("Combined Risk Overlay is disabled.")

    base = calculate_base_overlay_score(
        mr1_score=mr1_score,
        clean_relative_trend_score=clean_relative_trend_score,
        swing_score=swing_score,
        volume_context=volume_context,
        swing_volatility_context=swing_volatility_context,
        config=settings,
    )
    if not base.get("available", False):
        result = _unavailable("Combined Risk Overlay cannot be calculated without MR-1 score.")
        result["warnings"] = base.get("warnings", result["warnings"])
        result["component_details"] = base.get("component_details", [])
        return result

    capped = apply_risk_caps(
        base_overlay=base,
        mr1_regime=mr1_regime,
        volume_context=volume_context,
        swing_volatility_context=swing_volatility_context,
        clean_relative_trend_score=clean_relative_trend_score,
        benchmark_trend_status=benchmark_trend_status,
        config=settings,
    )
    positives, warnings = _drivers_and_warnings(
        mr1_score=mr1_score,
        mr1_regime=mr1_regime,
        clean_relative_trend_score=clean_relative_trend_score,
        swing_score=swing_score,
        volume_context=volume_context,
        swing_volatility_context=swing_volatility_context,
        benchmark_trend_status=benchmark_trend_status,
    )
    warnings = _dedupe([*warnings, *capped["warnings"]])
    missing = list(base.get("missing_components", []))
    data_warnings = list((data_quality or {}).get("warnings", []))
    if missing or data_warnings:
        warnings.append("Some data is unavailable, so confidence is reduced.")

    confidence = _confidence(capped["overlay_score"], missing=missing, warnings=warnings, risk_cap=capped["risk_cap_applied"])
    main_support = _main_positive_driver(base.get("component_details", []), positives)
    main_warning = _main_risk(base=base, capped=capped, warnings=warnings)
    explanation = _explanation(capped, main_support, main_warning, base)

    return {
        "available": True,
        "base_overlay_score": int(round(base["core_conviction_score"])),
        "core_conviction_score": base["core_conviction_score"],
        "volatility_adjustment": base["volatility_adjustment"],
        "pre_gate_overlay": base["pre_gate_overlay"],
        "overlay_score": capped["overlay_score"],
        "overlay_label": capped["overlay_label"],
        "final_recommendation": capped["final_recommendation"],
        "suggested_exposure": capped["suggested_exposure"],
        "position_size_multiplier": capped["position_size_multiplier"],
        "risk_cap_applied": capped["risk_cap_applied"],
        "risk_cap_reason": capped["risk_cap_reason"],
        "active_hard_gates": capped["active_hard_gates"],
        "hard_gate_details": capped["hard_gate_details"],
        "volume_confirmed": capped["volume_confirmed"],
        "high_conviction_eligible": capped["high_conviction_eligible"],
        "weak_core_count": capped["weak_core_count"],
        "confidence": confidence,
        "main_support": main_support,
        "main_warning": main_warning,
        "main_positive_driver": main_support,
        "main_risk": main_warning,
        "positive_drivers": _dedupe(positives),
        "warnings": _dedupe(warnings),
        "explanation": explanation,
        "component_scores": base["component_scores"],
        "component_contributions": base["component_contributions"],
        "component_details": base["component_details"],
        "missing_components": missing,
    }


def _active_hard_gates(scores: dict, hard_gates: dict) -> list[dict]:
    gates: list[dict] = []
    mr1 = _number(scores.get("mr1_score"))
    relative = _number(scores.get("clean_relative_trend_score"))
    volume = _number(scores.get("volume_confirmation"))
    volatility = _number(scores.get("swing_volatility"))
    weak_count = _weak_core_count(scores=scores, threshold=float(hard_gates["weak_core_threshold"]))

    if mr1 is not None and mr1 < float(hard_gates["mr1_weak_threshold"]):
        gates.append(
            {
                "name": "MR-1 Final Score below 40",
                "score_cap": int(hard_gates["mr1_score_cap"]),
                "classification_cap": None,
                "warning": "Weak MR-1 regime caps the final overlay score at 55.",
            }
        )
    if relative is not None and relative < float(hard_gates["relative_trend_weak_threshold"]):
        gates.append(
            {
                "name": "Clean Relative Trend below 40",
                "score_cap": int(hard_gates["relative_trend_score_cap"]),
                "classification_cap": None,
                "warning": "Weak Clean Relative Trend caps the final overlay score at 60.",
            }
        )
    if volume is not None and volume < float(hard_gates["volume_unconfirmed_threshold"]):
        gates.append(
            {
                "name": "Volume Confirmation below 35",
                "score_cap": None,
                "classification_cap": "remove_confirmed",
                "warning": "Volume is not confirmed, so confirmed classifications are removed.",
            }
        )
    if volatility is not None and volatility < float(hard_gates["volatility_severe_threshold"]):
        gates.append(
            {
                "name": "Swing Volatility below 25",
                "score_cap": int(hard_gates["volatility_score_cap"]),
                "classification_cap": None,
                "warning": "Severe swing volatility caps the final overlay score at 55.",
            }
        )
    if weak_count >= int(hard_gates["weak_core_count_for_watchlist"]):
        gates.append(
            {
                "name": "Two or more core components below 40",
                "score_cap": None,
                "classification_cap": "watchlist",
                "warning": "Two weak core components prevent a classification above Watchlist.",
            }
        )
    return gates


def _weak_core_count(scores: dict, threshold: float) -> int:
    count = 0
    for key in CORE_COMPONENT_LABELS:
        value = _number(scores.get(key))
        if value is not None and value < threshold:
            count += 1
    return count


def _high_conviction_eligible(scores: dict, hard_gates: dict, active_hard_gates: list[dict], weak_core_count: int) -> bool:
    threshold = float(hard_gates["high_conviction_threshold"])
    required = [
        _number(scores.get("mr1_score")),
        _number(scores.get("clean_relative_trend_score")),
        _number(scores.get("volume_confirmation")),
    ]
    volatility = _number(scores.get("swing_volatility"))
    if any(value is None or value < threshold for value in required):
        return False
    if weak_core_count >= int(hard_gates["weak_core_count_for_watchlist"]):
        return False
    if volatility is not None and volatility < float(hard_gates["volatility_severe_threshold"]):
        return False
    return not any(gate.get("score_cap") is not None or gate.get("classification_cap") == "watchlist" for gate in active_hard_gates)


def _label_for_score(
    score: int,
    config: dict,
    high_conviction_eligible: bool,
    volume_confirmed: bool,
    max_watchlist: bool,
) -> tuple[str, str]:
    labels = config["labels"]
    if max_watchlist and score >= labels["constructive"]:
        return "watchlist", "Mixed / Watchlist"
    if score >= labels["high_conviction"]:
        if high_conviction_eligible:
            return "high_conviction", "High-Conviction Setup"
        return ("strong_confirmed", "Strong and Confirmed") if volume_confirmed else ("strong_not_confirmed", "Strong Setup - Volume Not Confirmed")
    if score >= labels["strong_confirmed"]:
        return ("strong_confirmed", "Strong and Confirmed") if volume_confirmed else ("strong_not_confirmed", "Strong Setup - Volume Not Confirmed")
    if score >= labels["constructive"]:
        return "constructive", "Constructive but Incomplete"
    if score >= labels["watchlist"]:
        return "watchlist", "Mixed / Watchlist"
    if score >= labels["weak"]:
        return "weak", "Weak or High Risk"
    return "avoid", "Avoid / Unfavorable"


def _recommendation_for_label(label_key: str) -> str:
    return {
        "high_conviction": "BUY / HIGH CONVICTION",
        "strong_confirmed": "SELECTIVE BUY / CONFIRMED",
        "strong_not_confirmed": "WATCH / WAIT FOR VOLUME",
        "constructive": "HOLD / SELECTIVE",
        "watchlist": "WATCHLIST",
        "weak": "REDUCE / WAIT",
        "avoid": "AVOID / DEFENSIVE",
    }[label_key]


def _drivers_and_warnings(
    mr1_score,
    mr1_regime,
    clean_relative_trend_score,
    swing_score,
    volume_context,
    swing_volatility_context,
    benchmark_trend_status,
) -> tuple[list[str], list[str]]:
    positives: list[str] = []
    warnings: list[str] = []
    if _text(mr1_regime) == "Risk-On":
        positives.append("MR-1 regime supports risk-taking")
    elif _text(mr1_regime) == "Defensive":
        warnings.append("MR-1 regime is Defensive")
    if _number(clean_relative_trend_score) is not None:
        if clean_relative_trend_score >= 80:
            positives.append("Clean Relative Trend confirms a high-quality setup")
        elif clean_relative_trend_score < 40:
            warnings.append("Clean Relative Trend is weak")
    else:
        warnings.append("Clean Relative Trend is unavailable")
    if _number(swing_score) is not None:
        if swing_score >= 70:
            positives.append("Swing Score supports tactical timing")
        elif swing_score < 45:
            warnings.append("Swing Score is weak")
    else:
        warnings.append("Swing Score is unavailable")

    volume_score = normalize_volume_context_to_score(volume_context)
    volume = _text(_get(volume_context or {}, "context", "volume_context", "Volume Context"))
    if volume_score is not None and volume_score >= 70:
        positives.append("Volume confirms participation")
    elif volume_score is not None and volume_score < 35:
        warnings.append("Volume confirmation is weak")
    elif volume in {"Weak Participation", "Distribution", "Panic / Liquidation"}:
        warnings.append(f"Volume context is {volume}")
    elif volume == "Neutral":
        warnings.append("Volume confirmation is neutral")
    elif volume_score is None:
        warnings.append("Volume context is unavailable")

    volatility_score = normalize_swing_volatility_to_score(swing_volatility_context)
    volatility = _text((swing_volatility_context or {}).get("volatility_status"))
    if volatility_score is not None and volatility_score >= 70:
        positives.append("Swing volatility allows normal sizing")
    elif volatility_score is not None and volatility_score < 25:
        warnings.append("Swing volatility is severe")
    elif volatility in {"Elevated", "High", "Extreme"}:
        warnings.append(f"Swing volatility is {volatility}")
    elif volatility_score is None:
        warnings.append("Swing volatility is unavailable")

    if _text(benchmark_trend_status) == "Bearish":
        warnings.append("Benchmark trend is bearish")
    elif _text(benchmark_trend_status) == "Bullish":
        positives.append("Benchmark trend supports risk")
    return positives, warnings


def _component_details(
    components: dict,
    contributions: dict,
    weights: dict,
    volatility_adjustment: float | None,
    volume_context: dict | None,
    swing_volatility_context: dict | None,
    settings: dict,
) -> list[dict]:
    rows = []
    for key, label in CORE_COMPONENT_LABELS.items():
        score = components.get(key)
        rows.append(
            {
                "Component": label,
                "Score": score,
                "Weight or Modifier": f"{float(weights[key]):.0%}",
                "Weighted Contribution": contributions.get(key),
                "Status": _component_status(score),
                "Warning": _component_warning(key, score, settings),
                "Main Driver": _component_driver(key, score, volume_context),
                "Confidence": _component_confidence(score),
                "Selected Timeframe": _component_timeframe(key, volume_context, swing_volatility_context),
            }
        )

    volatility_score = components.get("swing_volatility")
    rows.append(
        {
            "Component": "Swing Volatility",
            "Score": volatility_score,
            "Weight or Modifier": "Risk Modifier (-10 to +10)",
            "Weighted Contribution": volatility_adjustment,
            "Status": _volatility_status(volatility_score, settings),
            "Warning": _volatility_warning(volatility_score, settings),
            "Main Driver": _volatility_driver(volatility_score, swing_volatility_context, settings),
            "Confidence": _component_confidence(volatility_score),
            "Selected Timeframe": _component_timeframe("swing_volatility", volume_context, swing_volatility_context),
        }
    )
    return rows


def _component_status(score: float | None) -> str:
    if score is None:
        return "Unavailable"
    if score >= 70:
        return "Supportive"
    if score >= 50:
        return "Mixed"
    if score >= 40:
        return "Weak"
    return "Risk"


def _component_warning(key: str, score: float | None, settings: dict) -> str:
    if score is None:
        return "Input unavailable."
    gates = settings["hard_gates"]
    if key == "mr1_score" and score < float(gates["mr1_weak_threshold"]):
        return "Caps final score at 55."
    if key == "clean_relative_trend_score" and score < float(gates["relative_trend_weak_threshold"]):
        return "Caps final score at 60."
    if key == "volume_confirmation" and score < float(gates["volume_unconfirmed_threshold"]):
        return "Removes Confirmed designation."
    if key == "swing_score" and score < float(gates["weak_core_threshold"]):
        return "Counts as a weak core component."
    return "None"


def _component_driver(key: str, score: float | None, volume_context: dict | None) -> str:
    if key == "mr1_score":
        return "Market and asset regime."
    if key == "clean_relative_trend_score":
        return "Relative leadership and relationship stability."
    if key == "volume_confirmation":
        context = _text(_get(volume_context or {}, "context", "volume_context", "Volume Context"))
        return f"Participation read: {context}."
    if key == "swing_score":
        return "Tactical timing, momentum, trend alignment, and setup quality."
    return "Unavailable" if score is None else "Core conviction input."


def _component_confidence(score: float | None) -> str:
    if score is None:
        return "Low"
    if score >= 70:
        return "High"
    if score >= 45:
        return "Medium"
    return "Low"


def _component_timeframe(key: str, volume_context: dict | None, swing_volatility_context: dict | None) -> str:
    if key == "volume_confirmation":
        return str(_get(volume_context or {}, "timeframe_preset", "preset") or "Selected volume preset")
    if key in {"swing_score", "swing_volatility"}:
        return str(_get(swing_volatility_context or {}, "timeframe_preset", "preset") or "Selected swing preset")
    return "Selected dashboard timeframe"


def _volatility_status(score: float | None, settings: dict) -> str:
    if score is None:
        return "Unavailable"
    if score < float(settings["volatility_modifier"]["severe_risk_threshold"]):
        return "Severe Risk"
    if score < 50:
        return "Unfavorable"
    if score == 50:
        return "Neutral"
    return "Favorable"


def _volatility_warning(score: float | None, settings: dict) -> str:
    if score is None:
        return "No modifier applied because volatility is unavailable."
    neutral = float(settings["volatility_modifier"]["neutral_score"])
    adjustment = calculate_volatility_adjustment(score, settings)
    warning = f"Neutral reference is {neutral:.0f}; adjustment is {adjustment:+.1f}."
    if score < float(settings["volatility_modifier"]["severe_risk_threshold"]):
        warning += " Severe threshold active; final score cap can apply."
    return warning


def _volatility_driver(score: float | None, swing_volatility_context: dict | None, settings: dict) -> str:
    if score is None:
        return "Swing volatility unavailable."
    neutral = float(settings["volatility_modifier"]["neutral_score"])
    adjustment = calculate_volatility_adjustment(score, settings)
    return (
        f"Because 50 is neutral, ({score:.0f} - {neutral:.0f}) / {neutral:.0f} * 10 = {adjustment:+.1f}. "
        f"Modifier is capped between {settings['volatility_modifier']['max_negative_adjustment']:+.0f} and "
        f"{settings['volatility_modifier']['max_positive_adjustment']:+.0f}."
    )


def _main_positive_driver(component_details: list[dict], positives: list[str]) -> str:
    core_rows = [row for row in component_details if row["Component"] != "Swing Volatility" and row.get("Weighted Contribution") is not None]
    if core_rows:
        top = max(core_rows, key=lambda row: float(row.get("Weighted Contribution") or 0))
        return f"{top['Component']} contributes the most to Core Conviction."
    return positives[0] if positives else "No major support is confirmed."


def _main_risk(base: dict, capped: dict, warnings: list[str]) -> str:
    if capped.get("active_hard_gates"):
        return str(capped["active_hard_gates"][0])
    volatility_adjustment = float(base.get("volatility_adjustment", 0.0))
    if volatility_adjustment < 0:
        return f"Swing Volatility subtracts {abs(volatility_adjustment):.1f} points."
    return warnings[0] if warnings else "No major warning is active."


def _confidence(score: int, missing: list[str], warnings: list[str], risk_cap: bool) -> str:
    confidence = "High" if score >= 75 and len(warnings) <= 1 else "Medium" if score >= 50 else "Low"
    downgrades = len(missing) + (1 if risk_cap else 0) + (1 if len(warnings) >= 3 else 0)
    for _ in range(downgrades):
        confidence = {"High": "Medium", "Medium": "Low", "Low": "Low"}[confidence]
    return confidence


def _explanation(result: dict, main_support: str, main_warning: str, base: dict) -> str:
    core = float(base.get("core_conviction_score", 0.0))
    adjustment = float(base.get("volatility_adjustment", 0.0))
    pre_gate = float(base.get("pre_gate_overlay", 0.0))
    prefix = (
        f"{result['overlay_label']}: Core Conviction is {core:.1f}, volatility adjustment is "
        f"{adjustment:+.1f}, and pre-gate overlay is {pre_gate:.1f}. "
    )
    if result["risk_cap_applied"]:
        return (
            f"{prefix}{main_support}. Hard gate/risk cap: {result['risk_cap_reason']}. "
            f"Main risk: {main_warning}."
        )
    return f"{prefix}{main_support}. Main risk: {main_warning}."


def _cap_exposure(current: float, cap: float, recommendation: str) -> tuple[float, str]:
    return min(current, cap), recommendation


def _more_conservative_recommendation(current: str, candidate: str) -> str:
    order = {
        "BUY / HIGH CONVICTION": 6,
        "SELECTIVE BUY / CONFIRMED": 5,
        "WATCH / WAIT FOR VOLUME": 4,
        "HOLD / SELECTIVE": 3,
        "WATCHLIST": 3,
        "HOLD / SELECTIVE ONLY": 3,
        "HOLD / AVOID": 2,
        "REDUCE / WAIT": 2,
        "REDUCE": 2,
        "REDUCE / AVOID": 1,
        "AVOID / REDUCE": 1,
        "AVOID / DEFENSIVE": 0,
        "AVOID": 0,
    }
    return candidate if order.get(candidate, 3) < order.get(current, 3) else current


def _unavailable(message: str) -> dict:
    return {
        "available": False,
        "base_overlay_score": 0,
        "core_conviction_score": 0,
        "volatility_adjustment": 0,
        "pre_gate_overlay": 0,
        "overlay_score": 0,
        "overlay_label": "Unavailable",
        "final_recommendation": "HOLD",
        "suggested_exposure": 0.0,
        "position_size_multiplier": 0.0,
        "risk_cap_applied": False,
        "risk_cap_reason": "None",
        "active_hard_gates": [],
        "hard_gate_details": [],
        "volume_confirmed": False,
        "high_conviction_eligible": False,
        "weak_core_count": 0,
        "confidence": "Low",
        "main_support": "Unavailable",
        "main_warning": message,
        "main_positive_driver": "Unavailable",
        "main_risk": message,
        "positive_drivers": [],
        "warnings": [message],
        "explanation": message,
        "component_scores": {},
        "component_contributions": {},
        "component_details": [],
        "missing_components": [],
    }


def _settings(config: dict | None = None) -> dict:
    settings = copy.deepcopy(DEFAULT_COMBINED_RISK_OVERLAY_CONFIG)
    incoming = config or COMBINED_RISK_OVERLAY_CONFIG
    if incoming is DEFAULT_COMBINED_RISK_OVERLAY_CONFIG:
        return settings
    if "weights" in incoming and "core_conviction_weights" not in incoming:
        incoming = {
            **incoming,
            "core_conviction_weights": {
                "mr1_score": 0.30,
                "clean_relative_trend_score": 0.30,
                "volume_confirmation": 0.25,
                "swing_score": 0.15,
            },
        }
    _deep_update(settings, incoming)
    return settings


def _deep_update(base: dict, incoming: dict) -> dict:
    for key, value in (incoming or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _get(values: dict, *keys):
    for key in keys:
        if key in values:
            return values.get(key)
    return None


def _text(value) -> str:
    return str(value or "Unavailable")


def _number(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _clip(value: float) -> float:
    return max(0.0, min(100.0, float(value)))


def _dedupe(items: list[str]) -> list[str]:
    output: list[str] = []
    for item in items:
        if item and item not in output:
            output.append(item)
    return output
