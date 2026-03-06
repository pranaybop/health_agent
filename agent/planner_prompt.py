"""
Prompt construction for the LLM health planner.

Builds a structured system prompt and a dynamic user prompt from
today's metrics, historical trends, and ML prediction results.
"""

from __future__ import annotations

import sys
from pathlib import Path

try:
    from utils.config import USER_GOAL
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from utils.config import USER_GOAL


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _weight_trend_description(slope_lb_per_day: float | None) -> tuple[str, float]:
    """Human-readable weight trend direction and weekly rate.

    Returns (direction_str, lb_per_week).
    """
    if slope_lb_per_day is None or slope_lb_per_day != slope_lb_per_day:  # NaN check
        return "insufficient data", 0.0
    lb_per_week = slope_lb_per_day * 7
    if abs(lb_per_week) < 0.1:
        return "stable", lb_per_week
    elif lb_per_week < 0:
        return "losing", lb_per_week
    else:
        return "gaining", lb_per_week


def _fatigue_level(score: float | None) -> tuple[str, str]:
    """Map a fatigue risk score to a label and short advice string."""
    if score is None:
        return "Unknown", "Model not yet trained."
    if score < 0.3:
        return "Low Risk", "Training as planned is fine."
    elif score < 0.6:
        return "Moderate Risk", "Reduce intensity; prioritize warm-up and cool-down."
    else:
        return "High Risk", "Consider a rest day or active recovery only."


def _fmt(value, fmt: str = ".1f", fallback: str = "N/A"):
    """Format a numeric value, returning *fallback* for None/NaN."""
    if value is None:
        return fallback
    try:
        if value != value:  # NaN
            return fallback
        return f"{value:{fmt}}"
    except (TypeError, ValueError):
        return str(value)


# ──────────────────────────────────────────────
# Prompts
# ──────────────────────────────────────────────

def build_system_prompt() -> str:
    """Static system prompt establishing the assistant's role."""
    return (
        "You are a personal health and performance coach with deep expertise "
        "in endurance training, body composition, and recovery science. You "
        "analyse daily biometric data collected from wearable sensors and "
        "produce a concise, actionable daily plan.\n\n"
        "Guidelines:\n"
        "- Be specific and evidence-based. Avoid generic advice.\n"
        "- Prioritise fatigue management and injury prevention.\n"
        "- Tailor recommendations to the user's stated goal.\n"
        "- If fatigue risk is high (>0.6), be explicit about rest.\n"
        "- Keep the plan under 300 words with clear headings.\n"
    )


def build_user_prompt(
    today_metrics: dict,
    trends: dict,
    predictions: dict,
    user_profile: dict,
) -> str:
    """Construct the dynamic daily prompt.

    Parameters
    ----------
    today_metrics : dict
        Keys: date, weight_lb, sleep_hours, steps, resting_hr, hrv,
        active_calories, running_distance, workout_minutes, recovery_score.
    trends : dict
        Keys: sleep_debt, avg_7d_steps, weight_trend_28d, training_load.
    predictions : dict
        Keys: predicted_weight_7d, fatigue_risk_score.
    user_profile : dict
        Keys: age, sex, height_cm, current_weight_lb, goal.
    """
    # Weight trend
    trend_dir, trend_weekly = _weight_trend_description(trends.get("weight_trend_28d"))

    # Fatigue
    fatigue_score = predictions.get("fatigue_risk_score")
    fatigue_label, fatigue_advice = _fatigue_level(fatigue_score)

    # Profile section
    height_str = _fmt(user_profile.get("height_cm"), ".0f")
    age_str = _fmt(user_profile.get("age"), ".0f")
    goal = user_profile.get("goal", USER_GOAL)

    prompt = f"""\
=== USER PROFILE ===
Goal: {goal}
Height: {height_str} cm
Age: {age_str}

=== TODAY'S BIOMETRICS ({today_metrics.get('date', 'today')}) ===
Weight:               {_fmt(today_metrics.get('weight_lb'))} lb
Sleep:                {_fmt(today_metrics.get('sleep_hours'))} h  (debt this week: {_fmt(trends.get('sleep_debt'), '+.1f')} h)
Resting HR:           {_fmt(today_metrics.get('resting_hr'), '.0f')} bpm
HRV (SDNN):           {_fmt(today_metrics.get('hrv'))} ms
Steps:                {_fmt(today_metrics.get('steps'), ',.0f')}
Active Calories:      {_fmt(today_metrics.get('active_calories'), '.0f')} kcal
Running Distance:     {_fmt(today_metrics.get('running_distance'))} mi
Workout Minutes:      {_fmt(today_metrics.get('workout_minutes'), '.0f')} min
Recovery Score:       {_fmt(today_metrics.get('recovery_score'), '.2f')} / 1.00

=== 7-DAY TRENDS ===
Avg Daily Steps:      {_fmt(trends.get('avg_7d_steps'), ',.0f')}
28-Day Weight Trend:  {trend_dir} ({trend_weekly:+.2f} lb/week)
Training Load (EWM):  {_fmt(trends.get('training_load'))}

=== PREDICTIONS ===
Predicted weight in 7 days: {_fmt(predictions.get('predicted_weight_7d'))} lb
Fatigue risk score:         {_fmt(fatigue_score, '.2f')} / 1.00
  ({fatigue_label} — {fatigue_advice})

=== PLAN REQUEST ===
Based on the above data, provide:
1. WORKOUT RECOMMENDATION — type, duration, and intensity zone (easy / moderate / hard / rest)
2. TRAINING INTENSITY — RPE target and heart-rate zone guidance
3. FASTING / NUTRITION WINDOW — intermittent fasting window suggestion if appropriate for the goal
4. FATIGUE WARNINGS — explicit warnings if fatigue risk is elevated
5. WEIGHT TREND COMMENTARY — progress assessment toward the fat-loss goal

Keep the response under 300 words. Use clear headings.
"""
    return prompt
