"""Glucometer (fingerstick) log analysis for patients.

What this module does
---------------------
* Summarises tagged fingerstick readings (fasting, before a meal, after a meal,
  bedtime) against the ADA Standards of Care self-monitoring targets.
* Estimates HbA1c from the readings by inverting the ADAG relation
  (Nathan DM et al., Diabetes Care 31:1473-1478, 2008):

      eAG [mg/dl] = 28.7 x HbA1c [%] - 46.7   =>   HbA1c = (eAG + 46.7) / 28.7

  Readings are weighted by recency. Roughly half of HbA1c reflects glycaemia in
  the last 30 days and the rest the preceding 2-3 months (Tahara & Shima,
  Diabetes Care 18:440-447, 1995). An exponential weight with a 49-day time
  constant over a 120-day window puts 50% of the weight on the last 30 days.
* Recalibrates the estimate for each person against their own lab HbA1c
  results (an additive offset in percentage points), and flags persistent
  disagreement, which can come from conditions that change red-cell lifespan
  or haemoglobin (anaemia, sickle cell trait and other haemoglobin variants,
  chronic kidney disease, pregnancy, recent transfusion).
* Raises pattern flags (lows, repeated high fasting readings, after-meal
  spikes). Flags only ever recommend a review with a clinician. This module
  never computes or suggests an insulin or medication dose.

Targets (ADA Standards of Care, section 6, adults, individualised by clinician):
HbA1c < 7%; fasting / pre-meal capillary glucose 80-130 mg/dl; peak after-meal
< 180 mg/dl. Level 1 hypoglycaemia < 70 mg/dl, level 2 < 54 mg/dl.
6.5% is the HbA1c *diagnosis* cut-off, not the treatment target.
"""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone

MGDL_PER_MMOLL = 18.016

TAGS = ("fasting", "before_meal", "after_meal", "bedtime", "other")
TAG_LABELS = {
    "fasting": "Fasting (morning, before food)",
    "before_meal": "Before a meal",
    "after_meal": "1-2 h after a meal",
    "bedtime": "Bedtime",
    "other": "Other / random",
}
# capillary targets in mg/dl (low, high); None = no single guideline target
TAG_TARGETS: dict[str, tuple[float, float] | None] = {
    "fasting": (80.0, 130.0),
    "before_meal": (80.0, 130.0),
    "after_meal": (70.0, 180.0),
    "bedtime": (90.0, 150.0),  # common clinical practice range, not an ADA number
    "other": (70.0, 180.0),
}

WINDOW_DAYS = 120
TAU_DAYS = 49.0  # 50% of weight in the last 30 days of a 120-day window
MIN_READINGS = 10
MIN_DAYS_SPAN = 7
DEFAULT_TARGET_PCT = 7.0
GAP_FLAG_PCT = 1.0  # percentage points between estimate and lab
LOW = 70.0
VERY_LOW = 54.0
HIGH_FASTING = 130.0
HIGH_AFTER_MEAL = 180.0
VERY_HIGH = 300.0

DOSE_REVIEW = "Needs a dose review with your clinician."
DISCLAIMER = (
    "Estimated HbA1c is a guide between lab tests, not a lab result or a diagnosis. "
    "GlucoLab never suggests insulin or medicine doses: any change to treatment is decided with your clinician."
)


# ------------------------------------------------------------------ helpers

def _to_dt(s: str | datetime) -> datetime:
    if isinstance(s, datetime):
        dt = s
    else:
        txt = str(s).strip().replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(txt)
        except ValueError as e:
            raise ValueError(f"Could not read the date/time '{s}'. Use YYYY-MM-DD HH:MM.") from e
    # Compare naive local times as-is: patients enter wall-clock times.
    return dt.replace(tzinfo=None) if dt.tzinfo is None else dt.astimezone(timezone.utc).replace(tzinfo=None)


def to_mgdl(value: float, unit: str) -> float:
    return value * MGDL_PER_MMOLL if unit == "mmol/l" else float(value)


def a1c_from_mean(mean_mgdl: float) -> float:
    """Invert ADAG: HbA1c (%) from mean glucose (mg/dl)."""
    return (mean_mgdl + 46.7) / 28.7


def mean_from_a1c(a1c_pct: float) -> float:
    return 28.7 * a1c_pct - 46.7


def recency_weight(age_days: float) -> float:
    if age_days < 0 or age_days > WINDOW_DAYS:
        return 0.0
    return math.exp(-age_days / TAU_DAYS)


def weight_share_last_30_days() -> float:
    """Fraction of the total weight that falls in the last 30 days (continuous)."""
    return (1 - math.exp(-30 / TAU_DAYS)) / (1 - math.exp(-WINDOW_DAYS / TAU_DAYS))


def _normalise(readings: list[dict]) -> list[dict]:
    out = []
    for r in readings:
        tag = r.get("tag", "other")
        if tag not in TAGS:
            raise ValueError(f"Unknown reading tag '{tag}'. Use one of: {', '.join(TAGS)}.")
        unit = r.get("unit", "mg/dl")
        g = to_mgdl(float(r["value"]), unit)
        if not 10 <= g <= 900:
            raise ValueError(f"Reading {r['value']} {unit} is outside the range a glucometer can show.")
        out.append({"t": _to_dt(r["time"]), "g": g, "tag": tag})
    out.sort(key=lambda x: x["t"])
    return out


# ------------------------------------------------------------------ estimate

def raw_estimate(readings: list[dict], as_of: datetime) -> dict:
    """Recency-weighted ADAG estimate from normalised readings up to ``as_of``."""
    used = [r for r in readings if r["t"] <= as_of and (as_of - r["t"]).total_seconds() <= WINDOW_DAYS * 86400]
    if not used:
        return {"n": 0, "estimate_pct": None}
    ws = [recency_weight((as_of - r["t"]).total_seconds() / 86400) for r in used]
    wsum = sum(ws)
    mean = sum(w * r["g"] for w, r in zip(ws, used)) / wsum
    span = (used[-1]["t"] - used[0]["t"]).total_seconds() / 86400
    days = len({r["t"].date() for r in used})
    tag_w = defaultdict(float)
    for w, r in zip(ws, used):
        tag_w[r["tag"]] += w
    fasting_share = (tag_w["fasting"] + tag_w["before_meal"]) / wsum
    last30 = sum(1 for r in used if (as_of - r["t"]).days < 30)
    return {
        "n": len(used), "n_last_30_days": last30, "days_with_readings": days, "span_days": round(span, 1),
        "weighted_mean_mg_dl": mean, "estimate_pct": a1c_from_mean(mean),
        "fasting_share": fasting_share,
        "after_meal_share": tag_w["after_meal"] / wsum,
    }


def _confidence(est: dict) -> str:
    if est["n"] < MIN_READINGS or est["span_days"] < MIN_DAYS_SPAN:
        return "insufficient"
    if est["n"] >= 40 and est["span_days"] >= 30 and est["n_last_30_days"] >= 20:
        return "good"
    return "fair"


def calibrate(readings: list[dict], labs: list[dict]) -> dict:
    """Compare each lab HbA1c to the raw estimate at its date; derive a personal offset."""
    pairs = []
    for lab in sorted(labs, key=lambda x: _to_dt(x["date"])):
        when = _to_dt(lab["date"])
        est = raw_estimate(readings, when)
        if est["estimate_pct"] is None or est["n"] < MIN_READINGS:
            pairs.append({"date": when.date().isoformat(), "lab_pct": lab["hba1c_pct"], "estimate_pct": None,
                          "gap_pct": None, "usable": False})
            continue
        gap = lab["hba1c_pct"] - est["estimate_pct"]
        pairs.append({"date": when.date().isoformat(), "lab_pct": lab["hba1c_pct"],
                      "estimate_pct": round(est["estimate_pct"], 2), "gap_pct": round(gap, 2), "usable": True})
    usable = [p for p in pairs if p["usable"]]
    # Weight the most recent comparisons most (1, 1/2, 1/4) and use at most three.
    recent = usable[-3:][::-1]
    offset = None
    if recent:
        w = [0.5 ** i for i in range(len(recent))]
        offset = sum(wi * p["gap_pct"] for wi, p in zip(w, recent)) / sum(w)
    big = [p for p in usable if abs(p["gap_pct"]) >= GAP_FLAG_PCT]
    persistent = (len(usable) >= 2 and len(big) >= 2
                  and len({math.copysign(1, p["gap_pct"]) for p in big}) == 1)
    single = bool(usable) and abs(usable[-1]["gap_pct"]) >= GAP_FLAG_PCT and not persistent
    direction = None
    if persistent or single:
        direction = "lab_higher" if (big or usable)[-1]["gap_pct"] > 0 else "lab_lower"
    return {"comparisons": pairs, "offset_pct": None if offset is None else round(offset, 2),
            "n_used": len(recent), "persistent_gap": persistent, "single_gap": single, "gap_direction": direction}


def _disagreement_flag(cal: dict) -> dict | None:
    if not (cal["persistent_gap"] or cal["single_gap"]):
        return None
    lower = cal["gap_direction"] == "lab_lower"
    causes = (
        ["sickle cell trait or another haemoglobin variant", "anaemia from blood loss or red-cell breakdown",
         "chronic kidney disease", "pregnancy", "a recent blood transfusion"]
        if lower else
        ["iron-deficiency anaemia", "chronic kidney disease", "a haemoglobin variant", "few readings after meals"]
    )
    if cal["persistent_gap"]:
        return {
            "code": "lab_gap_persistent", "severity": "warn",
            "title": "Your lab HbA1c and the estimate keep disagreeing",
            "message": ("Your lab HbA1c has been " + ("lower" if lower else "higher") +
                        " than the estimate from your readings more than once. This can happen with "
                        + ", ".join(causes) + ". Please show this to your clinician; the lab test or the "
                        "estimate may not reflect your sugar levels well."),
            "action": "Discuss with your clinician.", "params": {"direction": cal["gap_direction"]},
        }
    return {
        "code": "lab_gap_single", "severity": "info",
        "title": "Your latest lab HbA1c differs from the estimate",
        "message": ("Your latest lab result is more than 1 percentage point " + ("lower" if lower else "higher") +
                    " than the estimate. The estimate has been adjusted to your lab. If this keeps happening, "
                    "ask your clinician about conditions that affect HbA1c such as " + ", ".join(causes[:3]) + "."),
        "action": "Keep logging and recheck at your next lab test.", "params": {"direction": cal["gap_direction"]},
    }


# ------------------------------------------------------------------ patterns

def pattern_flags(readings: list[dict], as_of: datetime, days: int = 14) -> list[dict]:
    """Safety and pattern flags. Every treatment-related flag says only: dose review with clinician."""
    since = as_of - timedelta(days=days)
    recent = [r for r in readings if since < r["t"] <= as_of]
    flags: list[dict] = []

    very_low = [r for r in recent if r["g"] < VERY_LOW]
    low = [r for r in recent if r["g"] < LOW]
    if low:
        flags.append({
            "code": "lows", "severity": "danger" if very_low else "warn",
            "title": "Low sugar readings" if not very_low else "Very low sugar readings",
            "message": (f"{len(low)} reading(s) below 70 mg/dl (3.9 mmol/l) in the last {days} days"
                        + (f", {len(very_low)} below 54 mg/dl (3.0 mmol/l)" if very_low else "") +
                        ". Lows can be dangerous. Follow the low-sugar plan your clinician gave you."),
            "action": DOSE_REVIEW, "params": {"n": len(low), "n_very_low": len(very_low), "days": days},
        })

    week = as_of - timedelta(days=7)
    fasting_days = defaultdict(list)
    for r in recent:
        if r["tag"] == "fasting" and r["t"] > week:
            fasting_days[r["t"].date()].append(r["g"])
    high_days = sorted(d for d, gs in fasting_days.items() if min(gs) > HIGH_FASTING)
    if len(high_days) >= 3:
        flags.append({
            "code": "high_fasting", "severity": "warn",
            "title": "High morning (fasting) readings on several days",
            "message": (f"Your fasting reading was above 130 mg/dl (7.2 mmol/l) on {len(high_days)} of the last 7 days."),
            "action": DOSE_REVIEW, "params": {"n_days": len(high_days)},
        })

    spikes = [r for r in recent if r["tag"] == "after_meal" and r["g"] > HIGH_AFTER_MEAL]
    if len(spikes) >= 3:
        flags.append({
            "code": "after_meal_spikes", "severity": "warn",
            "title": "High readings after meals",
            "message": (f"{len(spikes)} after-meal readings were above 180 mg/dl (10 mmol/l) in the last {days} days. "
                        "Note what you ate, and bring this to your clinic visit."),
            "action": DOSE_REVIEW, "params": {"n": len(spikes), "days": days},
        })

    very_high = [r for r in recent if r["g"] >= VERY_HIGH]
    if very_high:
        flags.append({
            "code": "very_high", "severity": "danger",
            "title": "Very high readings",
            "message": (f"{len(very_high)} reading(s) at or above 300 mg/dl (16.7 mmol/l) in the last {days} days. "
                        "If you feel unwell, are vomiting, very thirsty or drowsy, seek care today."),
            "action": "Contact your clinic.", "params": {"n": len(very_high), "days": days},
        })
    return flags


# ------------------------------------------------------------------ summary

def tag_summary(readings: list[dict], as_of: datetime, days: int) -> list[dict]:
    since = as_of - timedelta(days=days)
    out = []
    for tag in TAGS:
        gs = [r["g"] for r in readings if r["tag"] == tag and since < r["t"] <= as_of]
        if not gs:
            continue
        lo, hi = TAG_TARGETS[tag]
        in_t = sum(1 for g in gs if lo <= g <= hi)
        out.append({
            "tag": tag, "label": TAG_LABELS[tag], "n": len(gs),
            "mean_mg_dl": round(sum(gs) / len(gs), 1), "min_mg_dl": round(min(gs), 1), "max_mg_dl": round(max(gs), 1),
            "target_mg_dl": [lo, hi], "in_target_pct": round(100 * in_t / len(gs), 1),
            "below_70": sum(1 for g in gs if g < LOW), "above_target": sum(1 for g in gs if g > hi),
        })
    return out


def analyze(readings: list[dict], labs: list[dict] | None = None, target_pct: float = DEFAULT_TARGET_PCT,
            as_of: str | datetime | None = None, summary_days: int = 14) -> dict:
    labs = labs or []
    rs = _normalise(readings)
    if as_of is not None:
        now = _to_dt(as_of)
    elif rs:
        now = rs[-1]["t"]
    else:
        now = datetime.now()
    for lab in labs:
        if not 3.0 <= float(lab["hba1c_pct"]) <= 20.0:
            raise ValueError("Lab HbA1c must be between 3% and 20%.")

    est = raw_estimate(rs, now)
    conf = _confidence(est) if est["n"] else "insufficient"
    cal = calibrate(rs, labs)
    warnings: list[dict] = []

    estimate = None
    if est["estimate_pct"] is not None and conf != "insufficient":
        raw = est["estimate_pct"]
        adj = raw + (cal["offset_pct"] or 0.0)
        estimate = {
            "raw_pct": round(raw, 2), "calibrated_pct": round(adj, 2) if cal["offset_pct"] is not None else None,
            "value_pct": round(adj, 1), "mmol_mol": round((adj - 2.15) * 10.929, 0),
            "weighted_mean_mg_dl": round(est["weighted_mean_mg_dl"], 1),
            "weighted_mean_mmol_l": round(est["weighted_mean_mg_dl"] / MGDL_PER_MMOLL, 1),
            "confidence": conf, "calibrated": cal["offset_pct"] is not None,
        }
        if est["fasting_share"] >= 0.6:
            warnings.append({
                "code": "mostly_fasting", "severity": "warn",
                "title": "Most readings are fasting or before meals",
                "message": (f"{round(est['fasting_share'] * 100)}% of your recent readings are fasting or before meals. "
                            "Sugar is usually lowest then, so the estimate is probably too low. "
                            "Add some readings 1-2 hours after meals and at bedtime."),
                "params": {"pct": round(est["fasting_share"] * 100)},
            })
        if est["n_last_30_days"] < 8:
            warnings.append({
                "code": "few_recent", "severity": "info",
                "title": "Few readings in the last month",
                "message": "HbA1c depends most on the last 30 days. Add more recent readings to improve the estimate.",
                "params": {"n": est["n_last_30_days"]},
            })
    else:
        warnings.append({
            "code": "insufficient", "severity": "info",
            "title": "Not enough readings yet",
            "message": (f"An estimate needs at least {MIN_READINGS} readings spread over {MIN_DAYS_SPAN} days or more. "
                        f"You have {est['n']} reading(s)" + (f" over {est['span_days']:g} days." if est["n"] else ".")),
            "params": {"n": est["n"], "min_n": MIN_READINGS, "min_days": MIN_DAYS_SPAN},
        })

    gap = _disagreement_flag(cal)
    if gap:
        warnings.append(gap)

    target = {
        "target_pct": target_pct, "default": target_pct == DEFAULT_TARGET_PCT,
        "status": None if estimate is None else ("at_target" if estimate["value_pct"] < target_pct else "above_target"),
        "note": ("The usual treatment target is below 7% (ADA); your clinician may set a different target for you. "
                 "6.5% is the cut-off used to diagnose diabetes, not the treatment target."),
    }

    return {
        "as_of": now.isoformat(timespec="minutes"),
        "n_readings": len(rs),
        "first_reading": rs[0]["t"].isoformat(timespec="minutes") if rs else None,
        "last_reading": rs[-1]["t"].isoformat(timespec="minutes") if rs else None,
        "estimate": estimate,
        "inputs": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in est.items()},
        "calibration": cal,
        "target": target,
        "warnings": warnings,
        "flags": pattern_flags(rs, now, summary_days),
        "by_tag": tag_summary(rs, now, summary_days),
        "summary_days": summary_days,
        "method": {
            "formula": "HbA1c = (weighted mean glucose + 46.7) / 28.7 (ADAG, Nathan 2008), + personal lab offset",
            "window_days": WINDOW_DAYS, "tau_days": TAU_DAYS,
            "share_last_30_days": round(weight_share_last_30_days(), 3),
        },
        "disclaimer": DISCLAIMER,
    }
