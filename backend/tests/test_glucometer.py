import re
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.physiology import glucometer as gm

client = TestClient(app)
NOW = datetime(2026, 12, 8, 21, 0)


def _log(days=30, per_day=(("fasting", 7, 120), ("after_meal", 14, 160), ("bedtime", 21, 140)), end=NOW, unit="mg/dl"):
    out = []
    for d in range(days):
        day = (end - timedelta(days=d)).replace(hour=0, minute=0)
        for tag, hour, value in per_day:
            t = day + timedelta(hours=hour)
            if t <= end:
                out.append({"time": t.isoformat(timespec="minutes"), "value": value, "unit": unit, "tag": tag})
    return out


def test_adag_inversion_round_trips():
    assert gm.a1c_from_mean(154.2) == pytest.approx(7.0, abs=0.01)  # ADAG table: 7% -> 154 mg/dl
    for a1c in (5.0, 6.5, 7.0, 9.0, 12.0):
        assert gm.a1c_from_mean(gm.mean_from_a1c(a1c)) == pytest.approx(a1c)


def test_half_the_weight_is_in_the_last_30_days():
    assert gm.weight_share_last_30_days() == pytest.approx(0.5, abs=0.01)
    assert gm.recency_weight(0) == 1.0
    assert gm.recency_weight(121) == 0.0
    assert gm.recency_weight(10) > gm.recency_weight(60)


def test_constant_glucose_gives_adag_estimate_in_both_units():
    mg = gm.analyze(_log(days=35, per_day=(("fasting", 7, 154.2), ("after_meal", 14, 154.2), ("bedtime", 21, 154.2))), as_of=NOW)
    assert mg["estimate"]["value_pct"] == pytest.approx(7.0, abs=0.05)
    assert mg["estimate"]["confidence"] == "good"
    mm = gm.analyze(_log(per_day=(("fasting", 7, 8.56), ("after_meal", 14, 8.56), ("bedtime", 21, 8.56)), unit="mmol/l"), as_of=NOW)
    assert mm["estimate"]["value_pct"] == pytest.approx(mg["estimate"]["value_pct"], abs=0.05)


def test_recent_readings_count_more():
    old_high = _log(days=30, end=NOW - timedelta(days=60), per_day=(("other", 12, 250),))
    recent_ok = _log(days=30, per_day=(("other", 12, 130),))
    est = gm.analyze(old_high + recent_ok, as_of=NOW)["estimate"]
    simple_mean = gm.a1c_from_mean((250 + 130) / 2)
    assert est["raw_pct"] < simple_mean
    assert est["raw_pct"] > gm.a1c_from_mean(130)


def test_insufficient_readings_give_no_estimate():
    r = gm.analyze(_log(days=2), as_of=NOW)
    assert r["estimate"] is None
    assert any(w["code"] == "insufficient" for w in r["warnings"])


def test_mostly_fasting_warning():
    r = gm.analyze(_log(per_day=(("fasting", 7, 120), ("before_meal", 12, 125))), as_of=NOW)
    assert any(w["code"] == "mostly_fasting" for w in r["warnings"])
    mixed = gm.analyze(_log(), as_of=NOW)
    assert not any(w["code"] == "mostly_fasting" for w in mixed["warnings"])


def test_lab_recalibration_shifts_the_estimate():
    log = _log(days=90)
    raw = gm.analyze(log, as_of=NOW)["estimate"]["raw_pct"]
    lab_date = (NOW - timedelta(days=10)).date().isoformat()
    r = gm.analyze(log, labs=[{"date": lab_date, "hba1c_pct": raw + 0.5}], as_of=NOW)
    assert r["estimate"]["calibrated"]
    assert r["calibration"]["offset_pct"] == pytest.approx(0.5, abs=0.15)
    assert r["estimate"]["value_pct"] == pytest.approx(raw + r["calibration"]["offset_pct"], abs=0.06)
    assert not any(w["code"].startswith("lab_gap") for w in r["warnings"])


def test_persistent_lab_gap_is_flagged_with_causes():
    log = _log(days=110)
    raw = gm.analyze(log, as_of=NOW)["estimate"]["raw_pct"]
    labs = [{"date": (NOW - timedelta(days=d)).date().isoformat(), "hba1c_pct": raw - 1.6} for d in (80, 5)]
    r = gm.analyze(log, labs=labs, as_of=NOW)
    flag = next(w for w in r["warnings"] if w["code"] == "lab_gap_persistent")
    assert r["calibration"]["gap_direction"] == "lab_lower"
    assert "sickle cell" in flag["message"] and "kidney" in flag["message"] and "pregnancy" in flag["message"]


def test_single_lab_gap_is_softer():
    log = _log(days=60)
    raw = gm.analyze(log, as_of=NOW)["estimate"]["raw_pct"]
    r = gm.analyze(log, labs=[{"date": NOW.date().isoformat(), "hba1c_pct": raw + 1.5}], as_of=NOW)
    codes = [w["code"] for w in r["warnings"]]
    assert "lab_gap_single" in codes and "lab_gap_persistent" not in codes


def test_target_defaults_to_seven_not_six_point_five():
    r = gm.analyze(_log(per_day=(("other", 12, 160),)), as_of=NOW)
    assert r["target"]["target_pct"] == 7.0
    assert r["estimate"]["value_pct"] > 7.0 and r["target"]["status"] == "above_target"
    assert "6.5%" in r["target"]["note"] and "diagnose" in r["target"]["note"]
    ok = gm.analyze(_log(per_day=(("other", 12, 160),)), target_pct=7.5, as_of=NOW)
    assert ok["target"]["status"] == "at_target"


def test_pattern_flags_and_no_dose_advice():
    log = _log(days=14, per_day=(("fasting", 7, 150), ("after_meal", 14, 220), ("bedtime", 21, 140)))
    log.append({"time": (NOW - timedelta(days=1, hours=2)).isoformat(timespec="minutes"), "value": 50, "tag": "other"})
    log.append({"time": (NOW - timedelta(hours=3)).isoformat(timespec="minutes"), "value": 320, "tag": "other"})
    r = gm.analyze(log, as_of=NOW)
    codes = {f["code"]: f for f in r["flags"]}
    assert set(codes) == {"lows", "high_fasting", "after_meal_spikes", "very_high"}
    assert codes["lows"]["severity"] == "danger"
    for code in ("lows", "high_fasting", "after_meal_spikes"):
        assert codes[code]["action"] == "Needs a dose review with your clinician."
    text = " ".join(f"{f['title']} {f['message']} {f['action']}" for f in r["flags"] + r["warnings"]).lower()
    assert not re.search(r"\b(units?|iu)\b", text)
    assert "increase" not in text and "decrease" not in text and "reduce your" not in text


def test_no_flags_when_in_target():
    r = gm.analyze(_log(days=14, per_day=(("fasting", 7, 110), ("after_meal", 14, 150))), as_of=NOW)
    assert r["flags"] == []


def test_tag_summary_targets():
    r = gm.analyze(_log(days=14, per_day=(("fasting", 7, 140), ("after_meal", 14, 150))), as_of=NOW)
    by = {t["tag"]: t for t in r["by_tag"]}
    assert by["fasting"]["target_mg_dl"] == [80.0, 130.0] and by["fasting"]["in_target_pct"] == 0.0
    assert by["after_meal"]["in_target_pct"] == 100.0


def test_api_endpoint_and_validation():
    body = {"readings": _log(days=20), "labs": [], "as_of": NOW.isoformat()}
    res = client.post("/api/glucometer/analyze", json=body)
    assert res.status_code == 200, res.text
    assert res.json()["estimate"]["value_pct"] > 5
    bad = client.post("/api/glucometer/analyze", json={"readings": [{"time": "2026-12-01T07:00", "value": 100, "tag": "lunch"}]})
    assert bad.status_code == 422
    bad_date = client.post("/api/glucometer/analyze", json={"readings": [{"time": "yesterday!", "value": 100}]})
    assert bad_date.status_code in (400, 422)
