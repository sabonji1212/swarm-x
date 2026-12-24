"""
SWARM-X Deep Survivor Medical Care & Multi-Step Cooperative Rescue (bridge/survivor_care.py).

Upgrades survivors from static dots into realistic medical triage cases requiring true
multi-robot teamwork:
  - pinned_rubble    (RED)   : Trapped under concrete debris (debris_pct 100 -> 0).
                               Tech rover clears debris first, then Medic extracts.
  - smoke_inhalation (RED)   : Losing O2 rapidly. Scout Dog drops O2 mask to stabilize
                               vital signs until Medic extracts.
  - critical_trauma  (YELLOW): Elevated heart rate / trauma. Medic performs brief
                               field stabilization before stretcher extraction.
  - mobile_conscious (GREEN) : Conscious victim who walks behind any rover to safety!
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple


CONDITION_PROFILES = [
    {
        "condition": "pinned_rubble",
        "condition_label": "Pinned Under Rubble",
        "triage_tag": "RED",
        "debris_pct": 100.0,
        "o2_pct": 88.0,
        "heart_bpm": 118,
        "needs_tech": True,
        "mobile": False,
    },
    {
        "condition": "smoke_inhalation",
        "condition_label": "Smoke Inhalation (Low O2)",
        "triage_tag": "RED",
        "debris_pct": 0.0,
        "o2_pct": 76.0,
        "heart_bpm": 126,
        "needs_tech": False,
        "mobile": False,
    },
    {
        "condition": "critical_trauma",
        "condition_label": "Trauma — Needs Field Triage",
        "triage_tag": "YELLOW",
        "debris_pct": 0.0,
        "o2_pct": 93.0,
        "heart_bpm": 112,
        "needs_tech": False,
        "mobile": False,
    },
    {
        "condition": "mobile_conscious",
        "condition_label": "Conscious & Mobile (Follows Rover)",
        "triage_tag": "GREEN",
        "debris_pct": 0.0,
        "o2_pct": 97.0,
        "heart_bpm": 92,
        "needs_tech": False,
        "mobile": True,
    },
]


def initialize_survivor_medical_profiles(survivors: List[Dict[str, Any]]) -> None:
    """Attach rich medical vitals & cooperative rescue requirements to each survivor."""
    for idx, sv in enumerate(survivors):
        prof = CONDITION_PROFILES[idx % len(CONDITION_PROFILES)]
        sv.setdefault("condition", prof["condition"])
        sv.setdefault("condition_label", prof["condition_label"])
        sv.setdefault("triage_tag", prof["triage_tag"])
        sv.setdefault("debris_pct", float(prof["debris_pct"]))
        sv.setdefault("o2_pct", float(prof["o2_pct"]))
        sv.setdefault("heart_bpm", int(prof["heart_bpm"]))
        sv.setdefault("o2_stabilized", False)
        sv.setdefault("field_stabilized", not (prof["condition"] == "critical_trauma"))
        sv.setdefault("stabilize_pct", 100.0 if prof["condition"] != "critical_trauma" else 0.0)
        sv.setdefault("mobile", bool(prof["mobile"]))
        sv.setdefault("care_stage", _compute_care_stage(sv))


def _compute_care_stage(sv: Dict[str, Any]) -> str:
    st = str(sv.get("status", "hidden"))
    if st == "rescued":
        return "extracted"
    if st == "carried":
        return "walking_out" if sv.get("mobile") else "extracting"
    if float(sv.get("debris_pct", 0.0)) > 1.0:
        return "clearing_rubble" if sv.get("tech_working") else "awaiting_tech"
    if sv.get("condition") == "smoke_inhalation" and not sv.get("o2_stabilized"):
        return "needs_o2"
    if sv.get("condition") == "critical_trauma" and not sv.get("field_stabilized"):
        return "stabilizing"
    return "ready_for_extract"


def can_medic_extract(sv: Dict[str, Any]) -> bool:
    """Medic can lift survivor onto stretcher once heavy rubble is cleared."""
    return float(sv.get("debris_pct", 0.0)) <= 1.0


def step_survivor_care(
    survivors: List[Dict[str, Any]],
    robots: List[Dict[str, Any]],
    hazards: List[Dict[str, Any]],
    step_count: int,
) -> List[str]:
    """
    Update live survivor vitals, Tech rubble-cutting progress, Scout O2 delivery,
    and Medic field stabilization. Returns short radio/ticker messages on milestones.
    """
    notes: List[str] = []
    for sv in survivors:
        if sv.get("status") == "rescued":
            sv["care_stage"] = "extracted"
            sv["o2_pct"] = min(99.0, round(float(sv.get("o2_pct", 95.0)) + 0.3, 1))
            continue

        sv["tech_working"] = False
        if not sv.get("discovered"):
            continue

        sx, sy = float(sv.get("x", 0.0)), float(sv.get("y", 0.0))
        sfl = int(sv.get("floor", 1))

        # Check nearby active rovers for cooperative treatment
        for rb in robots:
            if not rb.get("active", True) or int(rb.get("floor", 1)) != sfl:
                continue
            d = math.hypot(float(rb["x"]) - sx, float(rb["y"]) - sy)
            u_cls = str(rb.get("unit_class", "scout")).lower()

            # 1) Tech (or any rover at slower rate) clears pinned rubble
            if float(sv.get("debris_pct", 0.0)) > 0.0 and d <= 2.3:
                sv["tech_working"] = True
                rate = 14.0 if u_cls == "tech" else 4.5
                prev_d = float(sv["debris_pct"])
                sv["debris_pct"] = round(max(0.0, prev_d - rate), 1)
                if prev_d > 0.0 and sv["debris_pct"] == 0.0:
                    notes.append(f"RUBBLE CLEARED: R{rb['id']} freed {sv['id']} — ready for Medic extraction!")

            # 2) Scout Dog delivers O2 mask to smoke inhalation victim
            if sv.get("condition") == "smoke_inhalation" and not sv.get("o2_stabilized") and d <= 2.4:
                if u_cls in ("scout", "medic"):
                    sv["o2_stabilized"] = True
                    sv["stabilized_by_scout"] = True
                    sv["o2_pct"] = min(96.0, round(float(sv.get("o2_pct", 76.0)) + 10.0, 1))
                    notes.append(f"O2 STABILIZED: R{rb['id']} ({u_cls.upper()}) delivered emergency oxygen to {sv['id']}!")

            # 3) Medic performs rapid field trauma stabilization
            if sv.get("condition") == "critical_trauma" and not sv.get("field_stabilized") and d <= 2.2:
                if u_cls in ("medic", "scout"):
                    rate = 25.0 if u_cls == "medic" else 12.0
                    sv["stabilize_pct"] = round(min(100.0, float(sv.get("stabilize_pct", 0.0)) + rate), 1)
                    if sv["stabilize_pct"] >= 100.0:
                        sv["field_stabilized"] = True
                        notes.append(f"TRIAGE COMPLETE: R{rb['id']} stabilized {sv['id']} for stretcher transport!")

        # Update live vitals (O2 & heart rate)
        near_smoke = any(
            hz.get("discovered") and not hz.get("extinguished")
            and math.hypot(float(hz["x"]) - sx, float(hz["y"]) - sy) <= float(hz.get("radius_m", 1.2)) + 2.2
            for hz in hazards
        )
        o2 = float(sv.get("o2_pct", 94.0))
        if sv.get("o2_stabilized"):
            o2 = min(98.0, o2 + 0.08)
        elif sv.get("condition") == "smoke_inhalation" or near_smoke:
            o2 = max(42.0, o2 - 0.14)
        sv["o2_pct"] = round(o2, 1)

        base_bpm = 90 if sv.get("o2_stabilized") or sv.get("field_stabilized") else 122
        sv["heart_bpm"] = int(base_bpm + 4 * math.sin(step_count * 0.25 + sx))
        sv["care_stage"] = _compute_care_stage(sv)

    return notes
