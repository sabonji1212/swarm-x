"""
SWARM-X Architectural Floorplan Engine (Sprint 0).

Pipeline:
  Room Program -> Layout Solver -> Doors & Corridor Spines -> Disaster Damage Pass
  -> Realistic Victim Placement -> Building-Code Validator & Realism Scorecard

Builds real-scale (60m-130m+) architecturally coherent disaster twins + 5 built-in
Flagship Facilities for immediate simulation and pre-incident mission planning.
"""

from collections import deque
import math
import random
from typing import Any, Dict, List, Optional, Tuple


FLAGSHIP_META: List[Dict[str, Any]] = [
    {
        "id": "hospital_trauma",
        "title": "St. Jude Trauma Hospital Wing",
        "subtitle": "ER, ICU Wards, Surgical Suites & Radiology Lead Vault",
        "building_type": "hospital",
        "default_half_size_m": 50.0,
        "span_label": "100m x 100m",
        "default_damage": "earthquake",
        "default_time": "night",
        "default_edge": "west",
        "description": "Central triage spine corridor feeding ER trauma bays, twin ICU wards, sterile OR suites, pharmacy, stairwells, and a lead-shielded radiology vault.",
    },
    {
        "id": "metro_concourse",
        "title": "Metro Central Subway Concourse",
        "subtitle": "Ticket Hall, Twin Rail Platforms & Service Tunnels",
        "building_type": "metro",
        "default_half_size_m": 55.0,
        "span_label": "110m x 110m",
        "default_damage": "chemical_leak",
        "default_time": "evacuation",
        "default_edge": "west",
        "description": "Upper ticketing hall, transfer gates, north and south rail platforms with structural column colonnades, station control, sealed HV vault, and ventilation tunnel.",
    },
    {
        "id": "logistics_hub",
        "title": "Apex Automated Fulfillment Hub",
        "subtitle": "Loading Docks, High-Bay Racking Aisles & Cold Storage",
        "building_type": "warehouse",
        "default_half_size_m": 60.0,
        "span_label": "120m x 120m",
        "default_damage": "fire",
        "default_time": "day",
        "default_edge": "west",
        "description": "Freight loading apron, shipping & QA offices, six structured pallet-racking aisles with wide forklift cross-aisles, battery bay, and sealed cold-storage vault.",
    },
    {
        "id": "commercial_mall",
        "title": "Grand Central Commercial Mall",
        "subtitle": "Ring Promenade, Central Atrium & 4 Corner Anchor Stores",
        "building_type": "mall",
        "default_half_size_m": 50.0,
        "span_label": "100m x 100m",
        "default_damage": "earthquake",
        "default_time": "day",
        "default_edge": "south",
        "description": "Column-ringed central atrium surrounded by wide promenades, four major corner retail anchors, food court seating hall, service wing, and sealed security vault.",
    },
    {
        "id": "research_campus",
        "title": "Subterranean Research Campus",
        "subtitle": "Decontamination Airlock, Cleanroom Ring & Reactor Core",
        "building_type": "campus",
        "default_half_size_m": 45.0,
        "span_label": "90m x 90m",
        "default_damage": "blast",
        "default_time": "day",
        "default_edge": "west",
        "description": "Hardened blast airlock feeding a four-quadrant ring corridor connecting bio, robotics, chemistry, and optics labs around a sealed central containment core.",
    },
]


def _r2(val: float) -> float:
    return round(float(val), 2)


def _seg(x1: float, y1: float, x2: float, y2: float, thick: float = 0.28, kind: str = "wall") -> Dict[str, Any]:
    # Constant real-world wall thickness (0.24-0.34m for walls, up to 0.44m for furniture/pillars)
    max_t = 0.34 if kind == "wall" else 0.44
    return {
        "x1": _r2(x1),
        "y1": _r2(y1),
        "x2": _r2(x2),
        "y2": _r2(y2),
        "thickness": _r2(max(0.22, min(max_t, thick))),
        "kind": kind if kind in ("wall", "obstacle") else "wall",
    }


def _wall_with_doors(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    doors: List[Tuple[float, float]],
    thick: float = 0.28,
) -> List[Dict[str, Any]]:
    """Split a straight horizontal or vertical wall by leaving clean door gaps (t in 0..1 or world coord)."""
    dx = x2 - x1
    dy = y2 - y1
    length = math.hypot(dx, dy)
    if length < 0.35:
        return []
    if not doors:
        return [_seg(x1, y1, x2, y2, thick, "wall")]

    # Convert (center_pos_world, width_m) along segment direction into [u0, u1] intervals
    ux = dx / length
    uy = dy / length
    gaps: List[Tuple[float, float]] = []
    for pos_coord, width_m in doors:
        # Infer projection t along segment depending on orientation
        if abs(dx) >= abs(dy):
            t = (pos_coord - x1) / dx if abs(dx) > 1e-6 else 0.5
        else:
            t = (pos_coord - y1) / dy if abs(dy) > 1e-6 else 0.5
        dist_along = t * length
        hw = max(0.85, float(width_m) * 0.5)
        g0 = max(0.0, dist_along - hw)
        g1 = min(length, dist_along + hw)
        if g1 - g0 >= 0.4:
            gaps.append((g0, g1))

    gaps.sort()
    merged: List[Tuple[float, float]] = []
    for g0, g1 in gaps:
        if not merged or g0 > merged[-1][1] + 0.15:
            merged.append((g0, g1))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], g1))

    out: List[Dict[str, Any]] = []
    cur = 0.0
    for g0, g1 in merged:
        if g0 - cur >= 0.35:
            out.append(_seg(x1 + ux * cur, y1 + uy * cur, x1 + ux * g0, y1 + uy * g0, thick, "wall"))
        cur = max(cur, g1)
    if length - cur >= 0.35:
        out.append(_seg(x1 + ux * cur, y1 + uy * cur, x2, y2, thick, "wall"))
    return out


def _add_room(
    rooms: List[Dict[str, Any]],
    walls: List[Dict[str, Any]],
    rid: str,
    name: str,
    role: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    doors_spec: Optional[List[Tuple[str, float, float]]] = None,
    sealed: bool = False,
    skip_edges: Optional[Tuple[str, ...]] = None,
    thick: float = 0.28,
) -> None:
    """Register a clean named rectangular room and emit its walls with real doorways."""
    x_lo, x_hi = min(x1, x2), max(x1, x2)
    y_lo, y_hi = min(y1, y2), max(y1, y2)
    skips = set(skip_edges or ())
    doors_by_edge: Dict[str, List[Tuple[float, float]]] = {"north": [], "south": [], "west": [], "east": []}
    door_objs: List[Dict[str, Any]] = []

    if not sealed and doors_spec:
        for edge, coord, width in doors_spec:
            e = edge.lower()
            if e in doors_by_edge:
                doors_by_edge[e].append((coord, width))
                dx_c = coord if e in ("north", "south") else (x_lo if e == "west" else x_hi)
                dy_c = coord if e in ("west", "east") else (y_hi if e == "north" else y_lo)
                door_objs.append({"edge": e, "x": _r2(dx_c), "y": _r2(dy_c), "width_m": _r2(width)})

    if "north" not in skips:
        walls.extend(_wall_with_doors(x_lo, y_hi, x_hi, y_hi, doors_by_edge["north"], thick))
    if "south" not in skips:
        walls.extend(_wall_with_doors(x_lo, y_lo, x_hi, y_lo, doors_by_edge["south"], thick))
    if "west" not in skips:
        walls.extend(_wall_with_doors(x_lo, y_lo, x_lo, y_hi, doors_by_edge["west"], thick))
    if "east" not in skips:
        walls.extend(_wall_with_doors(x_hi, y_lo, x_hi, y_hi, doors_by_edge["east"], thick))

    rooms.append({
        "id": rid,
        "name": name,
        "role": role,
        "x1": _r2(x_lo),
        "y1": _r2(y_lo),
        "x2": _r2(x_hi),
        "y2": _r2(y_hi),
        "cx": _r2((x_lo + x_hi) * 0.5),
        "cy": _r2((y_lo + y_hi) * 0.5),
        "sealed": bool(sealed),
        "doors": door_objs,
    })


def _add_column_grid(walls: List[Dict[str, Any]], xs: List[float], ys: List[float], size: float = 0.40) -> None:
    """Add crisp architectural structural columns."""
    hs = max(0.22, size * 0.5)
    for px in xs:
        for py in ys:
            walls.append(_seg(px - hs, py, px + hs, py, thick=max(0.26, min(0.45, size)), kind="obstacle"))


def _entry_clearance_box(half_m: float, edge: str, off: float) -> Tuple[float, float, float]:
    clear_r = max(2.8, min(6.0, half_m * 0.14))
    inset = min(3.0, max(1.4, half_m * 0.08))
    e = (edge or "west").lower()
    if e == "west":
        return (-half_m + inset, off, clear_r)
    if e == "east":
        return (half_m - inset, off, clear_r)
    if e == "south":
        return (off, -half_m + inset, clear_r)
    return (off, half_m - inset, clear_r)


def _segment_dist_pt(seg: Dict[str, Any], px: float, py: float) -> float:
    x1, y1, x2, y2 = float(seg["x1"]), float(seg["y1"]), float(seg["x2"]), float(seg["y2"])
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-8:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _rotate_spec_for_entry(
    walls: List[Dict[str, Any]],
    rooms: List[Dict[str, Any]],
    half_m: float,
    target_edge: str,
    native_edge: str = "west",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Rotate normalized layout coordinates so the architectural main lobby/entry faces target_edge.
    Note: (x, y) -> (y, -x) is a 90deg clockwise rotation: west -> north -> east -> south.
    """
    order = {"west": 0, "north": 1, "east": 2, "south": 3}
    steps = (order.get(target_edge.lower(), 0) - order.get(native_edge.lower(), 0)) % 4
    if steps == 0:
        return walls, rooms

    def _rot_pt(x: float, y: float) -> Tuple[float, float]:
        rx, ry = x, y
        for _ in range(steps):
            rx, ry = ry, -rx
        return _r2(rx), _r2(ry)

    new_walls = []
    for w in walls:
        nx1, ny1 = _rot_pt(w["x1"], w["y1"])
        nx2, ny2 = _rot_pt(w["x2"], w["y2"])
        new_walls.append(_seg(nx1, ny1, nx2, ny2, w["thickness"], w["kind"]))

    new_rooms = []
    for rm in rooms:
        p1x, p1y = _rot_pt(rm["x1"], rm["y1"])
        p2x, p2y = _rot_pt(rm["x2"], rm["y2"])
        rcx, rcy = _rot_pt(rm["cx"], rm["cy"])
        new_doors = []
        for d in rm.get("doors", []):
            dx, dy = _rot_pt(d["x"], d["y"])
            new_doors.append({"edge": d["edge"], "x": dx, "y": dy, "width_m": d["width_m"]})
        new_rooms.append({
            **rm,
            "x1": min(p1x, p2x),
            "y1": min(p1y, p2y),
            "x2": max(p1x, p2x),
            "y2": max(p1y, p2y),
            "cx": rcx,
            "cy": rcy,
            "doors": new_doors,
        })
    return new_walls, new_rooms


def _clear_entry_threshold(
    walls: List[Dict[str, Any]],
    half_m: float,
    edge: str,
    off: float,
) -> List[Dict[str, Any]]:
    """Drop any interior segment intruding into the entrance doorway arrival fan so rovers never wedge."""
    ex, ey, clear_r = _entry_clearance_box(half_m, edge, off)
    return [w for w in walls if _segment_dist_pt(w, ex, ey) >= clear_r * 0.92]


def _flip_y_spec(walls: List[Dict[str, Any]], rooms: List[Dict[str, Any]]) -> None:
    for w in walls:
        w["y1"], w["y2"] = _r2(-w["y1"]), _r2(-w["y2"])
    for rm in rooms:
        y_a, y_b = _r2(-rm["y1"]), _r2(-rm["y2"])
        rm["y1"], rm["y2"], rm["cy"] = min(y_a, y_b), max(y_a, y_b), _r2(-rm["cy"])
        for d in rm["doors"]:
            d["y"] = _r2(-d["y"])


# ==============================================================================
# 8 DIVERSE ARCHITECTURAL ARCHETYPES (Normalized to [-H, +H])
# ==============================================================================

def _build_hospital_trauma(h: float, rng: random.Random, flip_y: bool = False) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Tuple[float, float]]:
    """Trauma Hospital Wing: open Reception Lobby, spine corridor, ER bays, ICU wards, OR suites, Radiology Vault."""
    def u(frac: float) -> float:
        return _r2(frac * h)

    door_w = max(2.4, min(4.6, h * 0.105))
    thick = 0.28 if h >= 25.0 else 0.22
    rooms: List[Dict[str, Any]] = []
    walls: List[Dict[str, Any]] = []

    spine_shift = rng.uniform(-0.04, 0.04)
    bay_split = rng.uniform(-0.05, 0.06)

    # Open West Reception & Triage Lobby (skip_edges=("west",) prevents narrow vestibule choke!)
    _add_room(rooms, walls, "lobby", "Reception & Triage Lobby", "lobby", u(-0.95), u(-0.34), u(-0.46), u(0.34),
              doors_spec=[("east", u(spine_shift), door_w * 1.45), ("north", u(-0.70), door_w * 1.1), ("south", u(-0.70), door_w * 1.1)],
              skip_edges=("west",), thick=thick)
    _add_room(rooms, walls, "stair_nw", "North-West Stairwell", "stairwell", u(-0.92), u(0.46), u(-0.50), u(0.92),
              doors_spec=[("south", u(-0.70), door_w), ("east", u(0.68), door_w)], thick=thick)
    _add_room(rooms, walls, "ambulance_wait", "Ambulance Gear Bay", "office", u(-0.92), u(-0.92), u(-0.50), u(-0.46),
              doors_spec=[("north", u(-0.70), door_w), ("east", u(-0.68), door_w)], thick=thick)

    # North medical wing (ER Trauma 1, ER Trauma 2, ICU Ward A, Pharmacy)
    y_top_lo = u(0.15 + spine_shift)
    y_top_hi = u(0.92)
    x_er1_hi = u(0.02 + bay_split)
    x_er2_lo = u(0.08 + bay_split)
    _add_room(rooms, walls, "er_1", "ER Trauma Bay 1", "trauma", u(-0.38), y_top_lo, x_er1_hi, y_top_hi,
              doors_spec=[("south", u(-0.18), door_w), ("east", u(0.55), door_w)], thick=thick)
    _add_room(rooms, walls, "er_2", "ER Trauma Bay 2", "trauma", x_er2_lo, y_top_lo, u(0.50), y_top_hi,
              doors_spec=[("south", u(0.29), door_w), ("west", u(0.55), door_w)], thick=thick)
    _add_room(rooms, walls, "icu_a", "ICU Ward A", "ward", u(0.56), y_top_lo, u(0.92), u(0.56),
              doors_spec=[("south", u(0.74), door_w), ("west", u(0.35), door_w)], thick=thick)
    _add_room(rooms, walls, "pharmacy", "Clean Pharmacy & Lab", "lab", u(0.56), u(0.62), u(0.92), y_top_hi,
              doors_spec=[("west", u(0.76), door_w)], thick=thick)

    # South wing (Surgical Suite 1 & 2, ICU Ward B, Sealed Radiology Lead Vault)
    y_bot_lo = u(-0.92)
    y_bot_hi = u(-0.15 + spine_shift)
    _add_room(rooms, walls, "or_1", "Surgical Suite 1", "ward", u(-0.38), y_bot_lo, x_er1_hi, y_bot_hi,
              doors_spec=[("north", u(-0.18), door_w)], thick=thick)
    _add_room(rooms, walls, "icu_b", "ICU Ward B", "ward", x_er2_lo, u(-0.56), u(0.50), y_bot_hi,
              doors_spec=[("north", u(0.29), door_w), ("east", u(-0.35), door_w)], thick=thick)
    _add_room(rooms, walls, "radiology_vault", "Radiology Lead Vault", "vault", x_er2_lo, y_bot_lo, u(0.46), u(-0.62),
              doors_spec=[], sealed=True, thick=thick)
    _add_room(rooms, walls, "or_2", "Surgical Suite 2", "ward", u(0.56), y_bot_lo, u(0.92), y_bot_hi,
              doors_spec=[("north", u(0.74), door_w), ("west", u(-0.35), door_w)], thick=thick)

    nw_len = max(1.6, h * 0.13)
    walls.append(_seg(u(0.22) - nw_len * 0.5, u(spine_shift), u(0.22) + nw_len * 0.5, u(spine_shift), thick=max(0.32, h * 0.015), kind="obstacle"))

    for bx, by in [(u(-0.18), u(0.56)), (u(0.29), u(0.56)), (u(0.74), u(0.36)), (u(-0.18), u(-0.56)), (u(0.74), u(-0.56))]:
        bed_w = max(0.9, h * 0.075)
        walls.append(_seg(bx - bed_w * 0.5, by, bx + bed_w * 0.5, by, thick=max(0.28, h * 0.012), kind="obstacle"))

    if flip_y:
        _flip_y_spec(walls, rooms)

    return walls, rooms, (u(0.34), u(0.02))


def _build_metro_concourse(h: float, rng: random.Random, flip_y: bool = False) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Tuple[float, float]]:
    """Metro Subway Concourse: Open Ticket Hall, North/South Rail Platforms, Control Room, Traction Vault."""
    def u(frac: float) -> float:
        return _r2(frac * h)

    door_w = max(2.8, min(5.0, h * 0.12))
    thick = 0.28 if h >= 25.0 else 0.22
    rooms: List[Dict[str, Any]] = []
    walls: List[Dict[str, Any]] = []

    ctrl_shift = rng.uniform(-0.08, 0.06)

    # Open West Ticket Hall & Turnstile Concourse
    _add_room(rooms, walls, "ticket_hall", "Ticket & Turnstile Hall", "concourse", u(-0.95), u(-0.40), u(-0.46), u(0.40),
              doors_spec=[("east", u(-0.18), door_w * 1.15), ("east", u(0.18), door_w * 1.15), ("north", u(-0.68), door_w), ("south", u(-0.68), door_w)],
              skip_edges=("west",), thick=thick)

    _add_room(rooms, walls, "plat_north", "Northbound Rail Platform", "platform", u(-0.36), u(0.38), u(0.88), u(0.92),
              doors_spec=[("south", u(-0.12), door_w * 1.25), ("south", u(0.28), door_w * 1.25), ("south", u(0.66), door_w * 1.25), ("west", u(0.65), door_w)], thick=thick)
    _add_room(rooms, walls, "plat_south", "Southbound Rail Platform", "platform", u(-0.36), u(-0.92), u(0.88), u(-0.38),
              doors_spec=[("north", u(-0.12), door_w * 1.25), ("north", u(0.28), door_w * 1.25), ("north", u(0.66), door_w * 1.25), ("west", u(-0.65), door_w)], thick=thick)

    _add_room(rooms, walls, "control_rm", "Station Control Room", "office", u(-0.28 + ctrl_shift), u(-0.18), u(0.08 + ctrl_shift), u(0.18),
              doors_spec=[("west", 0.0, door_w), ("east", 0.0, door_w)], thick=thick)
    _add_room(rooms, walls, "elec_vault", "HV Traction Vault", "vault", u(0.26 + ctrl_shift * 0.5), u(-0.18), u(0.56 + ctrl_shift * 0.5), u(0.18),
              doors_spec=[], sealed=True, thick=thick)
    _add_room(rooms, walls, "vent_east", "Ventilation & Service Bay", "corridor", u(0.68), u(-0.22), u(0.94), u(0.22),
              doors_spec=[("west", 0.0, door_w), ("north", u(0.80), door_w), ("south", u(0.80), door_w)], thick=thick)

    _add_room(rooms, walls, "exit_nw", "North-West Subway Exit", "stairwell", u(-0.92), u(0.52), u(-0.46), u(0.92),
              doors_spec=[("south", u(-0.68), door_w), ("east", u(0.72), door_w)], thick=thick)
    _add_room(rooms, walls, "exit_sw", "South-West Subway Exit", "stairwell", u(-0.92), u(-0.92), u(-0.46), u(-0.52),
              doors_spec=[("north", u(-0.68), door_w), ("east", u(-0.72), door_w)], thick=thick)

    col_xs = [u(-0.20), u(0.10), u(0.40), u(0.70)]
    _add_column_grid(walls, col_xs, [u(0.66), u(-0.66)], size=max(0.32, h * 0.015))
    for ty in (u(-0.26), u(0.26)):
        walls.append(_seg(u(-0.54), ty, u(-0.48), ty, thick=max(0.26, h * 0.01), kind="obstacle"))

    if flip_y:
        _flip_y_spec(walls, rooms)

    return walls, rooms, (u(0.14), u(0.28))


def _build_logistics_hub(h: float, rng: random.Random, flip_y: bool = False) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Tuple[float, float]]:
    """Logistics Fulfillment Center: Open Loading Dock, Offices, Cold Vault, Structured Pallet Racking."""
    def u(frac: float) -> float:
        return _r2(frac * h)

    door_w = max(2.8, min(5.0, h * 0.12))
    thick = 0.28 if h >= 25.0 else 0.22
    rooms: List[Dict[str, Any]] = []
    walls: List[Dict[str, Any]] = []

    aisle_shift = rng.uniform(-0.04, 0.04)

    _add_room(rooms, walls, "loading_dock", "Loading Dock Apron", "lobby", u(-0.95), u(-0.34), u(-0.48), u(0.34),
              doors_spec=[("east", u(aisle_shift), door_w * 1.45), ("north", u(-0.70), door_w * 1.1), ("south", u(-0.70), door_w * 1.1)],
              skip_edges=("west",), thick=thick)
    _add_room(rooms, walls, "dispatch_office", "Dispatch & Control Office", "office", u(-0.92), u(0.46), u(-0.48), u(0.92),
              doors_spec=[("south", u(-0.70), door_w), ("east", u(0.68), door_w)], thick=thick)
    _add_room(rooms, walls, "cold_vault", "Cold-Storage Sealed Vault", "vault", u(-0.92), u(-0.92), u(-0.50), u(-0.46),
              doors_spec=[], sealed=True, thick=thick)

    _add_room(rooms, walls, "rack_north", "High-Bay Racking North", "aisle", u(-0.38), u(0.15 + aisle_shift), u(0.56), u(0.92),
              doors_spec=[("south", u(-0.10), door_w * 1.4), ("south", u(0.32), door_w * 1.4), ("west", u(0.54), door_w * 1.2), ("east", u(0.54), door_w * 1.2)], thick=thick)
    _add_room(rooms, walls, "rack_south", "High-Bay Racking South", "aisle", u(-0.38), u(-0.92), u(0.56), u(-0.15 + aisle_shift),
              doors_spec=[("north", u(-0.10), door_w * 1.4), ("north", u(0.32), door_w * 1.4), ("west", u(-0.54), door_w * 1.2), ("east", u(-0.54), door_w * 1.2)], thick=thick)

    _add_room(rooms, walls, "pack_line", "Automated Packing Line", "aisle", u(0.64), u(0.15 + aisle_shift), u(0.92), u(0.92),
              doors_spec=[("west", u(0.54), door_w), ("south", u(0.78), door_w)], thick=thick)
    _add_room(rooms, walls, "charge_bay", "AGV Battery & QA Wing", "office", u(0.64), u(-0.92), u(0.92), u(-0.15 + aisle_shift),
              doors_spec=[("west", u(-0.54), door_w), ("north", u(0.78), door_w)], thick=thick)

    shelf_thick = max(0.30, min(0.45, h * 0.012))
    rack_xs = [u(-0.22), u(0.02), u(0.26), u(0.44)] if not rng.choice([True, False]) else [u(-0.26), u(-0.04), u(0.18), u(0.42)]
    for rx in rack_xs:
        walls.append(_seg(rx, u(0.28), rx, u(0.50), thick=shelf_thick, kind="obstacle"))
        walls.append(_seg(rx, u(0.64), rx, u(0.84), thick=shelf_thick, kind="obstacle"))
        walls.append(_seg(rx, u(-0.50), rx, u(-0.28), thick=shelf_thick, kind="obstacle"))
        walls.append(_seg(rx, u(-0.84), rx, u(-0.64), thick=shelf_thick, kind="obstacle"))

    if flip_y:
        _flip_y_spec(walls, rooms)

    return walls, rooms, (u(0.16), u(aisle_shift))


def _build_commercial_mall(h: float, rng: random.Random, flip_y: bool = False) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Tuple[float, float]]:
    """Commercial Mall: Open Promenades, Central Glass Atrium, 4 Corner Anchor Stores, Security Vault opposite entry."""
    def u(frac: float) -> float:
        return _r2(frac * h)

    door_w = max(2.8, min(5.2, h * 0.12))
    thick = 0.28 if h >= 25.0 else 0.22
    rooms: List[Dict[str, Any]] = []
    walls: List[Dict[str, Any]] = []

    atr_r = rng.uniform(0.20, 0.25)

    _add_room(rooms, walls, "anchor_nw", "North-West Apparel Anchor", "retail", u(-0.92), u(0.32), u(-0.34), u(0.92),
              doors_spec=[("south", u(-0.62), door_w), ("east", u(0.62), door_w)], thick=thick)
    _add_room(rooms, walls, "anchor_ne", "North-East Tech Megastore", "retail", u(0.34), u(0.32), u(0.92), u(0.92),
              doors_spec=[("south", u(0.62), door_w), ("west", u(0.62), door_w)], thick=thick)
    _add_room(rooms, walls, "anchor_sw", "South-West Market Hall", "retail", u(-0.92), u(-0.92), u(-0.34), u(-0.32),
              doors_spec=[("north", u(-0.62), door_w), ("east", u(-0.62), door_w)], thick=thick)
    _add_room(rooms, walls, "food_court", "Food Court & Seating Wing", "retail", u(0.34), u(-0.92), u(0.92), u(-0.32),
              doors_spec=[("north", u(0.62), door_w), ("west", u(-0.62), door_w)], thick=thick)

    _add_room(rooms, walls, "atrium", "Grand Central Atrium", "atrium", u(-atr_r), u(-atr_r), u(atr_r), u(atr_r),
              doors_spec=[("west", 0.0, door_w * 1.15), ("east", 0.0, door_w * 1.15), ("north", 0.0, door_w * 1.15), ("south", 0.0, door_w * 1.15)], thick=thick)

    # Vault placed on far East wing (now rotates safely away from South/West entry!)
    _add_room(rooms, walls, "sec_vault", "Bank & Security Vault", "vault", u(0.66), u(-0.18), u(0.92), u(0.18),
              doors_spec=[], sealed=True, thick=thick)

    _add_column_grid(walls, [u(-0.64), u(0.64)], [u(-0.12), u(0.12)], size=max(0.32, h * 0.015))
    for fx, fy in [(u(-0.64), u(0.62)), (u(0.64), u(0.62)), (u(-0.64), u(-0.62)), (u(0.64), u(-0.62))]:
        fw = max(1.2, h * 0.09)
        walls.append(_seg(fx - fw * 0.5, fy, fx + fw * 0.5, fy, thick=max(0.28, h * 0.013), kind="obstacle"))

    if flip_y:
        _flip_y_spec(walls, rooms)

    return walls, rooms, (u(0.0), u(0.30))


def _build_research_campus(h: float, rng: random.Random, flip_y: bool = False) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Tuple[float, float]]:
    """Subterranean Research Campus: Open Decon Airlock, Ring Corridor, 4 Cleanroom Labs & Sealed Central Reactor."""
    def u(frac: float) -> float:
        return _r2(frac * h)

    door_w = max(2.4, min(4.6, h * 0.105))
    thick = 0.28 if h >= 25.0 else 0.22
    rooms: List[Dict[str, Any]] = []
    walls: List[Dict[str, Any]] = []

    core_r = rng.uniform(0.18, 0.24)

    _add_room(rooms, walls, "airlock", "Decontamination Airlock", "lobby", u(-0.95), u(-0.26), u(-0.54), u(0.26),
              doors_spec=[("east", 0.0, door_w * 1.4), ("north", u(-0.74), door_w * 1.1), ("south", u(-0.74), door_w * 1.1)],
              skip_edges=("west",), thick=thick)

    _add_room(rooms, walls, "reactor_core", "Sealed Reactor Containment Core", "vault", u(-core_r), u(-core_r), u(core_r), u(core_r),
              doors_spec=[], sealed=True, thick=thick)

    _add_room(rooms, walls, "lab_bio", "Bio-Containment Lab NW", "lab", u(-0.92), u(0.36), u(-0.10), u(0.92),
              doors_spec=[("south", u(-0.48), door_w), ("east", u(0.64), door_w)], thick=thick)
    _add_room(rooms, walls, "lab_rob", "Autonomous Robotics Lab NE", "lab", u(0.10), u(0.36), u(0.92), u(0.92),
              doors_spec=[("south", u(0.48), door_w), ("west", u(0.64), door_w)], thick=thick)
    _add_room(rooms, walls, "lab_chem", "Chemical Synthesis Lab SW", "lab", u(-0.92), u(-0.92), u(-0.10), u(-0.36),
              doors_spec=[("north", u(-0.48), door_w), ("east", u(-0.64), door_w)], thick=thick)
    _add_room(rooms, walls, "shelter_se", "Emergency Shelter & Cryo SE", "shelter", u(0.10), u(-0.92), u(0.92), u(-0.36),
              doors_spec=[("north", u(0.48), door_w), ("west", u(-0.64), door_w)], thick=thick)

    _add_room(rooms, walls, "ctrl_east", "Reactor Monitoring Annex", "office", u(0.54), u(-0.26), u(0.92), u(0.26),
              doors_spec=[("west", 0.0, door_w), ("north", u(0.72), door_w), ("south", u(0.72), door_w)], thick=thick)

    for bx, by in [(u(-0.50), u(0.64)), (u(0.50), u(0.64)), (u(-0.50), u(-0.64)), (u(0.50), u(-0.64))]:
        bw = max(1.1, h * 0.10)
        walls.append(_seg(bx - bw * 0.5, by, bx + bw * 0.5, by, thick=max(0.28, h * 0.013), kind="obstacle"))

    if flip_y:
        _flip_y_spec(walls, rooms)

    return walls, rooms, (u(0.36), u(0.02))


def _build_urban_earthquake(h: float, rng: random.Random, flip_y: bool = False) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Tuple[float, float]]:
    """Earthquake Urban Block: Wide Cross-Avenue Intersection, 4 Breached City Blocks, Collapsing Bank Vault."""
    def u(frac: float) -> float:
        return _r2(frac * h)

    door_w = max(2.6, min(5.0, h * 0.12))
    thick = 0.30 if h >= 25.0 else 0.24
    rooms: List[Dict[str, Any]] = []
    walls: List[Dict[str, Any]] = []

    ave_shift = rng.uniform(-0.05, 0.05)

    # 4 distinct multi-room city corner blocks around a wide central cross-avenue (y ∈ [-0.22h, +0.22h] completely open!)
    _add_room(rooms, walls, "apt_nw", "NW Residential Apartments", "ward", u(-0.90), u(0.24 + ave_shift), u(-0.22), u(0.90),
              doors_spec=[("south", u(-0.56), door_w * 1.2), ("east", u(0.56), door_w * 1.2)], thick=thick)
    _add_room(rooms, walls, "clinic_ne", "NE Corner Pharmacy & Clinic", "trauma", u(0.22), u(0.24 + ave_shift), u(0.90), u(0.90),
              doors_spec=[("south", u(0.56), door_w * 1.2), ("west", u(0.56), door_w * 1.2)], thick=thick)
    _add_room(rooms, walls, "garage_sw", "SW Parking Structure", "aisle", u(-0.90), u(-0.90), u(-0.22), u(-0.24 + ave_shift),
              doors_spec=[("north", u(-0.56), door_w * 1.2), ("east", u(-0.56), door_w * 1.2)], thick=thick)
    _add_room(rooms, walls, "bank_se", "SE Municipal Bank Hall", "office", u(0.22), u(-0.90), u(0.90), u(-0.24 + ave_shift),
              doors_spec=[("north", u(0.56), door_w * 1.2), ("west", u(-0.56), door_w * 1.2)], thick=thick)

    # Inner corner sealed bank safety vault inside SE corner
    _add_room(rooms, walls, "city_vault", "Collapsed Municipal Vault", "vault", u(0.58), u(-0.84), u(0.86), u(-0.56),
              doors_spec=[], sealed=True, thick=thick)

    # Sub-partitions inside apartment & clinic blocks + parking pillars + avenue median rubble
    walls.append(_seg(u(-0.56), u(0.42), u(-0.56), u(0.82), thick=0.24, kind="wall"))
    walls.append(_seg(u(0.36), u(0.56), u(0.76), u(0.56), thick=0.24, kind="wall"))
    _add_column_grid(walls, [u(-0.70), u(-0.42)], [u(-0.48), u(-0.74)], size=max(0.34, h * 0.015))
    # Street intersection jersey barriers / debris islands
    walls.append(_seg(u(-0.08), u(-0.02), u(0.10), u(0.06), thick=0.34, kind="obstacle"))
    walls.append(_seg(u(0.34), u(0.04), u(0.56), u(-0.04), thick=0.34, kind="obstacle"))

    if flip_y:
        _flip_y_spec(walls, rooms)

    return walls, rooms, (u(0.18), u(0.0))


def _build_office_campus(h: float, rng: random.Random, flip_y: bool = False) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Tuple[float, float]]:
    """Corporate Office & Server Campus: Open Reception Foyer, Perimeter Ring Suites & Central Sealed Server Vault."""
    def u(frac: float) -> float:
        return _r2(frac * h)

    door_w = max(2.4, min(4.4, h * 0.10))
    thick = 0.26 if h >= 25.0 else 0.22
    rooms: List[Dict[str, Any]] = []
    walls: List[Dict[str, Any]] = []

    srv_off = rng.uniform(-0.06, 0.06)

    # Open West Corporate Reception
    _add_room(rooms, walls, "foyer", "Corporate Reception Foyer", "lobby", u(-0.95), u(-0.34), u(-0.52), u(0.34),
              doors_spec=[("east", 0.0, door_w * 1.4), ("north", u(-0.72), door_w), ("south", u(-0.72), door_w)],
              skip_edges=("west",), thick=thick)

    # 3 North Perimeter Suites
    _add_room(rooms, walls, "exec_nw", "Executive Boardroom NW", "office", u(-0.92), u(0.46), u(-0.34), u(0.92),
              doors_spec=[("south", u(-0.62), door_w), ("east", u(0.68), door_w)], thick=thick)
    _add_room(rooms, walls, "dev_n", "AI Engineering Wing N", "office", u(-0.28), u(0.46), u(0.30), u(0.92),
              doors_spec=[("south", u(0.01), door_w * 1.15), ("east", u(0.68), door_w)], thick=thick)
    _add_room(rooms, walls, "conf_ne", "Auditorium & Briefing NE", "atrium", u(0.36), u(0.46), u(0.92), u(0.92),
              doors_spec=[("south", u(0.64), door_w * 1.15), ("west", u(0.68), door_w)], thick=thick)

    # 3 South Perimeter Suites
    _add_room(rooms, walls, "ops_sw", "Security Operations SW", "office", u(-0.92), u(-0.92), u(-0.34), u(-0.46),
              doors_spec=[("north", u(-0.62), door_w), ("east", u(-0.68), door_w)], thick=thick)
    _add_room(rooms, walls, "lounge_s", "Cafeteria & Break Hall S", "atrium", u(-0.28), u(-0.92), u(0.30), u(-0.46),
              doors_spec=[("north", u(0.01), door_w * 1.15), ("east", u(-0.68), door_w)], thick=thick)
    _add_room(rooms, walls, "noc_se", "Network NOC Suite SE", "lab", u(0.36), u(-0.92), u(0.92), u(-0.46),
              doors_spec=[("north", u(0.64), door_w * 1.15), ("west", u(-0.68), door_w)], thick=thick)

    # Central Open Atrium Workstations + Sealed Tier-4 Server Vault
    _add_room(rooms, walls, "server_vault", "Sealed Tier-4 Server Vault", "vault", u(0.10 + srv_off), u(-0.22), u(0.46 + srv_off), u(0.22),
              doors_spec=[], sealed=True, thick=thick)
    _add_room(rooms, walls, "work_hub", "Open Glass Collaboration Hub", "office", u(-0.34), u(-0.24), u(0.02 + srv_off), u(0.24),
              doors_spec=[("west", 0.0, door_w), ("north", u(-0.16), door_w), ("south", u(-0.16), door_w)], thick=thick)

    # Desk-cluster islands inside suites
    for dx, dy in [(u(0.0), u(0.68)), (u(0.64), u(0.68)), (u(0.0), u(-0.68)), (u(0.64), u(-0.68))]:
        dw = max(1.0, h * 0.085)
        walls.append(_seg(dx - dw * 0.5, dy, dx + dw * 0.5, dy, thick=0.28, kind="obstacle"))

    if flip_y:
        _flip_y_spec(walls, rooms)

    return walls, rooms, (u(0.64), u(0.0))


def _build_fortified_compound(h: float, rng: random.Random, flip_y: bool = False) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Tuple[float, float]]:
    """Fortified Tactical Compound: Blast Baffles, Asymmetric Munitions Bunkers, Courtyard & Chokepoints."""
    def u(frac: float) -> float:
        return _r2(frac * h)

    door_w = max(2.6, min(4.8, h * 0.11))
    thick = 0.32 if h >= 25.0 else 0.24
    rooms: List[Dict[str, Any]] = []
    walls: List[Dict[str, Any]] = []

    baffle_shift = rng.uniform(-0.06, 0.06)

    # Staggered West Breach Shield Wall (leaves huge north/south flanking corridors open!)
    walls.append(_seg(u(-0.56), u(-0.46 + baffle_shift), u(-0.56), u(0.46 + baffle_shift), thick=thick, kind="wall"))
    walls.append(_seg(u(-0.56), u(0.46 + baffle_shift), u(-0.34), u(0.46 + baffle_shift), thick=thick, kind="wall"))
    walls.append(_seg(u(-0.56), u(-0.46 + baffle_shift), u(-0.34), u(-0.46 + baffle_shift), thick=thick, kind="wall"))

    # 3 Tactical Guardhouses / Command Posts + 2 Sealed Munitions Bunkers
    _add_room(rooms, walls, "guard_nw", "NW Perimeter Bastion", "trauma", u(-0.88), u(0.56), u(-0.26), u(0.92),
              doors_spec=[("south", u(-0.56), door_w), ("east", u(0.74), door_w)], thick=thick)
    _add_room(rooms, walls, "guard_sw", "SW Checkpoint Garrison", "office", u(-0.88), u(-0.92), u(-0.26), u(-0.56),
              doors_spec=[("north", u(-0.56), door_w), ("east", u(-0.74), door_w)], thick=thick)
    _add_room(rooms, walls, "courtyard", "Central Tactical Courtyard", "atrium", u(-0.20), u(-0.28), u(0.24), u(0.28),
              doors_spec=[("north", u(0.02), door_w * 1.2), ("south", u(0.02), door_w * 1.2), ("west", 0.0, door_w * 1.2), ("east", 0.0, door_w * 1.2)], thick=thick)

    _add_room(rooms, walls, "bunker_ne", "Sealed North Munitions Bunker", "vault", u(0.18), u(0.52), u(0.56), u(0.88),
              doors_spec=[], sealed=True, thick=thick)
    _add_room(rooms, walls, "bunker_se", "Sealed South Armory Vault", "vault", u(0.18), u(-0.88), u(0.56), u(-0.52),
              doors_spec=[], sealed=True, thick=thick)
    _add_room(rooms, walls, "citadel_e", "East Command Citadel", "shelter", u(0.64), u(-0.62), u(0.92), u(0.62),
              doors_spec=[("west", u(-0.28), door_w), ("west", u(0.28), door_w), ("north", u(0.78), door_w), ("south", u(0.78), door_w)], thick=thick)

    # Angled tactical jersey-barrier chevrons & chokes
    for ox, oy in [(u(0.40), u(0.18)), (u(0.40), u(-0.18)), (u(-0.08), u(0.64)), (u(-0.08), u(-0.64))]:
        bw = max(1.0, h * 0.085)
        walls.append(_seg(ox - bw * 0.5, oy, ox + bw * 0.5, oy, thick=0.34, kind="obstacle"))

    if flip_y:
        _flip_y_spec(walls, rooms)

    return walls, rooms, (u(0.44), u(0.0))


ARCHETYPE_BUILDERS = {
    "hospital_trauma": _build_hospital_trauma,
    "metro_concourse": _build_metro_concourse,
    "logistics_hub": _build_logistics_hub,
    "commercial_mall": _build_commercial_mall,
    "research_campus": _build_research_campus,
    "urban_earthquake": _build_urban_earthquake,
    "office_campus": _build_office_campus,
    "fortified_compound": _build_fortified_compound,
}

EXTRA_ARCHETYPE_META: Dict[str, Dict[str, Any]] = {
    "urban_earthquake": {
        "id": "urban_earthquake",
        "title": "Earthquake Urban Disaster Block",
        "subtitle": "Cross-Avenue Street Grid, 4 City Corner Blocks & Municipal Vault",
        "building_type": "urban",
        "default_half_size_m": 45.0,
        "span_label": "90m x 90m",
        "default_damage": "earthquake",
        "default_time": "evacuation",
        "default_edge": "west",
        "description": "Four multi-room city corner blocks (apartments, pharmacy, parking deck, municipal bank) framing a cross-avenue street intersection with collapsed rubble.",
    },
    "office_campus": {
        "id": "office_campus",
        "title": "Corporate Office & Server Campus",
        "subtitle": "Reception Foyer, Perimeter Ring Suites & Tier-4 Server Vault",
        "building_type": "office",
        "default_half_size_m": 45.0,
        "span_label": "90m x 90m",
        "default_damage": "fire",
        "default_time": "day",
        "default_edge": "west",
        "description": "Corporate foyer opening onto a glass ring corridor, 6 perimeter office/engineering suites, central collaboration hub, and sealed Tier-4 server vault.",
    },
    "fortified_compound": {
        "id": "fortified_compound",
        "title": "Fortified Tactical Battlefield Compound",
        "subtitle": "Blast Baffles, Command Citadel & Dual Sealed Munitions Bunkers",
        "building_type": "compound",
        "default_half_size_m": 30.0,
        "span_label": "60m x 60m",
        "default_damage": "blast",
        "default_time": "day",
        "default_edge": "west",
        "description": "Staggered concrete blast-wall baffles, perimeter guard bastions, central courtyard, East Command Citadel, and twin sealed munitions bunkers.",
    },
}


# ==============================================================================
# DISASTER DAMAGE PASS (#D2), REALISTIC VICTIMS (#D5), VALIDATOR (#D6)
# ==============================================================================

def apply_disaster_damage(
    intact_walls: List[Dict[str, Any]],
    rooms: List[Dict[str, Any]],
    half_size_m: float,
    entrance_edge: str,
    entrance_offset_m: float,
    damage_mode: str,
    num_hazards: int,
    rng: random.Random,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Apply plausible post-disaster damage & debris clusters over an intact architectural plan."""
    mode = (damage_mode or "earthquake").strip().lower()
    damaged_walls = [dict(w) for w in intact_walls]
    lim = max(1.5, half_size_m * 0.82)
    ex, ey, clear_r = _entry_clearance_box(half_size_m, entrance_edge, entrance_offset_m)

    open_rooms = [rm for rm in rooms if not rm.get("sealed")]
    safe_rooms = [
        rm for rm in open_rooms
        if math.hypot(rm["cx"] - ex, rm["cy"] - ey) > clear_r + max(2.0, half_size_m * 0.16)
    ]
    if not safe_rooms:
        safe_rooms = open_rooms

    def _safe_rubble_seg(x1: float, y1: float, x2: float, y2: float, thick: float = 0.30) -> Optional[Dict[str, Any]]:
        seg = _seg(
            max(-lim, min(lim, x1)),
            max(-lim, min(lim, y1)),
            max(-lim, min(lim, x2)),
            max(-lim, min(lim, y2)),
            thick=thick,
            kind="obstacle",
        )
        if math.hypot(seg["x2"] - seg["x1"], seg["y2"] - seg["y1"]) < 0.35:
            return None
        if _segment_dist_pt(seg, ex, ey) < clear_r + 1.0:
            return None
        return seg

    # Clustered structural debris based on disaster type (never random floating sticks!)
    if mode in ("earthquake", "blast") and safe_rooms:
        num_clusters = 2 if half_size_m >= 25.0 else 1
        picks = rng.sample(safe_rooms, k=min(num_clusters, len(safe_rooms)))
        span = max(1.2, min(4.2, half_size_m * 0.085))
        r_thick = max(0.30, min(0.45, half_size_m * 0.013))
        for idx, rm in enumerate(picks):
            cx, cy = float(rm["cx"]), float(rm["cy"])
            ang = 0.38 if idx % 2 == 0 else -0.45
            c_cos, c_sin = math.cos(ang), math.sin(ang)
            # Collapsed beam + adjacent concrete chunk
            for ox, oy, sc in [(-span * 0.35, span * 0.25, 0.85), (span * 0.30, -span * 0.30, 0.65)]:
                px, py = cx + ox, cy + oy
                hx, hy = span * 0.42 * sc * c_cos, span * 0.42 * sc * c_sin
                rs = _safe_rubble_seg(px - hx, py - hy, px + hx, py + hy, thick=r_thick)
                if rs:
                    damaged_walls.append(rs)
    elif mode == "fire" and safe_rooms:
        # Fire-containment knockdown barriers in affected wing
        rm = rng.choice(safe_rooms)
        cx, cy = float(rm["cx"]), float(rm["cy"])
        span = max(1.0, min(3.2, half_size_m * 0.07))
        rs = _safe_rubble_seg(cx - span * 0.5, cy + span * 0.2, cx + span * 0.5, cy + span * 0.2, thick=0.32)
        if rs:
            damaged_walls.append(rs)

    # Place realistic hazards inside choke intersections / affected non-sealed rooms
    hazards: List[Dict[str, Any]] = []
    if num_hazards > 0:
        cand_pts: List[Tuple[float, float]] = []
        for rm in safe_rooms:
            cand_pts.append((float(rm["cx"]), float(rm["cy"])))
        if not cand_pts:
            cand_pts = [(0.0, 0.0), (lim * 0.4, -lim * 0.3)]
        rng.shuffle(cand_pts)
        for hi in range(num_hazards):
            hx, hy = cand_pts[hi % len(cand_pts)]
            if hi >= len(cand_pts):
                hx += rng.uniform(-1.5, 1.5)
                hy += rng.uniform(-1.5, 1.5)
            hazards.append({
                "id": f"HAZ-{hi + 1}",
                "x": _r2(max(-lim, min(lim, hx))),
                "y": _r2(max(-lim, min(lim, hy))),
                "base_radius_m": round(max(0.45, min(1.3, half_size_m * 0.025)), 2),
            })

    return damaged_walls, hazards


def place_realistic_victims(
    rooms: List[Dict[str, Any]],
    walls: List[Dict[str, Any]],
    half_size_m: float,
    entrance_edge: str,
    entrance_offset_m: float,
    time_of_day: str,
    num_survivors: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Place victims realistically by room occupancy role + time_of_day (never inside sealed vaults)."""
    if num_survivors <= 0:
        return []
    tod = (time_of_day or "day").strip().lower()
    ex, ey, clear_r = _entry_clearance_box(half_size_m, entrance_edge, entrance_offset_m)

    open_rooms = [
        rm for rm in rooms
        if not rm.get("sealed") and math.hypot(rm["cx"] - ex, rm["cy"] - ey) > clear_r + 1.0
    ]
    if not open_rooms:
        open_rooms = [rm for rm in rooms if not rm.get("sealed")]

    role_weights = {
        "night": {"ward": 5.0, "trauma": 4.0, "shelter": 5.0, "lab": 2.5, "office": 1.2, "stairwell": 1.5, "lobby": 1.0},
        "day": {"atrium": 4.5, "retail": 4.0, "trauma": 4.0, "platform": 4.5, "concourse": 4.0, "aisle": 3.5, "office": 3.5, "lab": 3.5},
        "evacuation": {"stairwell": 5.5, "lobby": 4.5, "concourse": 5.0, "corridor": 4.5, "platform": 3.5, "atrium": 3.0},
    }
    w_map = role_weights.get(tod, role_weights["day"])

    weighted_pool: List[Tuple[float, Dict[str, Any]]] = []
    for rm in open_rooms:
        w = float(w_map.get(str(rm.get("role", "")), 2.0))
        weighted_pool.append((w * rng.uniform(0.75, 1.35), rm))
    weighted_pool.sort(key=lambda item: item[0], reverse=True)

    survs: List[Dict[str, Any]] = []
    for idx in range(num_survivors):
        if weighted_pool:
            rm = weighted_pool[idx % len(weighted_pool)][1]
            rx_span = max(0.6, (rm["x2"] - rm["x1"]) * 0.24)
            ry_span = max(0.6, (rm["y2"] - rm["y1"]) * 0.24)
            sx = float(rm["cx"]) + rng.uniform(-rx_span, rx_span)
            sy = float(rm["cy"]) + rng.uniform(-ry_span, ry_span)
            # Nudge off nearby obstacle segments
            for seg in walls:
                if _segment_dist_pt(seg, sx, sy) < 0.75:
                    sx = float(rm["cx"]) + (0.6 if idx % 2 == 0 else -0.6)
                    sy = float(rm["cy"]) + (0.5 if idx % 3 == 0 else -0.5)
                    break
            sig = f"Thermal + Acoustic ({rm['name']})"
        else:
            lim = half_size_m * 0.65
            sx, sy = rng.uniform(-lim, lim), rng.uniform(-lim, lim)
            sig = "Thermal + Acoustic (Sector)"

        survs.append({
            "id": f"SURV-{idx + 1}",
            "x": _r2(max(-half_size_m * 0.90, min(half_size_m * 0.90, sx))),
            "y": _r2(max(-half_size_m * 0.90, min(half_size_m * 0.90, sy))),
            "signature": sig,
        })
    return survs


def validate_building_plan(
    walls: List[Dict[str, Any]],
    rooms: List[Dict[str, Any]],
    half_size_m: float,
    entrance_edge: str = "west",
    entrance_offset_m: float = 0.0,
) -> Dict[str, Any]:
    """Run coarse BFS reachability & architectural code checks; compute 0-100 Realism Scorecard."""
    res = max(0.55, min(1.4, (half_size_m * 2.0) / 76.0))
    n = int(round((half_size_m * 2.0) / res))
    n = max(24, min(96, n))

    # Build coarse collision bitmap (1 = wall)
    blocked = [[False] * n for _ in range(n)]

    def to_rc(x: float, y: float) -> Tuple[int, int]:
        c = int((x + half_size_m) / res)
        r = int((y + half_size_m) / res)
        return max(0, min(n - 1, r)), max(0, min(n - 1, c))

    for seg in walls:
        x1, y1 = float(seg["x1"]), float(seg["y1"])
        x2, y2 = float(seg["x2"]), float(seg["y2"])
        dist = math.hypot(x2 - x1, y2 - y1)
        steps = max(2, int(math.ceil(dist / (res * 0.45))))
        for s in range(steps + 1):
            t = s / float(steps)
            r, c = to_rc(x1 + (x2 - x1) * t, y1 + (y2 - y1) * t)
            blocked[r][c] = True

    ex, ey, _ = _entry_clearance_box(half_size_m, entrance_edge, entrance_offset_m)
    sr, sc = to_rc(ex, ey)
    blocked[sr][sc] = False

    visited = [[False] * n for _ in range(n)]
    q: deque = deque([(sr, sc)])
    visited[sr][sc] = True
    free_cells = sum(1 for r in range(n) for c in range(n) if not blocked[r][c])
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and not blocked[nr][nc] and not visited[nr][nc]:
                visited[nr][nc] = True
                q.append((nr, nc))

    open_rooms = [rm for rm in rooms if not rm.get("sealed")]
    sealed_rooms = [rm for rm in rooms if rm.get("sealed")]
    reachable_open = 0
    unreachable_names: List[str] = []

    for rm in open_rooms:
        # Check center or any cell in room bbox
        r0, c0 = to_rc(float(rm["x1"]) + 0.6, float(rm["y1"]) + 0.6)
        r1, c1 = to_rc(float(rm["x2"]) - 0.6, float(rm["y2"]) - 0.6)
        found = False
        for rr in range(min(r0, r1), max(r0, r1) + 1):
            for cc in range(min(c0, c1), max(c0, c1) + 1):
                if visited[rr][cc]:
                    found = True
                    break
            if found:
                break
        if found:
            reachable_open += 1
        else:
            unreachable_names.append(str(rm["name"]))

    reach_pct = round((reachable_open / max(1, len(open_rooms))) * 100.0, 1) if open_rooms else 100.0
    door_widths = [float(d.get("width_m", 2.0)) for rm in open_rooms for d in rm.get("doors", [])]
    avg_door = round(sum(door_widths) / len(door_widths), 2) if door_widths else 2.2
    corridor_ratio = round((free_cells / max(1, n * n)) * 100.0, 1)

    score = 100.0
    if open_rooms and reach_pct < 100.0:
        score -= (100.0 - reach_pct) * 0.45
    if avg_door < 1.8:
        score -= 12.0
    if len(rooms) < 4:
        score -= 15.0
    if len(walls) > 220:
        score -= 8.0
    score_int = int(max(35, min(100, round(score))))

    warnings: List[str] = []
    if open_rooms:
        if unreachable_names:
            warnings.append(f"Blocked access: {', '.join(unreachable_names[:2])}")
        else:
            warnings.append(f"All {len(open_rooms)} open rooms reachable from {entrance_edge.upper()} bay")
    if sealed_rooms:
        warnings.append(f"{len(sealed_rooms)} sealed enclosure ({sealed_rooms[0]['name']})")
    if avg_door < 1.8:
        warnings.append(f"Narrow average doorway ({avg_door}m < 1.8m code)")

    return {
        "realism_score": score_int,
        "room_count": len(rooms),
        "open_rooms": len(open_rooms),
        "sealed_count": len(sealed_rooms),
        "reachable_rooms": reachable_open,
        "reachable_rooms_pct": reach_pct,
        "avg_door_width_m": avg_door,
        "corridor_ratio_pct": corridor_ratio,
        "wall_count": len(walls),
        "warnings": warnings,
    }


def _meta_by_id(flagship_id: str) -> Dict[str, Any]:
    for m in FLAGSHIP_META:
        if m["id"] == flagship_id:
            return m
    if flagship_id in EXTRA_ARCHETYPE_META:
        return EXTRA_ARCHETYPE_META[flagship_id]
    return FLAGSHIP_META[0]


def list_flagship_metadata() -> List[Dict[str, Any]]:
    """Return flagship cards enriched with live validated scorecard metrics."""
    out: List[Dict[str, Any]] = []
    for meta in FLAGSHIP_META:
        spec = build_flagship_spec(
            meta["id"],
            half_size_m=meta["default_half_size_m"],
            entrance_edge=meta["default_edge"],
            damage_mode=meta["default_damage"],
            time_of_day=meta["default_time"],
        )
        out.append({
            **meta,
            "scorecard": spec["scorecard"],
        })
    return out


def _subdivide_and_detail_building(
    walls: List[Dict[str, Any]],
    rooms: List[Dict[str, Any]],
    h: float,
    building_type: str,
    rng: random.Random,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Scale architectural density with real area (constant-meter walls, doors, and interior props).

    Instead of stretching the same 8 rooms to 4x size on 60m-120m maps, this pass:
      1. Clamps every wall segment to realistic constant thickness (~0.28m).
      2. Subdivides oversized rooms (>18m wide/tall) into real multi-bay rooms with 2.6m doors.
      3. Populates large rooms with constant-meter interior detail (beds, racks, desks, columns)
         preserving >= 2.8m clear navigation aisles so reachability stays 100%.
    """
    out_walls: List[Dict[str, Any]] = []
    for w in walls:
        wc = dict(w)
        wc["thickness"] = _r2(min(0.32 if wc.get("kind") == "wall" else 0.42, max(0.22, float(wc.get("thickness", 0.28)))))
        out_walls.append(wc)

    if h < 20.0:
        return out_walls, list(rooms)

    out_rooms: List[Dict[str, Any]] = []
    door_w = 2.6
    max_extra_walls = 120
    added = 0

    for rm in rooms:
        if rm.get("sealed") or rm.get("role") in ("lobby", "entry", "corridor"):
            out_rooms.append(rm)
            continue

        x1, y1, x2, y2 = float(rm["x1"]), float(rm["y1"]), float(rm["x2"]), float(rm["y2"])
        rw = x2 - x1
        rh = y2 - y1

        # 1. Subdivide oversized rooms (>19m) into smaller real-scale bays with internal partition + doorway
        sub_boxes: List[Tuple[float, float, float, float, str]] = []
        if rw >= 19.0 and rw >= rh * 0.95 and added + 2 <= max_extra_walls:
            xm = _r2(0.5 * (x1 + x2))
            ym = _r2(0.5 * (y1 + y2))
            part = _wall_with_doors(xm, y1 + 0.15, xm, y2 - 0.15, [(ym, door_w)], thick=0.26)
            out_walls.extend(part)
            added += len(part)
            sub_boxes.append((x1, y1, xm, y2, f"{rm['name']} W"))
            sub_boxes.append((xm, y1, x2, y2, f"{rm['name']} E"))
        elif rh >= 19.0 and added + 2 <= max_extra_walls:
            xm = _r2(0.5 * (x1 + x2))
            ym = _r2(0.5 * (y1 + y2))
            part = _wall_with_doors(x1 + 0.15, ym, x2 - 0.15, ym, [(xm, door_w)], thick=0.26)
            out_walls.extend(part)
            added += len(part)
            sub_boxes.append((x1, y1, x2, ym, f"{rm['name']} S"))
            sub_boxes.append((x1, ym, x2, y2, f"{rm['name']} N"))
        else:
            sub_boxes.append((x1, y1, x2, y2, str(rm["name"])))

        for idx_b, (bx1, by1, bx2, by2, bname) in enumerate(sub_boxes):
            rm_copy = dict(rm)
            rm_copy["id"] = f"{rm['id']}_{idx_b}" if len(sub_boxes) > 1 else rm["id"]
            rm_copy["name"] = bname
            rm_copy["x1"], rm_copy["y1"], rm_copy["x2"], rm_copy["y2"] = _r2(bx1), _r2(by1), _r2(bx2), _r2(by2)
            rm_copy["cx"], rm_copy["cy"] = _r2(0.5 * (bx1 + bx2)), _r2(0.5 * (by1 + by2))
            rm_copy["bounds"] = [rm_copy["x1"], rm_copy["x2"], rm_copy["y1"], rm_copy["y2"]]
            out_rooms.append(rm_copy)

            # 2. Populate each bay with constant-meter interior furniture / racks / pillars (>= 3.0m clear aisles)
            bw = bx2 - bx1
            bh = by2 - by1
            if bw < 9.5 or bh < 9.5 or added >= max_extra_walls:
                continue

            margin = 3.2
            ix1, ix2 = bx1 + margin, bx2 - margin
            iy1, iy2 = by1 + margin, by2 - margin
            if ix2 - ix1 < 2.2 or iy2 - iy1 < 2.2:
                continue

            if building_type in ("warehouse", "logistics"):
                # Constant-meter pallet racking rows spaced every 5.0m
                n_rows = min(3, max(1, int((iy2 - iy1) / 4.8) + 1))
                for k in range(n_rows):
                    if added >= max_extra_walls:
                        break
                    ry = iy1 + (iy2 - iy1) * ((k + 0.5) / n_rows)
                    seg_w = min(6.5, (ix2 - ix1) * 0.72)
                    cx_r = 0.5 * (ix1 + ix2)
                    out_walls.append(_seg(cx_r - seg_w * 0.5, ry, cx_r + seg_w * 0.5, ry, thick=0.40, kind="obstacle"))
                    added += 1
            elif building_type in ("metro", "mall"):
                # Constant-meter structural pillar grid spaced every ~8m
                n_px = min(3, max(1, int((ix2 - ix1) / 7.5) + 1))
                n_py = min(2, max(1, int((iy2 - iy1) / 7.5) + 1))
                for kx in range(n_px):
                    for ky in range(n_py):
                        if added >= max_extra_walls:
                            break
                        px = ix1 + (ix2 - ix1) * ((kx + 0.5) / n_px)
                        py = iy1 + (iy2 - iy1) * ((ky + 0.5) / n_py)
                        out_walls.append(_seg(px - 0.35, py, px + 0.35, py, thick=0.42, kind="obstacle"))
                        added += 1
            else:
                # Hospital beds / office desk banks / lab benches (2.4m-3.6m constant-meter islands)
                n_isl = min(2, max(1, int((ix2 - ix1) / 7.0)))
                for k in range(n_isl):
                    if added >= max_extra_walls:
                        break
                    px = ix1 + (ix2 - ix1) * ((k + 0.5) / n_isl)
                    py = 0.5 * (iy1 + iy2)
                    half_l = min(1.8, (iy2 - iy1) * 0.32)
                    out_walls.append(_seg(px, py - half_l, px, py + half_l, thick=0.38, kind="obstacle"))
                    added += 1

    return out_walls, out_rooms


def build_flagship_spec(
    flagship_id: str,
    half_size_m: Optional[float] = None,
    entrance_edge: Optional[str] = None,
    entrance_offset_m: float = 0.0,
    damage_mode: Optional[str] = None,
    time_of_day: Optional[str] = None,
    num_survivors: int = 3,
    num_hazards: int = 1,
    enable_dynamic: bool = True,
    seed: int = 2026,
) -> Dict[str, Any]:
    meta = _meta_by_id(flagship_id)
    h = float(half_size_m if half_size_m is not None else meta["default_half_size_m"])
    h = max(8.0, min(65.0, h))
    edge = (entrance_edge or meta["default_edge"]).lower()
    dmg = (damage_mode or meta["default_damage"]).lower()
    tod = (time_of_day or meta["default_time"]).lower()

    rng = random.Random(seed + sum(ord(c) for c in meta["id"]))
    builder = ARCHETYPE_BUILDERS[meta["id"]]
    native_edge = "west"
    intact_walls, rooms, dyn_base = builder(h, rng, flip_y=False)
    intact_walls, rooms = _subdivide_and_detail_building(intact_walls, rooms, h, meta["building_type"], rng)

    if edge != native_edge:
        intact_walls, rooms = _rotate_spec_for_entry(intact_walls, rooms, h, edge, native_edge)
        order = {"west": 0, "north": 1, "east": 2, "south": 3}
        steps = (order.get(edge, 0) - order.get(native_edge, 0)) % 4
        dx_d, dy_d = dyn_base
        for _ in range(steps):
            dx_d, dy_d = dy_d, -dx_d
        dyn_base = (_r2(dx_d), _r2(dy_d))

    intact_walls = _clear_entry_threshold(intact_walls, h, edge, entrance_offset_m)
    damaged_walls, hazards = apply_disaster_damage(
        intact_walls, rooms, h, edge, entrance_offset_m, dmg, num_hazards, rng
    )
    damaged_walls = _clear_entry_threshold(damaged_walls, h, edge, entrance_offset_m)
    survs = place_realistic_victims(
        rooms, damaged_walls, h, edge, entrance_offset_m, tod, num_survivors, rng
    )
    scorecard = validate_building_plan(damaged_walls, rooms, h, edge, entrance_offset_m)

    return {
        "title": meta["title"],
        "rationale": f"{meta['description']} ({h*2:.0f}m x {h*2:.0f}m, {dmg.replace('_', ' ')} scenario, {tod} occupancy, {len(rooms)} architectural zones).",
        "building_type": meta["building_type"],
        "damage_mode": dmg,
        "time_of_day": tod,
        "dynamic_obstacle_xy": [dyn_base[0], dyn_base[1]] if enable_dynamic else [],
        "walls": damaged_walls,
        "intact_walls": intact_walls,
        "rooms": rooms,
        "custom_survivors": survs,
        "custom_hazards": hazards,
        "scorecard": scorecard,
    }


def _infer_flagship_from_prompt(prompt: str, seed: Optional[int]) -> str:
    p = (prompt or "").lower()
    if any(k in p for k in ("fortified", "battlefield", "bunker", "blast wall", "tactical", "compound")):
        return "fortified_compound"
    if any(k in p for k in ("urban", "street", "avenue", "city", "intersection", "earthquake urban")):
        return "urban_earthquake"
    if any(k in p for k in ("hospital", "medical", "icu", "trauma", "clinic", "triage")):
        return "hospital_trauma"
    if any(k in p for k in ("metro", "subway", "station", "rail", "platform", "train", "concourse")):
        return "metro_concourse"
    if any(k in p for k in ("warehouse", "logistics", "pallet", "rack", "fulfillment", "factory", "cargo")):
        return "logistics_hub"
    if any(k in p for k in ("mall", "commercial", "retail", "store", "food court")):
        return "commercial_mall"
    if any(k in p for k in ("office", "corporate", "server", "suite", "noc")):
        return "office_campus"
    if any(k in p for k in ("research", "cleanroom", "reactor", "subterranean", "airlock", "bio", "campus")):
        return "research_campus"
    keys = list(ARCHETYPE_BUILDERS.keys())
    idx = abs(int(seed)) % len(keys) if seed is not None else 0
    return keys[idx]


def generate_architectural_from_prompt(
    prompt: str,
    half_size_m: float,
    entrance_edge: str = "west",
    entrance_offset_m: float = 0.0,
    seed: Optional[int] = None,
    damage_mode: str = "earthquake",
    time_of_day: str = "day",
    num_survivors: int = 3,
    num_hazards: int = 1,
    enable_dynamic: bool = True,
) -> Dict[str, Any]:
    """Infer architectural program from prompt/seed and run the deterministic room-program solver."""
    fid = _infer_flagship_from_prompt(prompt, seed)
    s_val = int(seed) if seed is not None else (sum(ord(c) for c in (prompt or "swarmx")) % 90000 + 1000)
    rng = random.Random(s_val)
    flip_y = (s_val % 2 == 1)
    h = max(8.0, min(65.0, float(half_size_m)))

    builder = ARCHETYPE_BUILDERS[fid]
    meta = _meta_by_id(fid)
    intact_walls, rooms, dyn_base = builder(h, rng, flip_y=flip_y)
    intact_walls, rooms = _subdivide_and_detail_building(intact_walls, rooms, h, meta["building_type"], rng)

    edge = (entrance_edge or "west").lower()
    if edge != "west":
        intact_walls, rooms = _rotate_spec_for_entry(intact_walls, rooms, h, edge, "west")
        order = {"west": 0, "north": 1, "east": 2, "south": 3}
        steps = order.get(edge, 0) % 4
        dx_d, dy_d = dyn_base
        for _ in range(steps):
            dx_d, dy_d = dy_d, -dx_d
        dyn_base = (_r2(dx_d), _r2(dy_d))

    intact_walls = _clear_entry_threshold(intact_walls, h, edge, entrance_offset_m)
    damaged_walls, hazards = apply_disaster_damage(
        intact_walls, rooms, h, edge, entrance_offset_m, damage_mode, num_hazards, rng
    )
    damaged_walls = _clear_entry_threshold(damaged_walls, h, edge, entrance_offset_m)
    survs = place_realistic_victims(
        rooms, damaged_walls, h, edge, entrance_offset_m, time_of_day, num_survivors, rng
    )
    scorecard = validate_building_plan(damaged_walls, rooms, h, edge, entrance_offset_m)
    seed_tag = f" · Seed #{seed}" if seed is not None else ""

    return {
        "title": f"{meta['title']}{seed_tag}",
        "rationale": f"Room-program architectural layout ({h*2:.0f}m x {h*2:.0f}m, {meta['building_type']}, {damage_mode}, {time_of_day}) — {scorecard['open_rooms']} open rooms + {scorecard['sealed_count']} sealed vault(s).",
        "building_type": meta["building_type"],
        "damage_mode": damage_mode,
        "time_of_day": time_of_day,
        "dynamic_obstacle_xy": [dyn_base[0], dyn_base[1]] if enable_dynamic else [],
        "walls": damaged_walls,
        "intact_walls": intact_walls,
        "rooms": rooms,
        "custom_survivors": survs,
        "custom_hazards": hazards,
        "scorecard": scorecard,
    }


UPPER_FLOOR_TITLES: Dict[str, Dict[int, str]] = {
    "hospital": {
        1: "Ground ER & Triage Wing",
        2: "Sterile Surgical Ring & Pre-Op",
        3: "Private ICU Suites & Skybridge",
        4: "Helipad Deck & Bio-Isolation Lab",
    },
    "warehouse": {
        1: "Freight Dock & Pallet Racking",
        2: "Mezzanine Sorting Catwalk",
        3: "Automation Control & QA Suites",
        4: "Rooftop Chiller & Solar Plant",
    },
    "metro": {
        1: "Main Rail Platforms & Tracks",
        2: "Mezzanine Fare Concourse",
        3: "Operations Control & Vent Gallery",
        4: "Street-Level Plaza & Kiosks",
    },
    "mall": {
        1: "Ground Promenade & Anchor Stores",
        2: "Upper Atrium Balcony & Boutiques",
        3: "Cinema & Dining Terrace Wing",
        4: "Executive Management & HVAC Deck",
    },
    "campus": {
        1: "Ground Airlock & Primary Labs",
        2: "Cleanroom Atrium & Optics Ring",
        3: "High-Density Compute & Cryo Wing",
        4: "Telemetry Array & Penthouse",
    },
    "office": {
        1: "Main Lobby & Conference Hall",
        2: "Open-Plan Ring & Collaboration Pods",
        3: "Server Vaults & Engineering Wing",
        4: "Executive Boardroom & Roof Terrace",
    },
    "compound": {
        1: "Ground Courtyard & Blast Bays",
        2: "Upper Overwatch Ring & Barracks",
        3: "Command Comms & Tactical Suites",
        4: "Roof Observation & Radar Deck",
    },
}


def _point_wall_dist(w: Dict[str, Any], px: float, py: float) -> float:
    x1, y1, x2, y2 = float(w["x1"]), float(w["y1"]), float(w["x2"]), float(w["y2"])
    vx, vy = x2 - x1, y2 - y1
    l2 = vx * vx + vy * vy
    if l2 <= 1e-8:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * vx + (py - y1) * vy) / l2))
    return math.hypot(px - (x1 + t * vx), py - (y1 + t * vy))


def _clear_zone_walls(walls: List[Dict[str, Any]], cx: float, cy: float, radius: float) -> List[Dict[str, Any]]:
    """Trim or remove wall segments inside a circular stairwell landing zone so stairs are 100% accessible."""
    out: List[Dict[str, Any]] = []
    for w in walls:
        if _point_wall_dist(w, cx, cy) >= radius:
            out.append(w)
            continue
        # Split long axis-aligned walls around the landing zone instead of deleting entire long walls
        x1, y1, x2, y2 = float(w["x1"]), float(w["y1"]), float(w["x2"]), float(w["y2"])
        thick = float(w.get("thickness", 0.28))
        kind = str(w.get("kind", "wall"))
        if kind == "obstacle":
            continue
        if abs(y1 - y2) < 0.05 and abs(y1 - cy) < radius:
            xa, xb = min(x1, x2), max(x1, x2)
            gap = math.sqrt(max(0.25, radius * radius - (y1 - cy) ** 2)) + 0.35
            if cx - gap - xa >= 0.7:
                out.append(_seg(xa, y1, cx - gap, y1, thick, kind))
            if xb - (cx + gap) >= 0.7:
                out.append(_seg(cx + gap, y1, xb, y1, thick, kind))
        elif abs(x1 - x2) < 0.05 and abs(x1 - cx) < radius:
            ya, yb = min(y1, y2), max(y1, y2)
            gap = math.sqrt(max(0.25, radius * radius - (x1 - cx) ** 2)) + 0.35
            if cy - gap - ya >= 0.7:
                out.append(_seg(x1, ya, x1, cy - gap, thick, kind))
            if yb - (cy + gap) >= 0.7:
                out.append(_seg(x1, cy + gap, x1, yb, thick, kind))
    return out


def _furnish_room_by_btype(
    walls: List[Dict[str, Any]],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    btype: str,
    rng: random.Random,
) -> None:
    """Add realistic constant-meter interior furniture/racks/beds/benches while keeping >= 2.6m clear aisles."""
    rw, rh = abs(x1 - x0), abs(y1 - y0)
    if rw < 5.2 or rh < 5.2:
        return
    cx, cy = _r2((x0 + x1) * 0.5), _r2((y0 + y1) * 0.5)
    bt = (btype or "compound").lower()
    horiz = rw >= rh
    span = min(2.4, max(1.1, (rw if horiz else rh) * 0.28))

    if bt in ("warehouse", "logistics", "metro"):
        # Twin parallel shelving / equipment skids
        off = min(1.8, (rh if horiz else rw) * 0.22)
        if horiz:
            walls.append(_seg(cx - span, cy - off, cx + span, cy - off, 0.36, "obstacle"))
            walls.append(_seg(cx - span, cy + off, cx + span, cy + off, 0.36, "obstacle"))
        else:
            walls.append(_seg(cx - off, cy - span, cx - off, cy + span, 0.36, "obstacle"))
            walls.append(_seg(cx + off, cy - span, cx + off, cy + span, 0.36, "obstacle"))
    elif bt in ("hospital", "campus"):
        # Clinical examination table / lab bench island
        if horiz:
            walls.append(_seg(cx - span * 0.75, cy, cx + span * 0.75, cy, 0.38, "obstacle"))
        else:
            walls.append(_seg(cx, cy - span * 0.75, cx, cy + span * 0.75, 0.38, "obstacle"))
    else:
        # L-shaped workstation or structural pillar pair
        if rng.random() < 0.5:
            walls.append(_seg(cx - span * 0.65, cy, cx + span * 0.65, cy, 0.34, "obstacle"))
        else:
            walls.append(_seg(cx - 0.35, cy - 0.35, cx + 0.35, cy - 0.35, 0.40, "obstacle"))


def _build_topo_bsp_rooms(
    floor_num: int, h: float, btype: str, rng: random.Random
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """True Recursive Binary Space Partitioning (BSP) room-and-corridor architectural solver."""
    lim = _r2(h * 0.88)
    dw = max(2.4, min(3.4, _r2(h * 0.13)))
    corridor_gap = max(2.8, min(4.2, _r2(h * 0.15)))
    min_leaf = max(6.8, _r2(lim * 0.42))
    walls: List[Dict[str, Any]] = []
    rooms: List[Dict[str, Any]] = []

    leaves: List[Tuple[float, float, float, float]] = []

    def split_rect(x0: float, y0: float, x1: float, y1: float, depth: int) -> None:
        rw, rh = x1 - x0, y1 - y0
        can_v = rw >= min_leaf * 2.0 + corridor_gap
        can_h = rh >= min_leaf * 2.0 + corridor_gap
        if depth >= 3 or (not can_v and not can_h):
            leaves.append((x0, y0, x1, y1))
            return
        if can_v and can_h:
            split_v = (rw > rh * 1.15) or (rh <= rw * 1.15 and rng.random() < 0.5)
        else:
            split_v = can_v
        if split_v:
            lo = x0 + min_leaf
            hi = x1 - min_leaf - corridor_gap
            sx = _r2(rng.uniform(lo, max(lo, hi)))
            split_rect(x0, y0, sx, y1, depth + 1)
            split_rect(sx + corridor_gap, y0, x1, y1, depth + 1)
        else:
            lo = y0 + min_leaf
            hi = y1 - min_leaf - corridor_gap
            sy = _r2(rng.uniform(lo, max(lo, hi)))
            split_rect(x0, y0, x1, sy, depth + 1)
            split_rect(x0, sy + corridor_gap, x1, y1, depth + 1)

    split_rect(-lim, -lim, lim, lim, 0)
    role_names = ["Suite", "Lab", "Ward", "Bay", "Office", "Control", "Archive", "Clinic"]
    for idx, (x0, y0, x1, y1) in enumerate(leaves):
        cx, cy = _r2((x0 + x1) * 0.5), _r2((y0 + y1) * 0.5)
        # Open doors toward the interior corridors (facing toward origin (0,0)!)
        drs: List[Tuple[str, float, float]] = []
        if x1 < lim - 0.5:
            drs.append(("east", _r2(cy + rng.uniform(-0.8, 0.8)), dw))
        if x0 > -lim + 0.5:
            drs.append(("west", _r2(cy + rng.uniform(-0.8, 0.8)), dw))
        if y1 < lim - 0.5:
            drs.append(("north", _r2(cx + rng.uniform(-0.8, 0.8)), dw))
        if y0 > -lim + 0.5:
            drs.append(("south", _r2(cx + rng.uniform(-0.8, 0.8)), dw))
        if not drs:
            drs.append(("south", cx, dw))
        # Keep 1-2 doors per room so rooms have real architectural walls
        rng.shuffle(drs)
        drs = drs[: rng.choice([1, 2])]
        r_lbl = f"L{floor_num} {role_names[idx % len(role_names)]} {idx + 1}"
        _add_room(rooms, walls, f"F{floor_num}-BSP{idx+1}", r_lbl, "ward", x0, y0, x1, y1, doors_spec=drs)
        _furnish_room_by_btype(walls, x0, y0, x1, y1, btype, rng)

    return walls, rooms


def _build_topo_staggered_spine(
    floor_num: int, h: float, btype: str, rng: random.Random
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Double-loaded central spine corridor with randomized room counts, staggered doorways & nurses' island."""
    lim = _r2(h * 0.88)
    dw = max(2.4, min(3.4, _r2(h * 0.13)))
    corr_half = _r2(max(2.2, min(4.2, lim * rng.uniform(0.18, 0.25))))
    walls: List[Dict[str, Any]] = []
    rooms: List[Dict[str, Any]] = []

    # Randomize number of rooms on North side (2..4) and South side (2..4) independently!
    n_north = rng.choice([2, 3, 4])
    n_south = rng.choice([2, 3, 4])

    def build_row(count: int, y_lo: float, y_hi: float, door_edge: str, tag: str) -> None:
        # Irregular architectural bay widths
        weights = [rng.uniform(0.75, 1.35) for _ in range(count)]
        tot = sum(weights)
        cur_x = -lim
        for k, wt in enumerate(weights):
            nxt_x = lim if k == count - 1 else _r2(cur_x + (lim * 2.0) * (wt / tot))
            if nxt_x - cur_x >= 3.2:
                dc = _r2((cur_x + nxt_x) * 0.5 + rng.uniform(-0.7, 0.7))
                _add_room(
                    rooms, walls, f"F{floor_num}-{tag}{k+1}", f"L{floor_num} {tag} Bay {k+1}", "ward",
                    cur_x, y_lo, nxt_x, y_hi, doors_spec=[(door_edge, dc, dw)],
                )
                _furnish_room_by_btype(walls, cur_x, y_lo, nxt_x, y_hi, btype, rng)
            cur_x = nxt_x

    build_row(n_north, corr_half, lim, "south", "North")
    build_row(n_south, -lim, -corr_half, "north", "South")

    # Central spine workstation / structural column colonnade
    for cx_col in (_r2(-lim * 0.38), _r2(lim * 0.38)):
        walls.append(_seg(cx_col - 0.55, 0.0, cx_col + 0.55, 0.0, 0.36, "obstacle"))

    return walls, rooms


def _build_topo_offset_ring_atrium(
    floor_num: int, h: float, btype: str, rng: random.Random
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Offset central atrium/core surrounded by an open ring promenade and asymmetric perimeter suites."""
    lim = _r2(h * 0.88)
    dw = max(2.4, min(3.4, _r2(h * 0.13)))
    walls: List[Dict[str, Any]] = []
    rooms: List[Dict[str, Any]] = []

    # Randomize atrium offset & size so no two rings look identical!
    ox = _r2(rng.uniform(-lim * 0.14, lim * 0.14))
    oy = _r2(rng.uniform(-lim * 0.14, lim * 0.14))
    cw = _r2(lim * rng.uniform(0.20, 0.28))
    cd = _r2(lim * rng.uniform(0.18, 0.26))
    core_doors = rng.choice([
        [("north", ox, dw), ("south", ox, dw)],
        [("east", oy, dw), ("west", oy, dw)],
        [("north", ox, dw), ("east", oy, dw), ("west", oy, dw)],
    ])
    _add_room(
        rooms, walls, f"F{floor_num}-ATRIUM", f"L{floor_num} Central Atrium", "core",
        ox - cw, oy - cd, ox + cw, oy + cd, doors_spec=core_doors,
    )

    # Perimeter suites around the ring (skip 1 random corner to create an open overlook lounge!)
    s_in = _r2(lim * rng.uniform(0.46, 0.54))
    all_corners = [
        ("NW", -lim, s_in, -s_in, lim, [("east", _r2((s_in + lim) * 0.5), dw), ("south", _r2((-lim - s_in) * 0.5), dw)]),
        ("NE", s_in, s_in, lim, lim, [("west", _r2((s_in + lim) * 0.5), dw), ("south", _r2((s_in + lim) * 0.5), dw)]),
        ("SW", -lim, -lim, -s_in, -s_in, [("east", _r2((-lim - s_in) * 0.5), dw), ("north", _r2((-lim - s_in) * 0.5), dw)]),
        ("SE", s_in, -lim, lim, -s_in, [("west", _r2((-lim - s_in) * 0.5), dw), ("north", _r2((s_in + lim) * 0.5), dw)]),
    ]
    skip_idx = rng.randrange(4)
    for k, (tag, x0, y0, x1, y1, drs) in enumerate(all_corners):
        if k == skip_idx:
            # Open corner terrace with 2 architectural columns
            walls.append(_seg(_r2((x0 + x1) * 0.5) - 0.35, _r2((y0 + y1) * 0.5), _r2((x0 + x1) * 0.5) + 0.35, _r2((y0 + y1) * 0.5), 0.42, "obstacle"))
            continue
        _add_room(rooms, walls, f"F{floor_num}-{tag}", f"L{floor_num} {tag} Suite", "office", x0, y0, x1, y1, doors_spec=drs)
        _furnish_room_by_btype(walls, x0, y0, x1, y1, btype, rng)

    # Add 2 side pods on randomized opposite edges
    if rng.random() < 0.5:
        _add_room(rooms, walls, f"F{floor_num}-NPOD", f"L{floor_num} North Pod", "lab", _r2(-s_in + 0.8), _r2(lim * 0.60), _r2(s_in - 0.8), lim, doors_spec=[("south", 0.0, dw)])
        _add_room(rooms, walls, f"F{floor_num}-SPOD", f"L{floor_num} South Pod", "lab", _r2(-s_in + 0.8), -lim, _r2(s_in - 0.8), _r2(-lim * 0.60), doors_spec=[("north", 0.0, dw)])
    else:
        _add_room(rooms, walls, f"F{floor_num}-WPOD", f"L{floor_num} West Pod", "lab", -lim, _r2(-s_in + 0.8), _r2(-lim * 0.60), _r2(s_in - 0.8), doors_spec=[("east", 0.0, dw)])
        _add_room(rooms, walls, f"F{floor_num}-EPOD", f"L{floor_num} East Pod", "lab", _r2(lim * 0.60), _r2(-s_in + 0.8), lim, _r2(s_in - 0.8), doors_spec=[("west", 0.0, dw)])

    return walls, rooms


def _build_topo_asymmetric_l_wing(
    floor_num: int, h: float, btype: str, rng: random.Random
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Asymmetric L-Wing Concourse: dense lab/office block on two sides + wide open hall & equipment bays."""
    lim = _r2(h * 0.88)
    dw = max(2.4, min(3.4, _r2(h * 0.13)))
    walls: List[Dict[str, Any]] = []
    rooms: List[Dict[str, Any]] = []

    w_cut = _r2(lim * rng.uniform(-0.38, -0.18))
    h_cut = _r2(lim * rng.uniform(0.18, 0.38))

    # West vertical wing (3 stacked rooms)
    ys = [-lim, _r2(-lim * 0.32), _r2(lim * 0.34), lim]
    for k in range(3):
        yc = _r2((ys[k] + ys[k + 1]) * 0.5)
        _add_room(rooms, walls, f"F{floor_num}-LW{k+1}", f"L{floor_num} West Wing {k+1}", "lab", -lim, ys[k], w_cut, ys[k + 1], doors_spec=[("east", yc, dw)])
        _furnish_room_by_btype(walls, -lim, ys[k], w_cut, ys[k + 1], btype, rng)

    # North horizontal wing (2 wide conference/surgical bays)
    mid_x = _r2((w_cut + lim) * 0.5 + rng.uniform(-1.0, 1.0))
    _add_room(rooms, walls, f"F{floor_num}-LN1", f"L{floor_num} North Hall A", "ward", w_cut + 0.4, h_cut, mid_x, lim, doors_spec=[("south", _r2((w_cut + mid_x) * 0.5), dw)])
    _add_room(rooms, walls, f"F{floor_num}-LN2", f"L{floor_num} North Hall B", "ward", mid_x, h_cut, lim, lim, doors_spec=[("south", _r2((mid_x + lim) * 0.5), dw)])

    # Open SE concourse with structured parallel islands / racks
    n_isl = rng.choice([2, 3])
    for k in range(n_isl):
        iy = _r2(-lim * 0.72 + (k + 0.5) * ((h_cut + lim * 0.55) / n_isl))
        walls.append(_seg(_r2(w_cut + lim * 0.28), iy, _r2(lim * 0.78), iy, 0.38, "obstacle"))

    return walls, rooms


def _build_topo_industrial_mezzanine(
    floor_num: int, h: float, btype: str, rng: random.Random
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Mezzanine sorting deck with structured parallel conveyor/racking bays + corner QA control suites."""
    lim = _r2(h * 0.88)
    dw = max(2.4, min(3.4, _r2(h * 0.13)))
    walls: List[Dict[str, Any]] = []
    rooms: List[Dict[str, Any]] = []

    # 2 diagonally opposite enclosed Control/QA offices
    ow = _r2(lim * rng.uniform(0.36, 0.46))
    od = _r2(lim * rng.uniform(0.34, 0.44))
    _add_room(rooms, walls, f"F{floor_num}-QA1", f"L{floor_num} Control Room", "control", -lim, lim - od, -lim + ow, lim, doors_spec=[("east", _r2(lim - od * 0.5), dw), ("south", _r2(-lim + ow * 0.5), dw)])
    _add_room(rooms, walls, f"F{floor_num}-QA2", f"L{floor_num} Systems Vault", "utility", lim - ow, -lim, lim, -lim + od, doors_spec=[("west", _r2(-lim + od * 0.5), dw), ("north", _r2(lim - ow * 0.5), dw)])

    # Parallel high-bay racking / server / conveyor banks with wide central cross-aisle
    n_rows = rng.choice([3, 4, 5])
    gap_x = _r2(lim * rng.uniform(0.14, 0.22))
    for k in range(n_rows):
        ry = _r2(-lim * 0.72 + (k / max(1, n_rows - 1)) * (lim * 1.44))
        if abs(ry) < lim * 0.52:
            walls.append(_seg(_r2(-lim * 0.75), ry, -gap_x, ry, 0.36, "obstacle"))
            walls.append(_seg(gap_x, ry, _r2(lim * 0.75), ry, 0.36, "obstacle"))

    return walls, rooms


def _build_topo_rooftop_penthouse(
    floor_num: int, h: float, btype: str, rng: random.Random
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Rooftop Mechanical Penthouse, Twin HVAC Chiller Enclosures & Open Helipad / Telemetry Deck."""
    lim = _r2(h * 0.88)
    dw = max(2.4, min(3.4, _r2(h * 0.14)))
    walls: List[Dict[str, Any]] = []
    rooms: List[Dict[str, Any]] = []

    p_w = _r2(lim * rng.uniform(0.42, 0.56))
    p_y = _r2(lim * rng.uniform(0.24, 0.36))
    _add_room(rooms, walls, f"F{floor_num}-PENT", f"L{floor_num} Penthouse Control", "control", -p_w, p_y, p_w, lim, doors_spec=[("south", _r2(rng.uniform(-1.0, 1.0)), dw * 1.15)])
    _add_room(rooms, walls, f"F{floor_num}-HVACW", f"L{floor_num} West Chiller Plant", "utility", -lim, -lim, _r2(-lim * 0.36), _r2(-lim * 0.22), doors_spec=[("east", _r2(-lim * 0.60), dw)])
    _add_room(rooms, walls, f"F{floor_num}-HVACE", f"L{floor_num} East Telemetry Bay", "utility", _r2(lim * 0.36), -lim, lim, _r2(-lim * 0.22), doors_spec=[("west", _r2(-lim * 0.60), dw)])
    # Solar / equipment skids flanking open helipad apron
    walls.append(_seg(_r2(-lim * 0.72), _r2(lim * 0.12), _r2(-lim * 0.72), _r2(lim * 0.58), 0.38, "obstacle"))
    walls.append(_seg(_r2(lim * 0.72), _r2(lim * 0.12), _r2(lim * 0.72), _r2(lim * 0.58), 0.38, "obstacle"))
    return walls, rooms


UPPER_TOPO_BUILDERS = {
    "bsp_modular_campus": _build_topo_bsp_rooms,
    "staggered_ward_spine": _build_topo_staggered_spine,
    "offset_ring_atrium": _build_topo_offset_ring_atrium,
    "asymmetric_l_wing": _build_topo_asymmetric_l_wing,
    "industrial_mezzanine": _build_topo_industrial_mezzanine,
    "rooftop_penthouse": _build_topo_rooftop_penthouse,
}


def _rotate_walls_rooms_90(
    walls: List[Dict[str, Any]], rooms: List[Dict[str, Any]], times: int
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Rotate a generated upper floorplan by 90*times degrees for rich architectural variety."""
    k = times % 4
    if k == 0:
        return walls, rooms

    def rot_pt(x: float, y: float) -> Tuple[float, float]:
        rx, ry = x, y
        for _ in range(k):
            rx, ry = ry, -rx
        return _r2(rx), _r2(ry)

    rw: List[Dict[str, Any]] = []
    for w in walls:
        nx1, ny1 = rot_pt(float(w["x1"]), float(w["y1"]))
        nx2, ny2 = rot_pt(float(w["x2"]), float(w["y2"]))
        rw.append({**w, "x1": nx1, "y1": ny1, "x2": nx2, "y2": ny2})

    rr: List[Dict[str, Any]] = []
    for rm in rooms:
        rc = dict(rm)
        if rc.get("cx") is not None and rc.get("cy") is not None:
            rc["cx"], rc["cy"] = rot_pt(float(rc["cx"]), float(rc["cy"]))
        rr.append(rc)
    return rw, rr


def _build_distinct_upper_floor_geometry(
    floor_num: int,
    h: float,
    btype: str,
    rng: random.Random,
    topo_key: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build genuinely varied, seed-driven architectural floorplans for Floors 2..4."""
    key = topo_key
    if key not in UPPER_TOPO_BUILDERS:
        if floor_num >= 4:
            key = "rooftop_penthouse"
        else:
            pool = ["bsp_modular_campus", "staggered_ward_spine", "offset_ring_atrium", "asymmetric_l_wing", "industrial_mezzanine"]
            key = rng.choice(pool)
    walls, rooms = UPPER_TOPO_BUILDERS[key](floor_num, h, btype, rng)
    # Apply random 0/90/180/270 orientation + optional mirror flip so every seed looks truly unique!
    rot_k = rng.randrange(4)
    walls, rooms = _rotate_walls_rooms_90(walls, rooms, rot_k)
    if rng.random() < 0.5:
        walls = [{**w, "y1": _r2(-float(w["y1"])), "y2": _r2(-float(w["y2"]))} for w in walls]
        rooms = [{**rm, "cy": _r2(-float(rm["cy"]))} if rm.get("cy") is not None else dict(rm) for rm in rooms]
    if h >= 22.0:
        walls, rooms = _subdivide_and_detail_building(walls, rooms, h, btype, rng)
    return walls, rooms


def generate_multi_floor_building(
    floor1_walls: List[Dict[str, Any]],
    half_size_m: float,
    building_type: str = "hospital",
    num_floors: int = 2,
    damage_mode: str = "earthquake",
    num_survivors_upper: int = 2,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    Given Floor 1's walls and desired `num_floors` (1..4), generate:
      - `stairs`: sloped physical staircases connecting Floor k -> Floor k+1 (staggered wings, clear landings)
      - `upper_floors`: list of genuinely distinct, seed-varied architectural layouts for Floor 2..N
      - `floor1_walls`: Floor 1 walls with guaranteed open approach around Stair 1->2 bottom landing
    """
    nf = max(1, min(4, int(num_floors)))
    h = max(6.0, float(half_size_m))
    bt = (building_type or "compound").lower()
    titles_map = UPPER_FLOOR_TITLES.get(bt, UPPER_FLOOR_TITLES["compound"])
    f1_trimmed = [dict(w) for w in floor1_walls]

    if nf <= 1:
        return {
            "num_floors": 1,
            "floor1_title": titles_map.get(1, "Level 1 · Ground"),
            "floor1_walls": f1_trimmed,
            "stairs": [],
            "upper_floors": [],
        }

    stair_run = _r2(max(3.6, min(5.8, h * 0.28)))
    clear_r = max(2.6, min(3.6, h * 0.16))

    # Pick a DIFFERENT architectural topology for every upper floor based on seed + building_type!
    rng_master = random.Random(int(seed) * 7919 + sum(ord(c) for c in bt) * 31)
    topo_pool = ["bsp_modular_campus", "offset_ring_atrium", "asymmetric_l_wing", "staggered_ward_spine", "industrial_mezzanine"]
    rng_master.shuffle(topo_pool)

    stairs: List[Dict[str, Any]] = []
    upper_raw: Dict[int, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = {}
    for idx_u, fl in enumerate(range(2, nf + 1)):
        rng_fl = random.Random(int(seed) * 1009 + fl * 9973 + idx_u * 353)
        chosen_topo = "rooftop_penthouse" if fl == 4 else topo_pool[idx_u % len(topo_pool)]
        upper_raw[fl] = _build_distinct_upper_floor_geometry(fl, h, bt, rng_fl, topo_key=chosen_topo)

    for k in range(1, nf):
        # Candidate stair centers biased so k=1 is slightly west/central, k=2 is east/central, k=3 is central-north
        x_bias = -h * 0.22 if (k % 2 == 1) else h * 0.24
        y_bias = -h * 0.14 if k == 1 else (h * 0.16 if k == 2 else 0.0)
        lower_walls = f1_trimmed if k == 1 else upper_raw[k][0]

        best_bot = [_r2(x_bias), _r2(y_bias)]
        best_top = [_r2(x_bias + stair_run), _r2(y_bias)]
        best_sc = -1e9
        lim_s = h * 0.62
        for gx in [x_bias, 0.0, -x_bias, -h * 0.32, h * 0.32]:
            for gy in [y_bias, 0.0, -h * 0.28, h * 0.28]:
                bx = float(max(-lim_s, min(lim_s - stair_run, gx)))
                by = float(max(-lim_s, min(lim_s, gy)))
                tx = bx + stair_run
                ty = by
                # Avoid overlapping previous stair landing
                too_close = False
                for prev_st in stairs:
                    if math.hypot(bx - prev_st["top_xy"][0], by - prev_st["top_xy"][1]) < clear_r * 1.6:
                        too_close = True
                        break
                if too_close:
                    continue
                d_low = min((_point_wall_dist(w, bx, by) for w in lower_walls), default=8.0)
                d_up = min((_point_wall_dist(w, tx, ty) for w in upper_raw[k + 1][0]), default=8.0)
                sc = min(d_low, 3.5) + min(d_up, 3.5) - 0.04 * math.hypot(bx - x_bias, by - y_bias)
                if sc > best_sc:
                    best_sc = sc
                    best_bot = [_r2(bx), _r2(by)]
                    best_top = [_r2(tx), _r2(ty)]

        # Carve clean landing zones on both the lower floor and the upper floor
        if k == 1:
            f1_trimmed = _clear_zone_walls(f1_trimmed, best_bot[0], best_bot[1], clear_r)
        else:
            upper_raw[k] = (_clear_zone_walls(upper_raw[k][0], best_bot[0], best_bot[1], clear_r), upper_raw[k][1])
        upper_raw[k + 1] = (_clear_zone_walls(upper_raw[k + 1][0], best_top[0], best_top[1], clear_r), upper_raw[k + 1][1])

        stairs.append({
            "id": f"STAIR-{k}-{k+1}",
            "from_floor": k,
            "to_floor": k + 1,
            "bot_xy": best_bot,
            "top_xy": best_top,
            "width_m": _r2(max(1.8, min(2.6, h * 0.10))),
            "discovered": False,
        })

    # Place blind-hidden upper-floor survivors clear of walls & stair landings
    upper_floors_out: List[Dict[str, Any]] = []
    for fl in range(2, nf + 1):
        uwalls, urooms = upper_raw[fl]
        rng_s = random.Random(seed + fl * 1777)
        # Distribute survivors across upper floors (1-2 per upper floor)
        n_s = max(1, min(2, int(num_survivors_upper))) if fl == 2 else 1
        usurvs: List[Dict[str, Any]] = []
        room_pts = [(float(rm.get("cx", 0.0)), float(rm.get("cy", 0.0)), str(rm.get("name", "Upper Suite"))) for rm in urooms if rm.get("role") != "core"]
        rng_s.shuffle(room_pts)
        fallback_pts = [(-h * 0.58, h * 0.58, "NW Suite"), (h * 0.58, -h * 0.58, "SE Suite"), (h * 0.58, h * 0.58, "NE Suite")]
        cand_pts = room_pts + fallback_pts
        for px, py, rlabel in cand_pts:
            if len(usurvs) >= n_s:
                break
            if any(math.hypot(px - st["top_xy"][0], py - st["top_xy"][1]) < 3.6 or math.hypot(px - st["bot_xy"][0], py - st["bot_xy"][1]) < 3.6 for st in stairs):
                continue
            if any(_point_wall_dist(w, px, py) < 0.75 for w in uwalls):
                continue
            if any(math.hypot(px - es["x"], py - es["y"]) < 4.0 for es in usurvs):
                continue
            usurvs.append({
                "id": f"F{fl}-SURV-{len(usurvs) + 1}",
                "x": _r2(px),
                "y": _r2(py),
                "floor": fl,
                "signature": f"{rlabel} Thermal",
                "discovered": False,
                "status": "hidden",
                "health_pct": round(82.0 + (fl % 2) * 8.0, 1),
                "triage_level": "urgent",
                "drain_per_step": 0.025,
                "assigned_robot_id": None,
                "carrier_robot_id": None,
            })

        upper_floors_out.append({
            "floor": fl,
            "title": titles_map.get(fl, f"Level {fl} · Upper Wing"),
            "walls": uwalls,
            "rooms": urooms,
            "survivors": usurvs,
        })

    return {
        "num_floors": nf,
        "floor1_title": titles_map.get(1, "Level 1 · Ground"),
        "floor1_walls": f1_trimmed,
        "stairs": stairs,
        "upper_floors": upper_floors_out,
    }
