"""Distributed Contract-Net Protocol (CNP) Auction Bidding for SWARM-X.

Computes transparent, decentralized peer-to-peer bids for high-priority tasks
(survivor extraction, field repair, and top frontier sectors) based on:
  - Euclidean/corridor travel cost
  - Remaining battery reserve
  - Unit class affinity bonus (Medic for rescue, Tech for repair, Scout for speed)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional


def run_contract_net_auction(
    robots: List[Dict[str, Any]],
    survivors: List[Dict[str, Any]],
    faulted_robots: List[Dict[str, Any]],
    step: int,
) -> List[Dict[str, Any]]:
    """Run one decentralized Contract-Net auction round and return winning bid records."""
    tasks: List[Dict[str, Any]] = []

    for sv in survivors:
        if sv.get("discovered") and sv.get("status") not in ("rescued", "carried"):
            tasks.append({
                "task_id": str(sv.get("id", "SURV")),
                "task_type": "rescue",
                "x": float(sv["x"]),
                "y": float(sv["y"]),
            })

    for fr in faulted_robots:
        tasks.append({
            "task_id": f"REPAIR-R{fr['id']}",
            "task_type": "repair",
            "x": float(fr["x"]),
            "y": float(fr["y"]),
        })

    # Also auction active frontier exploration targets so decentralized bidding is always live & visible
    if len(tasks) < 4:
        for bot in robots:
            tgt = bot.get("target")
            if bot.get("active", True) and isinstance(tgt, (list, tuple)) and len(tgt) >= 2:
                tasks.append({
                    "task_id": f"FRONTIER-{bot['id']}",
                    "task_type": "frontier",
                    "x": float(tgt[0]),
                    "y": float(tgt[1]),
                })
                if len(tasks) >= 4:
                    break

    if not tasks:
        return []

    active_bidders = [r for r in robots if r.get("active", True) and r.get("role") != "relay"]
    if not active_bidders:
        return []

    winners: List[Dict[str, Any]] = []
    claimed_rids = set()

    for task in tasks[:6]:
        tx, ty = task["x"], task["y"]
        ttype = task["task_type"]
        bids: List[Dict[str, Any]] = []

        for bot in active_bidders:
            rid = int(bot["id"])
            if rid in claimed_rids:
                continue
            bx, by = float(bot["x"]), float(bot["y"])
            dist = math.hypot(tx - bx, ty - by)
            bat = float(bot.get("battery_pct", 100.0))
            ucls = str(bot.get("unit_class", "scout")).lower()

            class_bonus = 0.0
            if ttype == "rescue" and ucls == "medic":
                class_bonus = 28.0
            elif ttype == "repair" and ucls == "tech":
                class_bonus = 35.0
            elif ucls == "scout":
                class_bonus = 8.0

            score = round(100.0 - dist * 1.4 + bat * 0.22 + class_bonus, 1)
            bids.append({
                "robot_id": rid,
                "unit_class": ucls,
                "dist_m": round(dist, 1),
                "bid_score": score,
            })

        if not bids:
            continue
        bids.sort(key=lambda b: b["bid_score"], reverse=True)
        win = bids[0]
        claimed_rids.add(win["robot_id"])
        winners.append({
            "step": int(step),
            "task_id": task["task_id"],
            "task_type": ttype,
            "x": round(tx, 2),
            "y": round(ty, 2),
            "winner_id": win["robot_id"],
            "winner_class": win["unit_class"],
            "winning_bid": win["bid_score"],
            "runner_up_bid": bids[1]["bid_score"] if len(bids) > 1 else None,
            "num_bidders": len(bids),
        })

    return winners
