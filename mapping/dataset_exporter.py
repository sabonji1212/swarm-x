"""Synthetic YOLO / COCO Dataset Exporter (Replicator-Compatible).

Exports a ready-to-train object detection dataset (`images/`, `labels/*.txt`,
`annotations.json`, `data.yaml`) of survivors, hazards, rovers, and walls from
the active SWARM-X mission — using live RTX FPV frames when Isaac Sim is running
plus synthesized multi-rover orthographic & sensor views.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

CLASSES = [
    {"id": 0, "name": "survivor"},
    {"id": 1, "name": "hazard_plume"},
    {"id": 2, "name": "rover"},
    {"id": 3, "name": "dynamic_obstacle"},
]


def _world_to_px(x: float, y: float, half_m: float, size: int) -> Tuple[float, float]:
    px = ((x + half_m) / (2.0 * half_m)) * size
    py = ((half_m - y) / (2.0 * half_m)) * size
    return px, py


def export_yolo_coco_dataset(
    exports_root: Path,
    state_gt: Dict[str, Any],
    fpv_jpeg: Optional[bytes] = None,
    num_frames: int = 8,
) -> Dict[str, Any]:
    """Generate a YOLO + COCO synthetic dataset folder under exports/dataset_<ts>/."""
    ts = time.strftime("%Y%m%d_%H%M%S")
    ds_dir = exports_root / f"dataset_{ts}"
    img_dir = ds_dir / "images"
    lbl_dir = ds_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    half_m = float(state_gt.get("arena_half_size_m", 15.0))
    walls = state_gt.get("walls") or []
    survivors = state_gt.get("survivors") or []
    hazards = state_gt.get("hazards") or []
    robots = state_gt.get("robots") or []
    dyn_xy = state_gt.get("dynamic_xy")

    coco_images: List[Dict[str, Any]] = []
    coco_anns: List[Dict[str, Any]] = []
    ann_id = 1
    img_id = 1
    W, H = 640, 640

    # 1. Include live Isaac Sim RTX FPV frame if currently streaming
    if fpv_jpeg:
        fpv_name = "frame_000_rtx_fpv.jpg"
        (img_dir / fpv_name).write_bytes(fpv_jpeg)
        (lbl_dir / "frame_000_rtx_fpv.txt").write_text("", encoding="utf-8")
        coco_images.append({"id": img_id, "file_name": f"images/{fpv_name}", "width": 640, "height": 360})
        img_id += 1

    # 2. Generate clean annotated overhead & zoomed tactical sensor crops
    crops = [
        ("full_arena", 0.0, 0.0, half_m),
    ]
    for i, sv in enumerate(survivors[:4]):
        crops.append((f"surv_{i+1}_crop", float(sv["x"]), float(sv["y"]), max(6.0, half_m * 0.35)))
    for i, hz in enumerate(hazards[:2]):
        crops.append((f"haz_{i+1}_crop", float(hz["x"]), float(hz["y"]), max(7.0, half_m * 0.40)))
    for i, r in enumerate(robots[: max(1, num_frames - len(crops))]):
        crops.append((f"rover_{r.get('id', i)}_crop", float(r["x"]), float(r["y"]), max(6.5, half_m * 0.35)))

    for tag, cx, cy, span_half in crops[:num_frames]:
        im = Image.new("RGB", (W, H), (14, 20, 30))
        dr = ImageDraw.Draw(im)

        def to_px(wx: float, wy: float) -> Tuple[float, float]:
            px = ((wx - (cx - span_half)) / (2.0 * span_half)) * W
            py = (((cy + span_half) - wy) / (2.0 * span_half)) * H
            return px, py

        # Draw walls
        for w in walls:
            p1 = to_px(float(w["x1"]), float(w["y1"]))
            p2 = to_px(float(w["x2"]), float(w["y2"]))
            col = (56, 189, 248) if w.get("kind") == "wall" else (245, 158, 11)
            dr.line([p1, p2], fill=col, width=max(2, int(round(float(w.get("thickness", 0.4)) / (2.0 * span_half) * W))))

        yolo_lines: List[str] = []

        def _record_box(cls_id: int, wx: float, wy: float, rad_m: float, fill: Tuple[int, int, int]) -> None:
            nonlocal ann_id
            px, py = to_px(wx, wy)
            rp = max(6.0, (rad_m / (2.0 * span_half)) * W)
            if px + rp < 0 or px - rp > W or py + rp < 0 or py - rp > H:
                return
            dr.ellipse([px - rp, py - rp, px + rp, py + rp], fill=fill, outline=(255, 255, 255), width=1)
            x1 = max(0.0, px - rp)
            y1 = max(0.0, py - rp)
            x2 = min(float(W), px + rp)
            y2 = min(float(H), py + rp)
            bw, bh = x2 - x1, y2 - y1
            if bw < 3.0 or bh < 3.0:
                return
            xc_n = (x1 + bw * 0.5) / W
            yc_n = (y1 + bh * 0.5) / H
            yolo_lines.append(f"{cls_id} {xc_n:.6f} {yc_n:.6f} {bw / W:.6f} {bh / H:.6f}")
            coco_anns.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cls_id,
                "bbox": [round(x1, 1), round(y1, 1), round(bw, 1), round(bh, 1)],
                "area": round(bw * bh, 1),
                "iscrowd": 0,
            })
            ann_id += 1

        for hz in hazards:
            _record_box(1, float(hz["x"]), float(hz["y"]), float(hz.get("radius_m", 1.8)), (245, 158, 11))
        for sv in survivors:
            _record_box(0, float(sv["x"]), float(sv["y"]), 0.9, (16, 185, 129))
        for r in robots:
            _record_box(2, float(r["x"]), float(r["y"]), 0.65, (59, 130, 246) if r.get("active", True) else (239, 68, 68))
        if isinstance(dyn_xy, (list, tuple)) and len(dyn_xy) == 2:
            _record_box(3, float(dyn_xy[0]), float(dyn_xy[1]), 0.9, (244, 63, 94))

        fname = f"frame_{img_id:03d}_{tag}.png"
        im.save(img_dir / fname)
        (lbl_dir / f"frame_{img_id:03d}_{tag}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")
        coco_images.append({"id": img_id, "file_name": f"images/{fname}", "width": W, "height": H})
        img_id += 1

    coco_doc = {
        "info": {"description": "SWARM-X Synthetic Search-and-Rescue Dataset", "created": ts},
        "categories": CLASSES,
        "images": coco_images,
        "annotations": coco_anns,
    }
    (ds_dir / "annotations.json").write_text(json.dumps(coco_doc, indent=2), encoding="utf-8")
    (ds_dir / "data.yaml").write_text(
        f"path: {ds_dir.as_posix()}\ntrain: images\nval: images\nnames:\n"
        + "\n".join(f"  {c['id']}: {c['name']}" for c in CLASSES)
        + "\n",
        encoding="utf-8",
    )

    return {
        "status": "ok",
        "dataset_dir": str(ds_dir),
        "relative_url": f"/exports/{ds_dir.name}/annotations.json",
        "num_images": len(coco_images),
        "num_annotations": len(coco_anns),
        "classes": [c["name"] for c in CLASSES],
        "includes_rtx_fpv": bool(fpv_jpeg),
    }
