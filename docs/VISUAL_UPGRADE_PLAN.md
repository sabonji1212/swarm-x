# SWARM-X Visual Upgrade Plan

Comprehensive visual, layout, 3D rendering, and UX upgrade plan for SWARM-X across Live Operations (`/`), Arena Studio (`/map-builder`), Telemetry & Replay (`/analytics`), Mobile Commander (`/mobile`), and NVIDIA Isaac Sim 6.2.0 (`run_isaac_3d.py`).

## 1. Layout & Focus Mode
- Widen the primary 3D/2D map canvas (`~62–68%` viewport width) and turn the right rail into a tabbed, collapsible side dock (`All`, `Fleet`, `AI`, `Safety`).
- Add **Focus Mode (`F`)** hiding side panels so the map fills the screen with a floating 3-KPI HUD (`Coverage`, `Rescued`, `Active Fleet`) and 1-line color legend.

## 2. Typography & Semantic Color Language
- Minimum `11px` labels, `13px` body, `22–28px` KPI numerals; monospace strictly for telemetry numbers (`tabular-nums`).
- Semantic color tokens: Green = safe/rescued, Amber = in-progress/warning, Red = danger/fault, Blue/Cyan = robots/sensors.
- Persistent `<details>` open/closed state in `localStorage`.

## 3. 3D Viewport Engine (`dashboard/swarmx_3d.js`)
- Smooth position interpolation (`lerp`) for all rovers & micro-drones.
- Glowing breadcrumb movement trails, distinct role silhouettes, animated LiDAR sweep rings, translucent drone scan cones, and survivor discovery pulses.
- Non-overlapping label placement (bounding-box collision avoidance + zoom-out decluttering).
- Floor stack **Explode Slider** (`0.5×–1.8×`) and translucent ghost rendering for non-focused upper floors.
- Soft wall ground shadows, varied city building heights/window bands, biome warning rings, and an automatic **radar minimap** for large (`>= 100m`) arenas and 5 km Mega Cities.

## 4. Motion, Toasts, Analytics, Studio & Mobile
- Fixed bottom-right **Toast Stack** (zero layout shift) with `<300ms` transitions and `prefers-reduced-motion` support.
- Replay timeline **event markers** (survivor found, rescued, fault) + `@media print` styles in `/analytics`.
- Thumb-friendly `>= 48px` controls and sticky bottom action bar in `/mobile`.

## 5. NVIDIA Isaac Sim 6.2.0 (`run_isaac_3d.py`)
- Smooth interpolated camera preset transitions (`lerp`) and 3D rover path breadcrumb markers in the RTX viewport.
