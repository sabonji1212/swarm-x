# SWARM-X — GenAI Devpost Submission & Demo Script

## Tagline
**Zero-Cost Local Edge GenAI + Autonomous Multi-Robot Blind Search-and-Rescue Digital Twin (30 m Buildings to 5 km Mega Cities) with NVIDIA Isaac Sim RTX.**

---

## Inspiration
In real earthquakes, building collapses, plane crashes, and urban floods, first responders never have an up-to-date floorplan — GPS fails indoors, cloud internet is down, and smoke or aftershocks change the environment every minute. Most robotics simulators either cheat by giving robots the full map upfront, rely on paid cloud LLM APIs that fail offline, or stop at tiny 2D toy grids.

We built **SWARM-X** to bridge **true blind multi-robot autonomy**, **100% local zero-cost Edge GenAI (`$0.00` via Ollama `gemma3:4b`)**, and **photorealistic NVIDIA Isaac Sim 6.2.0 RTX visualization** inside one self-contained, zero-CDN digital twin.

---

## What It Does
1. **Three Procedural Disaster Scales (30 m to 5 km):**
   - **Multi-Floor Buildings (1–4 Floors):** Procedural hospitals, warehouses, subways, and campuses linked by sloped 3D staircases, plus blueprint image vectorization and OpenStreetMap import.
   - **120 m Outdoor & Organic Terrains:** Zero-overlap *Earthquake Village*, *Plane Crash Site*, *Organic Cave*, and *Desert Canyon* with solid 3D caps, water pools, scorched trenches, and dynamic moving hazards (`ROCKFALL`, `BOULDER`, `EMBER GUST`, `FLOOD WAVE`).
   - **1 km – 5 km Mega City Mode:** Spacious, multi-district *Downtown Metropolis*, *Coastal Harbor*, and *Historic Medina* with adaptive `140×140` occupancy grids and long-range urban LiDAR.
2. **True Blind Multi-Rover + Air-Ground Drone Autonomy:**
   - 10 heterogeneous ground units (**Quadruped Scouts**, **LiDAR Mappers**, **Tracked Medics**, **Firefighting Techs**) + **0–6 Autonomous Micro-Drones** spawn outside in the Floor 1 Command Bay, enter only through the single open entrance doorway, respect solid walls, and merge maps via wall-occluded peer-to-peer gossip.
   - Multi-policy planner (**Voronoi + A\***, **PPO Actor-Critic RL**, **Contract-Net Auctions**, **Plugin SDK**) protected by a mathematical **Control Barrier Function (CBF) Safety Shield**.
3. **Zero-Cost Local Edge GenAI (`$0.00`):**
   - Bilingual **EN/FR Natural-Language Commander** (`"Envoie 3 scouts au nord-est"`, `"Avoid the gas hazard"`, `"Why did R2 stop?"`).
   - **AI Root-Cause Coach**, **Black Box Incident Investigator**, and **Real-Photo Disaster Vision Triage** powered by local Ollama (`gemma3:4b`) with deterministic edge fallback.
4. **NVIDIA Isaac Sim 6.2.0 Live RTX + Path-Traced 1080p HD Cinema:**
   - Live RTX 5060 Ti 3D visualizer with DLSS Balanced, exploded multi-floor steel-column cutaway, live `F1–F4` floor isolation, per-biome PBR materials, and **6 hands-free camera modes** (`Auto-Orbit 360°`, `Top-Down Cutaway`, `Follow Robot`, `Auto Director`, `Robot FPV`, `Overview`).
   - Offline **Path-Traced 1080p HD MP4 Cinema Renderer** (`128 SPP`, 8 bounces, OptiX AI Denoiser, 1024×1024 procedural PBR textures, Golden-Hour sky dome) directly from the web dashboard.

---

## How We Built It
- **Backend & Real-Time Physics:** Python 3, FastAPI, WebSockets, vectorized NumPy LiDAR raycasting (`mapping/fast_kernels.py`), adaptive `DiscoveredOccupancyGrid2D`, and embedded SQLite WAL persistence (`bridge/db.py`).
- **Autonomy & Safety:** Voronoi frontier exploration, inflated grid A*, Clipped-Surrogate PPO Actor-Critic (`ai/rl_policy.py`), Contract-Net auctions (`ai/auction_bidding.py`), and a strict Control Barrier Function (`ai/safety_shield.py`).
- **Local Edge GenAI:** Local Ollama REST integration (`gemma3:4b`) with JSON-schema constraints, OpenCV Stage-1 visual triage, and deterministic fallback (`ai/local_llm.py`, `ai/blackbox_and_vision.py`).
- **Offline 3D Web Suite:** Zero-CDN HTML5/CSS/JS with a custom 3D isometric/perspective cuboid viewport (`dashboard/swarmx_3d.js`) across `/`, `/map-builder`, `/analytics`, `/mobile`, and printable `/api/report/html`.
- **3D Digital Twin & Offline Cinema:** NVIDIA Isaac Sim 6.2.0 USD/PBR procedural scene builders (`run_isaac_3d.py`, `replay_isaac_3d.py`) + procedural 1024×1024 PBR texture synthesizer & H.264 MP4 encoder (`tools/cinema_pbr_assets.py`).

---

## Challenges We Ran Into
- **Preventing Ground-Truth Leakage:** Ensuring undiscovered walls, upper floors, roofs, and survivors never leak into `/api/state`, replay frames, or drone paths while keeping A* responsive.
- **Scaling from 30 m Rooms to 5 km Cities:** Eliminating grid memory blowups (`max_cells = 512` guard) and collision substep explosions while scaling LiDAR range and rover cruising speeds cleanly.
- **Isaac Sim RTX Readability & Performance:** Solving opaque multi-floor ceiling occlusion and stacked glass glare via an exploded steel-column architectural cutaway with live `F1–F4` floor isolation and DLSS Balanced.
- **Zero-Cost Offline AI Reliability:** Ensuring every GenAI feature runs at `$0.00` locally via Ollama `gemma3:4b` and degrades gracefully with deterministic edge reasoning when Ollama is offline.

---

## Accomplishments We're Proud Of
- **100% Offline, `$0.00` Edge Stack:** Zero external CDNs, zero paid API keys, verified across 5 automated regression suites (`tests/test_swarmx_suite.py` — 100% pass).
- **Unified Multi-Scale Platform:** One seamless pipeline from 1–4 floor indoor hospitals to 120 m organic caves and 5 km × 5 km Mega Cities.
- **Production-Grade Cinema Export:** One-click Path-Traced 1080p HD MP4 mission review videos rendered directly from saved `.swarmx.json` telemetry.

---

## What's Next
- Real ROS 2 / Isaac ROS Nav2 hardware-in-the-loop bridge for physical quadrupeds and micro-UAVs.
- Distributed multi-operator WebRTC incident command with live thermal camera ingestion.
- Trained YOLOv8n/v11 weights fine-tuned on our domain-randomized synthetic disaster datasets.

---

## 2.5-Minute Demo Video / Professor Presentation Script

| Time | Screen / Tab | Action & Talking Point |
|---|---|---|
| **0:00 – 0:20** | Path-Traced MP4 B-Roll → `/` | Open with 10s of Path-Traced 1080p cinema footage. Explain the problem: real disaster robots enter blind with zero cloud internet. |
| **0:20 – 0:50** | `/` Live Operations | Click **Launch 3F Demo**. Show 10 heterogeneous rovers + 2 Micro-Drones entering strictly through the single Command Bay entrance, climbing 3D stairs, and revealing floors blindly. |
| **0:50 – 1:25** | `/map-builder` Arena Studio | Flip through all **3 Modes**: **Building (1–4F)** → **Outdoor (120m Organic Cave / Desert Canyon)** → **Mega City (5 km Downtown Metropolis)**. Click **Apply Map**. |
| **1:25 – 1:55** | `/` Edge AI + Superpowers | Type `"Envoie 3 scouts au nord-est"` and `"Why did R0 choose that target?"` in **Local Ollama (`$0.00`)**, trigger an **Aftershock**, draw a **Whiteboard Arrow**, and show **Open 3D Isaac Sim** live in **Auto-Orbit 360°** + **F1/F2 isolation**. |
| **1:55 – 2:30** | `/analytics` & `/api/report/html` | Scrub the 3D replay timeline, open the **1-Page Printable Mission Report**, click **Render Path-Traced HD MP4**, and close on the final rendered cinema clip. |
