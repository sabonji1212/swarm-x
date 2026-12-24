# SWARM-X — Saved Next-Phase Roadmap (GenAI Devpost Priority)

Saved on 2026-12-13. Ready to execute in the next session.

## Sprint 0 (TOP PRIORITY — Real-World Utility & True Architectural Maps!)
*User Feedback: Current maps feel too small and basic/random, and the tool needs to feel genuinely usable IRL (not just a toy demo).*
1. **True Large-Scale Architectural Floorplan Engine (60m–150m+) + 5 Flagship Built-In Examples:**
   - Build 5 immediately playable, architecturally authentic **Flagship Real-Scale Facilities** right out of the box so users & judges can simulate realistic buildings in 1 click before uploading their own:
     - *Trauma Hospital Wing (100m × 100m):* Reception lobby, ambulance bay, ER trauma bays, ICU wards, surgical suites, radiology vault, central nurse spine, stairwells.
     - *Metro Subway Concourse (120m × 80m):* Ticket hall, turnstile concourse, twin rail platforms, structural column rows, service tunnels, ventilation shafts.
     - *Logistics Fulfillment Center (120m × 120m):* Loading docks, high-bay racking aisles, cross-aisles, cold-storage sealed room, shipping offices.
     - *Earthquake Commercial Mall (100m × 100m):* Central atrium, anchor stores, food court, collapsed rubble zones, emergency exits.
     - *Subterranean Research Campus (90m × 90m):* Airlock bay, ring corridor, cleanroom labs, central reactor/server vault, emergency shelter.
   - True architectural rules (named rooms, proper doorway openings with jambs, corridor spines, pillar grids, zero random floating sticks) + adaptive multi-res grid so 120m×120m runs smoothly at 60 FPS.
2. **Real Building Blueprint -> Clean 3D Twin (Upgraded Vectorizer + OpenStreetMap):**
   - Upgrade image floorplan import with clean straight-line wall snapping, doorway preservation, and noise removal so uploading *any real hospital/school/office blueprint* produces a crisp, accurate 2D/3D rescue arena.
   - Optional **OpenStreetMap Real-World Building Import** (type any real address/campus -> instant rescue twin).
3. **Real-World First-Responder Pre-Incident Planner & Robotics SDK:**
   - **Pre-Incident Rescue Analysis:** Upload a real building plan -> SWARM-X computes minimum rovers needed, radio dead-zones, collapse bottlenecks, and estimated sweep time.
   - **Drop-In Custom Policy SDK (`plugins/`):** Robotics engineers can drop their own Python swarm controller into `plugins/` and benchmark it immediately in 2D + 3D PhysX.

### Sprint 0 — Detailed Map Engine & Real-World Utility Picks (Batch C)
**Core insight:** Today the generator emits raw wall segments directly (and LLMs are bad at coordinates). Replace with an architect-style pipeline:
`Room Program -> Adjacency Graph -> Layout Solver -> Doors & Corridors -> Disaster Damage Pass -> Interior Props`.
The local LLM only writes the *room program* (intent); a deterministic solver produces clean geometry.

**Map Generation**
- **#D1 Room-Program Generator:** List of rooms with sizes + required adjacencies (ICU next to OR, lobby at entrance, ER next to ambulance bay) laid out by a solver along corridor spines.
- **#D2 Intact Building First, Then Disaster Damage Pass:** Generate a clean building, then apply earthquake / fire / blast damage — collapses cluster around structural failure points, blocked doors, plausible debris fields.
- **#D5 Realistic Victim Placement:** Victims placed by building type + time of day (night: patients in beds; day: occupants at desks; evacuation: stairwells/corridors) instead of random.
- **#D6 Building-Code Validator + Realism Score:** Checks dead-end corridor length, door widths, egress distance, and full reachability; auto-rejects bad maps.

**Real-World Utility**
- **#D10 Entry-Point Optimizer:** Simulate the mission from every possible entrance and recommend the fastest / highest-coverage entry.
- **#D11 Fleet-Sizing Curve:** Run 2–16 robots, plot time-to-90%-coverage vs fleet size ("little gain beyond N robots for this building").
- **#D13 Standard Robotics Export:** ROS `map_server` format (`.pgm` + `.yaml`) plus sector assignments so outputs can be loaded on real robots.
- **#D15 Printable Search-Plan Report (PDF):** One-page plan with assigned sectors, recommended entry, hazards, estimated sweep time, and required robot count.

**Simulate-First Onboarding**
- **#D17 Gallery Landing Page:** Thumbnails of flagship buildings with 1-click "Simulate" as the first screen.
- **#D18 Pre-Recorded Showcase Runs:** Each flagship map ships with a saved replay so the demo works even without Isaac Sim / a GPU.

## Zero-Cost Local Edge GenAI Architecture (No Paid API Tokens!)
- **Hardware Advantage:** NVIDIA GeForce RTX 5060 Ti (16 GB VRAM) runs **100% free, unlimited local Vision-Language + Tool-Calling LLMs** via **Ollama** (`http://127.0.0.1:11434`) — e.g. `gemma3:4b` or `qwen2.5vl:3b` (~3.5 GB VRAM, leaving 12+ GB for Isaac Sim Ultra RTX).
- **Devpost Pitch Angle:** *"Offline-first Edge GenAI for real disaster zones where cloud/cell networks are destroyed — zero API cost, zero rate limits."*
- **Provider Fallback Chain:** Local Ollama (free) -> Optional Gemini Free Tier (if key set) -> Fast deterministic fallback.

## GenAI Devpost Winning Pack (Final Curated Execution Order)
1. **Local Ollama Edge AI Core (`ai/local_llm.py`):** Unified zero-cost local `gemma3:4b` / `qwen2.5vl:3b` client (`127.0.0.1:11434`) with live latency & `$0.00 Offline Edge` proof badge + automatic deterministic fallback.
2. **Local VLM Vision Triage on Live RTX FPV:** Feed live NVIDIA Isaac Sim RTX FPV JPEG frames into local Vision LLM for real-time visual survivor/hazard triage cards.
3. **Bilingual (EN/FR) Voice + Text Tactical Commander (#16 + #C1 + #C5):** Web Speech / Whisper voice + text input -> Local Ollama JSON tool-calling + "Why did R4 do that?" rover Q&A + tactical radio voice callouts (#C2).
4. **Local Prompt -> 3D Disaster Twin:** Wire local Ollama into `POST /api/map/generate` so free natural-language prompts build structured 3D Isaac Sim arenas with zero paid API tokens.
5. **Live Multi-Cam RTX FPV Wall (#19 + #27) + Clean Collapsible UI:** Smooth low-latency live RTX FPV stream, 2x2 Quad-View POV wall, and uncluttered main operations layout.
6. **Formal Safety Shield CBF (#B17) + "Inject Chaos" Resilience Button (#C13) + Blind vs. Ground-Truth Curtain Slider (#C8):** High-impact visual proofs for the 3-minute Devpost video.
7. **1-Click "Showcase Demo" Mode (#B24) + Replicator Dataset Export (#6) + `demo_judge.bat` (#30 / #C14):** Choreographed 90-second demo mode, synthetic YOLO/COCO dataset export, and 1-click judge quick-start.

## Full Saved Feature Backlog (22 Items)

### NVIDIA Isaac Sim & RTX 5060 Ti 16GB
- **#5 Real Thermal / Depth / Semantic Camera Modes from Isaac Sim:** Stream actual Isaac Sim Depth, Semantic Segmentation, and Thermal IR render products into the dashboard's FPV PiP window.
- **#6 1-Click Synthetic Dataset Generator (`isaacsim.replicator`):** Export COCO/YOLO-formatted RGB + Depth + Bounding Boxes + Segmentation masks of survivors, hazards, and rubble straight from onboard rover cameras.
- **#10 Official NVIDIA Asset Downloader Wizard:** Non-blocking background downloader that caches official NVIDIA Nova Carter, Clearpath Jackal, Unitree Go2/Spot, and NVIDIA People USDs locally onto SSD for instant Ultra-mode loading.

### Swarm AI, Autonomy & Multi-Agent Intelligence
- **#11 Real PyTorch PPO / MAPPO Multi-Agent RL Trainer (GPU-Accelerated):** Upgrade `ai/rl_policy.py` to a GPU-trained PyTorch Multi-Agent PPO policy on RTX 5060 Ti with live reward/loss curves, checkpoint save/load, and policy arena battles.
- **#12 Vision-Based Survivor Detection (Real YOLO on RTX FPV):** Run YOLOv8/YOLO11 on live RTX FPV camera frames so rovers visually detect human survivors instead of distance-based discovery.
- **#15 Adversarial / Moving Threat AI (Patrol + Pursuit):** Upgrade `DYN` to an intelligent patrol/pursuit hazard unit (or falling aftershock debris) that rovers must predict, flank, or jam.
- **#16 LLM-Powered Mission Commander (Real Gemini Tool-Calling):** Upgrade `ai/nl_commander.py` with Gemini function-calling to execute complex natural-language multi-step tactical plans in English/French.
- **#18 Swarm Energy & Charging Queue Scheduler:** Smart dock scheduling prioritizing survivor-carrying Medics and staggering Scout recharges so exploration never stalls.

### Web Dashboard & Mission Control
- **#19 Multi-Camera Quad-View Wall (4 Live Rover POVs at Once):** 2x2 split-screen CCTV wall showing 4 rovers' live RTX FPV feeds simultaneously with click-to-takeover WASD teleop.
- **#22 Interactive Scenario Campaign Mode (5 Progressive Rescue Missions):** Pre-built scripted disaster missions (Hospital Collapse, Metro Gas Leak, Night Warehouse Fire, Earthquake Block, Fortified Bunker) with bronze/silver/gold scoring and leaderboard.

### Engineering, Benchmarking & Deployment
- **#25 ROS 2 + Nav2 + RViz2 Full Demo Package:** Launch files, TF2 (`map -> odom -> base_link`), `/scan`, `/map`, and `/cmd_vel` so real ROS 2 Nav2 stacks drive SWARM-X rovers.
- **#26 Automated Hyperparameter & Algorithm Tournament:** 50-seed Monte Carlo tournament comparing `Voronoi + A*`, `MAPPO RL`, and `Greedy` with boxplots, confidence intervals, and CSV/LaTeX paper export.
- **#27 WebRTC / MJPEG Low-Latency Video Streaming:** Upgrade JPEG polling FPV to true 30–60 FPS low-latency RTX video streaming in the browser.
- **#30 One-Click Portable Packaging + Automated Test Suite:** Full pytest regression suite + `start_swarmx.bat` launcher menu (`1: Web Only`, `2: Ultra RTX 3D`, `3: Ultra PhysX + LiDAR`, `4: ROS 2 Bridge`).

## Selected Advanced & Research Features (Batch 2 — 8 Items)

### Swarm Mechanics & 3D Output
- **#B6 Self-Healing / Field-Repair Engineer Rover:** Specialized Mechanic/Tech unit that drives to a faulted rover, docks beside it, and physically repairs/reboots it in the field.
- **#B9 Auction-Based Distributed Task Bidding (Contract Net Protocol):** Peer-to-peer auction where rovers bid travel cost + battery + class bonus to win rescue/frontier tasks, visualized as live bid bubbles on the map.
- **#B11 Real-Time 3D Mesh / Voxel Map Export (`.ply` / `.obj`):** Reconstruct and export the discovered arena as a downloadable 3D point-cloud or voxel mesh file for Blender, CloudCompare, or MeshLab.

### AI Safety, Persistence & Optimization
- **#B17 Formal Safety Shield / Control Barrier Function (CBF) Layer:** Mathematical safety filter on top of any policy (including RL) guaranteeing zero collisions with walls, hazards, and other rovers, with a live "Safety Interventions" counter.
- **#B18 Live Uncertainty & Entropy Map:** Visualize per-cell Shannon information entropy (stale/unscanned areas) so rovers perform persistent patrol, not just one-time mapping.
- **#B20 Genetic Algorithm / Evolutionary Fleet Optimizer:** Automatically evolve the optimal fleet mix (Scouts / Mappers / Medics / Techs) and planner weights for any custom map drawn in Arena Studio.

### Observability & Showcase
- **#B23 Live Telemetry Streaming to Grafana / Prometheus:** Expose `/metrics` endpoint streaming real-time robotics observability metrics to Prometheus + Grafana.
- **#B24 Automated Cinematic Trailer / Demo Mode:** 1-click "Showcase Demo" running a choreographed 90-second mission with smooth Auto-Director camera cuts, HUD callouts, and automatic map switching for presentations/portfolio videos.

