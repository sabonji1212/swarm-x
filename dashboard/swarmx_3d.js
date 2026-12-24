/**
 * SWARM-X Unified Architectural 3D Multi-Floor Viewport Engine
 * Shared across Live Operations (/), Arena Studio (/map-builder), and Telemetry & Replay (/analytics).
 * Pure offline HTML5 Canvas — solid backface-culled 3D cuboids, auto-fit framing, sloped 3D staircases,
 * true LiDAR perspective floor tiles, and full 360° orbit / tilt / zoom / pan navigation.
 */
(function () {
  "use strict";

  const FLOOR_THEMES = {
    1: {
      badge: "#38bdf8",
      slabTop: "#0b1423",
      slabEdge: "rgba(56, 189, 248, 0.62)",
      slabRimLit: "#1a2c47",
      slabRimDark: "#101c30",
      grid: "rgba(148, 163, 184, 0.07)",
      tile: "rgba(56, 189, 248, 0.17)",
      wallTop: "#bae6fd",
      wallLit: "#29699c",
      wallDark: "#184266",
      obsTop: "#fed7aa",
      obsLit: "#b45922",
      obsDark: "#783812",
    },
    2: {
      badge: "#34d399",
      slabTop: "#0a191b",
      slabEdge: "rgba(52, 211, 153, 0.62)",
      slabRimLit: "#163837",
      slabRimDark: "#0d2424",
      grid: "rgba(110, 231, 183, 0.07)",
      tile: "rgba(52, 211, 153, 0.18)",
      wallTop: "#a7f3d0",
      wallLit: "#217666",
      wallDark: "#13493f",
      obsTop: "#fde68a",
      obsLit: "#a66c1e",
      obsDark: "#6b4410",
    },
    3: {
      badge: "#f59e0b",
      slabTop: "#17130c",
      slabEdge: "rgba(245, 158, 11, 0.62)",
      slabRimLit: "#3b2c17",
      slabRimDark: "#241a0d",
      grid: "rgba(252, 211, 77, 0.07)",
      tile: "rgba(245, 158, 11, 0.17)",
      wallTop: "#fde68a",
      wallLit: "#946121",
      wallDark: "#5e3c12",
      obsTop: "#fecdd3",
      obsLit: "#9f3a4b",
      obsDark: "#66222e",
    },
    4: {
      badge: "#a78bfa",
      slabTop: "#121024",
      slabEdge: "rgba(167, 139, 250, 0.62)",
      slabRimLit: "#2e2657",
      slabRimDark: "#1c1738",
      grid: "rgba(196, 181, 253, 0.07)",
      tile: "rgba(167, 139, 250, 0.18)",
      wallTop: "#ddd6fe",
      wallLit: "#5b48a8",
      wallDark: "#382b6e",
      obsTop: "#fed7aa",
      obsLit: "#a85520",
      obsDark: "#6e3512",
    },
  };

  function getTheme(fl) {
    return FLOOR_THEMES[fl] || FLOOR_THEMES[2];
  }

  function decodeInt8Grid(b64, expectedN, cacheObj) {
    if (!b64 || !expectedN) return null;
    if (cacheObj && cacheObj.b64 === b64 && cacheObj.arr) return cacheObj.arr;
    try {
      const bin = atob(b64);
      const u8 = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
      const i8 = new Int8Array(u8.buffer);
      if (cacheObj) {
        cacheObj.b64 = b64;
        cacheObj.arr = i8;
      }
      return i8;
    } catch (_) {
      return null;
    }
  }

  function createViewport(canvas, opts = {}) {
    const ctx = canvas.getContext("2d");
    const state = {
      mode: opts.defaultMode || "3d", // "3d" | "2d"
      viewFloor: 0,                   // 0 = All Floors, 1..4 = Specific floor
      yaw: opts.defaultYaw ?? -0.68,  // Classic clean isometric-like 3D yaw
      pitch: opts.defaultPitch ?? 0.66,
      zoom: opts.defaultZoom ?? 1.0,
      panX: 0,
      panY: 0,
      floorSpread: 1.0,
      interpPos: {},
      trails: {},
      followEnabled: false,
      followTargetX: 0,
      followTargetY: 0,
      followTargetZ: 0,
      dragging: false,
      dragType: "orbit",
      lastX: 0,
      lastY: 0,
      dragMoved: false,
      gridCaches: {},
      lastProj: null,
    };

    const onRequestRenderRaw = typeof opts.onRequestRender === "function" ? opts.onRequestRender : () => {};
    let _rafPending = false;
    function onRequestRender() {
      if (_rafPending) return;
      _rafPending = true;
      requestAnimationFrame(() => {
        _rafPending = false;
        onRequestRenderRaw();
      });
    }
    const canOrbit = typeof opts.canOrbit === "function" ? opts.canOrbit : () => true;
    let _cachedBg = null, _cachedBgW = 0, _cachedBgH = 0;

    function fillRoundRect(x, y, w, h, r) {
      const rad = Math.min(r, w * 0.5, h * 0.5);
      ctx.beginPath();
      if (typeof ctx.roundRect === "function") {
        ctx.roundRect(x, y, w, h, rad);
      } else {
        ctx.moveTo(x + rad, y);
        ctx.lineTo(x + w - rad, y);
        ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
        ctx.lineTo(x + w, y + h - rad);
        ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
        ctx.lineTo(x + rad, y + h);
        ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
        ctx.lineTo(x, y + rad);
        ctx.quadraticCurveTo(x, y, x + rad, y);
        ctx.closePath();
      }
    }

    canvas.addEventListener("contextmenu", (ev) => {
      if (state.mode === "3d") ev.preventDefault();
    });

    canvas.addEventListener("pointerdown", (ev) => {
      if (state.mode !== "3d") return;
      if (ev.button === 2 || ev.shiftKey) {
        state.dragging = true;
        state.dragType = "pan";
      } else if (ev.button === 0 && canOrbit()) {
        state.dragging = true;
        state.dragType = "orbit";
      } else {
        return;
      }
      state.lastX = ev.clientX;
      state.lastY = ev.clientY;
      state.dragMoved = false;
      try { canvas.setPointerCapture(ev.pointerId); } catch (_) {}
      canvas.style.cursor = "grabbing";
    });

    canvas.addEventListener("pointermove", (ev) => {
      if (!state.dragging) return;
      const dx = ev.clientX - state.lastX;
      const dy = ev.clientY - state.lastY;
      if (Math.abs(dx) > 2 || Math.abs(dy) > 2) state.dragMoved = true;
      state.lastX = ev.clientX;
      state.lastY = ev.clientY;
      if (state.dragType === "orbit") {
        state.yaw -= dx * 0.0082;
        state.pitch = Math.max(0.28, Math.min(1.48, state.pitch + dy * 0.0072));
      } else {
        state.panX = Math.max(-320, Math.min(320, state.panX + dx));
        state.panY = Math.max(-320, Math.min(320, state.panY + dy));
      }
      onRequestRender();
    });

    function endDrag(ev) {
      if (!state.dragging) return;
      state.dragging = false;
      canvas.style.cursor = canOrbit() ? "grab" : "crosshair";
      try { canvas.releasePointerCapture(ev.pointerId); } catch (_) {}
    }
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);

    canvas.addEventListener("wheel", (ev) => {
      if (state.mode !== "3d") return;
      ev.preventDefault();
      const factor = ev.deltaY < 0 ? 1.10 : 0.91;
      state.zoom = Math.max(0.58, Math.min(2.85, state.zoom * factor));
      onRequestRender();
    }, { passive: false });

    canvas.addEventListener("dblclick", () => {
      if (state.mode === "3d" && canOrbit()) {
        state.yaw = opts.defaultYaw ?? -0.68;
        state.pitch = opts.defaultPitch ?? 0.66;
        state.zoom = 1.0;
        state.panX = 0;
        state.panY = 0;
        onRequestRender();
      }
    });

    function buildProjector(arenaHalf, numFloors, viewFloor) {
      const W = canvas.width, H = canvas.height;
      const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
      const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
      // Separation chosen so stacked floors NEVER touch or overlap at standard pitch
      const floorStepZ = Math.max(12.0, arenaHalf * 1.62) * (state.floorSpread || 1.0);
      const wallH = Math.max(1.55, arenaHalf * 0.125);
      const zMin = viewFloor === 0 ? 0 : (viewFloor - 1) * floorStepZ;
      const zMax = viewFloor === 0 ? (Math.max(1, numFloors) - 1) * floorStepZ + wallH : zMin + wallH;
      const zMid = (zMin + zMax) * 0.5;
      const camDist = Math.max(arenaHalf * 9.5, (zMax - zMin) * 4.2 + arenaHalf * 6.5);

      function rawProj(wx, wy, wz) {
        const xRel = state.followEnabled ? (wx - state.followTargetX) : wx;
        const yRel = state.followEnabled ? (wy - state.followTargetY) : wy;
        const zRel = state.followEnabled ? (wz - state.followTargetZ) : (wz - zMid);
        const rx = xRel * cy - yRel * sy;
        const ry = xRel * sy + yRel * cy;
        // Signed coordinate toward camera (+ = closer to viewer, - = farther away)
        const towardCam = -ry * cp + zRel * sp;
        const persp = camDist / Math.max(arenaHalf * 1.5, camDist - towardCam);
        return [rx * persp, -(ry * sp + zRel * cp) * persp, towardCam, persp];
      }

      // Compute exact bounding box of visible building so it ALWAYS fits & centers cleanly!
      const padM = arenaHalf + 2.2;
      let minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9;
      for (const sx of [-padM, padM]) {
        for (const sy_m of [-padM, padM]) {
          for (const sz of [zMin - 0.8, zMax + 0.6]) {
            const [ux, uy] = rawProj(sx, sy_m, sz);
            if (ux < minX) minX = ux;
            if (ux > maxX) maxX = ux;
            if (uy < minY) minY = uy;
            if (uy > maxY) maxY = uy;
          }
        }
      }
      const spanX = Math.max(1.0, maxX - minX);
      const spanY = Math.max(1.0, maxY - minY);
      const availW = W - 104;
      const availH = H - 92;
      const fitScale = Math.min(availW / spanX, availH / spanY) * state.zoom;
      const midUX = (minX + maxX) * 0.5;
      const midUY = (minY + maxY) * 0.5;
      const cx0 = W * 0.51 + state.panX - midUX * fitScale;
      const cy0 = H * 0.51 + state.panY - midUY * fitScale;

      // Camera direction vector in world space (pointing FROM scene TOWARD camera)
      // Used for exact 3D backface culling on solid cuboids!
      const camVecX = -sy * cp;
      const camVecY = -cy * cp;
      const camVecZ = sp;

      function project(wx, wy, wz = 0) {
        const [ux, uy, depth, persp] = rawProj(wx, wy, wz);
        return [cx0 + ux * fitScale, cy0 + uy * fitScale, depth, persp];
      }

      function zForFloor(flFloat) {
        return (flFloat - 1.0) * floorStepZ;
      }

      function unprojectToFloor(px, py, floorNum = 1) {
        const targetZ = zForFloor(floorNum);
        let wx = 0, wy = 0;
        for (let it = 0; it < 7; it++) {
          const [sx, sy_p] = project(wx, wy, targetZ);
          const ex = px - sx, ey = py - sy_p;
          if (Math.abs(ex) < 0.25 && Math.abs(ey) < 0.25) break;
          const [sx1, sy1] = project(wx + 0.5, wy, targetZ);
          const [sx2, sy2] = project(wx, wy + 0.5, targetZ);
          const j11 = (sx1 - sx) * 2, j21 = (sy1 - sy_p) * 2;
          const j12 = (sx2 - sx) * 2, j22 = (sy2 - sy_p) * 2;
          const det = j11 * j22 - j12 * j21;
          if (Math.abs(det) < 1e-6) break;
          wx += (j22 * ex - j12 * ey) / det;
          wy += (-j21 * ex + j11 * ey) / det;
        }
        return [Number(wx.toFixed(2)), Number(wy.toFixed(2))];
      }

      return { project, unprojectToFloor, zForFloor, floorStepZ, wallH, fitScale, camVecX, camVecY, camVecZ };
    }

    function poly2D(pts, fill, stroke, lw = 1) {
      ctx.beginPath();
      for (let i = 0; i < pts.length; i++) {
        if (i === 0) ctx.moveTo(pts[i][0], pts[i][1]);
        else ctx.lineTo(pts[i][0], pts[i][1]);
      }
      ctx.closePath();
      if (fill) { ctx.fillStyle = fill; ctx.fill(); }
      if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.stroke(); }
    }

    // Draw an oriented solid opaque 3D box along segment (x1,y1)->(x2,y2) with real thickness!
    function drawOrientedBox(proj, x1, y1, x2, y2, halfThick, z0, z1, colTop, colLit, colDark, edgeCol) {
      const dx = x2 - x1, dy = y2 - y1;
      const len = Math.hypot(dx, dy);
      let ux = 1, uy = 0;
      if (len > 1e-4) { ux = dx / len; uy = dy / len; }
      const nx = -uy * halfThick, ny = ux * halfThick;

      // 4 bottom corners & 4 top corners in world space (CCW around +Z)
      const b0 = [x1 - nx, y1 - ny, z0];
      const b1 = [x2 - nx, y2 - ny, z0];
      const b2 = [x2 + nx, y2 + ny, z0];
      const b3 = [x1 + nx, y1 + ny, z0];
      const t0 = [b0[0], b0[1], z1];
      const t1 = [b1[0], b1[1], z1];
      const t2 = [b2[0], b2[1], z1];
      const t3 = [b3[0], b3[1], z1];

      // 4 vertical side faces with outward normals
      const faces = [
        { pts: [b0, b1, t1, t0], ox: uy, oy: -ux },
        { pts: [b1, b2, t2, t1], ox: ux, oy: uy },
        { pts: [b2, b3, t3, t2], ox: -uy, oy: ux },
        { pts: [b3, b0, t0, t3], ox: -ux, oy: -uy },
      ];

      for (const f of faces) {
        // Exact 3D backface culling: draw only vertical faces whose outward normal points toward the camera!
        const facing = f.ox * proj.camVecX + f.oy * proj.camVecY;
        if (facing <= 0.001) continue;
        const sun = f.ox * 0.65 - f.oy * 0.76;
        const fill = sun >= 0 ? colLit : colDark;
        poly2D(f.pts.map((p) => proj.project(p[0], p[1], p[2])), fill, edgeCol || "rgba(6, 10, 18, 0.45)", 0.65);
      }

      // Solid opaque 4-corner top cap!
      poly2D([t0, t1, t2, t3].map((p) => proj.project(p[0], p[1], p[2])), colTop, "rgba(15, 23, 42, 0.40)", 0.7);
    }

    function render(scene) {
      if (typeof document !== "undefined" && document.hidden) return;
      const W = canvas.width, H = canvas.height;
      const arenaHalf = Number(scene.arenaHalf || 15.0);
      const worldHalf = Number(scene.worldHalf || (arenaHalf + 1.75));
      const floors = Array.isArray(scene.floors) && scene.floors.length ? scene.floors : [];
      const numFloors = Math.max(1, Number(scene.numFloors || floors.length || 1));
      const vf = (state.viewFloor >= 1 && state.viewFloor <= numFloors) ? state.viewFloor : 0;
      const stairs = Array.isArray(scene.stairs) ? scene.stairs : [];
      const robots = Array.isArray(scene.robots) ? scene.robots : [];
      const hazards = Array.isArray(scene.hazards) ? scene.hazards : [];
      const rescuePaths = Array.isArray(scene.rescuePaths) ? scene.rescuePaths : [];
      const focusedId = scene.focusedRobotId;
      const focusedDroneId = scene.focusedDroneId;
      const dronesList = Array.isArray(scene.drones) ? scene.drones : [];
      const isBlueprint = Boolean(scene.isBlueprint);
      const envType = String(scene.environmentType || "building");
      const isOutdoorOrCave = envType === "outdoor_terrain" || envType === "organic_cave" || envType === "terrain" || envType === "city";

      // Smooth damped 3D Follow camera tracking (tracks either a Rover OR a Micro-Drone across floors!)
      if (state.followEnabled && focusedDroneId != null) {
        const fDr = dronesList.find((d) => Number(d.id) === Number(focusedDroneId));
        if (fDr) {
          const floorStepTmp = Math.max(12.0, arenaHalf * 1.62);
          const tz = (Number(fDr.z_level || (Number(fDr.floor || 1) + 0.52)) - 1.0) * floorStepTmp;
          state.followTargetX += (Number(fDr.x || 0) - state.followTargetX) * 0.24;
          state.followTargetY += (Number(fDr.y || 0) - state.followTargetY) * 0.24;
          state.followTargetZ += (tz - state.followTargetZ) * 0.24;
        }
      } else if (state.followEnabled && focusedId != null) {
        const fBot = robots.find((r) => r.id === focusedId);
        if (fBot) {
          const floorStepTmp = Math.max(12.0, arenaHalf * 1.62);
          const tz = (Number(fBot.z_level || fBot.floor || 1.0) - 1.0) * floorStepTmp;
          state.followTargetX += (Number(fBot.x || 0) - state.followTargetX) * 0.22;
          state.followTargetY += (Number(fBot.y || 0) - state.followTargetY) * 0.22;
          state.followTargetZ += (tz - state.followTargetZ) * 0.22;
        }
      }

      const proj = buildProjector(arenaHalf, numFloors, vf);
      state.lastProj = { proj, arenaHalf, numFloors };

      // Clean dark architectural studio background (cached gradient for 60fps perf)
      if (!_cachedBg || _cachedBgW !== W || _cachedBgH !== H) {
        _cachedBg = ctx.createRadialGradient(W * 0.5, H * 0.44, 24, W * 0.5, H * 0.5, W * 0.76);
        _cachedBg.addColorStop(0, "#101b31");
        _cachedBg.addColorStop(0.65, "#0a101f");
        _cachedBg.addColorStop(1, "#050810");
        _cachedBgW = W;
        _cachedBgH = H;
      }
      ctx.fillStyle = _cachedBg;
      ctx.fillRect(0, 0, W, H);

      const slabH = Math.max(0.42, arenaHalf * 0.032);
      const maxChunk = Math.max(2.0, arenaHalf * 0.14);

      // Render floors from bottom (Floor 1) to top (Floor N)
      for (let fl = 1; fl <= numFloors; fl++) {
        if (vf !== 0 && vf !== fl) continue;
        const fObj = floors.find((f) => Number(f.floor) === fl) || {
          floor: fl, title: `Level ${fl}`, discovered: isBlueprint || fl === 1, coverage_pct: 0, walls: [], survivors: [],
        };
        const th = getTheme(fl);
        const zBase = proj.zForFloor(fl);
        const zBot = zBase - slabH;
        const isDisc = Boolean(fObj.discovered || isBlueprint || fl === 1);

        // 1) Solid 3D Architectural Concrete Slab (camera-facing rim + top deck)
        const rimFaces = [
          { pts: [[-arenaHalf, -arenaHalf, zBot], [arenaHalf, -arenaHalf, zBot], [arenaHalf, -arenaHalf, zBase], [-arenaHalf, -arenaHalf, zBase]], ox: 0, oy: -1, col: th.slabRimLit },
          { pts: [[arenaHalf, -arenaHalf, zBot], [arenaHalf, arenaHalf, zBot], [arenaHalf, arenaHalf, zBase], [arenaHalf, -arenaHalf, zBase]], ox: 1, oy: 0, col: th.slabRimDark },
          { pts: [[arenaHalf, arenaHalf, zBot], [-arenaHalf, arenaHalf, zBot], [-arenaHalf, arenaHalf, zBase], [arenaHalf, arenaHalf, zBase]], ox: 0, oy: 1, col: th.slabRimLit },
          { pts: [[-arenaHalf, arenaHalf, zBot], [-arenaHalf, -arenaHalf, zBot], [-arenaHalf, -arenaHalf, zBase], [-arenaHalf, arenaHalf, zBase]], ox: -1, oy: 0, col: th.slabRimDark },
        ];
        for (const rf of rimFaces) {
          if (rf.ox * proj.camVecX + rf.oy * proj.camVecY > 0.001) {
            poly2D(rf.pts.map((p) => proj.project(p[0], p[1], p[2])), rf.col, "rgba(8, 12, 22, 0.7)", 0.8);
          }
        }
        poly2D(
          [[-arenaHalf, -arenaHalf, zBase], [arenaHalf, -arenaHalf, zBase], [arenaHalf, arenaHalf, zBase], [-arenaHalf, arenaHalf, zBase]].map((p) => proj.project(p[0], p[1], p[2])),
          isDisc ? th.slabTop : "rgba(10, 15, 28, 0.52)",
          isDisc ? th.slabEdge : "rgba(100, 116, 139, 0.35)",
          1.7
        );

        // 1b) 3D Exterior Perimeter: Full-height house walls for Buildings; open rugged site boundary for Outdoor/Cave!
        if (!isOutdoorOrCave) {
        const extH = Math.max(3.6, arenaHalf * 0.28);
        const extT = Math.max(0.32, arenaHalf * 0.025);
        const perimEdges = [
          { x1: -arenaHalf, y1: -arenaHalf, x2: arenaHalf, y2: -arenaHalf, nx: 0, ny: -1, side: "south" },
          { x1: arenaHalf, y1: -arenaHalf, x2: arenaHalf, y2: arenaHalf, nx: 1, ny: 0, side: "east" },
          { x1: arenaHalf, y1: arenaHalf, x2: -arenaHalf, y2: arenaHalf, nx: 0, ny: 1, side: "north" },
          { x1: -arenaHalf, y1: arenaHalf, x2: -arenaHalf, y2: -arenaHalf, nx: -1, ny: 0, side: "west" },
        ];
        const entEdge = (fl === 1 && scene.entrance) ? String(scene.entrance.edge || "west") : "";
        const entOff = (fl === 1 && scene.entrance) ? Number(scene.entrance.offset_m || 0) : 0;
        const entHalfW = (fl === 1 && scene.entrance) ? Math.max(1.2, Number(scene.entrance.door_width_m || 2.4) * 0.55) : 0;
        for (const pe of perimEdges) {
          // Camera-away walls render full story height like a real house; front walls cutaway low so rooms stay clear!
          const isBackWall = (pe.nx * proj.camVecX + pe.ny * proj.camVecY) < 0.0;
          const hWall = isBackWall ? extH : extH * 0.16;
          const colTop = isBackWall ? th.slabEdge : "rgba(71, 85, 105, 0.55)";
          const colLit = isBackWall ? (isDisc ? "rgba(38, 52, 76, 0.92)" : "rgba(22, 30, 48, 0.72)") : "rgba(30, 41, 59, 0.42)";
          const colDark = isBackWall ? (isDisc ? "rgba(20, 30, 48, 0.95)" : "rgba(12, 18, 32, 0.76)") : "rgba(15, 23, 42, 0.48)";
          if (pe.side === entEdge && entHalfW > 0) {
            // Split entrance edge cleanly around the SINGLE open doorway portal on Floor 1
            if (pe.side === "west" || pe.side === "east") {
              const xFix = pe.x1;
              if (entOff - entHalfW > -arenaHalf + 0.3) {
                drawOrientedBox(proj, xFix, -arenaHalf, xFix, entOff - entHalfW, extT * 0.5, zBase, zBase + hWall, colTop, colLit, colDark);
              }
              if (entOff + entHalfW < arenaHalf - 0.3) {
                drawOrientedBox(proj, xFix, entOff + entHalfW, xFix, arenaHalf, extT * 0.5, zBase, zBase + hWall, colTop, colLit, colDark);
              }
              // Doorway header lintel above the single Floor 1 entrance
              drawOrientedBox(proj, xFix, entOff - entHalfW, xFix, entOff + entHalfW, extT * 0.5, zBase + extH * 0.72, zBase + extH, "#34d399", "#059669", "#065f46");
            } else {
              const yFix = pe.y1;
              if (entOff - entHalfW > -arenaHalf + 0.3) {
                drawOrientedBox(proj, -arenaHalf, yFix, entOff - entHalfW, yFix, extT * 0.5, zBase, zBase + hWall, colTop, colLit, colDark);
              }
              if (entOff + entHalfW < arenaHalf - 0.3) {
                drawOrientedBox(proj, entOff + entHalfW, yFix, arenaHalf, yFix, extT * 0.5, zBase, zBase + hWall, colTop, colLit, colDark);
              }
              drawOrientedBox(proj, entOff - entHalfW, yFix, entOff + entHalfW, yFix, extT * 0.5, zBase + extH * 0.72, zBase + extH, "#34d399", "#059669", "#065f46");
            }
          } else {
            drawOrientedBox(proj, pe.x1, pe.y1, pe.x2, pe.y2, extT * 0.5, zBase, zBase + hWall, colTop, colLit, colDark);
          }
        }
        // Subtle corner architectural columns so stacked floors read as one cohesive multi-story house
        if (numFloors >= 2 && fl < numFloors && vf === 0) {
          const zNextC = proj.zForFloor(fl + 1) - slabH;
          ctx.save();
          ctx.strokeStyle = "rgba(100, 116, 139, 0.28)";
          ctx.lineWidth = 1.6;
          for (const [cxC, cyC] of [[-arenaHalf, -arenaHalf], [arenaHalf, -arenaHalf], [arenaHalf, arenaHalf], [-arenaHalf, arenaHalf]]) {
            const p0 = proj.project(cxC, cyC, zBase);
            const p1 = proj.project(cxC, cyC, zNextC);
            ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
          }
          ctx.restore();
        }
        } else {
          // Outdoor Terrain / Organic Cave: clean open terrain horizon frame + staging gate (NO boxy house walls!)
          const gCol = envType === "organic_cave" ? "rgba(180, 120, 70, 0.35)" : "rgba(56, 189, 248, 0.35)";
          const cornersT = [
            proj.project(-arenaHalf, -arenaHalf, zBase + 0.08),
            proj.project(arenaHalf, -arenaHalf, zBase + 0.08),
            proj.project(arenaHalf, arenaHalf, zBase + 0.08),
            proj.project(-arenaHalf, arenaHalf, zBase + 0.08),
          ];
          ctx.save();
          ctx.strokeStyle = gCol;
          ctx.lineWidth = 2.0;
          ctx.setLineDash([8, 6]);
          ctx.beginPath();
          ctx.moveTo(cornersT[0][0], cornersT[0][1]);
          for (let k = 1; k < 4; k++) ctx.lineTo(cornersT[k][0], cornersT[k][1]);
          ctx.closePath();
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.restore();
        }

        // 1c) Rich Terrain Props (filled 3D village rooftops, stalagmite rock caps, subterranean water pools, roads & crash scorch trenches!)
        const tProps = (fl === 1 && Array.isArray(scene.terrainProps)) ? scene.terrainProps : [];
        for (const tp of tProps) {
          if (tp.kind === "water_pool" || tp.kind === "plaza") {
            const px = Number(tp.x || 0), py = Number(tp.y || 0), pr = Number(tp.radius_m || 6.0);
            ctx.save();
            ctx.beginPath();
            for (let k = 0; k <= 16; k++) {
              const a = (k / 16) * Math.PI * 2;
              const q = proj.project(px + Math.cos(a) * pr, py + Math.sin(a) * pr, zBase + 0.05);
              if (k === 0) ctx.moveTo(q[0], q[1]); else ctx.lineTo(q[0], q[1]);
            }
            ctx.fillStyle = tp.kind === "water_pool" ? "rgba(14, 165, 233, 0.34)" : (tp.color || "rgba(51, 65, 85, 0.45)");
            ctx.strokeStyle = tp.kind === "water_pool" ? "rgba(56, 189, 248, 0.65)" : "rgba(148, 163, 184, 0.35)";
            ctx.lineWidth = 1.3;
            ctx.fill(); ctx.stroke();
            ctx.restore();
          } else if (tp.kind === "road" || tp.kind === "scorch_trench") {
            const q0 = proj.project(Number(tp.x1 || 0), Number(tp.y1 || 0), zBase + 0.04);
            const q1 = proj.project(Number(tp.x2 || 0), Number(tp.y2 || 0), zBase + 0.04);
            ctx.save();
            ctx.strokeStyle = tp.kind === "scorch_trench" ? "rgba(249, 115, 22, 0.22)" : (tp.color || "rgba(71, 85, 105, 0.36)");
            ctx.lineWidth = Math.max(8, Number(tp.width_m || 6.0) * 1.4);
            ctx.lineCap = "round";
            ctx.beginPath(); ctx.moveTo(q0[0], q0[1]); ctx.lineTo(q1[0], q1[1]); ctx.stroke();
            ctx.restore();
          } else if (tp.kind === "park") {
            const px = Number(tp.x || 0), py = Number(tp.y || 0), pr = Number(tp.radius || 10.0);
            const pts = [];
            for (let k = 0; k < 20; k++) {
              const a = (k / 20) * Math.PI * 2;
              pts.push(proj.project(px + Math.cos(a) * pr, py + Math.sin(a) * pr, zBase + 0.03));
            }
            poly2D(pts, "rgba(16, 185, 129, 0.30)", "rgba(52, 211, 153, 0.72)", 1.3);
          } else if (tp.kind === "river") {
            const q0 = proj.project(Number(tp.x1 || 0), Number(tp.y1 || 0), zBase + 0.025);
            const q1 = proj.project(Number(tp.x2 || 0), Number(tp.y2 || 0), zBase + 0.025);
            const wPx = Math.max(8, Number(tp.width || 40) * proj.fitScale * 0.65);
            ctx.save();
            ctx.strokeStyle = "rgba(14, 165, 233, 0.42)";
            ctx.lineWidth = wPx;
            ctx.lineCap = "round";
            ctx.beginPath(); ctx.moveTo(q0[0], q0[1]); ctx.lineTo(q1[0], q1[1]); ctx.stroke();
            ctx.restore();
          } else if (tp.kind === "roof_poly") {
            // Drawn after walls in the post-wall roof pass so caps sit solidly flush on top!
          }
        }

        // Subtle metric floor grid
        const stepG = arenaHalf >= 40 ? 10 : (arenaHalf >= 20 ? 5 : 3);
        ctx.strokeStyle = th.grid;
        ctx.lineWidth = 0.75;
        for (let g = -Math.floor(arenaHalf / stepG) * stepG; g <= arenaHalf; g += stepG) {
          if (Math.abs(g) >= arenaHalf - 0.1) continue;
          const a = proj.project(g, -arenaHalf, zBase + 0.01), b = proj.project(g, arenaHalf, zBase + 0.01);
          ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
          const c = proj.project(-arenaHalf, g, zBase + 0.01), d = proj.project(arenaHalf, g, zBase + 0.01);
          ctx.beginPath(); ctx.moveTo(c[0], c[1]); ctx.lineTo(d[0], d[1]); ctx.stroke();
        }

        // Clean Left-Margin Callout Label for each floor (never truncates mid-word!)
        const pLeft = proj.project(-arenaHalf, 0, zBase);
        const covTxt = isBlueprint ? "" : ` · ${Number(fObj.coverage_pct || 0).toFixed(0)}%`;
        const subWords = String(fObj.title || `Level ${fl}`).replace(/^Level \d+\s*·\s*/i, "").split(/\s+/);
        let shortSub = "";
        for (const wd of subWords) {
          if ((shortSub + " " + wd).trim().length > 20) break;
          shortSub = (shortSub + " " + wd).trim();
        }
        shortSub = shortSub.replace(/[\s&·\-]+$/, "");
        const tagText = isDisc ? `F${fl} · ${shortSub || ("Level " + fl)}${covTxt}` : `F${fl} · UNEXPLORED`;
        ctx.save();
        ctx.font = "700 9.5px Inter, Segoe UI, Consolas, sans-serif";
        const tw = ctx.measureText(tagText).width + 18;
        const bx = Math.max(8, Math.min(W - tw - 8, pLeft[0] - tw - 8));
        const by = Math.max(40, Math.min(H - 34, pLeft[1] - 10));
        ctx.strokeStyle = th.badge;
        ctx.lineWidth = 1.0;
        ctx.beginPath(); ctx.moveTo(bx + tw, by + 9); ctx.lineTo(pLeft[0], pLeft[1]); ctx.stroke();
        ctx.fillStyle = "rgba(9, 14, 26, 0.90)";
        ctx.fillRect(bx, by, tw, 18);
        ctx.strokeRect(bx, by, tw, 18);
        ctx.fillStyle = th.badge;
        ctx.beginPath(); ctx.arc(bx + 7, by + 9, 3, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = isDisc ? "#f1f5f9" : "#94a3b8";
        ctx.fillText(tagText, bx + 14, by + 12.5);
        ctx.restore();

        // 2) True 3D Perspective LiDAR Explored Floor Tiles
        if (fObj.grid_b64 && fObj.num_cells) {
          if (!state.gridCaches[fl]) state.gridCaches[fl] = {};
          const gridArr = decodeInt8Grid(fObj.grid_b64, fObj.num_cells, state.gridCaches[fl]);
          if (gridArr) {
            const gN = Number(fObj.num_cells);
            const stride = Math.max(1, Math.floor(gN / 36));
            const resM = (worldHalf * 2) / gN;
            const halfT = resM * stride * 0.50;
            ctx.fillStyle = th.tile;
            for (let r = 0; r < gN; r += stride) {
              const wy = -worldHalf + (r + 0.5) * resM;
              if (Math.abs(wy) > arenaHalf - halfT * 0.4) continue;
              for (let c = 0; c < gN; c += stride) {
                if (gridArr[r * gN + c] === 1) {
                  const wx = -worldHalf + (c + 0.5) * resM;
                  if (Math.abs(wx) > arenaHalf - halfT * 0.4) continue;
                  const q0 = proj.project(wx - halfT, wy - halfT, zBase + 0.02);
                  const q1 = proj.project(wx + halfT, wy - halfT, zBase + 0.02);
                  const q2 = proj.project(wx + halfT, wy + halfT, zBase + 0.02);
                  const q3 = proj.project(wx - halfT, wy + halfT, zBase + 0.02);
                  ctx.beginPath();
                  ctx.moveTo(q0[0], q0[1]); ctx.lineTo(q1[0], q1[1]);
                  ctx.lineTo(q2[0], q2[1]); ctx.lineTo(q3[0], q3[1]);
                  ctx.closePath();
                  ctx.fill();
                }
              }
            }
          }
        }

        // Floor 1 Command Bay Portal & Ground Overlays
        if (fl === 1 && scene.entrance) {
          const ent = scene.entrance;
          const bayW = Number(ent.bay_width_m || 3.4), bayD = Number(ent.bay_depth_m || 1.8), off = Number(ent.offset_m || 0);
          let bayPts;
          if (ent.edge === "west") bayPts = [[-arenaHalf - bayD, off - bayW * 0.5, zBase], [-arenaHalf, off - bayW * 0.5, zBase], [-arenaHalf, off + bayW * 0.5, zBase], [-arenaHalf - bayD, off + bayW * 0.5, zBase]];
          else if (ent.edge === "east") bayPts = [[arenaHalf, off - bayW * 0.5, zBase], [arenaHalf + bayD, off - bayW * 0.5, zBase], [arenaHalf + bayD, off + bayW * 0.5, zBase], [arenaHalf, off + bayW * 0.5, zBase]];
          else if (ent.edge === "south") bayPts = [[off - bayW * 0.5, -arenaHalf - bayD, zBase], [off + bayW * 0.5, -arenaHalf - bayD, zBase], [off + bayW * 0.5, -arenaHalf, zBase], [off - bayW * 0.5, -arenaHalf, zBase]];
          else bayPts = [[off - bayW * 0.5, arenaHalf, zBase], [off + bayW * 0.5, arenaHalf, zBase], [off + bayW * 0.5, arenaHalf + bayD, zBase], [off - bayW * 0.5, arenaHalf + bayD, zBase]];
          poly2D(bayPts.map((p) => proj.project(p[0], p[1], p[2])), "rgba(56, 189, 248, 0.24)", "#38bdf8", 1.8);
        }

        // Gas plumes & Volumetric Animated Fire Particles on Floor 1
        if (fl === 1) {
          const tAnim = performance.now() * 0.0035;
          for (const hz of hazards) {
            if (!isBlueprint && !hz.discovered) continue;
            const cells = Array.isArray(hz.plume_cells) && hz.plume_cells.length ? hz.plume_cells : [[hz.x, hz.y]];
            const isFire = Boolean(hz.is_fire);
            ctx.fillStyle = isFire ? "rgba(249, 115, 22, 0.34)" : "rgba(250, 204, 21, 0.24)";
            for (let pi = 0; pi < cells.length; pi++) {
              const pt = cells[pi];
              const [gx, gy, , gp] = proj.project(Number(pt[0]), Number(pt[1]), zBase + 0.14);
              const rPx = Math.max(2.8, 0.54 * proj.fitScale * gp);
              ctx.beginPath(); ctx.ellipse(gx, gy, rPx, rPx * Math.sin(state.pitch), 0, 0, Math.PI * 2); ctx.fill();
              if (isFire && (pi % 3 === 0)) {
                const flick = 0.55 + 0.45 * Math.sin(tAnim + pi * 1.7);
                const pFlame = proj.project(Number(pt[0]), Number(pt[1]), zBase + 0.55 + flick * 0.85);
                ctx.fillStyle = "rgba(251, 146, 60, 0.52)";
                ctx.beginPath(); ctx.arc(pFlame[0], pFlame[1], Math.max(2.2, rPx * 0.55), 0, Math.PI * 2); ctx.fill();
                ctx.fillStyle = "rgba(249, 115, 22, 0.34)";
              }
            }
          }
          for (const ng of (scene.noGoZones || [])) {
            const [nx, ny, , np] = proj.project(Number(ng.x), Number(ng.y), zBase + 0.08);
            const rx = Number(ng.radius_m || 2) * proj.fitScale * np;
            ctx.fillStyle = "rgba(244, 63, 94, 0.15)";
            ctx.strokeStyle = "rgba(244, 63, 94, 0.85)";
            ctx.lineWidth = 1.4;
            ctx.beginPath(); ctx.ellipse(nx, ny, rx, rx * Math.sin(state.pitch), 0, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
          }
          if (scene.showTriage !== false) {
            for (const rp of rescuePaths) {
              const pts = Array.isArray(rp.points) ? rp.points : [];
              if (pts.length < 2) continue;
              ctx.save();
              ctx.strokeStyle = "#34d399";
              ctx.lineWidth = 2.4;
              ctx.setLineDash([6, 4]);
              ctx.beginPath();
              pts.forEach((pt, idx) => {
                const [px, py] = proj.project(Number(pt[0]), Number(pt[1]), zBase + 0.15);
                if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
              });
              ctx.stroke();
              ctx.restore();
            }
          }
          if (scene.showComms && Array.isArray(scene.commsPairs)) {
            ctx.strokeStyle = "rgba(56, 189, 248, 0.22)";
            ctx.lineWidth = 1.0;
            for (const pair of scene.commsPairs) {
              const ra = robots[pair[0]], rb = robots[pair[1]];
              if (!ra || !rb || ra.active === false || rb.active === false) continue;
              if ((ra.floor || 1) !== 1 || (rb.floor || 1) !== 1 || ra.on_stairs || rb.on_stairs) continue;
              const pa = proj.project(Number(ra.x), Number(ra.y), zBase + 0.35);
              const pb = proj.project(Number(rb.x), Number(rb.y), zBase + 0.35);
              ctx.beginPath(); ctx.moveTo(pa[0], pa[1]); ctx.lineTo(pb[0], pb[1]); ctx.stroke();
            }
          }
        }

        // Stair landing pads on this floor
        for (const stObj of stairs) {
          if (Number(stObj.from_floor) === fl) {
            const [bx, by] = stObj.bot_xy;
            const hw = Number(stObj.width_m || 2.0) * 0.62;
            poly2D(
              [[bx - hw, by - hw, zBase + 0.04], [bx + hw, by - hw, zBase + 0.04], [bx + hw, by + hw, zBase + 0.04], [bx - hw, by + hw, zBase + 0.04]].map((p) => proj.project(p[0], p[1], p[2])),
              "rgba(52, 211, 153, 0.28)", "#34d399", 1.6
            );
          }
          if (Number(stObj.to_floor) === fl) {
            const [tx, ty] = stObj.top_xy;
            const hw = Number(stObj.width_m || 2.0) * 0.62;
            poly2D(
              [[tx - hw, ty - hw, zBase + 0.04], [tx + hw, ty - hw, zBase + 0.04], [tx + hw, ty + hw, zBase + 0.04], [tx - hw, ty + hw, zBase + 0.04]].map((p) => proj.project(p[0], p[1], p[2])),
              "rgba(167, 139, 250, 0.28)", "#c4b5fd", 1.6
            );
          }
        }

        // 3) UNIFIED DEPTH-SORTED SOLID 3D OBJECT QUEUE FOR THIS FLOOR
        // (Subdivided opaque 3D wall cuboids + 3D rovers + survivor beacons + dynamic obstacle)
        const drawQueue = [];
        for (const w of (fObj.walls || [])) {
          const x1 = Number(w.x1), y1 = Number(w.y1), x2 = Number(w.x2), y2 = Number(w.y2);
          const isObs = w.kind === "obstacle";
          const hCur = isObs ? proj.wallH * 0.50 : proj.wallH;
          const halfT = Math.max(0.18, Number(w.thickness || 0.30) * 0.65);
          const segLen = Math.hypot(x2 - x1, y2 - y1);
          const nChunks = Math.max(1, Math.ceil(segLen / maxChunk));
          for (let k = 0; k < nChunks; k++) {
            const tA = k / nChunks, tB = (k + 1) / nChunks;
            const cxA = x1 + (x2 - x1) * tA, cyA = y1 + (y2 - y1) * tA;
            const cxB = x1 + (x2 - x1) * tB, cyB = y1 + (y2 - y1) * tB;
            const mx = (cxA + cxB) * 0.5, my = (cyA + cyB) * 0.5;
            const [, , depth] = proj.project(mx, my, zBase + hCur * 0.5);
            drawQueue.push({
              depth,
              draw: () => drawOrientedBox(
                proj, cxA, cyA, cxB, cyB, halfT, zBase, zBase + hCur,
                isObs ? th.obsTop : th.wallTop,
                isObs ? th.obsLit : th.wallLit,
                isObs ? th.obsDark : th.wallDark
              ),
            });
          }
        }

        // Survivors on this floor
        const pulsePhase = (performance.now() * 0.0018) % 1.0;
        for (const sv of (fObj.survivors || [])) {
          if (!isBlueprint && !sv.discovered) continue;
          const sx = Number(sv.x), sy = Number(sv.y);
          const [, , depth] = proj.project(sx, sy, zBase + proj.wallH * 0.6);
          drawQueue.push({
            depth,
            draw: () => {
              const sCol = sv.status === "rescued" ? "#22c55e" : (sv.triage_level === "critical" ? "#ef4444" : "#f59e0b");
              const sLit = sv.status === "rescued" ? "#16a34a" : (sv.triage_level === "critical" ? "#dc2626" : "#d97706");
              // Animated discovery pulse ring on floor deck
              if (sv.status !== "rescued") {
                const pBase = proj.project(sx, sy, zBase + 0.06);
                const radPx = (8 + pulsePhase * 22) * Math.max(0.6, Math.min(1.4, state.zoom));
                ctx.save();
                ctx.strokeStyle = sCol;
                ctx.globalAlpha = (1.0 - pulsePhase) * 0.72;
                ctx.lineWidth = 1.8;
                ctx.beginPath(); ctx.arc(pBase[0], pBase[1], radPx, 0, Math.PI * 2); ctx.stroke();
                ctx.restore();
              }
              const bR = Math.max(0.28, arenaHalf * 0.018);
              drawOrientedBox(proj, sx - bR, sy, sx + bR, sy, bR, zBase, zBase + proj.wallH * 1.18, "#ffffff", sCol, sLit);
              const pTop = proj.project(sx, sy, zBase + proj.wallH * 1.26);
              const lbl = String(sv.id || "SURV");
              ctx.font = "700 9.5px Consolas, monospace";
              const lw = ctx.measureText(lbl).width + 10;
              fillRoundRect(pTop[0] - lw * 0.5, pTop[1] - 14, lw, 14, 4);
              ctx.fillStyle = "rgba(9, 14, 26, 0.90)";
              ctx.fill();
              ctx.fillStyle = sCol;
              ctx.fillText(lbl, pTop[0] - lw * 0.5 + 5, pTop[1] - 3.5);
            },
          });
        }

        // Dynamic obstacle on Floor 1
        if (fl === 1 && Array.isArray(scene.dynamicXy) && scene.dynamicXy.length === 2) {
          const dx = Number(scene.dynamicXy[0]), dy = Number(scene.dynamicXy[1]);
          const [, , depth] = proj.project(dx, dy, zBase + 0.5);
          drawQueue.push({
            depth,
            draw: () => {
              const dR = Math.max(0.45, arenaHalf * 0.028);
              drawOrientedBox(proj, dx - dR, dy, dx + dR, dy, dR, zBase, zBase + proj.wallH * 0.65, "#fda4af", "#e11d48", "#9f1239");
              const pT = proj.project(dx, dy, zBase + proj.wallH * 0.75);
              ctx.fillStyle = "#ffe4e6"; ctx.font = "700 8.5px Consolas, monospace";
              ctx.fillText("DYN", pT[0] - 9, pT[1] - 2);
            },
          });
        }

        // Rovers on this floor (not mid-stair-climb)
        for (const r of robots) {
          if (r.on_stairs) continue;
          if (Number(r.floor || 1) !== fl) continue;
          const rx = Number(r.x || 0), ry = Number(r.y || 0), yaw = Number(r.yaw || 0);
          const [, , depth] = proj.project(rx, ry, zBase + 0.35);
          drawQueue.push({
            depth,
            draw: () => drawRoverUnit(proj, r, rx, ry, zBase, yaw, arenaHalf, focusedId, scene.roverColorFn),
          });
        }

        // Sort farthest-to-nearest (smallest towardCam first, largest towardCam last!)
        drawQueue.sort((a, b) => a.depth - b.depth);
        for (const item of drawQueue) item.draw();

        // 3b) Solid 3D Rooftops, Stalagmite Caps, Mesa Plateaus & Airliner Fuselage Tops (drawn AFTER walls so they cap solidly!)
        if (fl === 1 && Array.isArray(scene.terrainProps) && scene.terrainProps.length) {
          const discWalls = Array.isArray(fObj.walls) ? fObj.walls : [];
          const roofList = [];
          for (const tp of scene.terrainProps) {
            if (tp.kind !== "roof_poly" || !Array.isArray(tp.pts) || tp.pts.length < 3) continue;
            const zRoof = zBase + proj.wallH + 0.04;
            let sx = 0, sy = 0;
            for (const pt of tp.pts) { sx += Number(pt[0]); sy += Number(pt[1]); }
            sx /= tp.pts.length; sy /= tp.pts.length;
            if (!isBlueprint) {
              // Strict blind discovery: only reveal a roof/stalagmite cap once its walls are discovered!
              const revDist = Math.max(9.5, arenaHalf * 0.12);
              let nearDisc = false;
              for (let wi = 0; wi < discWalls.length; wi++) {
                const w = discWalls[wi];
                const mx = (Number(w.x1) + Number(w.x2)) * 0.5;
                const my = (Number(w.y1) + Number(w.y2)) * 0.5;
                if (Math.hypot(mx - sx, my - sy) < revDist) { nearDisc = true; break; }
              }
              if (!nearDisc) continue;
            }
            const [, , depth] = proj.project(sx, sy, zRoof);
            roofList.push({ tp, zRoof, depth });
          }
          roofList.sort((a, b) => a.depth - b.depth);
          for (const rf of roofList) {
            const pTops = rf.tp.pts.map((pt) => proj.project(Number(pt[0]), Number(pt[1]), rf.zRoof));
            poly2D(pTops, rf.tp.color || "#475569", "rgba(226, 232, 240, 0.52)", 1.25);
          }
        }

        // 4) REAL DIAGONAL 3D SLOPED STAIRCASE FROM FLOOR `fl` -> `fl + 1`
        for (const stObj of stairs) {
          if (Number(stObj.from_floor) !== fl) continue;
          if (vf !== 0 && vf !== fl && vf !== fl + 1) continue;
          const zNext = proj.zForFloor(fl + 1);
          drawSlopedStaircase3D(proj, stObj, zBase, zNext, slabH, arenaHalf);
        }
      }

      // Render any rovers currently mid-climb ON the diagonal 3D stairs!
      for (const r of robots) {
        if (!r.on_stairs) continue;
        const zLvl = Number(r.z_level || r.floor || 1.0);
        const zCur = proj.zForFloor(zLvl);
        drawRoverUnit(proj, r, Number(r.x || 0), Number(r.y || 0), zCur, Number(r.yaw || 0), arenaHalf, focusedId, scene.roverColorFn);
      }

      // Post-pass Living Disaster Physics, Micro-Drones, Foam Cones, Slabs & Whiteboard Arrows
      const dis = scene.disaster || null;
      const dronesArr = Array.isArray(scene.drones) ? scene.drones : [];
      const nowSec = performance.now() * 0.001;

      if (dis) {
        // 1) Flooded Subway rising translucent water sheet on Floor 1
        const floodM = Number(dis.flood_level_m || 0);
        if (floodM > 0.02 && (vf === 0 || vf === 1)) {
          const zW = proj.zForFloor(1) + Math.min(0.65, floodM * 0.55);
          const q0 = proj.project(-arenaHalf, -arenaHalf, zW);
          const q1 = proj.project(arenaHalf, -arenaHalf, zW);
          const q2 = proj.project(arenaHalf, arenaHalf, zW);
          const q3 = proj.project(-arenaHalf, arenaHalf, zW);
          ctx.save();
          ctx.fillStyle = `rgba(14, 165, 233, ${(0.12 + Math.min(0.28, floodM * 0.25)).toFixed(2)})`;
          ctx.strokeStyle = "rgba(56, 189, 248, 0.55)";
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.moveTo(q0[0], q0[1]); ctx.lineTo(q1[0], q1[1]);
          ctx.lineTo(q2[0], q2[1]); ctx.lineTo(q3[0], q3[1]);
          ctx.closePath(); ctx.fill(); ctx.stroke();
          ctx.restore();
        }

        // 2) Weak Cracking Floor Slabs on upper floors (#13)
        for (const sl of (dis.weak_slabs || [])) {
          const sfl = Number(sl.floor || 2);
          if (sfl > numFloors) continue;
          if (vf !== 0 && vf !== sfl) continue;
          const zS = proj.zForFloor(sfl) + 0.06;
          const sx = Number(sl.x || 0), sy = Number(sl.y || 0), sr = Number(sl.radius_m || 2.0);
          const collapsed = Boolean(sl.collapsed);
          const stress = Number(sl.stress_pct || 0);
          ctx.save();
          ctx.beginPath();
          for (let k = 0; k <= 14; k++) {
            const a = (k / 14) * Math.PI * 2;
            const pt = proj.project(sx + Math.cos(a) * sr, sy + Math.sin(a) * sr, zS);
            if (k === 0) ctx.moveTo(pt[0], pt[1]); else ctx.lineTo(pt[0], pt[1]);
          }
          ctx.fillStyle = collapsed ? "rgba(2, 6, 14, 0.85)" : (stress > 65 ? "rgba(239, 68, 68, 0.26)" : "rgba(245, 158, 11, 0.18)");
          ctx.strokeStyle = collapsed ? "#ef4444" : (stress > 65 ? "#f87171" : "#fbbf24");
          ctx.setLineDash([4, 3]);
          ctx.lineWidth = 1.6;
          ctx.fill(); ctx.stroke();
          const pC = proj.project(sx, sy, zS + 0.2);
          ctx.setLineDash([]);
          ctx.font = "700 8px Consolas, monospace";
          ctx.fillStyle = collapsed ? "#fca5a5" : "#fde68a";
          ctx.fillText(collapsed ? "COLLAPSED" : `SLAB ${Math.round(stress)}%`, pC[0] - 22, pC[1]);
          ctx.restore();
        }

        // 3) Radio Jamming Dead-Zones (#6)
        for (const jz of (dis.jamming_zones || [])) {
          const jfl = Number(jz.floor || 1);
          if (vf !== 0 && vf !== jfl) continue;
          const zJ = proj.zForFloor(jfl) + 0.12;
          const jx = Number(jz.x || 0), jy = Number(jz.y || 0), jr = Number(jz.radius_m || 4.0);
          ctx.save();
          ctx.beginPath();
          for (let k = 0; k <= 18; k++) {
            const a = (k / 18) * Math.PI * 2;
            const pt = proj.project(jx + Math.cos(a) * jr, jy + Math.sin(a) * jr, zJ);
            if (k === 0) ctx.moveTo(pt[0], pt[1]); else ctx.lineTo(pt[0], pt[1]);
          }
          ctx.fillStyle = "rgba(244, 63, 94, 0.12)";
          ctx.strokeStyle = "rgba(251, 113, 133, 0.75)";
          ctx.setLineDash([5, 4]);
          ctx.lineWidth = 1.5;
          ctx.fill(); ctx.stroke();
          const pJ = proj.project(jx, jy, zJ + 0.25);
          ctx.setLineDash([]);
          ctx.font = "700 8.5px Consolas, monospace";
          ctx.fillStyle = "#fda4af";
          ctx.fillText("RADIO JAM", pJ[0] - 24, pJ[1]);
          ctx.restore();
        }

        // 4) Active Firefighting Foam Cones (#10)
        for (const fm of (dis.foam_sprays || [])) {
          const ffl = Number(fm.floor || 1);
          if (vf !== 0 && vf !== ffl) continue;
          const zF = proj.zForFloor(ffl) + 0.35;
          const p0 = proj.project(Number(fm.x), Number(fm.y), zF);
          const p1 = proj.project(Number(fm.tx), Number(fm.ty), zF);
          ctx.save();
          ctx.strokeStyle = "rgba(186, 230, 253, 0.92)";
          ctx.lineWidth = 6.5;
          ctx.lineCap = "round";
          ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 2.4;
          ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
          ctx.restore();
        }

        // 5) Fire Chief Whiteboard Arrows (#14)
        for (const wa of (dis.whiteboard_arrows || [])) {
          const pts = wa.points || [];
          if (pts.length < 2) continue;
          const wfl = Number(wa.floor || 1);
          if (vf !== 0 && vf !== wfl) continue;
          const zA = proj.zForFloor(wfl) + 0.18;
          ctx.save();
          ctx.strokeStyle = "#38bdf8";
          ctx.lineWidth = 3.2;
          ctx.lineCap = "round";
          ctx.lineJoin = "round";
          ctx.beginPath();
          for (let k = 0; k < pts.length; k++) {
            const pp = proj.project(Number(pts[k][0]), Number(pts[k][1]), zA);
            if (k === 0) ctx.moveTo(pp[0], pp[1]); else ctx.lineTo(pp[0], pp[1]);
          }
          ctx.stroke();
          const pTip = proj.project(Number(pts[pts.length - 1][0]), Number(pts[pts.length - 1][1]), zA);
          ctx.fillStyle = "#7dd3fc";
          ctx.beginPath(); ctx.arc(pTip[0], pTip[1], 5, 0, Math.PI * 2); ctx.fill();
          ctx.restore();
        }

        // 6) Dynamic Moving Environmental Hazards (Rolling Rockfalls, Fireballs, Flood Debris)
        for (const mh of (dis.moving_hazards || [])) {
          const mfl = Number(mh.floor || 1);
          if (vf !== 0 && vf !== mfl) continue;
          const zM = proj.zForFloor(mfl) + 0.55;
          const pM = proj.project(Number(mh.x || 0), Number(mh.y || 0), zM);
          ctx.save();
          const pulse = 7.5 + 2.2 * Math.sin(nowSec * 6.0 + Number(mh.x || 0));
          ctx.fillStyle = "rgba(239, 68, 68, 0.26)";
          ctx.beginPath(); ctx.arc(pM[0], pM[1], pulse + 5, 0, Math.PI * 2); ctx.fill();
          ctx.fillStyle = "#f97316";
          ctx.strokeStyle = "#fef08a";
          ctx.lineWidth = 1.6;
          ctx.beginPath(); ctx.arc(pM[0], pM[1], pulse * 0.72, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
          ctx.fillStyle = "#fde68a";
          ctx.font = "700 8px Consolas, monospace";
          ctx.fillText(String(mh.label || "HAZARD"), pM[0] + 9, pM[1] + 3);
          ctx.restore();
        }

        // 6b) Power Blackout dark veil + Thermal IR badge (#6)
        if (dis.blackout_active) {
          ctx.save();
          ctx.fillStyle = "rgba(2, 5, 14, 0.34)";
          ctx.fillRect(0, 0, W, H);
          ctx.fillStyle = "rgba(249, 115, 22, 0.16)";
          ctx.strokeStyle = "#f97316";
          ctx.lineWidth = 1;
          ctx.fillRect(W - 164, 40, 152, 18);
          ctx.strokeRect(W - 164, 40, 152, 18);
          ctx.fillStyle = "#fdba74";
          ctx.font = "700 9px Consolas, monospace";
          ctx.fillText("BLACKOUT · THERMAL IR", W - 156, 52);
          ctx.restore();
        }
      }

      // 7) Autonomous Micro-Drones (#1) — hovering quad-rotors + downward thermal shadow + recharge beam
      // 7a) Dynamic Panic Crowd Civilians (#6) on Floor 1
      const civs3d = (scene.crowd && Array.isArray(scene.crowd.civilians)) ? scene.crowd.civilians : [];
      if (civs3d.length > 0 && (vf === 0 || vf === 1)) {
        const zCiv = proj.zForFloor(1) + 0.14;
        ctx.save();
        for (const cv of civs3d) {
          const pc = proj.project(Number(cv.x || 0), Number(cv.y || 0), zCiv);
          ctx.fillStyle = cv.guided_by != null ? "#34d399" : "#fde047";
          ctx.beginPath(); ctx.arc(pc[0], pc[1], 3.3, 0, Math.PI * 2); ctx.fill();
        }
        ctx.restore();
      }

      for (const dr of dronesArr) {
        const dfl = Number(dr.floor || 1);
        if (vf !== 0 && vf !== dfl) continue;
        const dx = Number(dr.x || 0), dy = Number(dr.y || 0);
        const zD = proj.zForFloor(Number(dr.z_level || (dfl + 0.52)));
        const zG = proj.zForFloor(dfl) + 0.04;
        const pD = proj.project(dx, dy, zD);
        const pG = proj.project(dx, dy, zG);
        ctx.save();
        // Downward thermal cone / charging beam
        ctx.strokeStyle = dr.state === "charging" ? "rgba(52, 211, 153, 0.85)" : "rgba(56, 189, 248, 0.32)";
        ctx.setLineDash(dr.state === "charging" ? [] : [3, 3]);
        ctx.lineWidth = dr.state === "charging" ? 2.5 : 1.2;
        ctx.beginPath(); ctx.moveTo(pD[0], pD[1]); ctx.lineTo(pG[0], pG[1]); ctx.stroke();
        ctx.setLineDash([]);
        // Ground thermal shadow ring
        ctx.fillStyle = dr.state === "charging" ? "rgba(52, 211, 153, 0.28)" : "rgba(56, 189, 248, 0.14)";
        ctx.beginPath(); ctx.arc(pG[0], pG[1], 7, 0, Math.PI * 2); ctx.fill();
        // Quad-rotor arms + spinning blades
        const armR = 7.5;
        ctx.strokeStyle = "#e0f2fe";
        ctx.lineWidth = 1.6;
        for (let aIdx = 0; aIdx < 4; aIdx++) {
          const ang = nowSec * 14.0 + aIdx * (Math.PI * 0.5);
          const rx = pD[0] + Math.cos(ang) * armR;
          const ry = pD[1] + Math.sin(ang) * (armR * 0.65);
          ctx.beginPath(); ctx.moveTo(pD[0], pD[1]); ctx.lineTo(rx, ry); ctx.stroke();
          ctx.fillStyle = dr.state === "rtb_pad" ? "#fbbf24" : "#38bdf8";
          ctx.beginPath(); ctx.arc(rx, ry, 2.0, 0, Math.PI * 2); ctx.fill();
        }
        // Translucent airborne drone scan cone projecting down to floor deck
        const pGround = proj.project(Number(dr.x || 0), Number(dr.y || 0), proj.zForFloor(Number(dr.floor || 1)) + 0.05);
        const coneR = Math.max(12, Math.min(34, 22 * state.zoom));
        ctx.fillStyle = "rgba(167, 139, 250, 0.13)";
        ctx.beginPath();
        ctx.moveTo(pD[0], pD[1]);
        ctx.lineTo(pGround[0] - coneR, pGround[1]);
        ctx.lineTo(pGround[0] + coneR, pGround[1]);
        ctx.closePath();
        ctx.fill();
        ctx.strokeStyle = "rgba(167, 139, 250, 0.32)";
        ctx.lineWidth = 1.0;
        ctx.beginPath(); ctx.ellipse(pGround[0], pGround[1], coneR, coneR * 0.48, 0, 0, Math.PI * 2); ctx.stroke();

        ctx.fillStyle = "#ffffff";
        ctx.beginPath(); ctx.arc(pD[0], pD[1], 2.8, 0, Math.PI * 2); ctx.fill();
        if (focusedDroneId != null && Number(dr.id) === Number(focusedDroneId)) {
          ctx.strokeStyle = "#38bdf8";
          ctx.lineWidth = 1.8;
          ctx.setLineDash([4, 3]);
          ctx.beginPath(); ctx.arc(pD[0], pD[1], 14, 0, Math.PI * 2); ctx.stroke();
          ctx.setLineDash([]);
        }
        ctx.font = "700 8.5px Consolas, monospace";
        ctx.fillStyle = dr.state === "charging" ? "#6ee7b7" : "#bae6fd";
        ctx.fillText(`${dr.name} ${Math.round(dr.battery_pct || 0)}%`, pD[0] + 9, pD[1] - 3);
        ctx.restore();
      }

      // Post-pass Staircase Labels (drawn AFTER upper slabs so never occluded!)
      ctx.save();
      ctx.font = "700 8.5px Consolas, monospace";
      for (const stObj of stairs) {
        const fL = Number(stObj.from_floor), fH = Number(stObj.to_floor);
        if (vf !== 0 && vf !== fL && vf !== fH) continue;
        const bx = Number(stObj.bot_xy[0]), by = Number(stObj.bot_xy[1]);
        const tx = Number(stObj.top_xy[0]), ty = Number(stObj.top_xy[1]);
        const pMid = proj.project((bx + tx) * 0.5, (by + ty) * 0.5, (proj.zForFloor(fL) + proj.zForFloor(fH)) * 0.5 + 0.8);
        const stLbl = `STAIRS F${fL}↔F${fH}`;
        const lw = ctx.measureText(stLbl).width + 10;
        ctx.fillStyle = "rgba(9, 14, 26, 0.92)";
        ctx.strokeStyle = "#34d399";
        ctx.lineWidth = 1.1;
        ctx.fillRect(pMid[0] - lw * 0.5, pMid[1] - 10, lw, 14);
        ctx.strokeRect(pMid[0] - lw * 0.5, pMid[1] - 10, lw, 14);
        ctx.fillStyle = "#6ee7b7";
        ctx.fillText(stLbl, pMid[0] - lw * 0.5 + 5, pMid[1]);
      }
      ctx.restore();

      // 5) NON-OVERLAPPING ROOM LABELS IN BLUEPRINT / ARENA STUDIO MODE
      if (isBlueprint && state.zoom >= 0.72) {
        const bpFl = vf === 0 ? 1 : vf;
        const fBp = floors.find((f) => Number(f.floor) === bpFl);
        if (fBp && Array.isArray(fBp.rooms)) {
          const zBp = proj.zForFloor(bpFl) + proj.wallH + 0.25;
          const placed = [];
          ctx.save();
          ctx.font = "700 9.5px Inter, Segoe UI, sans-serif";
          ctx.textAlign = "center";
          for (const rm of fBp.rooms) {
            if (rm.cx == null || rm.cy == null) continue;
            const [px, py] = proj.project(Number(rm.cx), Number(rm.cy), zBp);
            const txt = String(rm.label || rm.name || "").slice(0, 18).toUpperCase();
            const tw = ctx.measureText(txt).width + 10;
            const box = { x0: px - tw * 0.5, y0: py - 11, x1: px + tw * 0.5, y1: py + 3 };
            if (placed.some((b) => !(box.x1 < b.x0 || box.x0 > b.x1 || box.y1 < b.y0 || box.y0 > b.y1))) continue;
            placed.push(box);
            fillRoundRect(box.x0, box.y0, tw, 14, 4);
            ctx.fillStyle = "rgba(8, 13, 24, 0.78)";
            ctx.fill();
            ctx.fillStyle = "rgba(226, 232, 240, 0.88)";
            ctx.fillText(txt, px, py);
          }
          ctx.restore();
        }
      }

      // 5.5) BLIND / GROUND-TRUTH CURTAIN OVERLAY (when slider > 0% on Live Map)
      if (Number(scene.curtainPct || 0) > 0 && scene.groundTruth && Array.isArray(scene.groundTruth.floors)) {
        const splitX = Math.round((Number(scene.curtainPct) / 100.0) * W);
        ctx.save();
        ctx.beginPath(); ctx.rect(0, 0, splitX, H); ctx.clip();
        for (const gtf of scene.groundTruth.floors) {
          const flG = Number(gtf.floor || 1);
          if (vf !== 0 && vf !== flG) continue;
          const zG = proj.zForFloor(flG);
          ctx.strokeStyle = "rgba(125, 211, 252, 0.55)";
          ctx.lineWidth = 1.4;
          for (const w of (gtf.walls || [])) {
            const p1 = proj.project(Number(w.x1), Number(w.y1), zG + proj.wallH);
            const p2 = proj.project(Number(w.x2), Number(w.y2), zG + proj.wallH);
            ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.stroke();
          }
        }
        ctx.restore();
        ctx.save();
        ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 1.8; ctx.setLineDash([5, 4]);
        ctx.beginPath(); ctx.moveTo(splitX, 0); ctx.lineTo(splitX, H); ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = "rgba(9, 13, 22, 0.88)";
        ctx.fillRect(Math.max(6, splitX - 88), 38, 82, 16);
        ctx.fillStyle = "#7dd3fc"; ctx.font = "700 8.5px Consolas, monospace";
        ctx.fillText("GROUND TRUTH", Math.max(10, splitX - 84), 49);
        ctx.restore();
      }

      // 6) CLEAN TOP BAR PILLS, LARGE-ARENA RADAR MINIMAP & ROTATING 3D COMPASS GIZMO
      if (arenaHalf >= 50) {
        drawLargeArenaMinimap(W, H, arenaHalf, robots, dronesList, floors, hazards);
      }
      drawHudAndCompass(W, H, floors, numFloors, robots, stairs, isBlueprint);
    }

    function drawLargeArenaMinimap(W, H, arenaHalf, robots, drones, floors, hazards) {
      const sz = 112;
      const mx0 = W - sz - 14;
      const my0 = H - sz - 28;
      ctx.save();
      fillRoundRect(mx0, my0, sz, sz, 9);
      ctx.fillStyle = "rgba(7, 11, 20, 0.88)";
      ctx.fill();
      ctx.strokeStyle = "rgba(56, 189, 248, 0.34)";
      ctx.lineWidth = 1.2;
      ctx.stroke();

      const mapPt = (wx, wy) => [
        mx0 + 8 + ((wx + arenaHalf) / (2 * arenaHalf)) * (sz - 16),
        my0 + sz - 8 - ((wy + arenaHalf) / (2 * arenaHalf)) * (sz - 16),
      ];

      // Subtle radar crosshair
      ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
      ctx.lineWidth = 0.8;
      ctx.beginPath();
      ctx.moveTo(mx0 + sz * 0.5, my0 + 6); ctx.lineTo(mx0 + sz * 0.5, my0 + sz - 6);
      ctx.moveTo(mx0 + 6, my0 + sz * 0.5); ctx.lineTo(mx0 + sz - 6, my0 + sz * 0.5);
      ctx.stroke();

      // Hazards (red)
      for (const hz of (hazards || [])) {
        const [px, py] = mapPt(Number(hz.x || 0), Number(hz.y || 0));
        ctx.fillStyle = "rgba(239, 68, 68, 0.72)";
        ctx.beginPath(); ctx.arc(px, py, 3.2, 0, Math.PI * 2); ctx.fill();
      }
      // Discovered survivors (green/amber)
      for (const fl of (floors || [])) {
        for (const sv of (fl.survivors || [])) {
          if (!sv.discovered) continue;
          const [px, py] = mapPt(Number(sv.x || 0), Number(sv.y || 0));
          ctx.fillStyle = sv.status === "rescued" ? "#22c55e" : "#f59e0b";
          ctx.beginPath(); ctx.arc(px, py, 2.8, 0, Math.PI * 2); ctx.fill();
        }
      }
      // Robots (sky blue)
      for (const r of (robots || [])) {
        const [px, py] = mapPt(Number(r.x || 0), Number(r.y || 0));
        ctx.fillStyle = r.active === false ? "#ef4444" : "#38bdf8";
        ctx.beginPath(); ctx.arc(px, py, 2.4, 0, Math.PI * 2); ctx.fill();
      }
      // Drones (violet)
      for (const d of (drones || [])) {
        const [px, py] = mapPt(Number(d.x || 0), Number(d.y || 0));
        ctx.fillStyle = "#a78bfa";
        ctx.beginPath(); ctx.arc(px, py, 2.6, 0, Math.PI * 2); ctx.fill();
      }
      const scaleLbl = arenaHalf >= 400 ? `${(arenaHalf * 2 / 1000).toFixed(1)}km RADAR` : `${Math.round(arenaHalf * 2)}m RADAR`;
      ctx.font = "700 8.5px Consolas, monospace";
      ctx.fillStyle = "rgba(125, 211, 252, 0.85)";
      ctx.fillText(scaleLbl, mx0 + 7, my0 + 13);
      ctx.restore();
    }

    function drawRoverUnit(proj, r, rxRaw, ryRaw, zBase, yaw, arenaHalf, focusedId, colorFn) {
      const active = r.active !== false;
      const key = `r_${r.id}`;
      // Smooth position interpolation (lerp) so robots glide between ticks
      let prev = state.interpPos[key];
      if (!prev || Math.hypot(rxRaw - prev.x, ryRaw - prev.y) > arenaHalf * 0.45) {
        prev = { x: rxRaw, y: ryRaw, z: zBase };
      } else {
        prev.x += (rxRaw - prev.x) * 0.42;
        prev.y += (ryRaw - prev.y) * 0.42;
        prev.z += (zBase - prev.z) * 0.35;
      }
      state.interpPos[key] = prev;
      const rx = prev.x, ry = prev.y;

      // Record & draw glowing breadcrumb movement trail
      if (!state.trails[key]) state.trails[key] = [];
      const tr = state.trails[key];
      const lastPt = tr[tr.length - 1];
      if (!lastPt || Math.hypot(rx - lastPt[0], ry - lastPt[1]) > Math.max(0.35, arenaHalf * 0.015)) {
        tr.push([rx, ry, zBase + 0.06]);
        if (tr.length > 18) tr.shift();
      }
      const col = typeof colorFn === "function" ? colorFn(r) : (active ? "#38bdf8" : "#ef4444");
      if (tr.length >= 2) {
        ctx.save();
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.6;
        for (let i = 1; i < tr.length; i++) {
          const p0 = proj.project(tr[i - 1][0], tr[i - 1][1], tr[i - 1][2]);
          const p1 = proj.project(tr[i][0], tr[i][1], tr[i][2]);
          ctx.globalAlpha = (i / tr.length) * 0.42;
          ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
        }
        ctx.restore();
      }

      // Subtle animated LiDAR sweep ring for active scout/mapper units
      if (active && (r.role === "scout" || r.role === "mapper" || r.id === focusedId)) {
        const sweep = ((performance.now() * 0.0012 + (Number(r.id) || 0) * 0.23) % 1.0);
        const pC = proj.project(rx, ry, zBase + 0.05);
        ctx.save();
        ctx.strokeStyle = col;
        ctx.globalAlpha = (1.0 - sweep) * 0.36;
        ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.arc(pC[0], pC[1], 6 + sweep * 18, 0, Math.PI * 2); ctx.stroke();
        ctx.restore();
      }

      const rLen = Math.max(0.62, arenaHalf * 0.042);
      const rHalfW = rLen * 0.44;
      const rH = Math.max(0.45, arenaHalf * 0.032);
      const cY = Math.cos(yaw), sY = Math.sin(yaw);

      // Focus halo
      if (focusedId === r.id || r.on_stairs) {
        const pG = proj.project(rx, ry, zBase + 0.06);
        ctx.beginPath();
        ctx.ellipse(pG[0], pG[1], 12 * pG[3], 12 * pG[3] * Math.sin(state.pitch), 0, 0, Math.PI * 2);
        ctx.strokeStyle = r.on_stairs ? "#34d399" : "#ffffff";
        ctx.lineWidth = 1.8;
        ctx.stroke();
      }

      // Solid 3D Rover Chassis Box + White Front Nose Bar
      drawOrientedBox(
        proj,
        rx - cY * rLen * 0.5, ry - sY * rLen * 0.5,
        rx + cY * rLen * 0.5, ry + sY * rLen * 0.5,
        rHalfW, zBase + 0.04, zBase + rH,
        col, col, "#0f172a"
      );
      const pNose = proj.project(rx + cY * rLen * 0.48, ry + sY * rLen * 0.48, zBase + rH + 0.04);
      ctx.fillStyle = "#ffffff";
      ctx.beginPath(); ctx.arc(pNose[0], pNose[1], 2.3, 0, Math.PI * 2); ctx.fill();

      const pTop = proj.project(rx, ry, zBase + rH + 0.25);
      ctx.fillStyle = active ? "#f8fafc" : "#fda4af";
      ctx.font = "700 9px Consolas, monospace";
      const tag = r.on_stairs ? `R${r.id}⇅` : (r.locomotion === "quadruped_dog" ? `R${r.id}·DOG` : `R${r.id}`);
      ctx.fillText(tag, pTop[0] + 6, pTop[1] - 2);
    }

    function drawSlopedStaircase3D(proj, stObj, zLow, zHigh, slabH, arenaHalf) {
      const bx = Number(stObj.bot_xy[0]), by = Number(stObj.bot_xy[1]);
      const tx = Number(stObj.top_xy[0]), ty = Number(stObj.top_xy[1]);
      const zEnd = zHigh - slabH * 0.2;
      const halfW = Math.max(0.75, Number(stObj.width_m || 2.0) * 0.42);
      const nSteps = 9;
      const dx = tx - bx, dy = ty - by;
      const len = Math.max(0.1, Math.hypot(dx, dy));
      const ux = dx / len, uy = dy / len;
      const nx = -uy * halfW, ny = ux * halfW;

      // 9 solid 3D stair steps climbing diagonally from Floor k to Floor k+1!
      for (let s = 0; s < nSteps; s++) {
        const t0 = s / nSteps, t1 = (s + 0.92) / nSteps;
        const sx0 = bx + dx * t0, sy0 = by + dy * t0;
        const sx1 = bx + dx * t1, sy1 = by + dy * t1;
        const sz0 = zLow + (zEnd - zLow) * t0;
        const sz1 = zLow + (zEnd - zLow) * ((s + 1) / nSteps);
        drawOrientedBox(proj, sx0, sy0, sx1, sy1, halfW, sz0, sz1, "#e2e8f0", "#64748b", "#334155");
      }

      // Sleek angled cyan-emerald dual side handrails!
      const railH = Math.max(0.8, arenaHalf * 0.055);
      ctx.save();
      ctx.strokeStyle = "rgba(52, 211, 153, 0.85)";
      ctx.lineWidth = 1.8;
      for (const side of [-1, 1]) {
        const rx0 = bx + nx * side, ry0 = by + ny * side;
        const rx1 = tx + nx * side, ry1 = ty + ny * side;
        const pB0 = proj.project(rx0, ry0, zLow);
        const pT0 = proj.project(rx0, ry0, zLow + railH);
        const pB1 = proj.project(rx1, ry1, zEnd);
        const pT1 = proj.project(rx1, ry1, zEnd + railH);
        ctx.beginPath();
        ctx.moveTo(pB0[0], pB0[1]); ctx.lineTo(pT0[0], pT0[1]);
        ctx.lineTo(pT1[0], pT1[1]); ctx.lineTo(pB1[0], pB1[1]);
        ctx.stroke();
      }
      const pMid = proj.project((bx + tx) * 0.5, (by + ty) * 0.5, (zLow + zEnd) * 0.5 + railH + 0.3);
      const stLbl = `STAIRS F${stObj.from_floor}↔F${stObj.to_floor}`;
      ctx.font = "700 8.5px Consolas, monospace";
      const lw = ctx.measureText(stLbl).width + 12;
      fillRoundRect(pMid[0] - lw * 0.5, pMid[1] - 10.5, lw, 15, 5);
      ctx.fillStyle = "rgba(9, 14, 26, 0.90)";
      ctx.fill();
      ctx.strokeStyle = "rgba(52, 211, 153, 0.85)";
      ctx.lineWidth = 1.0;
      ctx.stroke();
      ctx.fillStyle = "#6ee7b7";
      ctx.fillText(stLbl, pMid[0] - lw * 0.5 + 6, pMid[1]);
      ctx.restore();
    }

    function drawHudAndCompass(W, H, floors, numFloors, robots, stairs, isBlueprint) {
      ctx.save();
      // Top-left sleek rounded per-floor status pills
      let curX = 12;
      for (let fl = 1; fl <= numFloors; fl++) {
        const fObj = floors.find((f) => Number(f.floor) === fl) || { coverage_pct: 0 };
        const th = getTheme(fl);
        const rCnt = robots.filter((r) => Number(r.floor || 1) === fl).length;
        const txt = isBlueprint ? `F${fl}` : `F${fl} ${Number(fObj.coverage_pct || 0).toFixed(0)}% (${rCnt})`;
        ctx.font = "700 9.5px Consolas, monospace";
        const pw = ctx.measureText(txt).width + 24;
        fillRoundRect(curX, 10, pw, 22, 6);
        ctx.fillStyle = "rgba(9, 14, 26, 0.86)";
        ctx.fill();
        ctx.strokeStyle = "rgba(148, 163, 184, 0.24)";
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = th.badge;
        ctx.beginPath(); ctx.arc(curX + 10, 21, 3.2, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = "#f1f5f9";
        ctx.fillText(txt, curX + 18, 24.5);
        curX += pw + 6;
      }

      // Top-right Live Rotating 3D Compass Gizmo
      const cx = W - 30, cy = 28, cr = 17;
      ctx.fillStyle = "rgba(9, 14, 26, 0.86)";
      ctx.strokeStyle = "rgba(56, 189, 248, 0.28)";
      ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.arc(cx, cy, cr, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      const nAng = -state.yaw - Math.PI * 0.5;
      ctx.strokeStyle = "#fb7185"; ctx.lineWidth = 2.0;
      ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + Math.cos(nAng) * 10, cy + Math.sin(nAng) * 10); ctx.stroke();
      ctx.strokeStyle = "#64748b"; ctx.lineWidth = 1.3;
      ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx - Math.cos(nAng) * 8, cy - Math.sin(nAng) * 8); ctx.stroke();
      ctx.fillStyle = "#fda4af"; ctx.font = "700 8px Consolas, monospace";
      ctx.fillText("N", cx + Math.cos(nAng) * 12.5 - 3, cy + Math.sin(nAng) * 12.5 + 3);

      // Clean subtle bottom hint
      ctx.fillStyle = "rgba(148, 163, 184, 0.62)";
      ctx.font = "600 9.5px Consolas, monospace";
      ctx.fillText("3D VIEW · Drag: Orbit · Scroll: Zoom · Right-Drag: Pan · Dbl-Click: Reset", 12, H - 10);
      ctx.restore();
    }

    function screenToWorld(px, py, floorNum = 1) {
      if (!state.lastProj) return [0, 0];
      const effFl = (state.viewFloor >= 1) ? state.viewFloor : floorNum;
      return state.lastProj.proj.unprojectToFloor(px, py, effFl);
    }

    return {
      state,
      render,
      screenToWorld,
      setMode(m) {
        state.mode = m === "2d" ? "2d" : "3d";
        canvas.style.cursor = state.mode === "3d" && canOrbit() ? "grab" : "default";
        onRequestRender();
      },
      setViewFloor(fl) {
        state.viewFloor = Number(fl || 0);
        onRequestRender();
      },
      setFloorSpread(mult) {
        state.floorSpread = Math.max(0.55, Math.min(1.85, Number(mult || 1.0)));
        onRequestRender();
      },
      setFollowEnabled(flag) {
        state.followEnabled = Boolean(flag);
        if (state.followEnabled) {
          state.zoom = Math.max(state.zoom, 1.45);
        } else {
          state.zoom = 1.0;
        }
        onRequestRender();
      },
      resetCamera() {
        state.yaw = opts.defaultYaw ?? -0.68;
        state.pitch = opts.defaultPitch ?? 0.66;
        state.zoom = 1.0;
        state.panX = 0;
        state.panY = 0;
        onRequestRender();
      },
    };
  }

  window.SwarmX3D = { createViewport };
})();
