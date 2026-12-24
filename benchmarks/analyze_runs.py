import glob
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    exports_dir = r"C:\isaacsim\swarm-x\exports"
    bench_path = os.path.join(exports_dir, "fault_tolerance_benchmark.json")

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    fig.patch.set_facecolor("#0f172a")

    # Panel 1: Fault-tolerance benchmark steps (aggregated by mode)
    ax1 = axes[0]
    ax1.set_facecolor("#1e293b")
    if os.path.exists(bench_path):
        with open(bench_path, "r", encoding="utf-8") as f:
            rows = json.load(f)

        grouped = defaultdict(list)
        scenario_label = rows[0].get("scenario", "benchmark") if rows else "benchmark"
        target_label = float(rows[0].get("target_coverage_pct", 95.0)) if rows else 95.0
        for r in rows:
            val = r.get("steps_to_target")
            if val is None:
                val = r.get("final_step", 0)
            grouped[r.get("mode", "run")].append(float(val))

        modes = list(grouped.keys())
        means = [float(np.mean(grouped[m])) for m in modes]
        stds = [float(np.std(grouped[m])) if len(grouped[m]) > 1 else 0.0 for m in modes]
        palette = ["#38bdf8", "#f97316", "#22c55e", "#a855f7", "#eab308"]
        colors = [palette[i % len(palette)] for i in range(len(modes))]

        x_pos = np.arange(len(modes))
        bars = ax1.bar(
            x_pos,
            means,
            yerr=stds,
            capsize=4,
            color=colors,
            width=0.52,
            error_kw={"ecolor": "#f8fafc"},
        )
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels([m.replace("_", "\n") for m in modes], fontsize=8.5)

        max_y = max(means) if means else 100.0
        for bar, m_val, s_val in zip(bars, means, stds):
            lbl = f"{m_val:.0f}" if s_val == 0.0 else f"{m_val:.0f}±{s_val:.0f}"
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                m_val + max_y * 0.03,
                f"{lbl} steps",
                ha="center",
                va="bottom",
                color="#f8fafc",
                fontsize=8.5,
            )
        ax1.set_ylim(0, max_y * 1.18 if max_y > 0 else 100.0)
        ax1.set_title(f"{scenario_label} (Target {target_label:.1f}%)", color="#f8fafc", fontsize=10.5)
        ax1.set_ylabel("Simulation Steps", color="#cbd5e1")
        ax1.tick_params(colors="#cbd5e1")
        ax1.grid(axis="y", linestyle="--", alpha=0.25, color="#94a3b8")
    else:
        ax1.text(0.5, 0.5, "No fault_tolerance_benchmark.json yet", ha="center", va="center", color="#94a3b8")

    # Collect saved snapshot JSON points grouped by series label
    snap_jsons = sorted(glob.glob(os.path.join(exports_dir, "*.json")))
    series_map = defaultdict(list)
    for p in snap_jsons:
        if os.path.basename(p) == "fault_tolerance_benchmark.json":
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            step_val = data.get("step")
            cov_val = data.get("coverage_pct")
            if cov_val is None and "coverage_ratio" in data:
                cov_val = round(float(data["coverage_ratio"]) * 100.0, 2)
            if step_val is not None and cov_val is not None:
                label = data.get("mode") or data.get("source") or "snapshot"
                series_map[label].append((int(step_val), float(cov_val)))
        except Exception:
            continue

    # Panel 2: Snapshot coverage trajectories grouped by mode
    ax2 = axes[1]
    ax2.set_facecolor("#1e293b")
    if series_map:
        line_colors = ["#38bdf8", "#f97316", "#22c55e", "#a855f7", "#eab308"]
        for idx, (label, pts) in enumerate(sorted(series_map.items())):
            pts.sort(key=lambda x: x[0])
            ax2.plot(
                [x[0] for x in pts],
                [x[1] for x in pts],
                marker="o",
                markersize=4,
                linewidth=1.8,
                color=line_colors[idx % len(line_colors)],
                label=label,
            )
        ax2.legend(
            loc="lower right",
            fontsize=8,
            facecolor="#0f172a",
            edgecolor="#334155",
            labelcolor="#e2e8f0",
        )
        ax2.set_title("Snapshot Coverage by Run (0–100%)", color="#f8fafc", fontsize=10.5)
        ax2.set_xlabel("Simulation Step", color="#cbd5e1")
        ax2.set_ylabel("Coverage (%)", color="#cbd5e1")
        ax2.set_ylim(0, 108)
        ax2.tick_params(colors="#cbd5e1")
        ax2.grid(True, linestyle="--", alpha=0.25, color="#94a3b8")
    else:
        ax2.text(0.5, 0.5, "No snapshot JSON files found", ha="center", va="center", color="#94a3b8")

    # Panel 3: Total fleet path length (m) across benchmark modes
    ax3 = axes[2]
    ax3.set_facecolor("#1e293b")
    if os.path.exists(bench_path):
        with open(bench_path, "r", encoding="utf-8") as f:
            rows = json.load(f)
        path_grouped = defaultdict(list)
        for r in rows:
            path_grouped[r.get("mode", "run")].append(float(r.get("total_path_m", 0.0)))
        modes = list(path_grouped.keys())
        p_means = [float(np.mean(path_grouped[m])) for m in modes]
        palette = ["#38bdf8", "#f97316", "#22c55e", "#a855f7", "#eab308"]
        x_pos = np.arange(len(modes))
        bars3 = ax3.bar(
            x_pos,
            p_means,
            color=[palette[i % len(palette)] for i in range(len(modes))],
            width=0.52,
        )
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels([m.replace("_", "\n") for m in modes], fontsize=8.5)
        max_p = max(p_means) if p_means else 50.0
        for bar, p_val in zip(bars3, p_means):
            ax3.text(
                bar.get_x() + bar.get_width() / 2.0,
                p_val + max_p * 0.03,
                f"{p_val:.1f} m",
                ha="center",
                va="bottom",
                color="#f8fafc",
                fontsize=8.5,
            )
        ax3.set_ylim(0, max_p * 1.18 if max_p > 0 else 50.0)
        ax3.set_title("Total Fleet Path Length (m)", color="#f8fafc", fontsize=10.5)
        ax3.set_ylabel("Meters", color="#cbd5e1")
        ax3.tick_params(colors="#cbd5e1")
        ax3.grid(axis="y", linestyle="--", alpha=0.25, color="#94a3b8")
    else:
        ax3.text(0.5, 0.5, "No benchmark path data yet", ha="center", va="center", color="#94a3b8")

    plt.tight_layout()
    out_img = os.path.join(exports_dir, "swarm_x_analytics.png")
    plt.savefig(out_img, dpi=150, facecolor=fig.get_facecolor())
    print(f"Saved analytics chart to {out_img}")


if __name__ == "__main__":
    main()