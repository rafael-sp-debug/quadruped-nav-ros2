#!/usr/bin/env python3
"""Turn the raw benchmark recordings (docs/results/raw/*.csv, *.json) into tables and charts.

Writes
    docs/results/summary.csv, summary.json     one row per scenario x configuration
    docs/results/landmarks.csv                 mapped landmark error vs the true marker poses
    docs/results/kidnapped.csv                 wrong-start recovery numbers
    docs/benchmark_error_over_time.svg         (a) position error over time, one panel per world
    docs/benchmark_error_summary.svg           (b) RMSE / p95 / max bars per world and configuration
    docs/benchmark_robots.svg                  (b2) the same numbers for the three robots in the office
    docs/benchmark_landmarks.svg               (c) landmark map error and uncertainty per marker
    docs/benchmark_kidnapped.svg               (d) recovery from a wrong start pose
    docs/benchmark_uncertainty.svg             (e) real error vs the error the filter expects, and how its uncertainty evolves
    docs/results/consistency.csv               share of time the real error is inside the filter's 95 % radius

Needs numpy, PyYAML and matplotlib (all in the simulation image):

    docker/run.sh "python3 /ws/src/repo/tools/eval/plot_results.py"
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.environ.get("QNAV_RESULTS_RAW") or os.path.join(ROOT, "docs", "results", "raw")
RES = os.path.join(ROOT, "docs", "results")
DOCS = os.path.join(ROOT, "docs")

TEXT = "#222222"
COLOURS = {"A": "#7c3aed", "B": "#1f77b4", "C": "#16a34a", "D": "#e8710a"}
LABELS = {"A": "Odometry only", "B": "Odometry + AMCL (LiDAR map matching)",
          "C": "Odometry + AMCL + ArUco markers", "D": "Odometry + ArUco markers (no LiDAR matching)"}
SHORT = {"A": "odometry only", "B": "AMCL", "C": "AMCL + ArUco", "D": "ArUco only"}
WORLD_TITLES = {"corridor": "Corridor (40 m, featureless)", "warehouse": "Warehouse (repetitive aisles)",
                "office": "Office (rooms and doors)"}
RECOVER_M = 0.3
RECOVER_HOLD_S = 3.0
FOOT = ("Simulation: Gazebo with simulated LiDAR and camera; odometry has +3 % stride error, 1 %/m sideways slip and "
        "0.01 rad/m heading drift (fixed seed).\nExact floor-plan maps (not SLAM maps); one run per bar, so small "
        "differences are within run-to-run variation.")

plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT,
                     "ytick.color": TEXT, "axes.edgecolor": "#888888", "svg.fonttype": "none",
                     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})


# ------------------------------------------------------------------------------------------- loading
def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def load_run(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    cols = {}
    for k in rows[0]:
        try:
            cols[k] = np.array([float(r[k]) if r[k] != "" else np.nan for r in rows])
        except ValueError:
            cols[k] = np.array([r[k] for r in rows])
    return cols


def errors(d):
    tx, ty, tyaw = d["truth_x"], d["truth_y"], d["truth_yaw"]
    return {"loc": np.hypot(d["loc_x"] - tx, d["loc_y"] - ty),
            "loc_yaw": np.abs(wrap(d["loc_yaw"] - tyaw)),
            "odom": np.hypot(d["odom_x"] - tx, d["odom_y"] - ty),
            "amcl": np.hypot(d["amcl_x"] - tx, d["amcl_y"] - ty)}


def stats(e):
    e = e[np.isfinite(e)]
    return {"rmse": float(np.sqrt(np.mean(e ** 2))), "mean": float(np.mean(e)), "p95": float(np.percentile(e, 95)),
            "max": float(np.max(e)), "final": float(e[-1])}


def recovery_time(t, err, thr=RECOVER_M, hold=RECOVER_HOLD_S):
    """First time after which the error stays below thr for at least `hold` seconds (None if never)."""
    ok = err < thr
    for i in range(len(t)):
        if ok[i]:
            j = np.searchsorted(t, t[i] + hold)
            if j >= len(t):
                return None if not ok[i:].all() else float(t[i])
            if ok[i:j + 1].all():
                return float(t[i])
    return None


def runs():
    out = {}
    for meta_path in sorted(glob.glob(os.path.join(RAW, "*.json"))):
        meta = json.load(open(meta_path))
        csv_path = meta_path[:-5] + ".csv"
        if "survey" in meta:
            continue                                   # landmark survey runs are not benchmark runs
        if meta.get("error") or not os.path.isfile(csv_path):
            print(f"skipping {os.path.basename(meta_path)}: {meta.get('error') or 'no csv'}")
            continue
        cfg = meta["config"] + (f"_{meta['tag']}" if meta.get("tag") else "")
        out[(meta["scenario"], cfg)] = (meta, load_run(csv_path))
    return out


# ------------------------------------------------------------------------------------------- tables
def summarise(data):
    rows = []
    for (scen, cfg), (meta, d) in sorted(data.items()):
        e = errors(d)
        # configuration A is "odometry only": score the raw aligned odometry as well as the filter output
        s = stats(e["loc"])
        t = d["t"]
        dist = float(np.sum(np.hypot(np.diff(d["truth_x"]), np.diff(d["truth_y"]))))
        st0, st1 = meta.get("stats_at_start", {}), meta.get("stats_final", {})
        row = {"scenario": scen, "config": cfg, "robot": meta["robot"], "world": meta["world"],
               "ended": meta["ended"], "route_state": (meta.get("route_final") or {}).get("state", ""),
               "route_progress": (lambda rf: f"{rf.get('waypoint')}/{rf.get('total')} (lap {rf.get('lap')})"
                                  if rf else "fixed path")(meta.get("route_final")),
               "skipped_waypoints": len((meta.get("route_final") or {}).get("failures", [])),
               "duration_s": round(float(t[-1]), 1), "distance_m": round(dist, 1),
               **{f"pos_{k}_m": round(v, 3) for k, v in s.items()},
               "yaw_rmse_deg": round(math.degrees(float(np.sqrt(np.nanmean(e["loc_yaw"] ** 2)))), 2),
               "odom_rmse_m": round(stats(e["odom"])["rmse"], 3), "odom_max_m": round(stats(e["odom"])["max"], 3),
               "drift_per_m_pct": round(100 * stats(e["odom"])["final"] / max(dist, 1e-6), 2),
               "mean_sigma_xy_m": round(float(np.sqrt(np.nanmean(d["cov_xy"] / 2))), 3),
               "marker_updates": int(st1.get("marker_used", 0) - st0.get("marker_used", 0)),
               "marker_rejected": int(st1.get("marker_rejected", 0) - st0.get("marker_rejected", 0)),
               "marker_relocalizations": int(st1.get("marker_relocalizations", 0) - st0.get("marker_relocalizations", 0)),
               "rear_lidar": meta.get("rear_lidar", ""),
               "amcl_updates": int(st1.get("amcl_used", 0) - st0.get("amcl_used", 0)),
               "amcl_rejected": int(st1.get("amcl_rejected", 0) - st0.get("amcl_rejected", 0)),
               "landmarks_usable": meta.get("landmarks_usable", "")}
        rows.append(row)
    return rows


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


SOURCES = {"survey": ("src/qnav_sim/maps/{w}_landmarks_survey.yaml", "surveyed on the floor-plan map (AMCL)"),
           "slam": ("src/qnav_bringup/maps/{w}_landmarks.yaml", "mapped during the SLAM run")}


def landmark_table():
    rows = []
    for source, (pattern, _) in SOURCES.items():
        rows += landmark_rows(source, pattern)
    return rows


def landmark_rows(source, pattern):
    rows = []
    for world in ("corridor", "warehouse", "office"):
        truth = yaml.safe_load(open(os.path.join(ROOT, "src", "qnav_sim", "worlds", f"{world}_markers.yaml")))
        mapped = yaml.safe_load(open(os.path.join(ROOT, pattern.format(w=world))))
        tm = {m["id"]: m for m in truth["markers"]}
        for lm in mapped["landmarks"]:
            t = tm.get(lm["id"])
            if t is None:
                continue
            cov = np.array(lm["covariance"]).reshape(4, 4)
            rows.append({"source": source, "world": world, "id": lm["id"], "error_m": round(math.hypot(lm["x"] - t["x"], lm["y"] - t["y"]), 4),
                         "yaw_error_deg": round(math.degrees(abs(wrap(lm["yaw"] - t["yaw"]))), 2),
                         "sigma_m": round(math.sqrt(max(np.linalg.eigvalsh(cov[:2, :2]))), 4),
                         "observations": lm["observations"]})
        missing = sorted(set(tm) - {lm["id"] for lm in mapped["landmarks"]})
        if missing:
            print(f"{source} {world}: markers never mapped: {missing}")
    return rows


# ------------------------------------------------------------------------------------------- charts
def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


def footnote(fig, extra=""):
    fig.text(0.01, 0.005, FOOT + extra, fontsize=7.5, color="#555555", va="bottom", ha="left")


def chart_error_time(data):
    worlds = [w for w in ("corridor", "warehouse", "office") if any((w, c) in data for c in "ABC")]
    fig, axes = plt.subplots(1, len(worlds), figsize=(5.6 * len(worlds), 4.9), squeeze=False)
    for ax, w in zip(axes[0], worlds):
        style(ax)
        for cfg in "ABC":
            if (w, cfg) not in data:
                continue
            _, d = data[(w, cfg)]
            e = errors(d)
            y = e["odom"] if cfg == "A" else e["loc"]   # A: the raw odometry aligned to the start pose
            ax.plot(d["t"], y, color=COLOURS[cfg], lw=1.6, label=LABELS[cfg])
        ax.set_title(WORLD_TITLES[w], fontsize=11, color=TEXT)
        ax.set_xlabel("time since the route started (s)")
        ax.set_ylabel("position error vs. true pose (m)")
        ax.set_ylim(bottom=0)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, title="Colour key", loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle("How far off is the robot's position estimate? (lower is better)", fontsize=13, y=0.995, color=TEXT)
    fig.tight_layout(rect=(0, 0.07, 1, 0.88))
    footnote(fig)
    fig.savefig(os.path.join(DOCS, "benchmark_error_over_time.svg"))
    plt.close(fig)


def bars(ax, groups, series, ylabel):
    """groups: list of labels; series: {cfg: [values]}. Values written on the bars."""
    n = len(series)
    width = 0.8 / n
    ymax = max((v for vals in series.values() for v in vals if np.isfinite(v)), default=1)
    for i, (cfg, vals) in enumerate(series.items()):
        xs = np.arange(len(groups)) + (i - (n - 1) / 2) * width
        ax.bar(xs, vals, width * 0.92, color=COLOURS[cfg], label=LABELS[cfg])
        for x, v in zip(xs, vals):
            if np.isfinite(v):
                ax.text(x, v + ymax * 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, ymax * 1.12)
    style(ax)


def chart_summary(rows):
    worlds = [w for w in ("corridor", "warehouse", "office") if any(r["scenario"] == w for r in rows)]
    fig, axes = plt.subplots(1, len(worlds), figsize=(5.6 * len(worlds), 4.9), squeeze=False)
    for ax, w in zip(axes[0], worlds):
        series = {}
        for cfg in "ABC":
            r = next((r for r in rows if r["scenario"] == w and r["config"] == cfg), None)
            if r:
                series[cfg] = [r["pos_rmse_m"], r["pos_p95_m"], r["pos_max_m"]]
        bars(ax, ["RMSE", "95th percentile", "worst case"], series, "position error (m)")
        ax.set_title(WORLD_TITLES[w], fontsize=11, color=TEXT)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, title="Colour key", loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle("Position error summary per world (lower is better)", fontsize=13, y=0.995, color=TEXT)
    fig.tight_layout(rect=(0, 0.07, 1, 0.88))
    footnote(fig)
    fig.savefig(os.path.join(DOCS, "benchmark_error_summary.svg"))
    plt.close(fig)


def chart_robots(rows):
    names = [("office", "A2"), ("office_go2", "Go2"), ("office_as2", "AS2")]
    picks = [(lab, next((r for r in rows if r["scenario"] == s and r["config"] == "C"), None)) for s, lab in names]
    picks = [(lab, r) for lab, r in picks if r]
    if len(picks) < 2:
        return
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    metrics = [("pos_rmse_m", "RMSE"), ("pos_p95_m", "95th percentile"), ("pos_max_m", "worst case")]
    palette = ["#16a34a", "#e69f00", "#0b7285"]   # one colour per robot (not the localizer colours)
    width = 0.8 / len(picks)
    ymax = max(r[m] for _, r in picks for m, _ in metrics)
    for i, (lab, r) in enumerate(picks):
        xs = np.arange(3) + (i - (len(picks) - 1) / 2) * width
        vals = [r[m] for m, _ in metrics]
        ax.bar(xs, vals, width * 0.92, color=palette[i], label=lab)
        for x, v in zip(xs, vals):
            ax.text(x, v + ymax * 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(range(3))
    ax.set_xticklabels([n for _, n in metrics])
    ax.set_ylabel("position error (m)")
    ax.set_ylim(0, ymax * 1.15)
    style(ax)
    ax.legend(title="Colour key (robot)", frameon=False)
    ax.set_title("Same stack, three robots: office patrol, AMCL + ArUco", fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    footnote(fig)
    fig.savefig(os.path.join(DOCS, "benchmark_robots.svg"))
    plt.close(fig)


def chart_landmarks(rows):
    worlds = [w for w in ("corridor", "warehouse", "office") if any(r["world"] == w for r in rows)]
    fig, axes = plt.subplots(2, len(worlds), figsize=(5.6 * len(worlds), 8.2), squeeze=False)
    for row_ax, (source, (_, desc)) in zip(axes, SOURCES.items()):
        for ax, w in zip(row_ax, worlds):
            rs = [r for r in rows if r["world"] == w and r["source"] == source]
            if not rs:
                ax.set_visible(False)
                continue
            xs = np.arange(len(rs))
            ax.bar(xs, [100 * r["error_m"] for r in rs], 0.7, color="#d62839", label="error vs. true position")
            ax.plot(xs, [100 * r["sigma_m"] for r in rs], "D", color="#0b2d5c", ms=5,
                    label="filter's own uncertainty (1 sigma)")
            top = max(100 * max(r["error_m"], r["sigma_m"]) for r in rs)
            for x, r in zip(xs, rs):
                ax.text(x, 100 * max(r["error_m"], r["sigma_m"]) + top * 0.01, f"{100 * r['error_m']:.1f}",
                        ha="center", va="bottom", fontsize=7, color=TEXT)
            ax.set_xticks(xs)
            ax.set_xticklabels([r["id"] for r in rs], fontsize=8)
            ax.set_xlabel("marker id")
            ax.set_ylabel("cm")
            ax.set_title(f"{WORLD_TITLES[w].split(' (')[0]}, {desc}\nmean error "
                         f"{100 * np.mean([r['error_m'] for r in rs]):.1f} cm ({len(rs)} markers)",
                         fontsize=10, color=TEXT)
            style(ax)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, title="Colour key", loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("Landmark map quality: where the robot thinks each marker is, vs. where it really is",
                 fontsize=13, y=0.995, color=TEXT)
    fig.tight_layout(rect=(0, 0.03, 1, 0.91))
    fig.text(0.01, 0.005, "Simulation. Top row: markers learned by the stack on the floor-plan map it navigates with. "
             "Bottom row: markers from the SLAM mapping run (different frame, shown for comparison). Numbers above bars: error in cm.",
             fontsize=7.5, color="#555555", va="bottom")
    fig.savefig(os.path.join(DOCS, "benchmark_landmarks.svg"))
    plt.close(fig)


KIDNAPPED = [("kidnapped", "Warehouse: start 3.3 m off, one aisle over"),
             ("kidnapped_corridor", "Corridor: start 3.3 m off, along the corridor")]


def chart_kidnapped(data):
    scens = [(k, t) for k, t in KIDNAPPED if any((k, c) in data for c in "BC")]
    if not scens:
        return
    fig, axes = plt.subplots(1, len(scens), figsize=(6.6 * len(scens), 5.0), squeeze=False)
    for ax, (scen, title) in zip(axes[0], scens):
        style(ax)
        for cfg in "BC":
            if (scen, cfg) not in data:
                continue
            _, d = data[(scen, cfg)]
            e = errors(d)["loc"]
            rt = recovery_time(d["t"], e)
            ax.plot(d["t"], e, color=COLOURS[cfg], lw=1.8,
                    label=SHORT[cfg] + (f": back under {RECOVER_M} m after {rt:.0f} s" if rt is not None
                                        else f": never recovered in {d['t'][-1]:.0f} s"))
            if rt is not None:
                ax.axvline(rt, color=COLOURS[cfg], ls=":", lw=1.2)
        ax.axhline(RECOVER_M, color="#444444", ls="--", lw=1)
        ax.set_xlabel("time since the (wrong) start pose was given (s)")
        ax.set_ylabel("position error vs. true pose (m)")
        ax.set_ylim(bottom=0)
        ax.set_title(title, fontsize=11, color=TEXT)
        ax.legend(title="Colour key (dashed line = 'recovered' threshold)", frameon=False, loc="center right")
    fig.suptitle("Wrong start pose: who finds the way back? (lower is better)", fontsize=13, color=TEXT)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    footnote(fig, f"\nRecovered = error below {RECOVER_M} m for at least {RECOVER_HOLD_S:.0f} s. Robot driven along a "
                  "fixed path in the true place (no Nav2: it would plan from the wrong pose).")
    fig.savefig(os.path.join(DOCS, "benchmark_kidnapped.svg"))
    plt.close(fig)


def kidnapped_table(data):
    rows = []
    for scen, _ in KIDNAPPED:
        for cfg in "BC":
            if (scen, cfg) not in data:
                continue
            meta, d = data[(scen, cfg)]
            e = errors(d)["loc"]
            rt = recovery_time(d["t"], e)
            st = meta.get("stats_final", {})
            rows.append({"scenario": scen, "config": cfg, "initial_error_m": round(float(e[0]), 2),
                         "recovery_time_s": None if rt is None else round(rt, 1),
                         "final_error_m": round(float(e[-1]), 3), "max_error_m": round(float(np.max(e)), 2),
                         "marker_relocalizations": st.get("marker_relocalizations", 0),
                         "landmarks_usable": meta.get("landmarks_usable", ""),
                         "duration_s": round(float(d["t"][-1]), 1)})
    return rows


# ------------------------------------------------------------------------------------------- pedestrians
PEOPLE = [("office", "Office"), ("corridor", "Corridor")]
DYN = [("", "C", "#16a34a", "nobody around"), ("_people", "C", "#8c564b", "pedestrians"),
       ("_people", "C_dyn", "#d6336c", "pedestrians + moving-object filter")]


def dynamic_table(data):
    from tracking_eval import people_gap
    rows = []
    for scen, _ in PEOPLE + [("kidnapped", "")]:
        for suffix, cfg, _, label in DYN:
            if (scen + suffix, cfg) not in data:
                continue
            meta, d = data[(scen + suffix, cfg)]
            e = errors(d)["loc"]
            s = stats(e)
            rt = recovery_time(d["t"], e) if scen == "kidnapped" else None
            rf = meta.get("route_final") or {}
            dist = float(np.sum(np.hypot(np.diff(d["truth_x"]), np.diff(d["truth_y"]))))
            rows.append({"scenario": scen + suffix, "config": cfg, "condition": label,
                         "pos_rmse_m": round(s["rmse"], 3), "pos_p95_m": round(s["p95"], 3), "pos_max_m": round(s["max"], 3),
                         "recovery_time_s": "" if rt is None else round(rt, 1), "distance_m": round(dist, 1),
                         "duration_s": round(float(d["t"][-1]), 1), "retries": rf.get("retries", ""),
                         "skipped_waypoints": len(rf.get("failures", [])), "contacts": "", "min_gap_m": ""})
            stem = os.path.join(RAW, f"{scen}{suffix}_{cfg}")
            if suffix and os.path.isfile(stem + "_people.csv"):
                contacts, gap = people_gap(stem, meta["robot"], d)
                rows[-1].update(contacts=contacts, min_gap_m=round(gap, 2))
    return rows


def tracking_table(data):
    from tracking_eval import score
    rows = []
    for (scen, cfg), (meta, d) in sorted(data.items()):
        stem = os.path.join(RAW, scen + "_" + cfg)
        if not scen.endswith("_people") or not os.path.isfile(stem + "_tracks.csv"):
            continue
        m = score(stem, meta["world"], d)
        rows.append({"scenario": scen, "config": cfg, "gt_visible": m["gt_visible"],
                     **{k: round(m[k], 3) for k in ("recall", "precision", "mota", "motp_m")},
                     "id_switches": m["id_switches"], "false_positives": m["false_positives"],
                     "mean_tracks": round(m["mean_tracks"], 2),
                     **{k: round(m[k], 3) for k in ("person_recall", "person_precision", "recognised_in_front")},
                     "person_false_positives": m["person_false_positives"]})
    return rows


def labelled_bars(ax, groups, series, fmt):
    """series: [(label, colour, values)], one value per group."""
    style(ax)
    width = 0.8 / len(series)
    for i, (label, colour, vals) in enumerate(series):
        x = np.arange(len(groups)) - 0.4 + (i + 0.5) * width
        ax.bar(x, vals, width * 0.92, color=colour, label=label)
        for xi, v in zip(x, vals):
            ax.annotate(fmt(v), (xi, max(v, 0)), (0, 3), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(np.arange(len(groups)), groups)
    ax.margins(y=0.15)


def chart_dynamic(rows):
    by = {(r["scenario"], r["config"]): r for r in rows}
    worlds = [(w, t) for w, t in PEOPLE if all((w + s, c) in by for s, c, _, _ in DYN)]
    if not worlds:
        print("no pedestrian runs: benchmark_dynamic.svg not written")
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    for ax, key, title, unit in ((axes[0], "pos_rmse_m", "Typical position error (RMSE)", 100),
                                 (axes[1], "pos_p95_m", "Bad moments (95 % of errors are smaller)", 100),
                                 (axes[2], None, "Distance walked per minute", 1)):
        val = (lambda r: unit * r[key]) if key else (lambda r: 60 * r["distance_m"] / r["duration_s"])
        labelled_bars(ax, [t for _, t in worlds], [(lab, col, [val(by[(w + s, c)]) for w, _ in worlds])
                                                   for s, c, col, lab in DYN], lambda v: f"{v:.0f}")
        ax.set_title(title, fontsize=11, color=TEXT)
        ax.set_ylabel("cm (lower is better)" if key else "m/min (higher is better)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, title="Colour key", loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.93))
    fig.suptitle("Do people walking around hurt localisation, and does removing them from the scan help?",
                 fontsize=13, color=TEXT)
    fig.tight_layout(rect=(0, 0.12, 1, 0.82))
    footnote(fig, "\nAll runs use odometry + AMCL + ArUco. Pedestrians follow a fixed script, but the robot meets them at "
                  "different moments in each run.\nPeople step aside, but in the office they still slow the robot down.")
    fig.savefig(os.path.join(DOCS, "benchmark_dynamic.svg"))
    plt.close(fig)


def chart_tracking(rows):
    if not rows:
        print("no pedestrian runs: benchmark_tracking.svg not written")
        return
    names = {"office_people": "Office", "corridor_people": "Corridor"}
    rows = [r for r in rows if r["scenario"] in names]     # a lost robot cannot place people on the map: see tracking.csv
    groups = [names[r["scenario"]] + ("\n(filter on)" if r["config"].endswith("dyn") else "\n(filter off)")
              for r in rows]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [2.2, 1]})
    labelled_bars(ax, groups, [
        ("visible people that had a track", "#1f77b4", [100 * r["recall"] for r in rows]),
        ("tracks that were really people, LiDAR alone", "#f08c00", [100 * r["precision"] for r in rows]),
        ("the same, only tracks the camera recognised", "#2f9e44", [100 * r["person_precision"] for r in rows])],
                  lambda v: f"{v:.0f}")
    ax.set_ylabel("% (higher is better)")
    ax.set_ylim(0, 112)
    ax.legend(title="Colour key", frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    labelled_bars(bx, groups, [("", "#d6336c", [100 * r["motp_m"] for r in rows])], lambda v: f"{v:.0f}")
    bx.set_ylabel("cm (lower is better)")
    bx.set_title("Distance between a track and its person", fontsize=11, color=TEXT)
    bx.tick_params(axis="x", labelsize=8)
    fig.suptitle("How well are moving people tracked?", fontsize=13, color=TEXT)
    fig.tight_layout(rect=(0, 0.12, 1, 0.96))
    footnote(fig, "\nA person counts while within 8 m of the robot with a free line of sight; a track matches within 0.5 m. "
                  "Tracks inherit the robot's own localisation error.")
    fig.savefig(os.path.join(DOCS, "benchmark_tracking.svg"))
    plt.close(fig)


CROSSING = [("nopred", "#868e96", "people are only obstacles where they stand"),
            ("", "#2f9e44", "the robot also predicts where they will be")]


def crossing_table(data):
    """People who do not step aside, with and without prediction: runs hall_people_C_<n> and hall_people_C_nopred<n>."""
    from crossing_eval import score
    rows = []
    for (scen, cfg) in sorted(data):
        tag = cfg.partition("_")[2]
        run = tag.removeprefix("nopred")
        if scen == "hall_people" and run.isdigit():
            rows.append({"prediction": not tag.startswith("nopred"), "run": int(run),
                         **score(os.path.join(RAW, f"{scen}_{cfg}"))})
    return rows


def chart_crossing(rows):
    by = {(r["prediction"], r["run"]): r for r in rows}
    runs_ = [n for n in sorted({r["run"] for r in rows}) if (True, n) in by and (False, n) in by]
    if not runs_:
        print("no pairs of hall_people runs: benchmark_crossing.svg not written")
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    for ax, key, title, ylabel, fmt in (
            (axes[0], "contacts", "Times a person and the robot touched", "contacts (lower is better)", "{:.0f}"),
            (axes[1], "median_closest_m", "How close people typically came", "cm (higher is better)", "{:.0f}"),
            (axes[2], "distance_m", "Distance walked", "m (higher is better)", "{:.0f}")):
        k = 100 if key == "median_closest_m" else 1
        labelled_bars(ax, [f"run {n}" for n in runs_],
                      [(label, colour, [k * by[(tag == "", n)][key] for n in runs_]) for tag, colour, label in CROSSING],
                      fmt.format)
        ax.set_title(title, fontsize=11, color=TEXT)
        ax.set_ylabel(ylabel)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, title="Colour key", loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.93))
    fig.suptitle("Does predicting people help when they do not step aside?", fontsize=13, color=TEXT)
    fig.tight_layout(rect=(0, 0.12, 1, 0.82))
    footnote(fig, "\nFive people cross the hall or walk against the robot and never react to it. 4 minutes per run. "
                  "Distance between bodies, from the true positions; typical = median over the encounters (closer than 1.5 m).")
    fig.savefig(os.path.join(DOCS, "benchmark_crossing.svg"))
    plt.close(fig)


CHI2_95_2DOF = 5.991          # 95 % quantile of chi-square with 2 degrees of freedom


def uncertainty_stats(d):
    """Real position error, the filter's 95 % radius and whether the error is inside it.

    With the full 2x2 covariance (loc_var_x, loc_var_y, loc_cov_xy) the test is exact (Mahalanobis distance squared
    <= 5.991). With only the trace (cov_xy = var_x + var_y) it assumes an isotropic covariance: r95 = sqrt(5.991 * cov_xy / 2).
    The plotted radius always uses the trace, so the band reads the same for both methods.
    """
    err = errors(d)["loc"]
    r95 = np.sqrt(CHI2_95_2DOF * d["cov_xy"] / 2)
    if all(k in d for k in ("loc_var_x", "loc_var_y", "loc_cov_xy")):
        ex, ey = d["loc_x"] - d["truth_x"], d["loc_y"] - d["truth_y"]
        vx, vy, cxy = d["loc_var_x"], d["loc_var_y"], d["loc_cov_xy"]
        det = vx * vy - cxy ** 2
        m2 = (vy * ex ** 2 - 2 * cxy * ex * ey + vx * ey ** 2) / det
        inside, method = m2 <= CHI2_95_2DOF, "exact"
    else:
        inside, method = err <= r95, "isotropic"
    return err, r95, inside, method


def corrections(d):
    """Times at which a marker correction was accepted (the cumulative counter goes up)."""
    used = d["marker_used"]
    return d["t"][1:][np.diff(used) > 0]


def consistency_table(data):
    rows = []
    for w in ("corridor", "warehouse", "office"):
        for cfg in "ABCD":
            if (w, cfg) not in data:
                continue
            _, d = data[(w, cfg)]
            err, r95, inside, method = uncertainty_stats(d)
            ok = np.isfinite(err) & np.isfinite(r95)
            rows.append({"scenario": w, "config": cfg,
                         "pct_inside_95": round(100 * float(np.mean(inside[ok])), 1),
                         "mean_sigma_xy_m": round(float(np.sqrt(np.nanmean(d["cov_xy"] / 2))), 3),
                         "median_error_over_r95": round(float(np.median(err[ok] / r95[ok])), 2),
                         "method": method,
                         "marker_corrections": int(d["marker_used"][-1] - d["marker_used"][0])})
    return rows


def chart_uncertainty(data):
    worlds = [w for w in ("corridor", "warehouse", "office") if (w, "C") in data]
    if not worlds:
        return
    fig, axes = plt.subplots(2, len(worlds), figsize=(5.6 * len(worlds), 8.6), squeeze=False)
    for col, w in enumerate(worlds):
        top, bot = axes[0][col], axes[1][col]
        style(top)
        style(bot)
        _, d = data[(w, "C")]
        err, r95, _, _ = uncertainty_stats(d)
        top.fill_between(d["t"], 0, r95, color="#cfe8cf", lw=0)
        top.plot(d["t"], err, color=COLOURS["C"], lw=1.4)
        tc = corrections(d)
        top.plot(tc, np.zeros(len(tc)), "|", color="black", ms=9, mew=1.0, clip_on=False)
        top.set_ylim(bottom=-0.01 * max(np.nanmax(err), np.nanmax(r95)))
        top.set_title(WORLD_TITLES[w], fontsize=11, color=TEXT)
        top.set_xlabel("time since the route started (s)")
        top.set_ylabel("position error (m)" if col == 0 else "")
        for cfg in "ABCD":
            if (w, cfg) not in data:
                continue
            _, dd = data[(w, cfg)]
            bot.plot(dd["t"], np.sqrt(dd["cov_xy"] / 2), color=COLOURS[cfg], lw=1.6)
        bot.set_yscale("log")
        bot.set_xlabel("time since the route started (s)")
        bot.set_ylabel("uncertainty the filter reports (m, log scale)" if col == 0 else "")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=COLOURS["C"], lw=1.6), Patch(color="#cfe8cf"),
               Line2D([], [], color="black", marker="|", ls="", ms=9)]
    labels = ["top row: real error of the full stack (odometry + AMCL + ArUco)",
              "top row: error the filter expects, 95 % of the time",
              "top row: a marker correction was accepted"]
    for cfg in "ABCD":
        if any((w, cfg) in data for w in worlds):
            handles.append(Line2D([], [], color=COLOURS[cfg], lw=1.6))
            labels.append("bottom row: " + LABELS[cfg])
    fig.legend(handles, labels, title="Colour key", loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.945))
    fig.suptitle("Does the filter know how wrong it is?  Top: does the green line stay inside the band?  "
                 "Bottom: does the uncertainty keep growing or stay bounded?", fontsize=11.5, y=0.995, color=TEXT)
    fig.tight_layout(rect=(0, 0.05, 1, 0.83))
    footnote(fig, "\nBand radius assumes the same uncertainty in x and y: sqrt(5.991 x (var_x + var_y) / 2). "
                  "Bottom row: sqrt((var_x + var_y) / 2). One run per line.")
    fig.savefig(os.path.join(DOCS, "benchmark_uncertainty.svg"))
    plt.close(fig)


def main():
    os.makedirs(RES, exist_ok=True)
    data = runs()
    if not data:
        raise SystemExit(f"no runs found in {RAW}")
    rows = summarise(data)
    write_csv(os.path.join(RES, "summary.csv"), rows)
    lm = landmark_table()
    write_csv(os.path.join(RES, "landmarks.csv"), lm)
    kid = kidnapped_table(data)
    write_csv(os.path.join(RES, "kidnapped.csv"), kid)
    lm_summary = {f"{src}/{w}": {"markers": len(sel), "mean_error_cm": round(100 * float(np.mean(sel)), 2),
                                 "max_error_cm": round(100 * float(np.max(sel)), 2)}
                  for src in SOURCES for w in sorted({r["world"] for r in lm})
                  for sel in [[r["error_m"] for r in lm if r["world"] == w and r["source"] == src]] if sel}
    with open(os.path.join(RES, "summary.json"), "w") as f:
        json.dump({"runs": rows, "landmark_map_vs_truth": lm_summary, "kidnapped": kid}, f, indent=1)
    chart_error_time(data)
    chart_summary(rows)
    chart_robots(rows)
    chart_landmarks(lm)
    chart_kidnapped(data)
    cons = consistency_table(data)
    write_csv(os.path.join(RES, "consistency.csv"), cons)
    chart_uncertainty(data)
    dyn, trk = dynamic_table(data), tracking_table(data)
    if trk:
        write_csv(os.path.join(RES, "dynamic.csv"), dyn)
        write_csv(os.path.join(RES, "tracking.csv"), trk)
    chart_dynamic(dyn)
    chart_tracking(trk)
    crossing = crossing_table(data)
    if crossing:
        write_csv(os.path.join(RES, "crossing.csv"), crossing)
    chart_crossing(crossing)
    for r in rows:
        print(f"{r['scenario']:>11} {r['config']}  rmse {r['pos_rmse_m']:.3f}  p95 {r['pos_p95_m']:.3f}  "
              f"max {r['pos_max_m']:.3f}  final {r['pos_final_m']:.3f}  {r['route_state'] or r['ended']}")
    for k in kid:
        print("kidnapped", k)
    for c in cons:
        print("consistency", c)
    print(lm_summary)


if __name__ == "__main__":
    main()
