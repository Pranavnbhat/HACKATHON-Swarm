"""
experiments.py - v9 EXPERIMENT RUNNER (backend only, no GUI)

ONE COMMAND runs everything and writes graphs:
    python experiments.py                 full run (default 20 seeds)
    python experiments.py --quick         tiny run to check the pipeline (~1 min)
    python experiments.py --plots-only    redraw the graphs from the saved CSV

WHAT IT RUNS (every combination, same seeds in every condition):
    4 blueprints x 3 conditions x robot counts x failure rates x seeds

CONDITIONS (kept separate, so "second depot" is not confused with "markers"):
    baseline_single_depot   one depot, no markers  (plain greedy shortest path)
    dual_depot_no_markers   two depots, no markers
    dual_depot_markers      two depots + stigmergy markers (the ACO-style heuristic)

FAILURES: at tick FAIL_TICK, round(rate * robots) robots are frozen at once.
          They stay on the map as obstacles (swarm_v6 behaviour).

OUTPUT (folder `results/`):
    config.json            every setting + seeds + backend constants + backend file hash
    results_raw.csv        one row per run
    results_summary.csv    one row per (blueprint, condition, robots, failure rate)
    fig1_time_vs_robots.png, fig2_time_vs_failure.png, fig3_unfinished_runs.png

HONESTY RULES BUILT IN
    * Unfinished runs (deadlock, v3 is NOT fixed) are counted separately and are
      NEVER averaged in as the cap value. Means use finished runs only, so they
      can look better than reality when many runs are unfinished. Check fig 3.
    * Every run checks that no two robots share a cell and that a finished
      structure equals the blueprint exactly.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
from multiprocessing import Pool

import swarm_v6 as sv

# ==============================================================================
# SETTINGS
# ==============================================================================
# NOTE: these 4 blueprints were written for this file (the teammate's swarm.py
# presets were not available here). Same style: '#' = block, row 0 = top.
BLUEPRINTS = {
    "archway": [
        "................",
        "....########....",
        "....###..###....",
        "....###..###....",
        "....###..###....",
        "....###..###....",
    ],
    "window": [
        "................",
        "....########....",
        "....########....",
        "....###..###....",
        "....###..###....",
        "....########....",
    ],
    "solid": [
        "................",
        "....########....",
        "....########....",
        "....########....",
        "....########....",
        "....########....",
    ],
    "pyramid": [
        "................",
        ".......##.......",
        "......####......",
        ".....######.....",
        "....########....",
        "...##########...",
    ],
}

# name -> keyword arguments for Swarm (use_aco=False so only these decide)
CONDITIONS = {
    "baseline_single_depot": dict(dual_depot=False, use_markers=False),
    "dual_depot_no_markers": dict(dual_depot=True, use_markers=False),
    "dual_depot_markers": dict(dual_depot=True, use_markers=True),
}

COND_LABEL = {
    "baseline_single_depot": "Single depot, no markers (baseline)",
    "dual_depot_no_markers": "Two depots, no markers",
    "dual_depot_markers": "Two depots + markers",
}

DEFAULTS = dict(
    seeds=20,
    base_seed=1000,
    robots=[10, 20, 30, 50],
    fail_rates=[0.0, 0.1, 0.3],
    fail_tick=15,
    max_ticks=3000,
    stall_limit=0,          # 0 = off. N = give up if no new block for N ticks
    failure_condition="dual_depot_markers",
    out="results",
)

RAW_FIELDS = [
    "blueprint", "condition", "robots", "fail_rate", "seed",
    "ticks", "finished", "end_reason", "blocks_target", "blocks_built",
    "accuracy", "exact_match", "failures_requested", "failures_applied",
    "robot_ticks_per_block", "carry_steps", "marked_carry_steps", "deposits",
    "collision_ticks",
]

SUMMARY_FIELDS = [
    "blueprint", "condition", "robots", "fail_rate", "runs", "finished_runs",
    "unfinished_runs", "mean_ticks", "sem_ticks", "median_ticks", "min_ticks",
    "max_ticks", "mean_robot_ticks_per_block", "exact_match_rate_finished",
    "mean_carry_steps", "slowdown_vs_0pct",
]

# colours: validated reference palette slots 1-3 (blue, orange, aqua), light mode
COND_COLOR = {
    "baseline_single_depot": "#2a78d6",
    "dual_depot_no_markers": "#eb6834",
    "dual_depot_markers": "#1baf7a",
}
COND_MARKER = {
    "baseline_single_depot": "o",
    "dual_depot_no_markers": "s",
    "dual_depot_markers": "^",
}
# robot counts: one hue (blue), light -> dark = more robots
ROBOT_SHADES = ["#a9c8f0", "#6ea3e6", "#2a78d6", "#154a8f"]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


# ==============================================================================
# ONE RUN
# ==============================================================================
def run_one(job):
    """Run one simulation. `job` is a plain tuple so it works with multiprocessing."""
    (bp_name, cond, n_robots, fail_rate, seed,
     fail_tick, max_ticks, stall_limit) = job

    sw = sv.Swarm(BLUEPRINTS[bp_name], n_robots, seed, use_aco=False,
                  **CONDITIONS[cond])
    n_fail = int(round(fail_rate * n_robots))
    applied = 0
    collision_ticks = 0
    last_count = 0
    last_progress = 0
    end_reason = "cap"

    while True:
        if sw.finished:
            end_reason = "finished"
            break
        if sw.tick >= max_ticks:
            end_reason = "cap"
            break
        if stall_limit and sw.tick - last_progress >= stall_limit:
            end_reason = "stalled"
            break
        if sw.tick == fail_tick and n_fail > 0:      # inject ALL failures at once
            for _ in range(n_fail):
                if sw.inject_failure() is not None:
                    applied += 1
        sw.logic_tick()
        if len({r.pos for r in sw.robots}) != len(sw.robots):
            collision_ticks += 1                       # two robots on one cell
        if len(sw.built) != last_count:
            last_count = len(sw.built)
            last_progress = sw.tick

    finished = end_reason == "finished"
    targets, built = sw.targets, sw.built
    accuracy = len(built & targets) / len(targets)
    exact = finished and built == targets
    rtpb = (n_robots * sw.tick / len(built)) if built else ""
    return {
        "blueprint": bp_name, "condition": cond, "robots": n_robots,
        "fail_rate": fail_rate, "seed": seed,
        "ticks": sw.tick, "finished": int(finished), "end_reason": end_reason,
        "blocks_target": len(targets), "blocks_built": len(built),
        "accuracy": round(accuracy, 6), "exact_match": int(exact),
        "failures_requested": n_fail, "failures_applied": applied,
        "robot_ticks_per_block": round(rtpb, 4) if rtpb != "" else "",
        "carry_steps": sw.stats["carry_steps"],
        "marked_carry_steps": sw.stats["marked_carry_steps"],
        "deposits": sw.stats["deposits"],
        "collision_ticks": collision_ticks,
    }


# ==============================================================================
# JOBS, CONFIG, SUMMARY
# ==============================================================================
def make_jobs(cfg):
    seeds = [cfg["base_seed"] + i for i in range(cfg["seeds"])]
    jobs = []
    for bp in BLUEPRINTS:
        for cond in CONDITIONS:
            for n in cfg["robots"]:
                for rate in cfg["fail_rates"]:
                    for seed in seeds:
                        jobs.append((bp, cond, n, rate, seed, cfg["fail_tick"],
                                     cfg["max_ticks"], cfg["stall_limit"]))
    return jobs, seeds


def backend_constants():
    names = ["WALL_LANE_Y", "BUILD_LANES", "GROUND_LANES", "DEPOT", "PICKUP_RADIUS",
             "EVAPORATION", "MARKER_MIN", "MARKER_MAX", "DEPOSIT_Q", "MARKER_PULL",
             "MARKED_THRESHOLD"]
    out = {}
    for name in names:
        v = getattr(sv, name)
        out[name] = list(v) if isinstance(v, (range, tuple)) else v
    return out


def write_config(cfg, seeds, path):
    with open(sv.__file__, "rb") as f:
        backend_hash = hashlib.sha256(f.read()).hexdigest()
    data = {
        "settings": {k: v for k, v in cfg.items() if k != "out"},   # out folder is not a result setting
        "seeds_used": seeds,
        "blueprints": BLUEPRINTS,
        "conditions": CONDITIONS,
        "backend_file": os.path.basename(sv.__file__),
        "backend_sha256": backend_hash,
        "backend_constants": backend_constants(),
        "python": platform.python_version(),
        "command": " ".join(sys.argv),
        "rerun_with": "python experiments.py --seeds %d --base-seed %d --max-ticks %d"
                      " --fail-tick %d --stall-limit %d"
                      % (cfg["seeds"], cfg["base_seed"], cfg["max_ticks"],
                         cfg["fail_tick"], cfg["stall_limit"]),
        "notes": [
            "Same seeds are used in every condition (paired comparison).",
            "Failures: round(rate*robots) robots frozen at once at fail_tick.",
            "Means use FINISHED runs only; unfinished runs are counted separately.",
            "Robots have global knowledge (see swarm_v6.py); not a sensing-radius model.",
        ],
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def summarise(rows):
    """Group raw rows into one summary row per (blueprint, condition, robots, rate)."""
    groups = {}
    for r in rows:
        key = (r["blueprint"], r["condition"], int(r["robots"]), float(r["fail_rate"]))
        groups.setdefault(key, []).append(r)

    out = []
    for key, rs in groups.items():
        bp, cond, n, rate = key
        fin = [r for r in rs if int(r["finished"]) == 1]
        ticks = [int(r["ticks"]) for r in fin]
        rt = [float(r["robot_ticks_per_block"]) for r in fin
              if r["robot_ticks_per_block"] != ""]
        row = {
            "blueprint": bp, "condition": cond, "robots": n, "fail_rate": rate,
            "runs": len(rs), "finished_runs": len(fin),
            "unfinished_runs": len(rs) - len(fin),
            "mean_ticks": "", "sem_ticks": "", "median_ticks": "",
            "min_ticks": "", "max_ticks": "",
            "mean_robot_ticks_per_block": "", "exact_match_rate_finished": "",
            "mean_carry_steps": round(statistics.mean(int(r["carry_steps"]) for r in rs), 2),
            "slowdown_vs_0pct": "",
        }
        if ticks:
            row["mean_ticks"] = round(statistics.mean(ticks), 3)
            row["sem_ticks"] = round(statistics.stdev(ticks) / math.sqrt(len(ticks)), 3) \
                if len(ticks) > 1 else 0.0
            row["median_ticks"] = statistics.median(ticks)
            row["min_ticks"] = min(ticks)
            row["max_ticks"] = max(ticks)
            row["mean_robot_ticks_per_block"] = round(statistics.mean(rt), 3) if rt else ""
            row["exact_match_rate_finished"] = round(
                sum(int(r["exact_match"]) for r in fin) / len(fin), 4)
        out.append(row)

    # slowdown = mean ticks at this failure rate / mean ticks at 0% (same group)
    base = {(r["blueprint"], r["condition"], r["robots"]): r["mean_ticks"]
            for r in out if r["fail_rate"] == 0.0 and r["mean_ticks"] != ""}
    for r in out:
        b = base.get((r["blueprint"], r["condition"], r["robots"]))
        if b and r["mean_ticks"] != "":
            r["slowdown_vs_0pct"] = round(r["mean_ticks"] / b, 3)
    out.sort(key=lambda r: (list(BLUEPRINTS).index(r["blueprint"]),
                            list(CONDITIONS).index(r["condition"]),
                            r["robots"], r["fail_rate"]))
    return out


def write_csv(path, fields, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_summary(path):
    """Read the summary CSV back with proper number types."""
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            for k in ("robots", "runs", "finished_runs", "unfinished_runs"):
                r[k] = int(r[k])
            r["fail_rate"] = float(r["fail_rate"])
            for k in ("mean_ticks", "sem_ticks", "slowdown_vs_0pct"):
                r[k] = float(r[k]) if r[k] != "" else None
            rows.append(r)
    return rows


# ==============================================================================
# GRAPHS
# ==============================================================================
def _style_axes(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)


def _figure(rows, nrows, ncols, size, title, subtitle):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(nrows, ncols, figsize=size, facecolor=SURFACE,
                             squeeze=False)
    fig.suptitle(title, color=INK, fontsize=14, fontweight="bold", x=0.01, ha="left", y=0.995)
    fig.text(0.01, 0.945, subtitle, color=INK2, fontsize=9, ha="left", va="top")
    return fig, axes


def plot_fig1(rows, outdir, n_seeds):
    """Build time vs robot count at 0% failures, one line per condition."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = _figure(rows, 2, 2, (11, 8),
                        "Build time vs number of robots (no failures)",
                        "Mean ticks over finished runs, bars = +/-1 standard error, "
                        f"{n_seeds} seeds per point. Lower is faster. "
                        "'k stuck' = runs that never finished (not in the mean).")
    for ax, bp in zip(axes.flat, BLUEPRINTS):
        _style_axes(ax)
        for cond in CONDITIONS:
            pts = sorted([r for r in rows if r["blueprint"] == bp and r["condition"] == cond
                          and r["fail_rate"] == 0.0 and r["mean_ticks"] is not None],
                         key=lambda r: r["robots"])
            if not pts:
                continue
            ax.errorbar([p["robots"] for p in pts], [p["mean_ticks"] for p in pts],
                        yerr=[p["sem_ticks"] for p in pts], color=COND_COLOR[cond],
                        marker=COND_MARKER[cond], markersize=7, linewidth=2,
                        markeredgecolor=SURFACE, markeredgewidth=1.5, capsize=3,
                        label=COND_LABEL[cond])
            for p in pts:
                if p["unfinished_runs"] > 0:
                    ax.annotate(f"{p['unfinished_runs']} stuck", (p["robots"], p["mean_ticks"]),
                                textcoords="offset points", xytext=(0, 9), ha="center",
                                fontsize=7, color=INK2)
        ax.set_title(bp.capitalize() + " wall", color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Robots", color=INK2, fontsize=9)
        ax.set_ylabel("Build time (ticks)", color=INK2, fontsize=9)
        ax.set_xticks(sorted({r["robots"] for r in rows}))
        ax.set_ylim(bottom=0)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9,
               labelcolor=INK, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    fig.savefig(os.path.join(outdir, "fig1_time_vs_robots.png"), dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_fig2(rows, outdir, n_seeds, condition):
    """Build time vs failure rate, one line per robot count."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    robot_counts = sorted({r["robots"] for r in rows})
    fig, axes = _figure(rows, 2, 2, (11, 8),
                        "Build time vs robot failure rate",
                        f"Condition: {COND_LABEL[condition]}. Failures injected all at once at the "
                        f"fail tick. Mean ticks over finished runs, +/-1 SE, {n_seeds} seeds. "
                        "'k stuck' = unfinished runs (not in the mean).")
    for ax, bp in zip(axes.flat, BLUEPRINTS):
        _style_axes(ax)
        for i, n in enumerate(robot_counts):
            pts = sorted([r for r in rows if r["blueprint"] == bp and r["condition"] == condition
                          and r["robots"] == n and r["mean_ticks"] is not None],
                         key=lambda r: r["fail_rate"])
            if not pts:
                continue
            color = ROBOT_SHADES[min(i, len(ROBOT_SHADES) - 1)]
            ax.errorbar([p["fail_rate"] * 100 for p in pts], [p["mean_ticks"] for p in pts],
                        yerr=[p["sem_ticks"] for p in pts], color=color,
                        marker="os^D"[i % 4], markersize=7, linewidth=2,
                        markeredgecolor=SURFACE, markeredgewidth=1.5, capsize=3,
                        label=f"{n} robots")
            for p in pts:
                if p["unfinished_runs"] > 0:
                    ax.annotate(f"{p['unfinished_runs']} stuck",
                                (p["fail_rate"] * 100, p["mean_ticks"]),
                                textcoords="offset points", xytext=(0, 9), ha="center",
                                fontsize=7, color=INK2)
        ax.set_title(bp.capitalize() + " wall", color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Robots disabled (%)", color=INK2, fontsize=9)
        ax.set_ylabel("Build time (ticks)", color=INK2, fontsize=9)
        ax.set_xticks(sorted({r["fail_rate"] * 100 for r in rows}))
        ax.set_ylim(bottom=0)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, fontsize=9,
               labelcolor=INK, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    fig.savefig(os.path.join(outdir, "fig2_time_vs_failure.png"), dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_fig3(rows, outdir):
    """Share of runs that never finished (deadlock / blocked), pooled over blueprints and seeds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    robot_counts = sorted({r["robots"] for r in rows})
    rates = sorted({r["fail_rate"] for r in rows})
    fig, axes = _figure(rows, 1, 3, (13, 5),
                        "Runs that never finished",
                        "Share of all runs (all 4 blueprints, all seeds) that hit the tick cap "
                        "without completing. These are excluded from the average-time charts.")
    width = 0.8 / len(robot_counts)
    # one shared y-scale for all panels, so the conditions can be compared fairly
    ymax = 1.0
    for r in rows:
        group = [g for g in rows if g["condition"] == r["condition"]
                 and g["robots"] == r["robots"] and g["fail_rate"] == r["fail_rate"]]
        total = sum(g["runs"] for g in group)
        if total:
            ymax = max(ymax, 100.0 * sum(g["unfinished_runs"] for g in group) / total)
    for ax, cond in zip(axes.flat, CONDITIONS):
        _style_axes(ax)
        for i, n in enumerate(robot_counts):
            xs, ys, labels = [], [], []
            for j, rate in enumerate(rates):
                rs = [r for r in rows if r["condition"] == cond and r["robots"] == n
                      and r["fail_rate"] == rate]
                total = sum(r["runs"] for r in rs)
                bad = sum(r["unfinished_runs"] for r in rs)
                xs.append(j + (i - (len(robot_counts) - 1) / 2) * width)
                ys.append(100.0 * bad / total if total else 0.0)
                labels.append(f"{bad}/{total}" if bad else "")
            color = ROBOT_SHADES[min(i, len(ROBOT_SHADES) - 1)]
            bars = ax.bar(xs, ys, width=width * 0.9, color=color, edgecolor=SURFACE,
                          linewidth=2, label=f"{n} robots")
            for b, t in zip(bars, labels):
                if t:
                    ax.annotate(t, (b.get_x() + b.get_width() / 2, b.get_height()),
                                textcoords="offset points", xytext=(0, 3), ha="center",
                                fontsize=7, color=INK2)
        ax.set_title(COND_LABEL[cond], color=INK, fontsize=10, loc="left")
        ax.set_xticks(range(len(rates)))
        ax.set_xticklabels([f"{int(r * 100)}%" for r in rates])
        ax.set_xlabel("Robots disabled", color=INK2, fontsize=9)
        ax.set_ylabel("Unfinished runs (%)", color=INK2, fontsize=9)
        ax.set_ylim(0, ymax * 1.15)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, fontsize=9,
               labelcolor=INK, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 0.88))
    fig.savefig(os.path.join(outdir, "fig3_unfinished_runs.png"), dpi=150, facecolor=SURFACE)
    plt.close(fig)


def make_plots(summary_path, outdir, failure_condition):
    rows = read_summary(summary_path)
    n_seeds = max(r["runs"] for r in rows)
    plot_fig1(rows, outdir, n_seeds)
    plot_fig2(rows, outdir, n_seeds, failure_condition)
    plot_fig3(rows, outdir)


# ==============================================================================
# MAIN
# ==============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Swarm experiment runner (v9)")
    p.add_argument("--seeds", type=int, default=DEFAULTS["seeds"])
    p.add_argument("--base-seed", type=int, default=DEFAULTS["base_seed"])
    p.add_argument("--robots", type=int, nargs="+", default=DEFAULTS["robots"])
    p.add_argument("--fail-rates", type=float, nargs="+", default=DEFAULTS["fail_rates"])
    p.add_argument("--fail-tick", type=int, default=DEFAULTS["fail_tick"])
    p.add_argument("--max-ticks", type=int, default=DEFAULTS["max_ticks"])
    p.add_argument("--stall-limit", type=int, default=DEFAULTS["stall_limit"],
                   help="stop a run if no block placed for this many ticks (0 = off)")
    p.add_argument("--failure-condition", default=DEFAULTS["failure_condition"],
                   choices=list(CONDITIONS))
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--out", default=DEFAULTS["out"])
    p.add_argument("--quick", action="store_true",
                   help="3 seeds, robots 10 and 20 only (pipeline check)")
    p.add_argument("--plots-only", action="store_true",
                   help="redraw graphs from the existing results_summary.csv")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = dict(seeds=args.seeds, base_seed=args.base_seed, robots=args.robots,
               fail_rates=args.fail_rates, fail_tick=args.fail_tick,
               max_ticks=args.max_ticks, stall_limit=args.stall_limit,
               failure_condition=args.failure_condition, out=args.out)
    if args.quick:
        cfg["seeds"], cfg["robots"] = 3, [10, 20]

    for name, rows in BLUEPRINTS.items():          # blueprints must be valid
        sv.validate_blueprint(rows)

    os.makedirs(cfg["out"], exist_ok=True)
    raw_path = os.path.join(cfg["out"], "results_raw.csv")
    sum_path = os.path.join(cfg["out"], "results_summary.csv")

    if args.plots_only:
        make_plots(sum_path, cfg["out"], cfg["failure_condition"])
        print("graphs redrawn from", sum_path)
        return

    jobs, seeds = make_jobs(cfg)
    write_config(cfg, seeds, os.path.join(cfg["out"], "config.json"))
    print(f"{len(jobs)} runs on {args.workers} worker(s) ...", flush=True)

    t0 = time.time()
    results = []
    with Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap(run_one, jobs, chunksize=4), 1):
            results.append(res)                    # imap keeps job order -> deterministic
            if i % max(1, len(jobs) // 10) == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} done ({time.time() - t0:.0f}s)", flush=True)

    write_csv(raw_path, RAW_FIELDS, results)
    summary = summarise(results)
    write_csv(sum_path, SUMMARY_FIELDS, summary)
    make_plots(sum_path, cfg["out"], cfg["failure_condition"])

    # --- sanity report printed at the end ------------------------------------
    unfinished = [r for r in results if not r["finished"]]
    bad_match = [r for r in results if r["finished"] and not r["exact_match"]]
    collide = [r for r in results if r["collision_ticks"] > 0]
    print("\nDONE in %.0fs. Files in %s/" % (time.time() - t0, cfg["out"]))
    print(f"  runs: {len(results)} | unfinished: {len(unfinished)} | "
          f"finished but NOT matching blueprint: {len(bad_match)} | "
          f"runs where two robots shared a cell: {len(collide)}")


if __name__ == "__main__":
    main()
