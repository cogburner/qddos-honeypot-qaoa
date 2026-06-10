#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


MPS_JSON = Path("outputs/simulator_p1_repeats/qaoa_p1_mps_summary.json")

# Prefer this if it exists because it can include the expanded H110 Boston set.
HW_JSON_PREFERRED = Path("outputs/paper_build/summaries/boston_for_mps_comparison_summary.json")
HW_JSON_FALLBACK = Path("outputs/paper_build/summaries/boston_all_seed_summary.json")

OUT_DIR = Path("outputs/paper_build")
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"

FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path):
    return json.loads(path.read_text())


def norm_dataset(name: str) -> str:
    name = str(name)
    if name.startswith("H66"):
        return "H66"
    if name.startswith("H110"):
        return "H110"
    return name


def aggregate(rows, source: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["dataset"] = df["dataset_name"].map(norm_dataset)
    df["source"] = source

    # Safety check for corrected timestamped H32.
    h32 = df[df["dataset"] == "H32"]
    if not h32.empty:
        if not h32["num_graph_edges"].eq(43).all():
            raise RuntimeError(f"Stale H32 found in {source}: expected 43 graph edges.")
        if not (h32["reference_objective_value"] > 100).all():
            raise RuntimeError(f"Stale H32 found in {source}: expected reference objective > 100.")

    agg = (
        df.groupby(["source", "dataset"], observed=True)
        .agg(
            seeds=("seed", "count"),
            nodes=("num_nodes", "first"),
            edges=("num_graph_edges", "first"),
            cost_mean=("cost_ratio", "mean"),
            cost_std=("cost_ratio", "std"),
            balanced_mean=("balanced_security_score", "mean"),
            balanced_std=("balanced_security_score", "std"),
            time_eval_mean=("wall_clock_time_per_eval_s", "mean"),
            time_eval_std=("wall_clock_time_per_eval_s", "std"),
        )
        .reset_index()
    )

    return agg


def fmt_pm(mean, std, digits=3):
    return f"{mean:.{digits}f} $\\pm$ {std:.{digits}f}"

def select_seed_window(rows, *, seed_lo: int, seed_hi: int):
    """Select one row per dataset/seed inside the requested seed window."""
    selected = {}

    for r in rows:
        if "seed" not in r:
            continue

        seed = int(r["seed"])
        if not (seed_lo <= seed <= seed_hi):
            continue

        ds = norm_dataset(r["dataset_name"])
        key = (ds, seed)

        # If duplicates exist, keep the later one encountered. This should not
        # matter for clean summaries, but it prevents duplicate seed rows from
        # inflating counts.
        selected[key] = r

    return list(selected.values())



def main() -> int:
    hw_json = HW_JSON_PREFERRED if HW_JSON_PREFERRED.exists() else HW_JSON_FALLBACK

    print(f"Using MPS summary: {MPS_JSON}")
    print(f"Using hardware summary: {hw_json}")

    #mps = aggregate(load_json(MPS_JSON), "MPS")
    #hw = aggregate(load_json(hw_json), "ibm_boston")


    # MPS baseline uses five seeds for every dataset.
    mps_ranges = {
        "H16": (124, 128),
        "H32": (124, 128),
        "H66": (124, 128),
        "H110": (124, 129),
    }

    # Hardware comparison uses the same Boston scaling seeds for H16--H66
    # and the expanded six-seed Boston H110 set used in the architecture study.
    hw_ranges = {
        "H16": (124, 128),
        "H32": (124, 128),
        "H66": (124, 128),
        "H110": (124, 129),
    }

    def select_by_ranges(rows, ranges):
        selected = {}
        for r in rows:
            ds = norm_dataset(r["dataset_name"])
            if ds not in ranges:
                continue
            lo, hi = ranges[ds]
            seed = int(r["seed"])
            if lo <= seed <= hi:
                selected[(ds, seed)] = r
        return list(selected.values())

    mps_rows = select_by_ranges(load_json(MPS_JSON), mps_ranges)
    hw_rows = select_by_ranges(load_json(hw_json), hw_ranges)

    mps = aggregate(mps_rows, "MPS")
    hw = aggregate(hw_rows, "ibm_boston")


    order = ["H16", "H32", "H66", "H110"]
    mps["dataset"] = pd.Categorical(mps["dataset"], categories=order, ordered=True)
    hw["dataset"] = pd.Categorical(hw["dataset"], categories=order, ordered=True)
    mps = mps.sort_values("dataset")
    hw = hw.sort_values("dataset")

    # Require the new five-seed MPS baseline except H110.
    #expected = {"H16": 5, "H32": 5, "H66": 5, "H110": 5}
    expected = {"H16": 5, "H32": 5, "H66": 5, "H110": 6}
    observed = dict(zip(mps["dataset"].astype(str), mps["seeds"].astype(int)))
    for ds, n in expected.items():
        if observed.get(ds) != n:
            raise RuntimeError(f"MPS seed count for {ds} is {observed.get(ds)}, expected {n}.")

    # Combined raw table.
    combined = pd.concat([mps, hw], ignore_index=True)
    combined.to_csv(TAB_DIR / "table_mps_vs_hardware_raw.csv", index=False)

    hw_lookup = hw.set_index("dataset")

    rows = []
    for _, r in mps.iterrows():
        ds = str(r["dataset"])
        h = hw_lookup.loc[ds]

        rows.append(
            {
                "Dataset": ds,
                "Nodes": int(r["nodes"]),
                "Edges": int(r["edges"]),
                "MPS seeds": int(r["seeds"]),
                "MPS cost ratio": fmt_pm(r["cost_mean"], r["cost_std"]),
                "Boston hardware seeds": int(h["seeds"]),
                "Boston hardware cost ratio": fmt_pm(h["cost_mean"], h["cost_std"]),
                "MPS balanced security": fmt_pm(r["balanced_mean"], r["balanced_std"]),
                "Boston hardware balanced security": fmt_pm(h["balanced_mean"], h["balanced_std"]),
                "MPS time/eval (s)": fmt_pm(r["time_eval_mean"], r["time_eval_std"], digits=2),
            }
        )

    table = pd.DataFrame(rows)
    table.to_csv(TAB_DIR / "table_mps_vs_hardware.csv", index=False)

    table.to_latex(
        TAB_DIR / "table_mps_vs_hardware.tex",
        index=False,
        escape=False,
        column_format="lrrrllrlll",
    )

    # Okabe-Ito colors.
    colors = {
        "MPS": "#D55E00",          # vermillion
        "ibm_boston": "#0072B2",   # blue
    }

    styles = {
        "MPS": {
            "marker": "o",
            "linestyle": "-",
            "label": "MPS simulator",
            "color": colors["MPS"],
        },
        "ibm_boston": {
            "marker": "s",
            "linestyle": "--",
            "label": "ibm_boston hardware",
            "color": colors["ibm_boston"],
        },
    }

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharex=True)

    for source, sub in combined.groupby("source"):
        sub = sub.sort_values("nodes")
        st = styles[source]

        axes[0].errorbar(
            sub["nodes"],
            sub["cost_mean"],
            yerr=sub["cost_std"],
            marker=st["marker"],
            linestyle=st["linestyle"],
            capsize=3,
            linewidth=1.4,
            label=st["label"],
            color=st["color"],
        )

        axes[1].errorbar(
            sub["nodes"],
            sub["balanced_mean"],
            yerr=sub["balanced_std"],
            marker=st["marker"],
            linestyle=st["linestyle"],
            capsize=3,
            linewidth=1.4,
            label=st["label"],
            color=st["color"],
        )

    axes[0].set_title("(a) Objective quality")
    axes[0].set_xlabel("event nodes / qubits")
    axes[0].set_ylabel("cost ratio")
    axes[0].set_ylim(0.55, 1.05)
    axes[0].grid(True, alpha=0.25)

    axes[1].set_title("(b) Security quality")
    axes[1].set_xlabel("event nodes / qubits")
    axes[1].set_ylabel("balanced security")
    axes[1].set_ylim(0.35, 1.05)
    axes[1].grid(True, alpha=0.25)

    axes[0].legend(loc="lower left")

    # Dynamic H110 annotation.
    #h110_mps = mps[mps["dataset"].astype(str) == "H110"].iloc[0]
    #axes[0].annotate(
    #    f"MPS H110 n={int(h110_mps['seeds'])}",
    #    xy=(h110_mps["nodes"], h110_mps["cost_mean"]),
    #    xytext=(-62, -22),
    #    textcoords="offset points",
    #    arrowprops=dict(arrowstyle="->", lw=0.8),
    #    fontsize=7,
    #)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_mps_vs_hardware_qaoa_p1.png", dpi=300)
    plt.close(fig)

    print("Wrote:")
    print(TAB_DIR / "table_mps_vs_hardware.csv")
    print(TAB_DIR / "table_mps_vs_hardware.tex")
    print(FIG_DIR / "fig_mps_vs_hardware_qaoa_p1.png")
    print()
    print(table.to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
