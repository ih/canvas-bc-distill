"""Compare two or more BC labeling runs that share frame UIDs.

Reads N parquet files produced by `build_bc_dataset.py`, inner-joins on
`frame_uid`, and reports:

  - per-mode class distribution (how often each labeler picked each action),
  - pairwise agreement rate and Cohen's kappa,
  - pairwise confusion matrices (rows = first labeler, cols = second),
  - a per-class agreement breakdown.

Use this to evaluate the WM-vs-direct-anchored ablation: a high diagonal
in the WM x direct-anchored matrix means the WM forward pass is not
contributing information Claude could not infer from s0 alone.

Example:

    python scripts/compare_labelers.py \\
        --inputs datasets/bc_red_kong/dataset.parquet \\
                 datasets/bc_red_kong_direct_anchored/dataset.parquet \\
        --names wm direct_anchored \\
        --output reports/labeler_compare_red_kong/
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


CANDIDATES = (1, 2, 3)
ACTION_NAMES = {1: "move+", 2: "move-", 3: "stay"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", nargs="+", required=True,
                   help="Parquet files to compare (>=2).")
    p.add_argument("--names", nargs="+", default=None,
                   help="Display names per input (default: parquet stem).")
    p.add_argument("--output", required=True, help="Directory to write the report into.")
    return p.parse_args()


def load_runs(paths: list[Path], names: list[str]) -> dict[str, pd.DataFrame]:
    runs = {}
    for name, path in zip(names, paths):
        df = pd.read_parquet(path)
        df = df[["frame_uid", "action_label"]].copy()
        df["action_label"] = df["action_label"].astype(int)
        # If a uid appears more than once in a single run (with-replacement
        # sampling), keep the first label — comparison joins are pairwise
        # on uid sets, so a single representative per uid keeps the join clean.
        df = df.drop_duplicates(subset="frame_uid", keep="first").reset_index(drop=True)
        runs[name] = df
    return runs


def class_distribution(df: pd.DataFrame) -> dict[int, int]:
    return {a: int((df["action_label"] == a).sum()) for a in CANDIDATES}


def confusion(a: pd.Series, b: pd.Series) -> np.ndarray:
    """3x3 confusion matrix indexed by (1,2,3)."""
    mat = np.zeros((3, 3), dtype=int)
    for i, ai in enumerate(CANDIDATES):
        for j, bj in enumerate(CANDIDATES):
            mat[i, j] = int(((a == ai) & (b == bj)).sum())
    return mat


def cohens_kappa(mat: np.ndarray) -> float:
    n = mat.sum()
    if n == 0:
        return float("nan")
    po = np.trace(mat) / n
    row = mat.sum(axis=1) / n
    col = mat.sum(axis=0) / n
    pe = float((row * col).sum())
    if pe >= 1.0:
        return float("nan")
    return float((po - pe) / (1.0 - pe))


def per_class_agreement(mat: np.ndarray) -> dict[str, dict]:
    """For each action a, report: count(a in first labeler), agreement-on-a,
    most-common substitution when they disagree."""
    out = {}
    for i, ai in enumerate(CANDIDATES):
        row = mat[i, :]
        total = int(row.sum())
        agree = int(row[i])
        # Argmax substitution from disagreement
        sub = None
        sub_count = 0
        for j, bj in enumerate(CANDIDATES):
            if j == i:
                continue
            if int(row[j]) > sub_count:
                sub_count = int(row[j])
                sub = ACTION_NAMES[bj]
        out[ACTION_NAMES[ai]] = {
            "count_in_first": total,
            "agreed": agree,
            "agreement_rate": (agree / total) if total else float("nan"),
            "top_substitute": sub,
            "top_substitute_count": sub_count,
        }
    return out


def render_confusion_markdown(mat: np.ndarray, name_a: str, name_b: str) -> str:
    header = f"|  {name_a} \\\\ {name_b}  | " + " | ".join(ACTION_NAMES[a] for a in CANDIDATES) + " | row total |"
    sep = "|" + "---|" * (len(CANDIDATES) + 2)
    lines = [header, sep]
    for i, ai in enumerate(CANDIDATES):
        row_vals = [str(mat[i, j]) for j in range(len(CANDIDATES))]
        lines.append(f"| **{ACTION_NAMES[ai]}** | " + " | ".join(row_vals) + f" | {int(mat[i].sum())} |")
    col_totals = [str(int(mat[:, j].sum())) for j in range(len(CANDIDATES))]
    lines.append("| **col total** | " + " | ".join(col_totals) + f" | {int(mat.sum())} |")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    paths = [Path(p) for p in args.inputs]
    if len(paths) < 2:
        print("ERROR: need at least 2 --inputs to compare.", file=sys.stderr)
        return 1
    names = args.names or [p.stem for p in paths]
    if len(names) != len(paths):
        print(f"ERROR: --names ({len(names)}) must match --inputs ({len(paths)}).", file=sys.stderr)
        return 1
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = load_runs(paths, names)

    # Inner-join on the intersection of all uid sets.
    uid_sets = [set(df["frame_uid"]) for df in runs.values()]
    common = set.intersection(*uid_sets) if uid_sets else set()
    if not common:
        print("ERROR: no common frame_uid across runs.", file=sys.stderr)
        return 1

    # Build a wide DataFrame: one row per common uid, one action col per run.
    wide = pd.DataFrame({"frame_uid": sorted(common)})
    for name, df in runs.items():
        wide = wide.merge(
            df[df["frame_uid"].isin(common)][["frame_uid", "action_label"]].rename(
                columns={"action_label": name}
            ),
            on="frame_uid",
            how="left",
        )

    report = {
        "inputs": {name: str(path) for name, path in zip(names, paths)},
        "rows_per_run": {name: int(len(df)) for name, df in runs.items()},
        "common_uids": len(common),
        "class_distribution": {
            name: {ACTION_NAMES[a]: c for a, c in class_distribution(df).items()}
            for name, df in runs.items()
        },
        "pairwise": {},
    }

    markdown_blocks = []
    markdown_blocks.append(f"# Labeler comparison\n")
    markdown_blocks.append(f"- Common frames: **{len(common)}**")
    markdown_blocks.append(f"- Inputs: " + ", ".join(f"`{n}` ({p})" for n, p in zip(names, paths)))

    markdown_blocks.append("\n## Class distribution (over common frames)\n")
    dist_lines = ["| labeler | " + " | ".join(ACTION_NAMES[a] for a in CANDIDATES) + " | total |"]
    dist_lines.append("|" + "---|" * (len(CANDIDATES) + 2))
    for name in names:
        counts = class_distribution(wide[["frame_uid", name]].rename(columns={name: "action_label"}))
        total = sum(counts.values())
        dist_lines.append(
            f"| **{name}** | " + " | ".join(str(counts[a]) for a in CANDIDATES) + f" | {total} |"
        )
    markdown_blocks.append("\n".join(dist_lines))

    for a_name, b_name in combinations(names, 2):
        a = wide[a_name]
        b = wide[b_name]
        mat = confusion(a, b)
        agree = int(np.trace(mat))
        total = int(mat.sum())
        rate = agree / total if total else float("nan")
        kappa = cohens_kappa(mat)
        pcd = per_class_agreement(mat)
        report["pairwise"][f"{a_name}_vs_{b_name}"] = {
            "agreement_rate": rate,
            "cohens_kappa": kappa,
            "confusion_matrix": mat.tolist(),
            "per_class": pcd,
        }
        markdown_blocks.append(f"\n## {a_name} vs {b_name}\n")
        markdown_blocks.append(f"- Agreement: **{agree}/{total} = {rate:.3f}**")
        markdown_blocks.append(f"- Cohen's kappa: **{kappa:.3f}**")
        markdown_blocks.append("\n### Confusion matrix (rows = " + a_name + ", cols = " + b_name + ")\n")
        markdown_blocks.append(render_confusion_markdown(mat, a_name, b_name))
        markdown_blocks.append("\n### Per-class breakdown (relative to " + a_name + ")\n")
        pc_lines = ["| action | count | agreed | agree rate | top substitute |"]
        pc_lines.append("|---|---|---|---|---|")
        for action_name, stats in pcd.items():
            sub = f"{stats['top_substitute']} ({stats['top_substitute_count']})" if stats['top_substitute'] else "-"
            rate_str = f"{stats['agreement_rate']:.3f}" if not np.isnan(stats['agreement_rate']) else "n/a"
            pc_lines.append(
                f"| {action_name} | {stats['count_in_first']} | {stats['agreed']} | {rate_str} | {sub} |"
            )
        markdown_blocks.append("\n".join(pc_lines))

    # Write outputs.
    json_path = out_dir / "compare.json"
    md_path = out_dir / "compare.md"
    wide_path = out_dir / "joined_labels.parquet"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(markdown_blocks) + "\n")
    wide.to_parquet(wide_path, index=False)
    print(f"Wrote:\n  {json_path}\n  {md_path}\n  {wide_path}")

    # Print a compact summary to stdout.
    for key, p in report["pairwise"].items():
        print(f"\n[{key}] agreement={p['agreement_rate']:.3f}  kappa={p['cohens_kappa']:.3f}")
        mat = np.array(p["confusion_matrix"])
        print("  confusion (rows=first, cols=second):")
        print("       " + "  ".join(f"{ACTION_NAMES[a]:>5}" for a in CANDIDATES))
        for i, ai in enumerate(CANDIDATES):
            print(f"  {ACTION_NAMES[ai]:>5} " + "  ".join(f"{mat[i,j]:>5d}" for j in range(3)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
