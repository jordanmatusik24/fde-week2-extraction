"""Compare hand-labeled ground truth against model outputs.

Reads labels.json (your truth) and the most recent runs from extraction_runs.db.
Computes accuracy per approach × provider × field. Highlights disagreements.
"""

import json
import sqlite3
from collections import defaultdict
from pathlib import Path

import typer

LABELS_PATH = Path(__file__).parent / "labels.json"
DB_PATH = Path(__file__).parent / "extraction_runs.db"

app = typer.Typer()


def load_labels() -> dict:
    if not LABELS_PATH.exists():
        raise SystemExit("No labels.json found. Run label_issues.py first.")
    return json.loads(LABELS_PATH.read_text(encoding="utf-8"))


def load_runs(labeled_issue_numbers: set[int]) -> list[dict]:
    """Load the most recent run per (issue, approach, provider) for labeled issues."""
    conn = sqlite3.connect(DB_PATH)
    placeholders = ",".join("?" * len(labeled_issue_numbers))
    rows = conn.execute(f"""
        SELECT issue_number, approach, provider, extracted_json, schema_conformant
        FROM runs
        WHERE issue_number IN ({placeholders})
        AND id IN (
            SELECT MAX(id) FROM runs
            WHERE issue_number IN ({placeholders})
            GROUP BY issue_number, approach, provider
        )
        ORDER BY issue_number, approach, provider
    """, (*labeled_issue_numbers, *labeled_issue_numbers)).fetchall()
    conn.close()
    return [
        {
            "issue_number": r[0],
            "approach": r[1],
            "provider": r[2],
            "extracted": json.loads(r[3]) if r[3] else None,
            "conformant": bool(r[4]),
        }
        for r in rows
    ]


@app.command()
def score():
    """Compute accuracy per approach × provider against hand labels."""
    labels = load_labels()
    labeled_nums = set(int(k) for k in labels.keys())
    runs = load_runs(labeled_nums)

    # Buckets: {(approach, provider, field): {"correct": n, "total": n}}
    scores: dict[tuple[str, str, str], dict[str, int]] = defaultdict(
        lambda: {"correct": 0, "total": 0}
    )

    for run in runs:
        if not run["conformant"] or not run["extracted"]:
            # Non-conformant runs count as wrong on all fields they're missing
            for field in ("issue_type", "severity", "is_actionable"):
                key = (run["approach"], run["provider"], field)
                scores[key]["total"] += 1
            continue

        truth = labels[str(run["issue_number"])]
        for field in ("issue_type", "severity", "is_actionable"):
            key = (run["approach"], run["provider"], field)
            scores[key]["total"] += 1
            if run["extracted"].get(field) == truth[field]:
                scores[key]["correct"] += 1

    # Print results
    typer.echo(f"\nGround truth labels: {len(labels)} issues")
    typer.echo(f"Model runs evaluated: {len(runs)}")
    typer.echo("=" * 70)

    # Group by field for readability
    fields = ["issue_type", "severity", "is_actionable"]
    approaches = sorted(set(k[0] for k in scores.keys()))
    providers = sorted(set(k[1] for k in scores.keys()))

    for field in fields:
        typer.echo(f"\n{field.upper()}")
        typer.echo(f"  {'approach':<14}{'provider':<12}{'correct':<10}{'total':<8}{'accuracy':<10}")
        typer.echo(f"  {'-' * 54}")
        for approach in approaches:
            for provider in providers:
                key = (approach, provider, field)
                if key not in scores:
                    continue
                s = scores[key]
                acc = s["correct"] / s["total"] if s["total"] > 0 else 0
                typer.echo(
                    f"  {approach:<14}{provider:<12}"
                    f"{s['correct']:<10}{s['total']:<8}{acc:>6.1%}"
                )


@app.command()
def disagreements(field: str = typer.Option("severity", help="Field to inspect")):
    """Show per-issue disagreements between your labels and each approach/provider."""
    labels = load_labels()
    labeled_nums = set(int(k) for k in labels.keys())
    runs = load_runs(labeled_nums)

    # Group runs by issue
    by_issue: dict[int, list[dict]] = defaultdict(list)
    for run in runs:
        by_issue[run["issue_number"]].append(run)

    typer.echo(f"\nDisagreements on '{field}' (your label vs. each model run)")
    typer.echo("=" * 70)

    for issue_num in sorted(by_issue.keys()):
        truth = labels[str(issue_num)][field]
        rows = by_issue[issue_num]
        # Only show issues where at least one model disagrees
        disagreements = [
            r for r in rows
            if r["conformant"] and r["extracted"] and r["extracted"].get(field) != truth
        ]
        if not disagreements:
            continue
        typer.echo(f"\nIssue #{issue_num} — your label: {truth!r}")
        for r in rows:
            if not r["conformant"] or not r["extracted"]:
                marker = "FAIL"
                value = "(non-conformant)"
            else:
                value = r["extracted"].get(field)
                marker = "OK  " if value == truth else "DIFF"
            typer.echo(f"  {marker}  {r['approach']:<12}{r['provider']:<10}{value!r}")


if __name__ == "__main__":
    app()