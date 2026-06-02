"""Hand-label a sample of issues for ground-truth comparison.

Reads issues from issues/, shows title + body, prompts for three labels,
saves to labels.json. Skips issues already labeled (resumable).
"""

import json
import random
from pathlib import Path

ISSUES_DIR = Path(__file__).parent / "issues"
LABELS_PATH = Path(__file__).parent / "labels.json"
N_TO_LABEL = 15
SEED = 42  # fixed seed so the same 15 issues get picked across re-runs

VALID_ISSUE_TYPES = ["bug", "feature_request", "question", "documentation", "other"]
VALID_SEVERITIES = ["critical", "high", "medium", "low", "unknown"]


def load_existing_labels() -> dict:
    if LABELS_PATH.exists():
        return json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    return {}


def save_labels(labels: dict) -> None:
    LABELS_PATH.write_text(json.dumps(labels, indent=2), encoding="utf-8")


def prompt_choice(field: str, options: list[str]) -> str:
    """Prompt user for one of the listed options. Loops until valid."""
    options_str = " / ".join(f"[{i+1}] {o}" for i, o in enumerate(options))
    while True:
        raw = input(f"  {field}: {options_str}\n  > ").strip().lower()
        # Allow number or full name
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1]
        if raw in options:
            return raw
        print(f"  Invalid. Choose one of: {options}")


def prompt_bool(field: str) -> bool:
    while True:
        raw = input(f"  {field}: [y]es / [n]o\n  > ").strip().lower()
        if raw in ("y", "yes", "true", "1"):
            return True
        if raw in ("n", "no", "false", "0"):
            return False
        print("  Invalid. Type y or n.")


def main() -> None:
    issue_paths = sorted(
        ISSUES_DIR.glob("issue_*.json"),
        key=lambda p: int(p.stem.split("_")[1]),
    )

    # Pick a fixed random sample
    rng = random.Random(SEED)
    sample = rng.sample(issue_paths, min(N_TO_LABEL, len(issue_paths)))

    labels = load_existing_labels()

    print(f"Labeling {len(sample)} issues. Already labeled: {len(labels)}.")
    print(f"Labels are saved after each issue, so you can stop anytime with Ctrl+C.")
    print("=" * 70)

    for i, path in enumerate(sample, 1):
        issue = json.loads(path.read_text(encoding="utf-8"))
        issue_num = str(issue["number"])

        if issue_num in labels:
            print(f"\n[{i}/{len(sample)}] Issue #{issue_num} already labeled, skipping.")
            continue

        print(f"\n[{i}/{len(sample)}] Issue #{issue['number']}")
        print(f"Title: {issue['title']}")
        print(f"\nBody:")
        body = issue.get("body") or "(empty)"
        # Truncate very long bodies for readability
        if len(body) > 2000:
            print(body[:2000])
            print(f"\n... [truncated, {len(body) - 2000} more characters]")
        else:
            print(body)
        print("\n" + "-" * 70)

        labels[issue_num] = {
            "issue_type": prompt_choice("issue_type", VALID_ISSUE_TYPES),
            "severity": prompt_choice("severity", VALID_SEVERITIES),
            "is_actionable": prompt_bool("is_actionable"),
        }

        save_labels(labels)
        print(f"  Saved.")

    print(f"\nDone. {len(labels)} issues labeled. Saved to {LABELS_PATH}")


if __name__ == "__main__":
    main()