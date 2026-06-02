"""Run all three extractors against a sample of issues. Log everything to SQLite."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import typer

import extractor_naive
import extractor_jsonmode
import extractor_instructor

DB_PATH = Path(__file__).parent / "extraction_runs.db"
ISSUES_DIR = Path(__file__).parent / "issues"

# Pricing per 1M tokens, USD
PRICING = {
    "claude-sonnet-4-5": {"input": 3.00, "output": 15.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
}

# Required fields per the canonical schema; used for conformance checking
REQUIRED_FIELDS = {"title_summary", "issue_type", "severity", "is_actionable"}
VALID_ISSUE_TYPES = {"bug", "feature_request", "question", "documentation", "other"}
VALID_SEVERITIES = {"critical", "high", "medium", "low", "unknown"}


def init_db() -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            ts              TEXT NOT NULL,
            issue_number    INTEGER NOT NULL,
            approach        TEXT NOT NULL,
            provider        TEXT NOT NULL,
            model           TEXT NOT NULL,
            parse_success   INTEGER NOT NULL,
            schema_conformant INTEGER NOT NULL,
            input_tokens    INTEGER,
            output_tokens   INTEGER,
            cost_usd        REAL,
            latency_ms      INTEGER,
            raw_response    TEXT,
            extracted_json  TEXT,
            issue_type      TEXT,
            severity        TEXT,
            error           TEXT
        )
    """)
    conn.commit()
    conn.close()


def check_conformance(data: dict | None) -> tuple[bool, str | None]:
    """Check whether the parsed data conforms to the expected schema.
    Returns (conformant: bool, error: str | None).
    """
    if data is None:
        return False, "no_parse"
    if not isinstance(data, dict):
        return False, f"not_dict: {type(data).__name__}"
    missing = REQUIRED_FIELDS - set(data.keys())
    if missing:
        return False, f"missing_fields: {sorted(missing)}"
    if data.get("issue_type") not in VALID_ISSUE_TYPES:
        return False, f"invalid_issue_type: {data.get('issue_type')!r}"
    if data.get("severity") not in VALID_SEVERITIES:
        return False, f"invalid_severity: {data.get('severity')!r}"
    if not isinstance(data.get("is_actionable"), bool):
        return False, f"is_actionable_not_bool: {type(data.get('is_actionable')).__name__}"
    return True, None


def compute_cost(model: str, in_tok: int, out_tok: int) -> float:
    price = PRICING.get(model, {"input": 0, "output": 0})
    return (in_tok * price["input"] + out_tok * price["output"]) / 1_000_000


def log_run(
    issue_number: int,
    approach: str,
    provider: str,
    model: str,
    parsed: dict | None,
    raw: str | None,
    in_tok: int,
    out_tok: int,
    latency_ms: int,
) -> None:
    parse_success = parsed is not None
    conformant, error = check_conformance(parsed)
    cost = compute_cost(model, in_tok, out_tok)

    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """INSERT INTO runs (
            ts, issue_number, approach, provider, model,
            parse_success, schema_conformant,
            input_tokens, output_tokens, cost_usd, latency_ms,
            raw_response, extracted_json, issue_type, severity, error
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            datetime.now(timezone.utc).isoformat(),
            issue_number,
            approach,
            provider,
            model,
            int(parse_success),
            int(conformant),
            in_tok,
            out_tok,
            cost,
            latency_ms,
            raw,
            json.dumps(parsed) if parsed else None,
            parsed.get("issue_type") if parsed else None,
            parsed.get("severity") if parsed else None,
            error,
        ),
    )
    conn.commit()
    conn.close()


def run_naive(issue: dict) -> None:
    """Approach 1: both providers."""
    raw, in_tok, out_tok, latency = extractor_naive.extract_anthropic(issue)
    parsed = extractor_naive.parse_or_none(raw)
    log_run(issue["number"], "naive", "anthropic", "claude-sonnet-4-5",
            parsed, raw, in_tok, out_tok, latency)

    raw, in_tok, out_tok, latency = extractor_naive.extract_openai(issue)
    parsed = extractor_naive.parse_or_none(raw)
    log_run(issue["number"], "naive", "openai", "gpt-4o-mini",
            parsed, raw, in_tok, out_tok, latency)


def run_jsonmode(issue: dict) -> None:
    """Approach 2: both providers."""
    parsed, in_tok, out_tok, latency = extractor_jsonmode.extract_anthropic(issue)
    log_run(issue["number"], "jsonmode", "anthropic", "claude-sonnet-4-5",
            parsed, json.dumps(parsed) if parsed else None, in_tok, out_tok, latency)

    parsed, in_tok, out_tok, latency = extractor_jsonmode.extract_openai(issue)
    log_run(issue["number"], "jsonmode", "openai", "gpt-4o-mini",
            parsed, json.dumps(parsed) if parsed else None, in_tok, out_tok, latency)


def run_instructor(issue: dict) -> None:
    """Approach 3: both providers. Pydantic objects converted to dicts for logging."""
    result, in_tok, out_tok, latency = extractor_instructor.extract_anthropic(issue)
    parsed = result.model_dump() if result else None
    log_run(issue["number"], "instructor", "anthropic", "claude-sonnet-4-5",
            parsed, json.dumps(parsed) if parsed else None, in_tok, out_tok, latency)

    result, in_tok, out_tok, latency = extractor_instructor.extract_openai(issue)
    parsed = result.model_dump() if result else None
    log_run(issue["number"], "instructor", "openai", "gpt-4o-mini",
            parsed, json.dumps(parsed) if parsed else None, in_tok, out_tok, latency)


APPROACHES: dict[str, Callable[[dict], None]] = {
    "naive": run_naive,
    "jsonmode": run_jsonmode,
    "instructor": run_instructor,
}


app = typer.Typer()


@app.command()
def run(
    limit: int = typer.Option(10, "--limit", "-n", help="Number of issues to process"),
    approaches: str = typer.Option("naive,jsonmode,instructor", "--approaches",
                                    help="Comma-separated approaches to run"),
):
    """Run extractors against a sample of issues."""
    init_db()

    issue_paths = sorted(
        ISSUES_DIR.glob("issue_*.json"),
        key=lambda p: int(p.stem.split("_")[1]),  # numeric sort
    )[:limit]

    approach_list = [a.strip() for a in approaches.split(",")]
    invalid = set(approach_list) - set(APPROACHES.keys())
    if invalid:
        typer.echo(f"Unknown approaches: {invalid}", err=True)
        raise typer.Exit(code=1)

    total_calls = len(issue_paths) * len(approach_list) * 2  # 2 providers per approach
    typer.echo(f"Running {len(approach_list)} approach(es) on {len(issue_paths)} issues = {total_calls} API calls")
    typer.echo(f"Approaches: {approach_list}")
    typer.echo(f"Logging to: {DB_PATH}")
    typer.echo("-" * 60)

    for i, path in enumerate(issue_paths, 1):
        issue = json.loads(path.read_text(encoding="utf-8"))
        typer.echo(f"[{i}/{len(issue_paths)}] Issue #{issue['number']}: {issue['title'][:60]}")
        for approach in approach_list:
            typer.echo(f"  Running {approach}...", nl=False)
            try:
                APPROACHES[approach](issue)
                typer.echo(" done")
            except Exception as e:
                typer.echo(f" ERROR: {e}")

    typer.echo("\nDone. Run 'uv run python runner.py stats' for summary.")


@app.command()
def stats():
    """Summarize the most recent runs."""
    if not DB_PATH.exists():
        typer.echo("No runs logged yet.")
        return

    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("""
        SELECT
            approach, provider,
            COUNT(*) as n_calls,
            SUM(parse_success) as n_parsed,
            SUM(schema_conformant) as n_conformant,
            ROUND(AVG(input_tokens), 0) as avg_in_tok,
            ROUND(AVG(output_tokens), 0) as avg_out_tok,
            ROUND(SUM(cost_usd), 4) as total_cost,
            ROUND(AVG(latency_ms), 0) as avg_latency_ms
        FROM runs
        GROUP BY approach, provider
        ORDER BY approach, provider
    """).fetchall()
    conn.close()

    headers = ["approach", "provider", "n", "parsed", "conform", "avg_in", "avg_out", "cost", "avg_ms"]
    typer.echo("  ".join(f"{h:<12}" for h in headers))
    typer.echo("-" * 110)
    for row in rows:
        typer.echo("  ".join(f"{str(v):<12}" for v in row))


if __name__ == "__main__":
    app()