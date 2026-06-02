# fde-week2-extraction

A comparison of three structured-output approaches for extracting typed data from unstructured GitHub issues, measured against hand-labeled ground truth.

Built as week 2 of a 16-week forward-deployed engineering study plan. The goal: understand the difference between *getting valid JSON back* and *getting correct data back*, and why those are two different engineering problems.

## What it does

Fetches recent issues from `microsoft/vscode`, runs each through three extraction strategies, and logs everything to SQLite for analysis.

The three approaches:

1. **Naive** — Request JSON via prompt instructions. Parse with `json.loads`. Hope for the best.
2. **JSON mode / tool-call-as-output** — Use provider-native structured output. Anthropic's `tool_choice` enforces a schema at the protocol level. OpenAI's `response_format={"type": "json_object"}` guarantees valid JSON but does *not* enforce schema.
3. **Pydantic + Instructor** — Define the schema as a Pydantic model. Instructor handles tool/schema setup, validation, and automatic retries on validation failure. Returns typed Python objects.

Each approach runs against both Anthropic (Claude Sonnet 4.5) and OpenAI (gpt-4o-mini).

## Why it exists

Most "structured extraction" tutorials stop at "the model returned JSON, success." Production work requires distinguishing two axes:

- **Conformance** — Did the output parse? Match the schema?
- **Quality** — Are the values in the output actually correct?

Schema enforcement (approaches 2 and 3) controls the conformance axis. The model controls the quality axis. They're independent problems and require different tools.

## Findings

After running 50 issues through all three approaches and hand-labeling 15 for ground truth:

- **Schema conformance does not improve answer quality.** Across Anthropic's three approaches, accuracy was identical on every field. Schema enforcement guarantees you get a parseable answer back; it doesn't make the answer correct.
- **OpenAI's `json_object` mode produced 0% schema conformance** on a 50-issue sample. The mode guarantees valid JSON syntax but allows the model to invent field names. Use `json_schema` mode or Instructor for actual schema enforcement.
- **Models have systematic calibration biases on subjective fields.** On severity classification, gpt-4o-mini systematically rated higher than the human label; Claude Sonnet clustered toward "medium." Neither is wrong — they have different priors. Model selection for production should account for which bias is more costly to the business.
- **Inter-model agreement on classification was ~80%, on severity ~50%.** Most disagreements were not random noise but consistent directional bias.

Detailed numbers in the notes repo.

## The schema

```python
class IssueExtraction(BaseModel):
    title_summary: str
    issue_type: Literal["bug", "feature_request", "question", "documentation", "other"]
    severity: Literal["critical", "high", "medium", "low", "unknown"]
    affected_component: Optional[str] = None
    reproduction_steps: Optional[list[str]] = None
    environment: Optional[Environment] = None
    is_actionable: bool
```

## Setup

```bash
git clone https://github.com/jordanmatusik24/fde-week2-extraction
cd fde-week2-extraction
uv sync
```

Create `.env`:

```
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
```

## Usage

```bash
# Fetch 50 recent issues
uv run python fetch_issues.py

# Run a smoke test on one issue per extractor
uv run python extractor_naive.py
uv run python extractor_jsonmode.py
uv run python extractor_instructor.py

# Batch run all approaches against the issues, log to SQLite
uv run python runner.py run --limit 50

# Print summary stats
uv run python runner.py stats

# Hand-label 15 issues for ground truth (resumable)
uv run python label_issues.py

# Score model outputs against your labels
uv run python score_labels.py score
uv run python score_labels.py disagreements --field severity
```

## Architecture

```
fetch_issues.py       → fetches GitHub issues to issues/*.json
extractor_naive.py    → approach 1
extractor_jsonmode.py → approach 2
extractor_instructor.py → approach 3 (Pydantic + Instructor)
runner.py             → batches all approaches × providers, logs to SQLite
label_issues.py       → hand-labeling tool, writes labels.json
score_labels.py       → computes accuracy and disagreements
```

All extractors honor the same defenses against prompt injection: delimiter-wrapped issue content (`<issue_body>...</issue_body>`), explicit system prompt warnings, and constrained output schemas. The injection-defense vs. injection-propagation distinction is documented in the findings.

## Stack

- Python 3.12, managed by [uv](https://docs.astral.sh/uv/)
- [typer](https://typer.tiangolo.com/) for the CLI
- [pydantic](https://docs.pydantic.dev/) for schema definition
- [instructor](https://python.useinstructor.com/) for schema-enforced LLM calls
- Anthropic and OpenAI official SDKs
- SQLite (stdlib) for run logging