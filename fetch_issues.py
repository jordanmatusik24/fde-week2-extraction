"""Fetch recent issues from microsoft/vscode for extraction practice."""

import json
import time
from pathlib import Path
import requests

REPO = "microsoft/vscode"
ISSUES_DIR = Path(__file__).parent / "issues"
ISSUES_DIR.mkdir(exist_ok=True)

# Public GitHub API doesn't require auth, but we set a User-Agent
HEADERS = {
    "User-Agent": "jordanmatusik24-fde-study",
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
}


def fetch_recent_issues(n: int = 50) -> list[dict]:
    """Fetch the N most recent non-PR issues from the repo."""
    issues: list[dict] = []
    page = 1
    while len(issues) < n:
        url = f"https://api.github.com/repos/{REPO}/issues"
        params = {
            "state": "all",
            "per_page": 100,
            "page": page,
            "sort": "created",
            "direction": "desc",
        }
        response = requests.get(url, headers=HEADERS, params=params, timeout=30)
        response.raise_for_status()
        batch = response.json()
        if not batch:
            break
        # GitHub returns PRs in the issues endpoint; filter them out
        real_issues = [item for item in batch if "pull_request" not in item]
        issues.extend(real_issues)
        page += 1
        time.sleep(0.5)  # be polite to the API
    return issues[:n]


def save_issues(issues: list[dict]) -> list[Path]:
    """Save each issue as a .json file. Return list of paths."""
    paths: list[Path] = []
    for issue in issues:
        number = issue["number"]
        path = ISSUES_DIR / f"issue_{number}.json"
        # We only need a subset of fields for extraction
        slim = {
            "number": issue["number"],
            "title": issue["title"],
            "body": issue.get("body") or "",
            "labels": [l["name"] for l in issue.get("labels", [])],
            "state": issue["state"],
            "created_at": issue["created_at"],
        }
        path.write_text(json.dumps(slim, indent=2), encoding="utf-8")
        paths.append(path)
    return paths


if __name__ == "__main__":
    print(f"Fetching 50 recent issues from {REPO}...")
    issues = fetch_recent_issues(50)
    print(f"Got {len(issues)} issues")
    paths = save_issues(issues)
    print(f"Saved to {ISSUES_DIR}")
    # Show a sample
    if paths:
        sample = json.loads(paths[0].read_text(encoding="utf-8"))
        print(f"\nSample issue #{sample['number']}: {sample['title']}")
        print(f"Body preview: {sample['body'][:200]}...")