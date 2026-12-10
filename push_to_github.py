"""Upload the entire project folder hierarchy to a new or existing GitHub repository without requiring Git CLI."""

from __future__ import annotations

import argparse
import base64
import getpass
from pathlib import Path
from typing import List, Tuple

import requests

ROOT_DIR = Path(__file__).resolve().parent
SKIP_PARTS = {"__pycache__", ".git", ".venv", "venv", "tts_cache"}
SKIP_FILES = {"history.json"}


def collect_project_files(root: Path = ROOT_DIR) -> List[Tuple[Path, str]]:
    """Collect all project files with POSIX relative paths, skipping caches and local runtime state."""
    collected: List[Tuple[Path, str]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in SKIP_PARTS for part in rel.parts):
            continue
        if rel.name in SKIP_FILES or rel.suffix in {".pyc", ".pyo"}:
            continue
        collected.append((path, rel.as_posix()))
    return collected


def github_request(method: str, url: str, token: str, **kwargs) -> dict:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    resp = requests.request(method, url, headers=headers, timeout=30, **kwargs)
    if not resp.ok:
        raise RuntimeError(f"GitHub API error {resp.status_code} on {url}: {resp.text}")
    return resp.json() if resp.content else {}


def push_folder_to_github(repo_name: str, token: str, private: bool = False) -> str:
    files = collect_project_files()
    user = github_request("GET", "https://api.github.com/user", token)
    owner = user["login"]

    # Create repository (auto_init=True creates initial 'main' branch so Git Trees API works cleanly)
    repo_url = f"https://api.github.com/repos/{owner}/{repo_name}"
    check = requests.get(
        repo_url,
        headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
        timeout=15,
    )
    if check.status_code == 404:
        repo_data = github_request(
            "POST",
            "https://api.github.com/user/repos",
            token,
            json={
                "name": repo_name,
                "description": "AI-Based Plant Disease Image Classification System (PlantVillage + Kannada & Hindi Audio)",
                "private": private,
                "auto_init": True,
            },
        )
        default_branch = repo_data.get("default_branch", "main")
    elif check.ok:
        repo_data = check.json()
        default_branch = repo_data.get("default_branch", "main")
    else:
        raise RuntimeError(f"Failed checking repo {repo_url}: {check.status_code} {check.text}")

    ref_data = github_request(
        "GET",
        f"https://api.github.com/repos/{owner}/{repo_name}/git/ref/heads/{default_branch}",
        token,
    )
    base_commit_sha = ref_data["object"]["sha"]
    base_commit = github_request(
        "GET",
        f"https://api.github.com/repos/{owner}/{repo_name}/git/commits/{base_commit_sha}",
        token,
    )
    base_tree_sha = base_commit["tree"]["sha"]

    tree_entries = []
    for idx, (fpath, rel_posix) in enumerate(files, start=1):
        raw = fpath.read_bytes()
        b64 = base64.b64encode(raw).decode("ascii")
        blob = github_request(
            "POST",
            f"https://api.github.com/repos/{owner}/{repo_name}/git/blobs",
            token,
            json={"content": b64, "encoding": "base64"},
        )
        tree_entries.append(
            {
                "path": rel_posix,
                "mode": "100644",
                "type": "blob",
                "sha": blob["sha"],
            }
        )
        print(f"[{idx}/{len(files)}] Staged {rel_posix} ({len(raw)} bytes)")

    new_tree = github_request(
        "POST",
        f"https://api.github.com/repos/{owner}/{repo_name}/git/trees",
        token,
        json={"base_tree": base_tree_sha, "tree": tree_entries},
    )
    new_commit = github_request(
        "POST",
        f"https://api.github.com/repos/{owner}/{repo_name}/git/commits",
        token,
        json={
            "message": "Upload AgroVision AI PlantVillage classifier with Kannada & Hindi voice support",
            "tree": new_tree["sha"],
            "parents": [base_commit_sha],
        },
    )
    github_request(
        "PATCH",
        f"https://api.github.com/repos/{owner}/{repo_name}/git/refs/heads/{default_branch}",
        token,
        json={"sha": new_commit["sha"]},
    )
    return f"https://github.com/{owner}/{repo_name}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload entire project folder to GitHub via API (no Git CLI needed).")
    parser.add_argument("--repo", default="agrovision-plant-disease", help="Target GitHub repository name.")
    parser.add_argument("--private", action="store_true", help="Create as a private repository.")
    parser.add_argument("--dry-run", action="store_true", help="List files that would be uploaded without contacting GitHub.")
    args = parser.parse_args()

    files = collect_project_files()
    if args.dry_run:
        for _, rel in files:
            print(rel)
        print(f"Total files ready for GitHub: {len(files)}")
        return

    token = getpass.getpass("Paste your GitHub Personal Access Token (with repo/Contents write permission): ").strip()
    if not token:
        raise SystemExit("No token entered. Cancelled.")
    html_url = push_folder_to_github(repo_name=args.repo, token=token, private=args.private)
    print(f"\nSuccessfully uploaded all {len(files)} files to: {html_url}")


if __name__ == "__main__":
    main()
