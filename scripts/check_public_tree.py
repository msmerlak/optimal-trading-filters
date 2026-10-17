"""Reject tracked private/preliminary material in the current Git index.

This checks the next commit's tree only. It cannot remove past commits, GitHub
caches, forks, or previously downloaded copies.
"""
from pathlib import Path, PurePosixPath
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = {".private", "preliminary", "notes", "outputs", ".pi-subagents", ".feynman"}


def private_path(name):
    parts = [part.casefold() for part in PurePosixPath(name).parts]
    return any(part in PRIVATE or part.startswith(("preliminary-", "preliminary_"))
               for part in parts) or parts[-1] in {"agents.md", "claude.md"}


def main():
    # Oracles: real reproduction assets are public; private archives stay local.
    assert not private_path("reproduce/data/value-heatmap-data.json")
    assert not private_path("arxiv/optimal-trading-filters.tex")
    for name in ("preliminary/a.tex", ".private/preliminary/a.tex",
                 "nested/preliminary-backup/a.tex", "notes/log.txt", "AGENTS.md"):
        assert private_path(name), name
    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    bad = [name for name in files if name and private_path(name)]
    if bad:
        raise SystemExit("Private material is tracked:\n" + "\n".join(bad))
    print("PASS: current Git index excludes private/preliminary material (history not checked)")


if __name__ == "__main__":
    main()
