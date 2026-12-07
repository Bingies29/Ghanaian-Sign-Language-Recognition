"""Prepare a release: SHA-256 of every tracked file, and a refusal if private or third-party data slipped in.

Run: python 04_src/10_make_release.py
Output: release/SHA256SUMS and a check on screen. Tag the release in Git afterwards (Appendix A, A6).
"""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, say  # noqa: E402

NEVER = ["02_data/raw", "02_data/live", "02_data/human", "02_data/expert", "02_data/external", "00_admin"]
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv"} | set(NEVER)
DATA_EXT = {".npz", ".npy", ".pose", ".mp4", ".zip", ".pth", ".pt"}


def files():
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT).as_posix()
        if p.is_dir() or any(rel == d or rel.startswith(d + "/") for d in SKIP_DIRS) or any(part in SKIP_DIRS for part in p.parts):
            continue
        if rel.startswith("release/SHA256SUMS"):
            continue
        yield p, rel


def main():
    problems, lines = [], []
    for p, rel in files():
        if p.suffix in DATA_EXT:
            problems.append(rel)
        lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel}")
    if problems:
        say("REFUSED: data or model files found. Remove them or check their licence first:")
        for r in problems:
            say("  " + r)
        sys.exit(1)
    out = ROOT / "release" / "SHA256SUMS"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    say(f"Wrote {out.relative_to(ROOT)} for {len(lines)} files. Now complete release/RELEASE_CHECKLIST.md.")


if __name__ == "__main__":
    main()
