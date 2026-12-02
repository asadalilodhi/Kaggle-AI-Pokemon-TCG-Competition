"""Automated packaging script for Kaggle PTCG AI Battle submissions.

Bundles mandatory files:
1. main.py (entrypoint)
2. deck.csv (60-card configuration)

Validates constraints:
- Both files must be at top-level of archive (no enclosing folders).
- Total archive size must be <= 197.7 MiB.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import tarfile

ROOT_DIR = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT_DIR / "submission" / "dist"
DECK_PATH = ROOT_DIR / "data" / "deck.csv"
TEMPLATE_PATH = ROOT_DIR / "submission" / "main_template.py"
MAX_SIZE_MIB = 197.7


RL_DIR = ROOT_DIR / "src" / "agents" / "rl_agent"
RL_FILES = ["features.py", "policy.py", "best_model.npz"]


def package_submission(archive_name: str = "submission.tar.gz", agent: str = "heuristic") -> Path:
    """Build and validate submission.tar.gz for Kaggle."""
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    out_archive = DIST_DIR / archive_name

    staging_dir = DIST_DIR / "_staging"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    # Copy mandatory files into staging root
    main_dst = staging_dir / "main.py"
    deck_dst = staging_dir / "deck.csv"

    extra = []
    if agent == "rl":
        shutil.copy2(ROOT_DIR / "submission" / "main_rl.py", main_dst)
        (staging_dir / "rl").mkdir()
        (staging_dir / "rl" / "__init__.py").write_text("")
        for name in RL_FILES:
            shutil.copy2(RL_DIR / name, staging_dir / "rl" / name)
        extra.append(staging_dir / "rl")
    else:
        shutil.copy2(TEMPLATE_PATH, main_dst)
    shutil.copy2(DECK_PATH, deck_dst)

    # Create tar.gz with top-level files
    with tarfile.open(out_archive, "w:gz") as tar:
        tar.add(main_dst, arcname="main.py")
        tar.add(deck_dst, arcname="deck.csv")
        for path in extra:
            tar.add(path, arcname=path.name)

    shutil.rmtree(staging_dir)

    # Size check
    size_bytes = out_archive.stat().st_size
    size_mib = size_bytes / (1024 * 1024)

    print(f"Archive successfully created: {out_archive}")
    print(f"Archive size: {size_mib:.3f} MiB (Limit: {MAX_SIZE_MIB} MiB)")

    if size_mib > MAX_SIZE_MIB:
        raise ValueError(f"Archive exceeds Kaggle limit of {MAX_SIZE_MIB} MiB!")

    print("Submission archive is verified and ready for upload to Kaggle!")
    return out_archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=["heuristic", "rl"], default="heuristic")
    args = parser.parse_args()
    package_submission(f"submission_{args.agent}.tar.gz", args.agent)

