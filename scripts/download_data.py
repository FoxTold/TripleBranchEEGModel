"""Download the project data from the Hugging Face Hub.

Fetches the dataset repo foxtold/tbconformer-eeg-data into the repository
root, so files land where the pipeline expects them (BCICompetitionIVGDF/,
data/pre/, ...). Both locations are git-ignored.

The repo is private: log in first with `hf auth login` (a Read token is
enough), or set the HF_TOKEN environment variable.

    python scripts/download_data.py                              # everything
    python scripts/download_data.py --include "BCICompetitionIVGDF/*"
    python scripts/download_data.py --include "data/pre/*" --dest /some/dir

Requires: pip install -U huggingface_hub
"""

import argparse
import sys
from pathlib import Path

REPO_ID = "foxtold/tbconformer-eeg-data"
REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo_id", default=REPO_ID,
                        help=f"dataset repo on the Hub (default: {REPO_ID})")
    parser.add_argument("--dest", type=Path, default=REPO_ROOT,
                        help="where to put the files (default: repository root)")
    parser.add_argument("--include", nargs="+", default=None,
                        help="only download files matching these glob patterns")
    parser.add_argument("--revision", default=None,
                        help="branch, tag or commit to download (default: main)")
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    except ImportError:
        print("huggingface_hub is not installed: pip install -U huggingface_hub",
              file=sys.stderr)
        return 1

    print(f"Downloading {args.repo_id} -> {args.dest}")
    if args.include:
        print(f"  only: {' '.join(args.include)}")

    try:
        path = snapshot_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            local_dir=args.dest,
            allow_patterns=args.include,
            revision=args.revision,
        )
    except (RepositoryNotFoundError, GatedRepoError):
        print(f"Cannot access {args.repo_id}. The repo is private: run "
              "`hf auth login` or set HF_TOKEN, and check that your account "
              "has access.", file=sys.stderr)
        return 1

    print(f"Done: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
