"""Regenerate the synthetic dataset in data/ (seeded, deterministic)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ctmatch.synth import save_dataset  # noqa: E402

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    print(save_dataset(Path(__file__).resolve().parent.parent / "data", n=n, seed=seed))
