"""Reproduce all analyses from the released data."""

from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    for name in ("model", "human_analysis", "behavior", "simulation", "sensitivity"):
        print(f"Running {name}.py", flush=True)
        subprocess.run([sys.executable, "-B", str(root / "code" / f"{name}.py")], cwd=root, check=True)
    print("Saved analysis tables in results/tables/")
