"""Recreate the manuscript estimates and the individual figure panels."""

import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    env = dict(os.environ, MPLBACKEND="Agg")
    scripts = [
        "model",
        "human_analysis",
        "behavior",
        "simulation",
        "sensitivity",
        "plot_figures",
    ]
    for name in scripts:
        print(f"Running {name}.py", flush=True)
        subprocess.run(
            [sys.executable, "-B", str(root / "code" / f"{name}.py")], cwd=root, env=env, check=True
        )
    print("Saved tables to results/tables and panels to results/figures.")


if __name__ == "__main__":
    main()
