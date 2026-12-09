"""Draw one manuscript panel or all panels from the reproduced estimates."""

import argparse
from importlib import import_module
from pathlib import Path


def main():
    directory = Path(__file__).resolve().parent / "figures"
    panels = sorted(file.stem[3:] for file in directory.glob("fig[1-5][a-g].py"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", nargs="?", default="all", choices=["all", *panels])
    selected = parser.parse_args().panel
    for panel in panels if selected == "all" else [selected]:
        import_module(f"figures.fig{panel}").main()


if __name__ == "__main__":
    main()
