"""Small lazy command dispatcher for the PBISC release tools."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import sys

from pbisc import __version__


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="pbisc", description="PBISC Diffusion research tools")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("command", nargs="?", choices=("sample", "export-model", "train", "data"))
    if not args or args[0] in {"--help", "-h", "--version"}:
        parser.parse_args(args)
        if not args:
            parser.print_help()
        return 0
    command = args.pop(0)
    if command == "sample":
        from pbisc.inference import sample_main
        return sample_main(args) or 0
    if command == "export-model":
        from pbisc.inference import export_main
        return export_main(args) or 0
    if command == "train":
        from pbisc.training import main as train_main
        return train_main(args) or 0
    if command == "data":
        from pbisc.data_release import main as data_main
        return data_main(args) or 0
    parser.error(f"unknown command: {command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
