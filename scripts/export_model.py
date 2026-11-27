#!/usr/bin/env python3
"""Compatibility script for ``pbisc export-model`` after installing the package."""
from pbisc.inference import export_main

if __name__ == "__main__":
    raise SystemExit(export_main())
