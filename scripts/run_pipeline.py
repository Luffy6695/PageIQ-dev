#!/usr/bin/env python
"""Convenience wrapper around `pageiq run`.

Equivalent to the installed console script:  pageiq run --input <dir>
Kept so the pipeline can be launched without installing the package.

    python scripts/run_pipeline.py --input test.docs --output output
"""
import sys

from backend.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["run", *sys.argv[1:]]))
