#!/usr/bin/env python3
"""
Add the column "padding test" to the records of SpMV benchmark logs written
before the column existed (see the option --padding-free-flag of the
benchmark).

All records of TNL formats in such logs were measured with the test of the
padding elements, so they get "yes". Logs of the reference libraries
(tnl-benchmark-spmv-reference) should get "N/A".

The column is inserted right after "launch cfg." as text, so the rest of each
line is kept byte for byte. Records which already have the column and lines
which are not records are left as they are. The files are rewritten in place
through a temporary file, the original is kept with the suffix given by
--backup unless it is empty.

  add-padding-test-column.py [--value yes|N/A] [--backup .orig] LOG [LOG ...]
"""

import argparse
import os
import re
import sys

LAUNCH_CFG = re.compile(r'"launch cfg\.": "(?:[^"\\]|\\.)*"')


def add_column(line, value):
    """Line with the column added, and whether it was added."""
    if '"padding test"' in line or not line.lstrip().startswith("{"):
        return line, False
    match = LAUNCH_CFG.search(line)
    if match is None:
        return line, False
    end = match.end()
    return line[:end] + f', "padding test": "{value}"' + line[end:], True


def process(path, value, backup):
    added = kept = 0
    tmp = path + ".padding-test.tmp"
    with open(path, encoding="utf-8", newline="") as src, open(tmp, "w", encoding="utf-8", newline="") as dst:
        for line in src:
            new, changed = add_column(line, value)
            added += changed
            kept += not changed
            dst.write(new)
    if backup:
        os.replace(path, path + backup)
    os.replace(tmp, path)
    return added, kept


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--value", default="yes", choices=["yes", "N/A"], help="value of the column")
    parser.add_argument("--backup", default="", help="suffix of the kept original files (default: none)")
    parser.add_argument("logs", nargs="+")
    args = parser.parse_args()
    for path in args.logs:
        added, kept = process(path, args.value, args.backup)
        print(f"{path}: added to {added} records, {kept} lines unchanged")


if __name__ == "__main__":
    sys.exit(main())
