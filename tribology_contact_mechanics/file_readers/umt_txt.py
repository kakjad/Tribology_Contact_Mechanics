r"""
Read a Bruker Data Viewer text export of a UMT TriboLab test (.txt) into the
TRIBOLOGY TEST table (see tribology_contact_mechanics/file_readers/__init__.py). The export is a SUMMARY
(e.g. one row per 2 s) made by Bruker's software, including Bruker's own
friction force (Ff) and coefficient of friction (COF). Use it to CHECK the
toolkit's own friction calculation from the raw .tst file, not instead of it.

HOW TO USE

    from tribology_contact_mechanics.file_readers.umt_txt import read_umt_txt

    summary = read_umt_txt(r"C:\path\to\your\WR_RT_TR1.txt")
    print(summary.attrs["set_normal_force_N"], summary.attrs["row_spacing_s"], summary.attrs["steps_in_export"])
    print(summary[["time_s", "normal_force_N", "Ff", "COF"]].head())

WHAT IT READS
  A text header written by Bruker Data Viewer (software versions, the source .tst,
  the script, "Set Force", "Velocity", "Duration", "Data Count", start time), then
  a line of column names (e.g. T Fx Fz LVDT Z Ff COF), a line of units, and the
  numbers, separated by spaces.

CONVERSIONS DONE HERE
  T -> time_s;  Fx -> tangential_force_N;  Fz -> normal_force_N = -Fz (stored negative);
  LVDT -> stroke_position_um (mm x 1000);  Z -> vertical_position_um (mm x 1000; it is the .tst
  Z1 channel, so it also INCREASES when the ball moves down);
  Ff and COF (Bruker's values) and any other column are kept unchanged as vendor extras
  (note: a channel the .tst calls Z3 may be called X in the export).

NOTES
  - Each row is Bruker's summary of many raw samples: Fx and LVDT here are close to
    their AVERAGE over the row's time span (near zero for a reciprocating test), not
    the friction force or the stroke. Friction, fretting loops and dissipated energy
    must be computed from the raw .tst file (tribology_contact_mechanics/file_readers/tst.py).
  - Bruker's definition of Ff (and so COF) for reciprocating tests is not written in
    the file; the friction package compares it with literature definitions.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

# vendor column -> (core column, factor)
CORE_COLUMNS = {
    "T": ("time_s", 1.0),
    "Fx": ("tangential_force_N", 1.0),
    "Fz": ("normal_force_N", -1.0),
    "LVDT": ("stroke_position_um", 1000.0),
    "Z": ("vertical_position_um", 1000.0),
}


def read_umt_txt(path):
    """Read a Bruker Data Viewer .txt export into the TRIBOLOGY TEST table (with Bruker's Ff and COF as extras).

    An export of several steps holds one table per step; the longest one (the test itself) is returned
    and attrs["steps_in_export"] gives the number of rows of each.
    """
    path = Path(path)
    lines = path.read_text(encoding="latin-1").splitlines()
    if not lines or "Bruker Data Viewer" not in lines[0]:
        raise ValueError(f"{path.name} does not look like a Bruker Data Viewer export")

    blocks = _find_tables(lines)
    if not blocks:
        raise ValueError(f"Could not find a table (a row of column names starting with 'T') in {path.name}")
    names_row, first_row, end_row = max(blocks, key=lambda block: block[2] - block[1])
    previous_end = max([b[2] for b in blocks if b[2] <= names_row], default=0)
    header = _read_header_values(lines[:20] + lines[previous_end:names_row])   # file header + this step's header

    names = lines[names_row].split()
    units = lines[names_row + 1].split()
    numbers = [row.split() for row in lines[first_row:end_row]]
    values = np.array([row for row in numbers if len(row) == len(names)], dtype=float)

    table = {}
    for index, name in enumerate(names):
        if name in CORE_COLUMNS:
            column, factor = CORE_COLUMNS[name]
            table[column] = values[:, index] * factor
        else:
            table[name] = values[:, index]
    for vendor_name, (column, _) in CORE_COLUMNS.items():
        table.setdefault(column, np.full(len(values), np.nan))
    summary = pd.DataFrame(table)

    spacing = float(np.median(np.diff(summary["time_s"]))) if len(summary) > 1 else np.nan
    summary.attrs.update({
        "format": "Bruker Data Viewer .txt export (UMT TriboLab)",
        "source_file": str(path),
        "source_tst_file": header.get("tst_file", ""),
        "script_file": header.get("Script file", ""),
        "start_time": header.get("Started at", ""),
        "set_normal_force_N": -float(header.get("Set Force", "nan")),
        "set_velocity": float(header.get("Velocity", "nan")),   # Hz for reciprocating, rpm for rotary tests
        "duration_s": float(header.get("Duration", "nan")),
        "raw_sample_count": int(float(header.get("Data Count", "0"))),
        "row_spacing_s": spacing,
        "steps_in_export": [b[2] - b[1] for b in blocks],
        "vendor_units": dict(zip(names, units + [""] * (len(names) - len(units)))),
    })
    return summary


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _read_header_values(lines):
    """Pick 'Key = value' and 'Key value' header entries that the toolkit records."""
    values = {}
    for line in lines:
        text = line.strip()
        match = re.match(r"(Set Force|Velocity|Duration|Data Count|Radius)\s*=\s*(\S+)", text)
        if match:
            values[match.group(1)] = match.group(2)
        elif text.startswith("Started at:"):
            values["Started at"] = text.split(":", 1)[1].strip()
        elif text.startswith("Script file"):
            values["Script file"] = text[len("Script file"):].strip()
        elif text.lower().endswith(".tst"):
            values["tst_file"] = text
    return values


def _find_tables(lines):
    """Every table in the export: (row of column names, first number row, row after the last number row)."""
    blocks = []
    number = 0
    while number < len(lines):
        words = lines[number].split()
        if words and words[0] == "T" and len(words) > 1:
            first = number + 2                     # skip the units row ...
            while first < len(lines) and not lines[first].strip():
                first += 1                         # ... and the blank line(s) after it
            end = first
            while end < len(lines) and _is_number_row(lines[end]):
                end += 1
            blocks.append((number, first, end))
            number = end
        else:
            number += 1
    return blocks


def _is_number_row(line):
    words = line.split()
    if not words:
        return False
    try:
        [float(word) for word in words]
        return True
    except ValueError:
        return False
