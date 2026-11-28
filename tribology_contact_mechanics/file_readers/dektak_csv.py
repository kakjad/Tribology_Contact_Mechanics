r"""
Read a surface profile exported from Bruker Vision64 (Dektak) as .csv into a
DataFrame with position_um and height_um.

HOW TO USE

    from tribology_contact_mechanics.file_readers.dektak_csv import read_dektak_csv

    profile = read_dektak_csv(r"C:\path\to\your\profile.csv")
    print(profile.head())                          # columns: position_um, height_um
    print(profile.attrs["height_name"])            # Vision64's name, e.g. "Raw" or "Height Data"

WHAT IT READS
  Vision64 writes a few optional sections (e.g. "Meta Data", "Analytical Results",
  "Data Leveling Position") and then the profile itself:

      Data
      Lateral(mm),Raw(µm),,
      0,2.56410398741559,,
      0.005,1.99727946377473,,

  The reader finds the header line that starts with "Lateral(", reads the units in
  brackets, converts both columns to µm (mm, µm, nm, Å, kÅ, m, in, mil are known)
  and reads the number pairs below it. Everything above the header is kept as text
  in profile.attrs["header_lines"].

NOTES
  - The height column is whatever Vision64 exported: "Raw(µm)" is as measured,
    "Height Data(µm)" is usually already LEVELLED by Vision64 (the cursor positions
    are in the "Data Leveling Position" section), "Total Profile(µm)" may be filtered.
    Its name is kept in profile.attrs["height_name"]; check it before comparing files.
  - Files re-saved by Excel ("Data," / CRLF line ends / "Height,Data(µm)" split by a
    comma) are read the same way.
  - The file usually starts with an invisible byte-order mark (BOM); it is removed.
"""

from pathlib import Path

import numpy as np
import pandas as pd

LENGTH_UNITS_IN_UM = {"m": 1e6, "mm": 1e3, "µm": 1.0, "μm": 1.0, "um": 1.0, "nm": 1e-3,
                      "Å": 1e-4, "kÅ": 0.1, "in": 25400.0, "mil": 25.4}


def read_dektak_csv(path):
    """Read a Vision64 profile export (.csv) -> DataFrame(position_um, height_um)."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8-sig").splitlines()     # utf-8-sig removes the BOM
    header_row = _find_header_row(lines, path)
    header = lines[header_row].split(",")
    position_unit = _unit_in_brackets(header[0])
    height_text = ",".join(field for field in header[1:] if field.strip())   # e.g. "Raw(µm)"
    height_unit = _unit_in_brackets(height_text)
    height_name = height_text[:height_text.rfind("(")].replace(",", " ").strip()

    positions, heights = [], []
    for line in lines[header_row + 1:]:
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 2 or not fields[0]:
            break                                                    # end of the data
        positions.append(float(fields[0]))
        heights.append(float(fields[1]) if fields[1] else np.nan)    # empty height = not measured

    profile = pd.DataFrame({
        "position_um": np.array(positions) * _micrometres_per(position_unit, path),
        "height_um": np.array(heights) * _micrometres_per(height_unit, path),
    })
    profile.attrs.update(format="Vision64 profile export (.csv)", source_file=str(path),
                         height_name=height_name, header_lines=lines[:header_row])
    return profile


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _find_header_row(lines, path):
    for number, line in enumerate(lines):
        if line.strip().startswith("Lateral("):
            return number
    raise ValueError(f"{path.name}: no header line starting with 'Lateral(' found; not a Vision64 profile export")


def _unit_in_brackets(text):
    """'Lateral(mm)' -> 'mm' (the text inside the last pair of brackets)."""
    return text[text.rfind("(") + 1:text.rfind(")")].strip()


def _micrometres_per(unit, path):
    if unit not in LENGTH_UNITS_IN_UM:
        raise ValueError(f"{path.name}: unit '{unit}' is not a length unit this reader knows")
    return LENGTH_UNITS_IN_UM[unit]
