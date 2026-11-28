r"""
Read a residual-stress depth profile saved as a CSV table (as written by the XRD
toolkit after its sin²ψ fits and layer-removal correction), for the contact
mechanics in tribology_contact_mechanics/hertz_contact/contact_with_residual_stress.py.

HOW TO USE

    from tribology_contact_mechanics.file_readers.residual_stress_csv import read_residual_stress_csv

    profile = read_residual_stress_csv(r"C:\path\to\your\residual_stress_profile.csv")
    print(profile.attrs["directions"])                  # e.g. ['phi_0', 'phi_90']
    print(profile[["depth_um", "stress_MPa", "direction"]].head())

WHAT IT READS
  A comma-separated table with one row per measurement and the columns
      depth_um                 depth below the ORIGINAL surface, µm (after layer-removal correction)
      stress_MPa               residual stress, MPa, TENSILE POSITIVE (compressive < 0)
      stress_uncertainty_MPa   (optional) its uncertainty, MPa
      direction                (optional) in-plane measuring direction, e.g. phi_0 / phi_90
  Any other column is kept as it is. A missing uncertainty becomes NaN and a missing
  direction becomes "unknown". Rows are sorted by direction and depth.

NOTES
  - XRD measures the stress in the plane of the surface; the stress normal to the surface
    is taken as zero (it must vanish at a free surface and stays small in a thin layer).
  - If your file uses other column names, rename them in a spreadsheet first; the reader
    stops with a clear message listing what it found.
"""

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("depth_um", "stress_MPa")


def read_residual_stress_csv(path):
    """Read a residual-stress depth profile (depth_um, stress_MPa, stress_uncertainty_MPa, direction)."""
    path = Path(path)
    profile = pd.read_csv(path, encoding="utf-8-sig")
    profile.columns = [column.strip() for column in profile.columns]
    missing = [column for column in REQUIRED_COLUMNS if column not in profile.columns]
    if missing:
        raise ValueError(f"{path.name} has no column(s) {missing}; found {list(profile.columns)}. "
                         "Expected depth_um, stress_MPa (tensile positive), optional stress_uncertainty_MPa, direction.")
    if "stress_uncertainty_MPa" not in profile.columns:
        profile["stress_uncertainty_MPa"] = np.nan
    if "direction" not in profile.columns:
        profile["direction"] = "unknown"
    profile["direction"] = profile["direction"].astype(str).str.strip()
    profile = profile.sort_values(["direction", "depth_um"]).reset_index(drop=True)
    if (profile["depth_um"] < 0).any():
        raise ValueError(f"{path.name}: depths must be 0 or positive (µm below the original surface)")
    profile.attrs.update({"format": "residual stress depth profile (CSV)", "source_file": str(path),
                          "directions": sorted(profile["direction"].unique())})
    return profile
