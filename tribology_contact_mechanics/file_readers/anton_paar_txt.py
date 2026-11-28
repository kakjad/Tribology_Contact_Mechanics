r"""
Anton Paar STeP / MHT indentation results export (.TXT): one row per indent, in the
INDENT RESULTS format of tribology_contact_mechanics/file_readers/__init__.py. The export holds the results of the
instrument's own Oliver-Pharr analysis, not the load-depth curves.

HOW TO USE

    from tribology_contact_mechanics.file_readers.anton_paar_txt import read_anton_paar_txt

    results = read_anton_paar_txt(r"C:\path\to\your\Z30-UNP.TXT")
    print(results[["Group", "Measurement", "hardness_GPa", "indentation_modulus_GPa"]].head())
    print(results.attrs["vendor_units"]["HVIT (O&P)"])          # 'Vickers'

WHAT IT READS
  A tab-separated, latin-1 text file in "long" format: a header line
  Group / Measurement / Parameter / Unit / Value, then one line per (indent, parameter).
  The lines are turned into one row per indent (Measurement number, in acquisition order).

  CORE COLUMNS (converted to the toolkit's units):
      max_load_mN                    Fm (O&P), mN
      max_depth_nm                   hm (O&P), µm x 1000
      contact_depth_nm               hc (O&P), µm x 1000
      contact_stiffness_mN_per_nm    S (O&P), mN/µm / 1000
      hardness_GPa                   HIT (O&P), GPa
      reduced_modulus_GPa            Er (O&P), GPa
      indentation_modulus_GPa        EIT (O&P), GPa
      x_um, y_um                     X, Y (stage position), µm
  VENDOR EXTRAS keep Anton Paar's names AND units (listed in results.attrs["vendor_units"]):
      Group, Measurement, HVIT (O&P), E* (O&P), Poisson's ratio, hr (O&P), hp (O&P),
      Epsilon (O&P), Ap (O&P), m (O&P), CIT, RIT, Welast, Wplast, Wtotal, nit, F/S²(O&P)

  How Anton Paar computed these (worked out from the exported numbers themselves and
  checked on all 368 indents of the IN625 exports, to the rounding of the export):
      HIT = Fm / Ap;  hc = hm - epsilon Fm / S with epsilon NOT fixed at 0.75 but taken from
      the fitted unloading exponent m (Pharr & Bolshakov, J. Mater. Res. 17 (2002) 2660;
      epsilon = 0.783 for m = 1.245); Er = sqrt(pi) S / (2 beta sqrt(Ap)) with beta = 1.034;
      EIT from Er with a diamond tip E = 1141 GPa, nu = 0.07, and the Poisson's ratio of the file.
      HVIT = 0.102 x sin(65.27°) x HIT (N/mm²) = 0.0926 x HIT: the force over the
      Berkovich tip's contact SURFACE, not ISO 14577-1's Vickers conversion 0.0945 x HIT.

NOTES
  - The Poisson's ratio used for EIT is stored per indent (column "Poisson's ratio") and
    is NOT the same in every export (0.27 in most IN625 files, 0.30 in Z30-SP), which
    changes EIT by about 2 %. Check it before comparing EIT between files.
  - The single-parameter "New Report" exports (one quantity per file) are not this
    format; the reader stops with a message.
  - Text values such as "---" (not computed) become NaN.
"""

from pathlib import Path

import numpy as np
import pandas as pd

LONG_FORMAT_COLUMNS = ["Group", "Measurement", "Parameter", "Unit", "Value"]

# core column: (Anton Paar parameter, {unit as written: factor to the toolkit's unit})
CORE_COLUMNS = {
    "max_load_mN": ("Fm (O&P)", {"mN": 1.0, "N": 1000.0}),
    "max_depth_nm": ("hm (O&P)", {"µm": 1000.0, "nm": 1.0}),
    "contact_depth_nm": ("hc (O&P)", {"µm": 1000.0, "nm": 1.0}),
    "contact_stiffness_mN_per_nm": ("S (O&P)", {"mN/µm": 1e-3, "mN/nm": 1.0}),
    "hardness_GPa": ("HIT (O&P)", {"GPa": 1.0, "MPa": 1e-3}),
    "reduced_modulus_GPa": ("Er (O&P)", {"GPa": 1.0}),
    "indentation_modulus_GPa": ("EIT (O&P)", {"GPa": 1.0}),
    "x_um": ("X", {"µm": 1.0, "mm": 1000.0}),
    "y_um": ("Y", {"µm": 1.0, "mm": 1000.0}),
}


def read_anton_paar_txt(path):
    """Read an Anton Paar long-format results export: one row per indent (INDENT RESULTS)."""
    path = Path(path)
    first_line = path.read_text(encoding="latin-1").split("\n", 1)[0]
    if [name.strip() for name in first_line.split("\t")][:5] != LONG_FORMAT_COLUMNS:
        raise ValueError(f"{path.name} is not an Anton Paar long-format export (expected the columns "
                         f"{LONG_FORMAT_COLUMNS}). Single-parameter 'New Report' exports are not supported: "
                         "export all parameters to one file instead.")
    table = pd.read_csv(path, sep="\t", encoding="latin-1", dtype=str, keep_default_na=False)
    table.columns = [str(name).strip() for name in table.columns]
    for column in table.columns:
        table[column] = table[column].str.strip()

    table["Value"] = pd.to_numeric(table["Value"], errors="coerce")      # "---" -> NaN
    table["Measurement"] = pd.to_numeric(table["Measurement"], errors="coerce").astype("Int64")
    units = _one_unit_per_parameter(table, path)

    # one row per (Group, Measurement), one column per parameter
    wide = table.pivot_table(index=["Group", "Measurement"], columns="Parameter", values="Value",
                             aggfunc="first", dropna=False, sort=True)
    wide.columns.name = None
    wide = wide.reset_index()

    results = pd.DataFrame({"Group": wide["Group"], "Measurement": wide["Measurement"]})
    for core_name, (parameter, factors) in CORE_COLUMNS.items():
        if parameter not in wide.columns:
            results[core_name] = np.nan
            continue
        unit = units[parameter]
        if unit not in factors:
            raise ValueError(f"{path.name}: unexpected unit {unit!r} for {parameter!r}")
        results[core_name] = wide[parameter].to_numpy(dtype=float) * factors[unit]

    core_parameters = {parameter for parameter, _ in CORE_COLUMNS.values()}
    for parameter in wide.columns:
        if parameter not in core_parameters and parameter not in ("Group", "Measurement"):
            results[parameter] = wide[parameter].to_numpy(dtype=float)

    results.attrs = {
        "format": "INDENT RESULTS",
        "source_file": str(path),
        "instrument": "Anton Paar STeP / MHT (results export)",
        "groups": sorted(results["Group"].unique().tolist()),
        "poisson_ratio_used_by_vendor": sorted(results["Poisson's ratio"].dropna().unique().tolist())
        if "Poisson's ratio" in results else [],
        "vendor_units": {p: u for p, u in units.items() if p not in core_parameters},
    }
    return results


def _one_unit_per_parameter(table, path):
    """{parameter: unit}; stops if one parameter is written with two different units."""
    units = table.groupby("Parameter")["Unit"].unique()
    mixed = [parameter for parameter, found in units.items() if len(found) > 1]
    if mixed:
        raise ValueError(f"{path.name}: parameters {mixed} appear with more than one unit")
    return {parameter: found[0] for parameter, found in units.items()}
