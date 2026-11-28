r"""
Hysitron (Bruker) tip area function file (.ara): the calibrated contact area A of the
indenter tip as a function of contact depth hc, as saved by Hysitron TriboScan.

HOW TO USE

    from tribology_contact_mechanics.file_readers.ara import read_ara, TipAreaFunction

    tip = read_ara(r"C:\path\to\your\tip.ara")
    print(tip.coefficients)                 # [C0, C1, C2, C3, C4, C5]
    print(tip.area_nm2(500.0))              # contact area at hc = 500 nm, in nm²

    perfect_berkovich = TipAreaFunction(coefficients=[24.5])   # A = 24.5 hc² (no calibration)

WHAT IT READS
  The .ara file is plain text: a title line, then name / value pairs on alternate lines
  (C0, C1, ... C5, B, their uncertainties, tip Poisson's ratio, tip modulus, tip type, ...).
  The area function is the series of Oliver & Pharr, J. Mater. Res. 7 (1992) 1564
  (cut after six terms, as Hysitron does), with hc in nm and A in nm²:

      A(hc) = C0 hc² + C1 hc + C2 hc^(1/2) + C3 hc^(1/4) + C4 hc^(1/8) + C5 hc^(1/16)

  C0 = 24.5 is the perfect Berkovich (and Vickers) value; the other terms describe the
  blunting of the real tip. This form was checked against Hysitron's own analysis
  exports: with the area function TriboScan used it reproduces TriboScan's contact areas
  to about 1e-8 (relative) for 120 unloading curves.

NOTES
  - The six coefficients nearly cancel each other (C3 ~ +1e9, C4 ~ -4e9, ...), so they
    must be used with ALL their digits. The .hld test files repeat them in their header
    ("Tip C0" ...), sometimes rounded to 6 digits, which can change A by ~3000 nm² (0.5 %
    at hc = 75 nm). Use the area function that TriboScan used for the analysis you compare
    with: in one test folder the .hld header coefficients, not the .ara file saved next to
    them, reproduced TriboScan's areas (the .ara differed by 0.02-0.09 %).
  - The polynomial is only valid inside the depth range it was calibrated for (usually
    on fused quartz). Outside that range it can give nonsense (even negative areas).
  - B: every .ara file seen so far has B = 0. Its meaning was not decoded, so area_nm2
    refuses to work if B is not 0 (rather than giving a silently wrong area).
  - The tip modulus and Poisson's ratio stored in the file (1140 GPa, 0.07) are read
    into tip_modulus_GPa and tip_poisson_ratio for reference; oliver_pharr_analysis
    uses its own tip_modulus_GPa argument (default 1141 GPa, Oliver & Pharr 1992).
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# exponent of hc for each coefficient C0 ... C5
AREA_FUNCTION_POWERS = [2.0, 1.0, 1 / 2, 1 / 4, 1 / 8, 1 / 16]

# Hysitron's numbering of tip types, as written in the .ara file
TIP_TYPES = {0: "Berkovich", 1: "Cono-spherical", 2: "Cube-Corner", 3: "Flat-Punch",
             4: "Knoop", 5: "Vickers", 99: "Other"}


@dataclass
class TipAreaFunction:
    coefficients: list                 # [C0, C1, ... C5]; missing ones count as 0
    b_nm: float = 0.0                  # Hysitron's "B" (always 0 so far; see NOTES)
    tip_poisson_ratio: float = 0.07
    tip_modulus_GPa: float = 1140.0
    tip_type: str = "Berkovich"
    source_file: str = ""
    metadata: dict = field(default_factory=dict)

    def area_nm2(self, contact_depth_nm):
        """Projected contact area A (nm²) at contact depth hc (nm); works on numbers and arrays."""
        if self.b_nm != 0:
            raise NotImplementedError(f"B = {self.b_nm} nm in {self.source_file}: the role of B in "
                                      "Hysitron's area function is not known, so A cannot be computed safely.")
        hc = np.asarray(contact_depth_nm, dtype=float)
        area = np.zeros_like(hc)
        with np.errstate(invalid="ignore"):              # hc < 0: no real root, gives NaN quietly
            for coefficient, power in zip(self.coefficients, AREA_FUNCTION_POWERS):
                area = area + coefficient * hc ** power
        area = np.where(hc >= 0, area, np.nan)
        return area if area.ndim else float(area)


def read_ara(path):
    """Read a Hysitron .ara tip area function file into a TipAreaFunction."""
    path = Path(path)
    lines = [line.strip() for line in path.read_text(encoding="latin-1").splitlines()]
    if not lines or not lines[0].startswith("Hysitron Area Function"):
        raise ValueError(f"{path.name} does not look like a Hysitron area function file "
                         f"(first line: {lines[0] if lines else 'empty'!r})")
    # after the title, the file is name / value / name / value ...; the one line
    # "Tip Types: Berkovich=0 ..." is a comment without a value, so it is left out first
    body = [line for line in lines[1:] if not line.startswith("Tip Types:")]
    values = dict(zip(body[0::2], body[1::2]))

    missing = [f"C{i}" for i in range(6) if f"C{i}" not in values]
    if missing:
        raise ValueError(f"{path.name}: coefficients {missing} not found")
    coefficients = [float(values[f"C{i}"]) for i in range(6)]

    tip_type_number = int(float(values.get("Tip Type", "99")))
    return TipAreaFunction(
        coefficients=coefficients,
        b_nm=float(values.get("B", 0.0)),
        tip_poisson_ratio=float(values.get("Tip Poisson's Ratio", 0.07)),
        tip_modulus_GPa=float(values.get("Tip Modulus (N/mm^2)", 1140000.0)) / 1000.0,   # N/mm² = MPa -> GPa
        tip_type=TIP_TYPES.get(tip_type_number, f"code {tip_type_number}"),
        source_file=str(path),
        metadata=values,                     # everything in the file, as written (strings)
    )
