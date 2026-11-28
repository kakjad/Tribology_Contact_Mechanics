r"""
Hysitron (Bruker) PI 89 / HighLoad indentation test file (.hld): one load-depth curve,
returned in the INDENTATION CURVE format of tribology_contact_mechanics/file_readers/__init__.py.

HOW TO USE

    from tribology_contact_mechanics.file_readers.hld import read_hld

    curve = read_hld(r"C:\path\to\your\indent.hld")
    print(curve[["time_s", "depth_nm", "load_mN"]].head())
    print(curve.attrs["segments"][2])        # one segment of the load function
    print(curve.attrs["x_um"], curve.attrs["y_um"], curve.attrs["drift_rate_nm_per_s"])

WHAT IT READS
  The file is text (latin-1, so "µN" is one byte): a header of "name: value unit" lines
  (calibration constants, stage position, drift and compliance values, the tip area
  function rounded to 6 digits, then the load function as blocks of "Segment ..." lines),
  then up to three data blocks, each "<name> Data Points: N", a line of column names and
  N tab-separated rows: Sample Approach, Drift Measurement and Test. Only the Test block
  (the indentation itself) is returned.

  Columns returned (one row per sample):
      time_s                     Time_s, time since the start of the test, s
      depth_nm                   Disp_nm - Disp Shift (see below), nm
      load_mN                    (Force_µN - Force Shift) / 1000, mN
      load_cell_deflection_nm    LoadCell_nm: deflection of the load-cell spring (negative when pushing)
      piezo_extension_nm         PiezoDisp_nm: extension of the piezo actuator
      displacement_sensor_V      Disp_V, the raw sensor voltage
      force_sensor_V             Force_V, the raw sensor voltage
      piezo_low_voltage_V        Piezo_LowV

  What Hysitron has ALREADY done to the stored numbers (checked on all 75 .hld files of
  the PI89 folder; the relations hold to better than 0.01 nm and 0.1 µN, except in the
  10-27-2026 tests, whose displacement sensor sat at its -10 V limit):
  1. Calibrated: Force_µN = (Force C0L + C1L V + ... + C6L V^6) - Force Offset, with V = Force_V;
     PiezoDisp_nm comes from Disp_V through the Disp C0L ... C6L polynomial (plus a constant).
     So the stored values are in µN and nm, not volts.
  2. Machine (frame) compliance and thermal drift are ALREADY SUBTRACTED from Disp_nm:
         Disp_nm = PiezoDisp_nm + LoadCell_nm - (Machine Comp) x Force_µN - (Drift Rate) x Time_s + constant
     Do not correct them again. The values used are kept in curve.attrs
     (machine_compliance_nm_per_mN, drift_rate_nm_per_s). The header's Drift Rate is
     MINUS the slope of a straight line through the last "Drift Analysis Time" seconds of
     the file's Drift Measurement block (true in all 58 files that have one).
  3. Contact point: "Disp Shift" and "Force Shift" in the header are the depth and load
     where the tip touched the surface, as set in TriboScan's analysis and saved back into
     the file (0 and 0 if never set). Hysitron's analysis subtracts them (checked: its hmax
     = largest Disp_nm - Disp Shift; its Pmax = Force_µN - Force Shift at the start of
     unloading). read_hld subtracts them too (apply_contact_shift=True), so depth and load
     are zero at contact. apply_contact_shift=False returns the stored values unchanged.

  curve.attrs (main entries):
      format, source_file, instrument, time_stamp, control_mode ("load" or "displacement")
      segments: the load function, a list of dicts with number, type, begin_time_s,
          end_time_s, begin_setpoint, end_setpoint, setpoint_unit ("mN" or "nm"), points
      stage_position_mm {"X", "Y", "Z"}; x_um = Stage X, y_um = Stage Z (the two in-plane
          axes, as Hysitron's analysis exports them as X and Y; Stage Y is the indentation axis)
      drift_rate_nm_per_s, machine_compliance_nm_per_mN (already applied, see above)
      contact_shift_applied, contact_shift_depth_nm, contact_shift_load_mN
      preload_mN, lift_height_nm, tip_area_coefficients_in_header (rounded: use the .ara file)
      vendor_header: every header line as written (strings)

NOTES
  - The contact shift is a choice made in TriboScan, not a measurement. Look at the start
    of the curve (save_load_depth_figure) before trusting it. A shift that is more than
    10 % of the largest load is reported with a warning (one PI89 file has
    Force Shift = 450431 µN, clearly a wrong click).
  - The drift correction is only as good as the drift measured before the test. With
    drift rates of 3-5 nm/s (several fused-quartz tests in PI89) it adds ~130 nm to the
    depth at the end of a 30 s test, so any error in it goes straight into hc and A.
  - Most load-controlled tests start with a lift of the tip ("Lift Height", load ~ the
    free-air zero) and a re-approach at zero set-point; these first two segments are part
    of the returned curve.
  - Sample Approach and Drift Measurement data are not returned.
"""

import io
import warnings
from pathlib import Path

import pandas as pd

# vendor column name -> clear name (the force column is handled separately, for its unit)
COLUMN_NAMES = {
    "Time_s": "time_s",
    "Disp_nm": "depth_nm",
    "LoadCell_nm": "load_cell_deflection_nm",
    "PiezoDisp_nm": "piezo_extension_nm",
    "Disp_V": "displacement_sensor_V",
    "Force_V": "force_sensor_V",
    "Piezo_LowV": "piezo_low_voltage_V",
}
FORCE_TO_MN = {"µN": 1e-3, "uN": 1e-3, "mN": 1.0}       # factor to mN
IMPLAUSIBLE_LOAD_SHIFT_FRACTION = 0.10


def read_hld(path, apply_contact_shift=True):
    """Read a Hysitron .hld test file: DataFrame time_s, depth_nm, load_mN (+ sensor columns)."""
    path = Path(path)
    # split on "\n" only: str.splitlines() would also split at byte 0x85 of latin-1 text
    lines = [line.rstrip("\r") for line in path.read_text(encoding="latin-1").split("\n")]
    header, segments = _read_header(lines, path)

    test_start = _line_starting_with(lines, "Test Data Points", path)
    n_rows = int(_number(lines[test_start].split(":", 1)[1]))
    table_text = "\n".join(lines[test_start + 1:test_start + 2 + n_rows])
    raw = pd.read_csv(io.StringIO(table_text), sep="\t")
    if len(raw) != n_rows:
        raise ValueError(f"{path.name}: header says {n_rows} test points, found {len(raw)}")

    force_column = next(c for c in raw.columns if c.startswith("Force_"))
    force_unit = force_column.split("_", 1)[1]
    if force_unit not in FORCE_TO_MN:
        raise ValueError(f"{path.name}: unknown force unit in column {force_column!r}")

    curve = pd.DataFrame({"time_s": raw["Time_s"].to_numpy(),
                          "depth_nm": raw["Disp_nm"].to_numpy(),
                          "load_mN": raw[force_column].to_numpy() * FORCE_TO_MN[force_unit]})
    for vendor_name in raw.columns:
        if vendor_name not in ("Time_s", "Disp_nm", force_column):
            curve[COLUMN_NAMES.get(vendor_name, vendor_name)] = raw[vendor_name].to_numpy()

    depth_shift_nm = _value_in_unit(header, "Disp Shift", {"nm": 1.0})
    load_shift_mN = _value_in_unit(header, "Force Shift", FORCE_TO_MN)
    largest_load_mN = curve["load_mN"].abs().max()
    if apply_contact_shift:
        curve["depth_nm"] -= depth_shift_nm
        curve["load_mN"] -= load_shift_mN
        if abs(load_shift_mN) > IMPLAUSIBLE_LOAD_SHIFT_FRACTION * largest_load_mN:
            warnings.warn(f"{path.name}: the contact shift saved in the file (Force Shift = "
                          f"{load_shift_mN:.4g} mN, Disp Shift = {depth_shift_nm:.4g} nm) is more than "
                          f"{IMPLAUSIBLE_LOAD_SHIFT_FRACTION:.0%} of the largest load; check it, or read "
                          "with apply_contact_shift=False.", stacklevel=2)

    stage_mm = {axis: _number(header.get(f"Stage {axis}", "nan")) for axis in ("X", "Y", "Z")}
    curve.attrs = {
        "format": "INDENTATION CURVE",
        "source_file": str(path),
        "instrument": f"{header.get('System', 'Hysitron')} ({header.get('File Version', '')})",
        "time_stamp": header.get("Time Stamp", ""),
        "test_type": header.get("Test Type", ""),
        "control_mode": _control_mode(header.get("FB Mode", "")),
        "segments": segments,
        "stage_position_mm": stage_mm,
        "stage_tilt_deg": _number(header.get("Stage Tilt", "nan")),
        "x_um": stage_mm["X"] * 1000.0,           # in-plane position, as Hysitron's "X(mm)"
        "y_um": stage_mm["Z"] * 1000.0,           # in-plane position, as Hysitron's "Y(mm)"
        "drift_rate_nm_per_s": _value_in_unit(header, "Drift Rate", {"nm/s": 1.0}),
        "machine_compliance_nm_per_mN": _value_in_unit(header, "Machine Comp",
                                                       {"nm/µN": 1000.0, "nm/uN": 1000.0, "nm/mN": 1.0}),
        "contact_shift_applied": bool(apply_contact_shift),
        "contact_shift_depth_nm": depth_shift_nm,
        "contact_shift_load_mN": load_shift_mN,
        "preload_mN": _value_in_unit(header, "Preload", FORCE_TO_MN),
        "lift_height_nm": _value_in_unit(header, "Lift Height", {"nm": 1.0}),
        "tip_area_coefficients_in_header": [_number(header.get(f"Tip C{i}", "nan")) for i in range(6)],
        "vendor_header": header,
    }
    return curve


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _read_header(lines, path):
    """Header lines -> (dict name: value text, list of load-function segments)."""
    header, segment_texts = {}, []
    for line in lines:
        if "Data Points:" in line:            # the first data block starts here
            break
        if ":" not in line:
            continue
        name, value = (part.strip() for part in line.split(":", 1))
        if name == "Segment Time":            # every segment block starts with this line
            segment_texts.append({})
        if name.startswith("Segment ") and segment_texts:
            segment_texts[-1][name] = value
        else:
            header.setdefault(name, value)
    if not header.get("File Version", "").startswith("Hysitron"):
        raise ValueError(f"{path.name} does not look like a Hysitron .hld file")
    return header, [_segment(text) for text in segment_texts]


def _segment(text):
    """One 'Segment ...' block -> a dict with clear names; load set-points in mN."""
    begin, unit = _number_and_unit(text.get("Segment Begin Demand", "nan"))
    end, _ = _number_and_unit(text.get("Segment End Demand", "nan"))
    if unit in FORCE_TO_MN:                   # load control: µN -> mN
        begin, end, unit = begin * FORCE_TO_MN[unit], end * FORCE_TO_MN[unit], "mN"
    return {"number": int(_number(text.get("Segment Number", "-1"))),
            "type": text.get("Segment Type", ""),
            "begin_time_s": _number(text.get("Segment Begin Time", "nan")),
            "end_time_s": _number(text.get("Segment End Time", "nan")),
            "begin_setpoint": begin, "end_setpoint": end, "setpoint_unit": unit,
            "points": int(_number(text.get("Segment Points", "0")))}


def _control_mode(fb_mode):
    if fb_mode.lower().startswith("load"):
        return "load"
    if fb_mode.lower().startswith("disp"):
        return "displacement"
    return fb_mode


def _line_starting_with(lines, start, path):
    for number, line in enumerate(lines):
        if line.startswith(start):
            return number
    raise ValueError(f"{path.name}: no '{start}' line found")


def _number_and_unit(text):
    """'4.4478 mm' -> (4.4478, 'mm'); '0 µN' -> (0.0, 'µN')."""
    parts = text.split()
    if not parts:
        return float("nan"), ""
    return float(parts[0]), " ".join(parts[1:])


def _number(text):
    return _number_and_unit(text)[0]


def _value_in_unit(header, name, factors):
    """Header value converted with factors {unit: factor}; NaN if the line is missing."""
    if name not in header:
        return float("nan")
    value, unit = _number_and_unit(header[name])
    if unit not in factors:
        raise ValueError(f"unexpected unit {unit!r} for header line {name!r}")
    return value * factors[unit]
