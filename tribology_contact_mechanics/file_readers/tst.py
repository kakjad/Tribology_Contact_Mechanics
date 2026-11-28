r"""
Read a Bruker UMT TriboLab raw test file (.tst, "Cetr Data file") into the
TRIBOLOGY TEST table (see tribology_contact_mechanics/file_readers/__init__.py): every stored record, e.g.
100 per second, so single fretting cycles can be analysed.

HOW TO USE

    import pandas as pd
    from tribology_contact_mechanics.file_readers.tst import read_tst

    test = read_tst(r"C:\path\to\your\WR_RT_TR1.tst")
    print(test.attrs["oscillation_frequency_Hz"], test.attrs["set_normal_force_N"], len(test))
    print(test[["time_s", "tangential_force_N", "normal_force_N", "stroke_position_um"]].head())
    print(pd.DataFrame(test.attrs["steps"]))   # every step of the script, e.g. "Apply touch load"
    loading = read_tst(r"C:\path\to\your\WR_RT_TR1.tst", step=5)   # one particular step

WHAT IT READS
  The file is a series of text header lines, each written as
      "# NN#Key           $value$" + CR LF      (NN = length of the whole line in bytes)
  first for the whole file (the recorded channels: name, unit, bytes; the recorder's
  SamplingRate and FilterWidth), then for every step of the test script (title, number
  of records, set force, oscillation frequency, start time, ...). After each step's
  header come its records: every channel as an 8-byte little-endian float (in the
  channel order of the file header), followed by one '$' byte.
  read_tst returns ONE step: by default the sliding test itself, i.e. among the steps
  that move (oscillation frequency above 0) and press (set force not 0), the one with the
  most records. The short steps before it (zeroing, approach, loading) and after it
  (unloading) are listed in attrs["steps"] and can be read with step=<number>.

CONVERSIONS DONE HERE (so analysis code never has to)
  Fx    -> tangential_force_N, as stored (N)
  Fz    -> normal_force_N = -Fz: the UMT stores the load pressing on the sample as a
           NEGATIVE Fz (the set force is e.g. -25 N), so the sign is flipped
  LVDT  -> stroke_position_um = LVDT x 1000 (mm -> µm): the position of the
           reciprocating stage, i.e. the imposed sliding displacement
  Z1    -> vertical_position_um = Z1 x 1000 (mm -> µm): the carriage holding the ball.
           Z1 INCREASES when the ball moves DOWN (checked on the approach step: Z1 rises
           from 58.0 to 59.05 mm while the ball comes down to touch, and falls when it is
           lifted off), so an increase during the test = the ball sinking into the sample.
  time_s = record number / record rate. The recorder samples at SamplingRate (1000 Hz)
           and stores the AVERAGE of every FilterWidth samples as one record, so the
           record rate is SamplingRate / FilterWidth (100 Hz for FilterWidth 10; checked on
           all 249 .tst files of the lab: it always equals records / logged duration).
           Bruker's own .txt export uses the same 0.01 s spacing.
  attrs["averaging_time_s"] = FilterWidth / SamplingRate: each record is the mean over
           this time, which slightly flattens fast signals (tribology_contact_mechanics/fretting_loops/cycles.py
           corrects the fitted amplitudes for it).
  Other channels (Z2, Z3, V1, V2, V3, TM, TR, ...) are kept unchanged as vendor extras,
  with their units in attrs["vendor_units"].

NOTES
  - LVDT is the stroke sensor of the reciprocating drive in the fretting set-up used
    for the IN625 tests (it swings +/-260 µm at 10 Hz). In a rotary (pin-on-disk) test
    the same channel name may measure something else: check before using it.
  - With FilterWidth 100 (10 records per second) a 10 Hz stroke averages out completely:
    such files cannot be used for single cycles (fretting_loops refuses them).
  - A core channel missing from a file becomes a column of NaN, listed in
    attrs["missing_channels"].
  - The heater set point in the header is NOT the measured temperature.
"""

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HEADER_START = re.compile(rb"#[ \d]{3}#")      # "# NN#": every header line starts like this
DURATION_UNIT_S = 1e-4                           # the step "Duration" is stored in units of 0.1 ms

# vendor channel name -> (core column, factor that converts the stored value)
CORE_CHANNELS = {
    "Fx": ("tangential_force_N", 1.0),
    "Fz": ("normal_force_N", -1.0),          # stored negative when pressing on the sample
    "LVDT": ("stroke_position_um", 1000.0),  # mm -> µm
    "Z1": ("vertical_position_um", 1000.0),  # mm -> µm, increases when the ball moves down
}


def read_tst(path, step=None):
    """Read one step of a Bruker UMT .tst file into the TRIBOLOGY TEST table.

    step: None = the sliding test itself (the moving, loaded step with the most records),
          or a step number as listed in attrs["steps"] (key "step").
    """
    path = Path(path)
    data = path.read_bytes()
    if not data.startswith(b"# 23#Cetr Data file"):
        raise ValueError(f"{path.name} does not look like a Bruker UMT .tst file")
    channels, recorder, steps = _read_channels_and_steps(data, path)

    if step is None:
        chosen = _the_sliding_step(steps, path)
    else:
        matching = [s for s in steps if s["step"] == int(step)]
        if not matching:
            raise ValueError(f"No step {step} in {path.name}; steps are {[s['step'] for s in steps]}")
        chosen = matching[0]

    if chosen.get("truncated"):
        warnings.warn(f"{path.name}: step {chosen['step']} is cut short (the file ends early); "
                      f"only its first {chosen['number_of_records']} records are read")
    records = _read_records(data, chosen, channels, path)
    test = _records_to_table(records, channels, chosen, recorder)
    test.attrs.update({
        "format": "Bruker UMT TriboLab .tst",
        "source_file": str(path),
        "step": chosen["step"],
        "step_title": chosen["title"],
        "start_time": chosen["started_at"],
        "duration_s": len(test) / test.attrs["sampling_rate_Hz"],
        "oscillation_frequency_Hz": chosen["velocity"] if chosen["speed_unit"] == "Hz" else np.nan,
        "set_normal_force_N": -chosen["force"],
        "script_file": chosen["script_file"],
        "heater_set_point": chosen["heater_set_point"],
        # a plain list of dicts (pd.DataFrame(test.attrs["steps"]) shows it as a table)
        "steps": [{key: s[key] for key in ("step", "title", "number_of_records", "logged_duration_s",
                                           "force", "velocity", "speed_unit", "started_at")}
                  for s in steps],
    })
    return test


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _header_line_at(data, position):
    """The header line starting at `position`, as (key, value, length), or None if binary data starts here."""
    if not HEADER_START.match(data, position):
        return None
    length = int(data[position + 1:position + 4])
    line = data[position:position + length]
    if not line.endswith(b"$\r\n"):
        return None
    key, _, value = line[5:-3].decode("latin-1").partition("$")
    return key.strip(), value.strip(), length


def _find_next_header(data, position):
    """Position of the next header line after `position` (or the end of the file)."""
    while True:
        position = data.find(b"#", position)
        if position < 0:
            return len(data)
        if _header_line_at(data, position):
            return position
        position += 1


def _read_channels_and_steps(data, path):
    """Walk through the file once: the channel list, the recorder settings, and every step with where its records are."""
    channels, steps = [], []
    recorder = {"SamplingRate": np.nan, "FilterWidth": 1.0, "FilterType": 0}
    script_file = ""
    record_size = None
    position = 0
    while position < len(data):
        header = _header_line_at(data, position)
        if header is None:                       # binary records of the current step start here
            if not steps:
                raise ValueError(f"{path.name}: found data before the first step header; the file may be damaged")
            if record_size is None:
                record_size = sum(c["bytes"] for c in channels) + 1     # + the '$' after every record
            step = steps[-1]
            if step["samples_in_header"] > 0:
                end = position + step["samples_in_header"] * record_size
                if end > len(data):              # the file stops early: keep the records that are there
                    step["truncated"] = True
                    end = position + (len(data) - position) // record_size * record_size
            else:                                # some steps say 0 samples but still hold records
                end = _find_next_header(data, position)
            step["first_byte"] = position
            step["number_of_records"] = (end - position) // record_size
            position = end
            continue

        key, value, length = header
        position += length
        if not steps:                            # file and run header: channels and recorder settings
            if key == "Name":
                channels.append({"name": value})
            elif key == "Unit" and channels:
                channels[-1]["unit"] = value
            elif key == "LengthInBytes" and channels:
                channels[-1]["bytes"] = int(value)
            elif key == "Type" and channels:
                channels[-1]["type"] = int(value)
            elif key in recorder:
                recorder[key] = float(value)
        if key == "ScriptFile":
            script_file = value
        if key == "Test":                        # every step block begins with "Test"
            steps.append({"step": None, "title": "", "samples_in_header": 0, "logged_duration_s": 0.0,
                          "force": 0.0, "velocity": 0.0, "speed_unit": "", "started_at": "",
                          "heater_set_point": np.nan, "script_file": script_file,
                          "first_byte": None, "number_of_records": 0})
        elif steps:
            _store_step_value(steps[-1], key, value)

    for channel in channels:
        if channel.get("bytes") != 8 or channel.get("type", 0) != 0:
            raise ValueError(f"{path.name}, channel {channel['name']}: only 8-byte numbers (type 0) are supported, "
                             f"found {channel.get('bytes')} bytes, type {channel.get('type')}")
    return channels, recorder, steps


def _store_step_value(step, key, value):
    if key == "Step":
        step["step"] = int(value)
    elif key == "Step title":
        step["title"] = value
    elif key == "Samples":
        step["samples_in_header"] = int(value)
    elif key == "Duration":
        step["logged_duration_s"] = float(value) * DURATION_UNIT_S
    elif key == "Force":
        step["force"] = float(value)
    elif key == "Velocity":
        step["velocity"] = float(value)
    elif key == "Y Speed Unit":
        step["speed_unit"] = value
    elif key == "Started at":
        step["started_at"] = value
    elif key == "HeaterSetpoint":
        step["heater_set_point"] = float(value)


def _the_sliding_step(steps, path):
    """The step that slides under load (moving and pressing) with the most records; else the longest step."""
    with_data = [s for s in steps if s["number_of_records"] > 0]
    if not with_data:
        raise ValueError(f"{path.name} holds no data records")
    sliding = [s for s in with_data if s["velocity"] > 0 and s["force"] != 0]
    return max(sliding or with_data, key=lambda s: s["number_of_records"])


def _read_records(data, step, channels, path):
    if not step["number_of_records"]:
        raise ValueError(f"{path.name}: step {step['step']} ({step['title'] or 'no title'}) has no data")
    layout = np.dtype([(c["name"], "<f8") for c in channels] + [("separator", "u1")])
    records = np.frombuffer(data, dtype=layout, count=step["number_of_records"], offset=step["first_byte"])
    if not np.all(records["separator"] == ord("$")):
        raise ValueError(f"{path.name}: records are not aligned (a separator byte is not '$'); "
                         "the file may be damaged")
    return records


def _records_to_table(records, channels, step, recorder):
    n = len(records)
    record_rate = recorder["SamplingRate"] / recorder["FilterWidth"]
    if not np.isfinite(record_rate) and step["logged_duration_s"] > 0:      # very old files: no recorder settings
        record_rate = float(round(n / step["logged_duration_s"]))
    table = {"time_s": np.arange(n) / record_rate}
    missing = []
    names = [c["name"] for c in channels]
    for vendor_name, (column, factor) in CORE_CHANNELS.items():
        if vendor_name in names:
            table[column] = records[vendor_name].astype(float) * factor
        else:
            table[column] = np.full(n, np.nan)
            missing.append(vendor_name)
    vendor_units = {}
    for channel in channels:
        if channel["name"] not in CORE_CHANNELS:
            table[channel["name"]] = records[channel["name"]].astype(float)
            vendor_units[channel["name"]] = channel.get("unit", "")
    test = pd.DataFrame(table)
    test.attrs.update({"sampling_rate_Hz": record_rate,
                       "recorder_sampling_rate_Hz": recorder["SamplingRate"],
                       "recorder_filter_width": recorder["FilterWidth"],
                       "averaging_time_s": recorder["FilterWidth"] / recorder["SamplingRate"]
                       if np.isfinite(recorder["SamplingRate"]) else 0.0,
                       "missing_channels": missing, "vendor_units": vendor_units})
    return test
