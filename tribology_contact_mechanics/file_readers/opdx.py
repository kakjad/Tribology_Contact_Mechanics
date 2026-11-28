r"""
Read a Bruker DektakXT / Vision64 surface-profiler file (.OPDx): a 3-D map scan
becomes a HeightMap, a single line scan becomes a DataFrame (position_um, height_um).

HOW TO USE

    from tribology_contact_mechanics.file_readers.opdx import read_opdx

    scan = read_opdx(r"C:\path\to\your\scan.OPDx")
    # a 3-D map scan gives a HeightMap:
    print(scan.shape, scan.x_step_um, scan.y_step_um)       # e.g. (3001, 300) 5.0 0.4997
    print(scan.metadata["Date"], scan.metadata["MeasurementSettings/StylusForce (mg)"])
    # a line scan gives a DataFrame: profile["position_um"], profile["height_um"]

WHAT IT READS
  Heights in µm: every stored number times the file's own height scale
  ("DataScale" of the data group), with its unit converted to µm. Positions in µm.
  Map scan, with the SAME x and y AS VISION64 (and Gwyddion): heights_um[row, column] has
  one COLUMN PER STYLUS TRACE (x = the direction the stage steps between traces) and one
  ROW PER POINT ALONG A TRACE (y = the direction the stylus moves).
      x_step_um = spacing between neighbouring traces   (Vision64 "MapResolution")
      y_step_um = spacing of the points along a trace   (Vision64 "ScanResolution")
  Line scan: one row per point, position_um from the stored positions.
  The heights are exactly as measured: no levelling, no filtering (level them with
  the wear_scar package before measuring anything).

THE FILE FORMAT (worked out from the bytes of 95 files from three projects; it agrees
with the description in Gwyddion's reader, modules/file/dektakvca.c, gwyddion.net)
  - The file starts with the 12 bytes b"VCA DATA\x01\x00\x00U", then a list of ITEMS
    until the end of the file. All numbers are little-endian.
  - An item = its NAME (4-byte length, then the UTF-8 text), one TYPE byte, then its content:
        0x01 yes/no (1 byte)          0x06 / 0x07  signed / unsigned 32-bit integer
        0x0A / 0x0B signed / unsigned 64-bit integer
        0x0C 32-bit float             0x0D 64-bit float           0x15 time stamp (9 bytes)
        0x12 text, 0x13 quantity, 0x18 unit:              SIZE, then the content
        0x7D group, 0x46 line-scan data, 0x47 map data:   SIZE, then items (same rules)
        0x0E enumeration, 0x40 number array, 0x42 list of texts, 0x45 matrix,
        0x7C position function:                           a TYPE NAME (text), SIZE, content
        0x7F end of the current group (name "", then 2 bytes 0xFF 0xFF)
    SIZE = 1 byte telling how many bytes the size has (1, 2 or 4), then the size itself.
  - A unit = name ("Micrometer"), symbol ("µm"), how many of this unit make one SI
    unit (1e6 µm per metre), then 4 + 4n + 4 bytes not needed here.
    A quantity = a 64-bit float value followed by a unit.
  - Items are named by their path, e.g. "/MetaData/MeasurementSettings/StylusForce".
  - MAP SCAN: /2D_Data/Raw/Matrix (type name "Matrix<float>"): two 32-bit counts
    n1 = points per trace and n2 = number of traces, then n1 x n2 32-bit floats stored
    POINT BY POINT: the n2 trace values of point 1, then of point 2, ... (checked: values
    n2 apart in the file differ by 0.05 µm rms, neighbours in the file by 0.5 µm rms).
    So the file is already (row = point along the trace, column = trace).
    Height = number x /2D_Data/Raw/DataScale. Point spacing = Dimension1Extent / (n1 - 1),
    trace spacing = Dimension2Extent / (n2 - 1) (both equal the "FixedSpacing2D" values).
  - LINE SCAN: /1D_Data/Raw/Array (type name "double * __ptr64"): 1 byte value type
    (0x0D = 64-bit float), 4 bytes = bytes per value (8), then NumPoints 64-bit floats.
    Height = number x /1D_Data/Raw/DataScale. /1D_Data/Raw/PositionFunction
    (type name "ArrayPosition1D") = a unit, a 64-bit count, then the positions.
  - /MetaData holds the date, time, stylus force and radius, scan length, ... (kept).

NOTES
  - Use the DataScale of the data group (/2D_Data/Raw, /1D_Data/Raw), NOT the one in
    /MetaData/MeasurementSettings (21 % smaller). Checked: two D2-steel line scans
    times /1D_Data/Raw/DataScale reproduce Vision64's own .csv export of the same
    scans to 1e-14 µm (after removing the straight line of its two-cursor levelling).
  - Axes checked against Vision64's own top-view pictures of three 700 °C scans (scratches
    and debris in the same places): Vision64 draws x to the right and y (the stylus
    direction) UPWARDS, starting at the first point. Our map figures put row 0 at the
    TOP, so they look like Vision64's picture turned upside down; positions are the same.
  - Missing points would be NaN (none found in the tested files).
  - An item type or data layout not seen before raises an error instead of guessing.
  - The whole file is read into memory: a 288 MB roughness map needs about 1 GB.
"""

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from tribology_contact_mechanics.file_readers.height_map import HeightMap

FILE_SIGNATURE = b"VCA DATA\x01\x00\x00U"

# item type codes (the byte after each item name) whose content has a fixed size
FIXED_SIZE_TYPES = {
    0x01: "<?",     # yes / no
    0x06: "<i",     # signed 32-bit integer
    0x07: "<I",     # unsigned 32-bit integer
    0x0A: "<q",     # signed 64-bit integer
    0x0B: "<Q",     # unsigned 64-bit integer
    0x0C: "<f",     # 32-bit float
    0x0D: "<d",     # 64-bit float
}
TIME_STAMP = 0x15                        # 9 bytes, not decoded
TEXT, QUANTITY, UNIT = 0x12, 0x13, 0x18
GROUP_TYPES = (0x7D, 0x46, 0x47)         # group of items, line-scan data, map data
TYPED_BLOCK_TYPES = (0x0E, 0x40, 0x42, 0x45, 0x7C)   # enumeration, number array, list of texts,
#                                                      matrix, position function
END_OF_GROUP = 0x7F

LENGTH_UNITS_IN_UM = {"m": 1e6, "mm": 1e3, "µm": 1.0, "μm": 1.0, "um": 1.0, "nm": 1e-3,
                      "Å": 1e-4, "kÅ": 0.1, "in.": 25400.0, "in": 25400.0, "mil": 25.4}


@dataclass
class _Quantity:
    """A number with a unit, as stored in the file (e.g. 5.0 µm)."""
    value: float
    unit_symbol: str
    units_per_si_unit: float          # e.g. 1e6 for µm (1e6 µm in one metre)


@dataclass
class _DataBlock:
    """Where a large item (matrix, array, ...) sits in the file; decoded only when needed."""
    type_name: str
    start: int                        # byte position of its content
    size: int                         # number of bytes of its content


def read_opdx(path):
    """Read a Bruker .OPDx file: a map scan -> HeightMap (µm), a line scan -> DataFrame (µm)."""
    path = Path(path)
    data = path.read_bytes()
    if not data.startswith(FILE_SIGNATURE):
        raise ValueError(f"{path.name} is not a Bruker OPDx file (it does not start with 'VCA DATA')")
    items = {}
    _read_items(data, len(FILE_SIGNATURE), len(data), "", items)
    metadata = _metadata(items)

    channel = items.get("/MetaData/PrimaryData2D", "Raw")       # the channel Vision64 shows ("Raw")
    if f"/2D_Data/{channel}/Matrix" in items:
        return _read_map_scan(data, items, f"/2D_Data/{channel}", path, metadata)
    if "/1D_Data/Raw/Array" in items:
        return _read_line_scan(data, items, "/1D_Data/Raw", path, metadata)
    raise ValueError(f"{path.name}: no height data found (no /2D_Data/.../Matrix or /1D_Data/Raw/Array)")


def _read_items(data, start, end, group_path, items):
    """Read the items between byte positions `start` and `end` into the dict `items`.

    items gets {"/path/of/item": value}; groups are read recursively, so their items
    get longer paths. Values: numbers, texts, _Quantity, or _DataBlock (large content).
    """
    position = start
    while position < end:
        name, position = _read_text(data, position)
        type_code = data[position]
        position += 1
        path = f"{group_path}/{name}"

        if type_code == END_OF_GROUP:
            return
        if type_code in FIXED_SIZE_TYPES:
            number_format = FIXED_SIZE_TYPES[type_code]
            items[path] = struct.unpack_from(number_format, data, position)[0]
            position += struct.calcsize(number_format)
        elif type_code == TIME_STAMP:
            position += 9
        elif type_code in GROUP_TYPES:
            size, position = _read_size(data, position)
            _read_items(data, position, position + size, path, items)
            position += size
        elif type_code == TEXT:
            size, position = _read_size(data, position)
            items[path] = data[position:position + size].decode("utf-8", errors="replace")
            position += size
        elif type_code == QUANTITY:
            size, position = _read_size(data, position)
            value = struct.unpack_from("<d", data, position)[0]
            symbol, units_per_si_unit = _read_unit(data, position + 8)
            items[path] = _Quantity(value, symbol, units_per_si_unit)
            position += size
        elif type_code == UNIT:
            size, position = _read_size(data, position)
            symbol, units_per_si_unit = _read_unit(data, position)
            items[path] = _Quantity(1.0, symbol, units_per_si_unit)
            position += size
        elif type_code in TYPED_BLOCK_TYPES:
            type_name, position = _read_text(data, position)
            size, position = _read_size(data, position)
            items[path] = _DataBlock(type_name, position, size)
            position += size
        else:
            raise ValueError(f"unknown OPDx item type 0x{type_code:02X} for '{path}' at byte {position - 1}: "
                             "this file variant is not supported yet")


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _read_map_scan(data, items, group, path, metadata):
    matrix = items[f"{group}/Matrix"]
    if matrix.type_name != "Matrix<float>":
        raise ValueError(f"{path.name}: map stored as '{matrix.type_name}', only 'Matrix<float>' is supported")
    points_per_trace, n_traces = struct.unpack_from("<II", data, matrix.start)
    if (points_per_trace, n_traces) != (items[f"{group}/Dimension1Points"], items[f"{group}/Dimension2Points"]):
        raise ValueError(f"{path.name}: matrix size does not match Dimension1Points / Dimension2Points")
    if matrix.size != 8 + 4 * points_per_trace * n_traces:
        raise ValueError(f"{path.name}: matrix has an unexpected number of bytes")

    stored = np.frombuffer(data, dtype="<f4", count=points_per_trace * n_traces, offset=matrix.start + 8)
    # The file stores point by point (all traces of point 1, then point 2, ...), so the
    # reshaped array is (row = point along the trace = y, column = trace = x), as in Vision64.
    heights_um = stored.reshape(points_per_trace, n_traces).astype(np.float64)    # a copy in µm below
    heights_um *= _in_micrometres(items[f"{group}/DataScale"])

    x_step_um = _in_micrometres(items[f"{group}/Dimension2Extent"]) / (n_traces - 1)
    y_step_um = _in_micrometres(items[f"{group}/Dimension1Extent"]) / (points_per_trace - 1)
    metadata["format"] = "Bruker OPDx map scan"
    return HeightMap(heights_um=heights_um, x_step_um=x_step_um, y_step_um=y_step_um,
                     source_file=str(path), metadata=metadata)


def _read_line_scan(data, items, group, path, metadata):
    n_points = items[f"{group}/NumPoints"]
    array = items[f"{group}/Array"]
    value_type, bytes_per_value = struct.unpack_from("<BI", data, array.start)
    if value_type != 0x0D or bytes_per_value != 8 or array.size != 5 + 8 * n_points:
        raise ValueError(f"{path.name}: line-scan heights are not stored as 64-bit floats as expected")
    stored = np.frombuffer(data, dtype="<f8", count=n_points, offset=array.start + 5)
    heights_um = stored * _in_micrometres(items[f"{group}/DataScale"])

    positions = items[f"{group}/PositionFunction"]
    if positions.type_name != "ArrayPosition1D":
        raise ValueError(f"{path.name}: positions stored as '{positions.type_name}', not supported yet")
    # content: a unit, a 64-bit count, then the positions (the last 8 x n_points bytes)
    symbol, units_per_si_unit = _read_unit(data, positions.start)
    first_position = positions.start + positions.size - 8 * n_points
    if struct.unpack_from("<Q", data, first_position - 8)[0] != n_points:
        raise ValueError(f"{path.name}: number of positions does not match NumPoints")
    stored_positions = np.frombuffer(data, dtype="<f8", count=n_points, offset=first_position)
    positions_um = stored_positions * _in_micrometres(_Quantity(1.0, symbol, units_per_si_unit))

    profile = pd.DataFrame({"position_um": positions_um, "height_um": heights_um})
    profile.attrs.update(format="Bruker OPDx line scan", source_file=str(path), metadata=metadata)
    return profile


def _read_text(data, position):
    """A 4-byte length followed by UTF-8 text; returns (text, position after it)."""
    length = struct.unpack_from("<I", data, position)[0]
    text = data[position + 4:position + 4 + length].decode("utf-8", errors="replace")
    return text, position + 4 + length


def _read_size(data, position):
    """1 byte telling how many bytes the size has (1, 2 or 4), then the size; returns (size, position after)."""
    size_formats = {1: "<B", 2: "<H", 4: "<I"}
    n_bytes = data[position]
    if n_bytes not in size_formats:
        raise ValueError(f"unexpected size field ({n_bytes} bytes) at byte {position}: file damaged or new variant")
    size = struct.unpack_from(size_formats[n_bytes], data, position + 1)[0]
    return size, position + 1 + n_bytes


def _read_unit(data, position):
    """A unit record: name, symbol, units per SI unit (+ bytes not needed); returns (symbol, units per SI unit)."""
    _name, position = _read_text(data, position)
    symbol, position = _read_text(data, position)
    units_per_si_unit = struct.unpack_from("<d", data, position)[0]
    return symbol, units_per_si_unit


def _in_micrometres(quantity):
    """Convert a stored length _Quantity to µm (checked against the file's own conversion factor)."""
    if quantity.unit_symbol not in LENGTH_UNITS_IN_UM:
        raise ValueError(f"unit '{quantity.unit_symbol}' is not a length unit this reader knows")
    um_per_unit = LENGTH_UNITS_IN_UM[quantity.unit_symbol]
    # the file says how many of its unit make one metre; that must agree with our table
    if not np.isclose(quantity.units_per_si_unit * um_per_unit, 1e6, rtol=1e-6):
        raise ValueError(f"unit '{quantity.unit_symbol}': stored factor {quantity.units_per_si_unit} "
                         "does not match a length unit")
    return quantity.value * um_per_unit


def _metadata(items):
    """Settings under /MetaData as a flat dict, e.g. {"MeasurementSettings/StylusForce (mg)": 1.0}."""
    metadata = {}
    for path, value in items.items():
        if not path.startswith("/MetaData/") or "/MeasurementDiagnostics/" in path:
            continue                    # skip data items and the computer's memory statistics
        key = path[len("/MetaData/"):]
        if isinstance(value, _Quantity):
            metadata[f"{key} ({value.unit_symbol})" if value.unit_symbol else key] = value.value
        elif not isinstance(value, _DataBlock):
            metadata[key] = value
    return metadata
