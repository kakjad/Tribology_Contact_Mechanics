r"""
Quality checks for indentation results: indents that did not test dense material, indents
too close to a specimen edge, the edge effect along lines of indents that start at an edge,
and the pile-up ratio from an optically measured contact area. Every function takes an
INDENT RESULTS table (tribology_contact_mechanics/file_readers/__init__.py), e.g. from read_anton_paar_txt or
oliver_pharr_analysis, and returns a copy with added columns (or a small result).

HOW TO USE

    import numpy as np
    from tribology_contact_mechanics.file_readers.anton_paar_txt import read_anton_paar_txt
    from tribology_contact_mechanics.indentation.indent_checks import (flag_invalid_indents, flag_indents_near_edge,
                                           edge_effect_test, pile_up_ratio)

    results = read_anton_paar_txt(r"C:\path\to\your\Z30-SP.TXT")

    # 1. deeper than 1.5 x the median depth, or E_IT below 140 GPa (YOUR limits, see below)
    results = flag_invalid_indents(results, max_depth_factor=1.5, min_modulus_GPa=140.0)
    print(results.loc[~results["valid"], ["Measurement", "max_depth_nm", "indentation_modulus_GPa"]])

    # 2. distance from a straight edge. Either an edge parallel to the stage y axis at x = 17 064 µm:
    results = flag_indents_near_edge(results, edge_x_um=17064.0)
    #    or an edge through two points (x1, y1) and (x2, y2), e.g. read on the instrument's microscope:
    results = flag_indents_near_edge(results, edge_x_um=(17082.0, 17054.0), edge_y_um=(37870.0, 38470.0))
    print(results.loc[results["near_edge"], ["Measurement", "distance_from_edge_um",
                                             "distance_in_indent_sizes"]])

    # 3. lines of indents that start at the edge; here the edge is at the largest stage x
    test = edge_effect_test(results, edge_side="max x")
    print(test["per_line"])
    print(test["median_relative_change_percent"], test["p_value"])

    # 4. pile-up: optically measured contact areas, µm², one per row of results (NaN = not measured)
    optical_area_um2 = np.full(len(results), np.nan)
    optical_area_um2[1] = 246.6                       # the second indent, outlined on its image
    results = pile_up_ratio(optical_area_um2, results)
    print(results[["Measurement", "pile_up_ratio", "hardness_GPa", "optical_hardness_GPa"]].head(3))

WHAT IT CALCULATES
  flag_invalid_indents: an indent that lands in a pore, a crack or on a loose particle goes
    much deeper under the same load and gives a far too low modulus. Flagged (True):
      too_deep          max_depth_nm > max_depth_factor x the median max_depth_nm
                        (of the whole table, or of each group with group_column)
      modulus_too_low   modulus_column (default indentation_modulus_GPa) < min_modulus_GPa
      no_result         depth or modulus missing (NaN)
      valid             none of the three (True = keep the indent)
    plus depth_to_median_ratio, to look at the spread before choosing the limits.
    Both limits are required: they depend on your material and load (see NOTES).

  flag_indents_near_edge: the perpendicular distance of each indent (x_um, y_um) from a
    straight edge, given as x = edge_x_um, or as the line through two points. Indent size
    (indent_size_um) from the contact depth hc of an ideal Berkovich tip: the projected
    contact area is A = 24.5 hc² (Oliver & Pharr, J. Mater. Res. 7 (1992) 1564), an
    equilateral triangle of side a = sqrt(4 A / sqrt(3)) = 7.52 hc. The size used here is
    the diameter of the smallest circle around that triangle, 2 a / sqrt(3) = 8.69 hc,
    because that is how ISO 14577-1:2015 defines the "indentation diameter" of a
    non-circular impression, and its spacing rules are written in that diameter.
    ISO 14577-1 asks for indents at least 3 indentation diameters away from free surfaces
    and interfaces (and at least 5 diameters from each other), hence the default
    minimum_distance_in_indent_sizes = 3. Added: distance_from_edge_um, indent_size_um,
    distance_in_indent_sizes, near_edge (True = closer than the minimum).

  edge_effect_test: a free edge adds a structural compliance in series with the contact
    (Jakes & Stone, Philos. Mag. 91 (2011) 1387), so an indent next to the edge gives a
    LOWER apparent modulus, whatever the hardness profile. For lines of indents that start
    at the edge:
    1. Lines: the indents are grouped by their position ACROSS the lines (y for an edge at
       min x / max x); a gap larger than line_tolerance_um starts a new line (default: half
       the median distance between neighbouring indents).
    2. In each line the indents are numbered from the edge (position_in_line 0 = nearest
       the edge side you name with edge_side, "min x", "max x", "min y" or "max y").
    3. Per line: the value (default indentation_modulus_GPa) of the first indent and the
       median of the same line from reference_from_position on (default 2: position 1 is
       left out, as in the source analysis, because it may still feel the edge).
    4. Paired Wilcoxon signed-rank test (Wilcoxon, Biometrics Bulletin 1 (1945) 80;
       scipy.stats.wilcoxon, two-sided, exact for small n) of first vs reference over the
       lines: does the first indent differ systematically from the rest of its line?
    Returns a dict: per_line (table), lines_tested, lines_lower_at_first_indent,
    median_difference (first - reference, units of value_column),
    median_relative_change_percent, wilcoxon_statistic, p_value,
    smallest_possible_p_value (= 2 / 2^n: with n lines, a p below this cannot occur),
    value_column, and indents (the table with line_number, position_in_line and
    distance_along_line_um added).

  pile_up_ratio: Oliver-Pharr finds the contact area from the depth, so material piled up
    around the indenter is missed and the area is underestimated (up to 60 % for large
    pile-up: Bolshakov & Pharr, J. Mater. Res. 13 (1998) 1049). Tsui, Oliver & Pharr
    (J. Mater. Res. 11 (1996) 752) compared optically measured contact areas with the
    Oliver-Pharr areas and showed that the apparent stress dependence of the modulus came
    from this underestimated area. Added columns:
      oliver_pharr_area_um2          A_OP = max_load_mN / hardness_GPa (mN / GPa = µm²)
      optical_area_um2               your measured area
      pile_up_ratio                  A_optical / A_OP (> 1: pile-up, < 1: sink-in)
      optical_hardness_GPa           max_load_mN / A_optical
      optical_reduced_modulus_GPa    Er sqrt(A_OP / A_optical) (Er is proportional to S / sqrt(A))

NOTES
  - Choosing max_depth_factor: under a fixed load H ~ F / h², so a depth f times the median
    means a hardness about f² times lower. Take f above sqrt(H_highest / H_lowest) of the
    REAL variation in your sample (e.g. a peened gradient 5.8 -> 3.7 GPa needs f > 1.25),
    and look at depth_to_median_ratio first; f = 1.5 (H 2.25 x lower) was used for IN625.
  - Choosing min_modulus_GPa: the modulus hardly changes with cold work or residual stress,
    and the indentation modulus of a cubic metal varies with grain orientation much less
    than its Young's modulus (Vlassak & Nix, J. Mech. Phys. Solids 42 (1994) 1223). Take a
    value clearly below the LOWEST genuine values of your material, check the histogram,
    and use the same column the limit is meant for (E_IT, Er or Anton Paar's "E* (O&P)").
  - The ISO rule was checked from excerpts of ISO 14577-1:2015 (and the 2026 edition), not
    the full text; quote the clause from your own copy. 3 diameters is a minimum: the
    edge compliance lowers the measured stiffness, and so the modulus, directly. In the
    AM IN625 grids the indents at 0.8-2.0 sizes had a 6-26 % lower modulus, and in one of
    four grids the next indent (4.2-4.6 sizes) was still about 10 % low. Pile-up makes the
    real impression larger than 8.69 hc (by sqrt(pile_up_ratio)). indent_size_um is for a
    Berkovich tip only (a cube corner or a sphere makes a different impression).
  - The edge position must be in stage coordinates. Reading it on the instrument's
    microscope only works if the microscope-to-indenter offset is calibrated (check on one
    imaged indent). An indent that lies on the other side of the edge gives a warning.
  - edge_effect_test: give ONE grid at a time (one file / one sample). Indents marked
    valid == False by flag_invalid_indents are left out (but keep their position number,
    so the first indent of a line is never replaced by the second). With 5 lines or fewer,
    p < 0.05 is impossible. If the first indent is also the first one MADE in each line,
    the test cannot separate the edge from "first in the line" effects (no earlier
    neighbour, stage settling after the long move back): run it on a control grid made the
    same way far from any edge. Lines must run along a stage axis.
  - pile_up_ratio: the optical area is the RESIDUAL impression after unloading, the O-P
    area is under load; for metals the lateral recovery is small, for ceramics and
    polymers it is not. The area must come from the same indents, in the same row order.
"""

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

NM_PER_UM = 1000.0                   # contact depths are in nm, positions in µm
# ideal Berkovich: A = 24.5 hc² (Oliver & Pharr 1992), an equilateral triangle of side a
BERKOVICH_AREA_PER_CONTACT_DEPTH_SQUARED = 24.5
BERKOVICH_TRIANGLE_SIDE_PER_CONTACT_DEPTH = np.sqrt(4 * BERKOVICH_AREA_PER_CONTACT_DEPTH_SQUARED / np.sqrt(3))
# diameter of the circle through the three corners (the smallest circle around the triangle)
BERKOVICH_INDENT_SIZE_PER_CONTACT_DEPTH = 2 * BERKOVICH_TRIANGLE_SIDE_PER_CONTACT_DEPTH / np.sqrt(3)
# edge_side: (stage coordinate along the lines, +1 if the edge is at its largest value, -1 if smallest)
EDGE_SIDES = {"min x": ("x_um", -1), "max x": ("x_um", +1), "min y": ("y_um", -1), "max y": ("y_um", +1)}
PLAUSIBLE_PILE_UP_RATIO = (0.5, 2.5)  # outside: usually a wrong image scale or outline (see pile_up_ratio)


def flag_invalid_indents(results, max_depth_factor, min_modulus_GPa, modulus_column="indentation_modulus_GPa",
                         group_column=None):
    """Mark indents much deeper than the median or with too low a modulus; returns a copy with
    depth_to_median_ratio, too_deep, modulus_too_low, no_result and valid (True = keep) added.
    """
    if not max_depth_factor > 1:
        raise ValueError("max_depth_factor is a multiple of the median depth and must be larger than 1")
    flagged = results.copy()
    depth = flagged["max_depth_nm"].astype(float)
    modulus = flagged[modulus_column].astype(float)
    if group_column is None:
        median_depth = depth.median()
    else:
        median_depth = depth.groupby(flagged[group_column]).transform("median")   # one median per group
    flagged["depth_to_median_ratio"] = depth / median_depth
    flagged["too_deep"] = flagged["depth_to_median_ratio"] > max_depth_factor
    flagged["modulus_too_low"] = modulus < min_modulus_GPa
    flagged["no_result"] = depth.isna() | modulus.isna()
    flagged["valid"] = ~(flagged["too_deep"] | flagged["modulus_too_low"] | flagged["no_result"])
    flagged.attrs = {**results.attrs, "invalid_indent_limits": {
        "max_depth_factor": max_depth_factor, "min_modulus_GPa": min_modulus_GPa,
        "modulus_column": modulus_column, "group_column": group_column}}
    return flagged


def flag_indents_near_edge(results, edge_x_um, minimum_distance_in_indent_sizes=3.0, edge_y_um=None):
    """Distance of each indent from a straight edge, in µm and in indent sizes; returns a copy with
    distance_from_edge_um, indent_size_um, distance_in_indent_sizes and near_edge added.

    edge_x_um alone:                          the edge is the line x = edge_x_um (parallel to y)
    edge_x_um=(x1, x2), edge_y_um=(y1, y2):   the edge is the line through (x1, y1) and (x2, y2)
    """
    (x1, y1), (x2, y2) = _two_points_on_edge(edge_x_um, edge_y_um)
    x = results["x_um"].to_numpy(dtype=float)
    y = results["y_um"].to_numpy(dtype=float)
    # distance of a point from the line through two points = cross product / length of the line;
    # its sign tells on which side of the line the point lies
    edge_length = np.hypot(x2 - x1, y2 - y1)
    signed_distance = ((x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)) / edge_length
    if (signed_distance > 0).any() and (signed_distance < 0).any():
        warnings.warn("Some indents lie on one side of the edge you gave and some on the other: check the "
                      "edge position (it must be in stage coordinates, like x_um and y_um).", stacklevel=2)

    flagged = results.copy()
    flagged["distance_from_edge_um"] = np.abs(signed_distance)
    flagged["indent_size_um"] = (BERKOVICH_INDENT_SIZE_PER_CONTACT_DEPTH
                                 * flagged["contact_depth_nm"].astype(float) / NM_PER_UM)
    flagged["distance_in_indent_sizes"] = flagged["distance_from_edge_um"] / flagged["indent_size_um"]
    # an indent without a contact depth (no result) has no size and is not flagged
    flagged["near_edge"] = flagged["distance_in_indent_sizes"] < minimum_distance_in_indent_sizes
    flagged.attrs = {**results.attrs, "edge": {
        "point_1_um": (x1, y1), "point_2_um": (x2, y2),
        "minimum_distance_in_indent_sizes": minimum_distance_in_indent_sizes,
        "indent_size": f"{BERKOVICH_INDENT_SIZE_PER_CONTACT_DEPTH:.3f} x contact depth (ideal Berkovich, "
                       "diameter of the circle around the impression, ISO 14577-1)"}}
    return flagged


def edge_effect_test(results, edge_side, value_column="indentation_modulus_GPa", reference_from_position=2,
                     line_tolerance_um=None):
    """First indent of each line (at the edge) vs the median of the rest of its line, over all lines:
    paired Wilcoxon signed-rank test. Returns a dict (see the module docstring).

    edge_side: where the edge is in stage coordinates: "min x", "max x", "min y" or "max y"
    """
    if edge_side not in EDGE_SIDES:
        raise ValueError(f"edge_side must be one of {list(EDGE_SIDES)}, not {edge_side!r}")
    if reference_from_position < 1:
        raise ValueError("reference_from_position must be 1 or more (0 is the first indent itself)")
    along_column, edge_direction = EDGE_SIDES[edge_side]
    across_column = "y_um" if along_column == "x_um" else "x_um"
    indents = _number_indents_in_lines(results, along_column, across_column, edge_direction, line_tolerance_um)
    _note_if_stage_moved_along_other_axis(results, along_column, across_column)

    values = indents[value_column].astype(float)
    if "valid" in indents:                       # from flag_invalid_indents: invalid indents are left out
        values = values.where(indents["valid"].astype(bool))
    per_line = _compare_first_indent_with_rest(indents, values, reference_from_position, across_column)

    tested = per_line[per_line["tested"]]
    n_lines = len(tested)
    if n_lines == 0:
        raise ValueError("No line has both a first indent and reference indents with a value.")
    smallest_possible_p = min(1.0, 2.0 / 2 ** n_lines)     # two-sided, all lines on the same side
    if smallest_possible_p > 0.05:
        warnings.warn(f"Only {n_lines} lines: the smallest possible p-value is {smallest_possible_p:.3g}, "
                      "so the test cannot reach p < 0.05.", stacklevel=2)
    wilcoxon = stats.wilcoxon(tested["first_indent_value"], tested["reference_median"])
    return {
        "per_line": per_line,
        "lines_tested": n_lines,
        "lines_lower_at_first_indent": int((tested["difference"] < 0).sum()),
        "median_difference": float(tested["difference"].median()),
        "median_relative_change_percent": float(tested["relative_change_percent"].median()),
        "wilcoxon_statistic": float(wilcoxon.statistic),
        "p_value": float(wilcoxon.pvalue),
        "smallest_possible_p_value": smallest_possible_p,
        "value_column": value_column,
        "indents": indents,
    }


def pile_up_ratio(optical_area_um2, results):
    """Optical / Oliver-Pharr contact area and the hardness and reduced modulus with the optical area;
    returns a copy with oliver_pharr_area_um2, optical_area_um2, pile_up_ratio, optical_hardness_GPa
    and optical_reduced_modulus_GPa added.

    optical_area_um2: one area (µm²) per row of results, in the same order; NaN = not measured
    """
    optical = np.atleast_1d(np.asarray(optical_area_um2, dtype=float))
    if optical.shape != (len(results),):
        raise ValueError(f"optical_area_um2 has {optical.size} values but results has {len(results)} rows: "
                         "give one area per row (NaN for indents you did not measure).")
    checked = results.copy()
    # Oliver-Pharr area from the table itself, H = Fmax / A, so A = Fmax / H; mN / GPa = µm²
    checked["oliver_pharr_area_um2"] = checked["max_load_mN"].astype(float) / checked["hardness_GPa"].astype(float)
    checked["optical_area_um2"] = optical
    checked["pile_up_ratio"] = checked["optical_area_um2"] / checked["oliver_pharr_area_um2"]
    checked["optical_hardness_GPa"] = checked["max_load_mN"].astype(float) / checked["optical_area_um2"]  # mN/µm² = GPa
    # Er = sqrt(pi) / (2 beta) x S / sqrt(A): same S and beta, optical area instead of A_OP
    checked["optical_reduced_modulus_GPa"] = (checked["reduced_modulus_GPa"].astype(float)
                                              / np.sqrt(checked["pile_up_ratio"]))
    ratio = checked["pile_up_ratio"]
    implausible = ratio.notna() & ~ratio.between(*PLAUSIBLE_PILE_UP_RATIO)
    if implausible.any():
        warnings.warn(f"{int(implausible.sum())} indents have an optical area below "
                      f"{PLAUSIBLE_PILE_UP_RATIO[0]} or above {PLAUSIBLE_PILE_UP_RATIO[1]} times the Oliver-Pharr "
                      "area: check the image scale (µm² per pixel) and the outline of the impression.",
                      stacklevel=2)
    return checked


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _two_points_on_edge(edge_x_um, edge_y_um):
    """Two points ((x1, y1), (x2, y2)) on the edge line, from the arguments of flag_indents_near_edge."""
    if edge_y_um is None:
        if np.ndim(edge_x_um) != 0:
            raise ValueError("edge_x_um has more than one value: give edge_y_um too (two points on the edge), "
                             "or a single x for an edge parallel to the y axis.")
        x = float(edge_x_um)
        return (x, 0.0), (x, 1.0)                     # two points of the line x = edge_x_um
    x_values = np.asarray(edge_x_um, dtype=float)
    y_values = np.asarray(edge_y_um, dtype=float)
    if x_values.shape != (2,) or y_values.shape != (2,):
        raise ValueError("For an edge through two points give edge_x_um=(x1, x2) and edge_y_um=(y1, y2).")
    if x_values[0] == x_values[1] and y_values[0] == y_values[1]:
        raise ValueError("The two points on the edge are the same point.")
    return (x_values[0], y_values[0]), (x_values[1], y_values[1])


def _number_indents_in_lines(results, along_column, across_column, edge_direction, line_tolerance_um):
    """Copy of results with line_number, position_in_line (0 = nearest the edge) and distance_along_line_um."""
    if not results.index.is_unique:
        raise ValueError("The row labels of the table are not unique (after pd.concat use ignore_index=True).")
    along = results[along_column].to_numpy(dtype=float)
    across = results[across_column].to_numpy(dtype=float)
    if not (np.isfinite(along).all() and np.isfinite(across).all()):
        raise ValueError("Some indents have no stage position (x_um, y_um); remove them first.")
    if line_tolerance_um is None:
        # half the typical distance between neighbouring indents: larger than the stage scatter
        # within a line, smaller than the distance between two lines
        line_tolerance_um = 0.5 * _median_nearest_neighbour_distance(along, across)
    if not line_tolerance_um > 0:
        raise ValueError("Many rows have the same stage position (e.g. all unloadings of one partial-unload "
                         "curve): keep one row per indent, or give line_tolerance_um.")

    # 1. lines: sort the across-line coordinate; a jump larger than the tolerance starts a new line
    order = np.argsort(across, kind="stable")
    new_line = np.diff(across[order]) > line_tolerance_um
    line_number = np.empty(len(across), dtype=int)
    line_number[order] = np.concatenate([[0], np.cumsum(new_line)])

    # 2. along each line, count from the edge: "distance from the edge end" grows away from the edge
    from_edge_end = -edge_direction * along
    indents = results.copy()
    indents["line_number"] = line_number
    indents["_from_edge_end"] = from_edge_end
    indents = indents.sort_values(["line_number", "_from_edge_end"], kind="stable")
    indents["position_in_line"] = indents.groupby("line_number").cumcount()
    line_start = indents.groupby("line_number")["_from_edge_end"].transform("min")
    indents["distance_along_line_um"] = indents["_from_edge_end"] - line_start

    steps = indents.groupby("line_number")["_from_edge_end"].diff()
    if (steps < line_tolerance_um).any():
        raise ValueError("Two indents of one line are at almost the same place. Is there more than one grid "
                         "in the table (run one grid at a time), or are the lines closer together than "
                         "line_tolerance_um?")
    starts = indents.groupby("line_number")["_from_edge_end"].min()
    late_lines = starts.index[starts > starts.min() + line_tolerance_um].tolist()
    if late_lines:
        warnings.warn(f"Lines {late_lines} start further from the edge than the others (a missing first "
                      "indent?): their first indent is not at the edge.", stacklevel=3)
    return indents.drop(columns="_from_edge_end").loc[results.index]      # back to the input row order


def _median_nearest_neighbour_distance(x, y):
    points = np.column_stack([x, y])
    distances, _ = cKDTree(points).query(points, k=2)      # column 0 is the point itself (distance 0)
    return float(np.median(distances[:, 1]))


def _note_if_stage_moved_along_other_axis(results, along_column, across_column):
    """Warn when, in acquisition order, the stage mostly stepped ACROSS the lines implied by edge_side."""
    along_steps = np.abs(np.diff(results[along_column].to_numpy(dtype=float)))
    across_steps = np.abs(np.diff(results[across_column].to_numpy(dtype=float)))
    smallest_step = 1.0                                      # µm: smaller moves are stage scatter
    if (across_steps > smallest_step).sum() > (along_steps > smallest_step).sum():
        warnings.warn(f"In acquisition order the stage stepped mostly along {across_column[0]}, but with this "
                      f"edge_side the lines run along {along_column[0]}. Check edge_side; the test uses lines "
                      "perpendicular to the edge.", stacklevel=3)


def _compare_first_indent_with_rest(indents, values, reference_from_position, across_column):
    """One row per line: first indent's value, median of the reference positions, difference."""
    rows = []
    for line_number, line in indents.groupby("line_number"):
        line_values = values.loc[line.index]
        first_value = line_values[line["position_in_line"] == 0].iloc[0]
        reference = line_values[line["position_in_line"] >= reference_from_position].dropna()
        reference_median = reference.median() if len(reference) else np.nan
        tested = bool(np.isfinite(first_value) and np.isfinite(reference_median))
        if not np.isfinite(first_value):
            note = "first indent has no (valid) value"
        elif not len(reference):
            note = f"no indent with a value from position {reference_from_position} on"
        else:
            note = ""
        rows.append({"line_number": line_number,
                     f"line_{across_column}": float(line[across_column].median()),
                     "indents_in_line": len(line),
                     "first_indent_row": line.index[line["position_in_line"] == 0][0],
                     "first_indent_value": first_value,
                     "reference_median": reference_median,
                     "reference_indents": len(reference),
                     "difference": first_value - reference_median,
                     "relative_change_percent": 100.0 * (first_value / reference_median - 1.0),
                     "tested": tested, "note": note})
    return pd.DataFrame(rows)
