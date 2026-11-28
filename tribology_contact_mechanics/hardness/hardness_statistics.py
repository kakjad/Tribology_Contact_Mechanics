r"""
Hardness statistics: mean, standard deviation and 95 % confidence interval per group,
the Vickers number from the indentation hardness, a hardness map and a hardness
profile along a chosen direction. Works on any INDENT RESULTS table (read_anton_paar_txt,
or oliver_pharr_analysis of many curves) and on any of its columns.

HOW TO USE

    import pandas as pd
    from tribology_contact_mechanics.file_readers.anton_paar_txt import read_anton_paar_txt
    from tribology_contact_mechanics.hardness.hardness_statistics import (hardness_summary, vickers_from_indentation_hardness,
                                              hardness_profile, save_hardness_map_figure,
                                              save_hardness_profile_figure)

    results = pd.concat([read_anton_paar_txt(r"C:\path\to\your\Z30-UNP.TXT"),
                         read_anton_paar_txt(r"C:\path\to\your\Z30-SP.TXT")], ignore_index=True)
    print(hardness_summary(results, group_column="Group"))             # n, mean, SD, 95 % CI of H_IT
    print(hardness_summary(results, value_column="indentation_modulus_GPa", group_column="Group"))
    results["HV"] = vickers_from_indentation_hardness(results["hardness_GPa"])

    one_sample = results[results["Group"] == "Z30-SP"]
    save_hardness_map_figure(one_sample, r"C:\path\to\results\hardness_map")
    # along -x (180°), starting at the column of indents with the largest x
    print(hardness_profile(one_sample, direction_deg=180.0, bin_width_um=50.0))
    save_hardness_profile_figure(one_sample, r"C:\path\to\results\hardness_profile",
                                 direction_deg=180.0, bin_width_um=50.0)

WHAT IT CALCULATES
  hardness_summary: for each group, n (indents with a value), the mean, the sample
    standard deviation SD (n - 1 in the denominator) and the confidence interval of the
    mean, mean ± t SD / sqrt(n), where t is Student's t for n - 1 degrees of freedom
    (t = 2.776 for n = 5 at 95 %; Student, Biometrika 6 (1908) 1).
  vickers_from_indentation_hardness: HV = 0.0945 x H_IT with H_IT in MPa (= N/mm²), as
    in ISO 14577-1:2015. Where 0.0945 comes from: HV is the force in kgf over the contact
    SURFACE of the Vickers pyramid in mm² (ISO 6507-1), HV = F / (g_n A_s), g_n = 9.80665
    m/s²; H_IT is the force over the PROJECTED area A_p. For the Vickers pyramid (136°
    between opposite faces) A_s = A_p / sin(68°), so HV = sin(68°) / 9.80665 x H_IT(MPa)
    = 0.09455 x H_IT(MPa); ISO 14577-1 rounds this to 0.0945.
  hardness_profile: the distance of each indent along a direction in the x-y plane,
    d = (x - x0) cos(angle) + (y - y0) sin(angle), angle from the +x axis (0 = along x,
    90 = along y), measured from start_point_um (default: the first indent along that
    direction, so d starts at 0). With bin_width_um, indents at about the same distance
    (e.g. one row of a grid) are averaged: mean, SD and n per bin.
  save_hardness_map_figure: one coloured dot per indent at its x, y position.
  save_hardness_profile_figure: the profile, with SD error bars when binned.

NOTES
  - Anton Paar's exported HVIT is NOT 0.0945 x HIT but 0.0926 x HIT: it divides the force
    by the contact surface of the Berkovich tip itself, A_s = A_p / sin(65.27°), giving
    sin(65.27°) / 9.80665 = 0.0926 (checked on all 368 IN625 indents). Both are
    "Vickers-like" numbers; say which one you report.
  - HV from H_IT is a conversion, not a Vickers test: the elastic recovery and pile-up of
    a real Vickers indent are not the same as in instrumented indentation.
  - The confidence interval describes the uncertainty of the MEAN from scatter between
    indents only; systematic errors (area function, compliance, beta) are not in it.
  - Map positions are stage coordinates. By default the map starts at the lower-left
    indent (relative_positions=True); the stage axes may be mirrored with respect to
    an optical image of the sample.
"""

import matplotlib
matplotlib.use("Agg")                       # draw to files only; works without a screen
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from tribology_contact_mechanics.shared_figures.figures import save_figure_png_and_tif, save_scatter_map_figure
from tribology_contact_mechanics.shared_figures.journal_style import LINE_COLORS, PANEL_SIZE_IN, apply_journal_style

VICKERS_FACTOR_ISO_14577 = 0.0945      # HV per MPa of H_IT (see WHAT IT CALCULATES)
AXIS_LABELS = {"hardness_GPa": "Hardness (GPa)", "indentation_modulus_GPa": "Indentation modulus (GPa)",
               "reduced_modulus_GPa": "Reduced modulus (GPa)", "HV": "Vickers hardness (HV)"}


def hardness_summary(results, value_column="hardness_GPa", group_column=None, confidence=0.95):
    """n, mean, SD and confidence interval (Student's t) of one column, one row per group."""
    groups = results.groupby(group_column, sort=False) if group_column else [("all indents", results)]
    rows = []
    for name, group in groups:
        values = group[value_column].to_numpy(dtype=float)
        values = values[np.isfinite(values)]          # NaN = no result for that indent
        n = len(values)
        mean = values.mean() if n > 0 else np.nan
        if n > 1:
            standard_deviation = values.std(ddof=1)   # sample SD: n - 1 in the denominator
            t_value = stats.t.ppf((1 + confidence) / 2, n - 1)
            half_width = t_value * standard_deviation / np.sqrt(n)
        else:
            standard_deviation = half_width = np.nan  # one value has no scatter
        rows.append({group_column or "group": name, "quantity": value_column, "n": n, "mean": mean,
                     "standard_deviation": standard_deviation,
                     "confidence_interval_low": mean - half_width,
                     "confidence_interval_high": mean + half_width,
                     "confidence_interval_half_width": half_width})
    summary = pd.DataFrame(rows)
    summary.attrs = {"confidence": confidence, "value_column": value_column}
    return summary


def vickers_from_indentation_hardness(hardness_GPa):
    """Vickers hardness number HV from H_IT in GPa (a number, numpy array or pandas column)."""
    return VICKERS_FACTOR_ISO_14577 * hardness_GPa * 1000.0       # GPa -> MPa (N/mm²)


def hardness_profile(results, direction_deg=0.0, start_point_um=None, value_column="hardness_GPa",
                     bin_width_um=None):
    """Value against distance along a direction: one row per indent, or per distance bin.

    Returns a DataFrame distance_um, mean, standard_deviation, n (sorted by distance).
    """
    angle = np.radians(direction_deg)
    x = results["x_um"].to_numpy(dtype=float)
    y = results["y_um"].to_numpy(dtype=float)
    values = results[value_column].to_numpy(dtype=float)
    keep = np.isfinite(x) & np.isfinite(y) & np.isfinite(values)
    x, y, values = x[keep], y[keep], values[keep]

    x0, y0 = start_point_um if start_point_um is not None else (0.0, 0.0)
    distance = (x - x0) * np.cos(angle) + (y - y0) * np.sin(angle)
    if start_point_um is None:
        distance = distance - distance.min()          # start at the first indent along the direction

    if bin_width_um is None:
        profile = pd.DataFrame({"distance_um": distance, "mean": values,
                                "standard_deviation": np.nan, "n": 1})
    else:
        # indents within half a bin of the same multiple of bin_width_um are averaged
        bin_centre = np.round(distance / bin_width_um) * bin_width_um
        table = pd.DataFrame({"distance_um": bin_centre, "value": values})
        profile = table.groupby("distance_um")["value"].agg(
            mean="mean", standard_deviation=lambda v: v.std(ddof=1), n="count").reset_index()
    profile = profile.sort_values("distance_um", ignore_index=True)
    profile.attrs = {"value_column": value_column, "direction_deg": direction_deg,
                     "bin_width_um": bin_width_um}
    return profile


def save_hardness_map_figure(results, path, value_column="hardness_GPa", colorbar_label=None,
                             relative_positions=True, value_limits=None, title=None):
    """Save one coloured dot per indent at its x, y position (PNG + TIFF); returns the files."""
    keep = results[value_column].notna() & results["x_um"].notna() & results["y_um"].notna()
    x = results.loc[keep, "x_um"].to_numpy(dtype=float)
    y = results.loc[keep, "y_um"].to_numpy(dtype=float)
    if relative_positions:                # start the axes at the lower-left indent
        x, y = x - x.min(), y - y.min()
    return save_scatter_map_figure(x, y, results.loc[keep, value_column].to_numpy(dtype=float), path,
                                   colorbar_label or AXIS_LABELS.get(value_column, value_column),
                                   title=title, value_limits=value_limits)


def save_hardness_profile_figure(results, path, direction_deg=0.0, start_point_um=None,
                                 value_column="hardness_GPa", bin_width_um=None, y_label=None,
                                 x_label="Distance (µm)", y_limits=None, title=None):
    """Save the hardness profile along a direction (PNG + TIFF), SD error bars when binned; returns the files."""
    profile = hardness_profile(results, direction_deg, start_point_um, value_column, bin_width_um)
    apply_journal_style()
    fig, ax = plt.subplots(figsize=(PANEL_SIZE_IN, PANEL_SIZE_IN))
    if bin_width_um is None:
        ax.plot(profile["distance_um"], profile["mean"], linestyle="none", marker="o",
                color=LINE_COLORS[1])
    else:
        ax.errorbar(profile["distance_um"], profile["mean"], yerr=profile["standard_deviation"],
                    marker="o", color=LINE_COLORS[1], ecolor="black", elinewidth=1.5, capsize=3)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label or AXIS_LABELS.get(value_column, value_column))
    if y_limits:
        ax.set_ylim(*y_limits)
    if title:
        ax.set_title(title)
    return save_figure_png_and_tif(fig, path)
