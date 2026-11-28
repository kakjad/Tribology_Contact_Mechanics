r"""
Wear-scar size from a single surface profile (a 2-D cross-section of the scar):
level the profile on its unworn ends, then measure depth, width and the worn and
piled-up cross-section areas.

HOW TO USE

    from tribology_contact_mechanics.file_readers.dektak_csv import read_dektak_csv      # or read_opdx for a line scan
    from tribology_contact_mechanics.wear_scar.profiles import level_profile, scar_size, save_profile_figure

    profile = read_dektak_csv(r"C:\path\to\your\cross_section.csv")
    levelled = level_profile(profile)                 # straight line through the outer 10 % at each end
    size = scar_size(levelled)
    print(size["max_depth_um"], size["width_um"], size["worn_area_um2"], size["piled_up_area_um2"])
    save_profile_figure(levelled, r"C:\path\to\results\cross_section")   # -> .png and .tif

WHAT IT CALCULATES
  level_profile: the unworn surface is the REFERENCE. A straight line is fitted by
    least squares through the points of the two ends of the profile (end_length_um, or
    end_fraction of the profile length, at EACH end) and subtracted, so the unworn
    surface lies at height 0 and the scar is negative. The scar itself is not used for
    the fit, so it does not pull the line down. (Least-squares reference line through
    the unworn surface: the 2-D form of the least-squares reference of ISO 25178-3:2012
    and of ISO 4287:1997 for profiles.)
  scar_size, on a levelled profile:
    - the scar CORE is the run of points deeper than noise_threshold_um (default
      3 x the RMS roughness of the reference ends) around the deepest point;
    - the scar ZONE is the core plus rim_width_um on each side (catches the pile-up rims);
    - max_depth_um: deepest point below the reference line;
    - width_um: distance between the two points where the profile, walking outwards
      from the core, comes back up to the reference line (height 0);
    - worn_area_um2: area between the reference line and the profile where the profile
      is BELOW it, inside the zone (trapezoid rule);
    - piled_up_area_um2: area where the profile is ABOVE the reference line, inside the zone;
    - net_area_um2 = worn - piled-up.
  ASTM G133-05(2016) (linearly reciprocating ball-on-flat sliding wear) calculates wear
  volumes from such dimensional changes of the flat; the worn cross-section area of a
  profile is the 2-D measure of it.

NOTES
  - The ends must be UNWORN and free of pile-up: check the figure and
    attrs["levelling"]["reference_rms_um"], which should be close to the roughness of
    the unworn surface (0.1-0.3 µm for the IN625 cross-sections). A much larger value
    means the ends reach into the scar, its pile-up or debris: pass a shorter
    end_length_um. (IN625 RT and 350 °C scars are 1.0-1.3 mm wide in 1.5 mm profiles:
    15 % ends gave up to 3 µm rms there, 5 % ends 0.1-0.3 µm.)
  - width_um is measured where the profile returns to the reference line, so a shallow
    (sub-µm) worn zone around the scar counts as part of it (e.g. 700C-Z30-TR2).
  - Vision64 "Height Data" exports are often already levelled with two cursors; levelling
    again here only removes what is left of a tilt (harmless).
  - The worn area is only the area below the reference: material pushed up at the rims
    (piled_up_area_um2) is reported separately, never silently subtracted.
  - Points that were not measured (NaN) are left out (the trapezoid bridges the gap).
  - A single profile is one cut: the scar depth changes along the track, so measure
    several cuts (or use tribology_contact_mechanics.wear_scar.wear_volume on a 3-D map) before quoting a volume.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tribology_contact_mechanics.shared_figures.figures import save_figure_png_and_tif
from tribology_contact_mechanics.shared_figures.journal_style import LINE_COLORS, PANEL_SIZE_IN, apply_journal_style

# heights closer to 0 than this (µm) are rounding errors of the levelling (~1e-15 µm), not "below 0"
ROUNDING_UM = 1e-9


def level_profile(profile, end_length_um=None, end_fraction=0.10):
    """Subtract the least-squares line through both unworn ends; returns a new DataFrame.

    profile:        DataFrame with position_um and height_um (from read_dektak_csv / read_opdx)
    end_length_um:  length of each end used as reference, µm (overrides end_fraction)
    end_fraction:   fraction of the profile length used at EACH end (default 0.10)
    """
    position = profile["position_um"].to_numpy(dtype=float)
    height = profile["height_um"].to_numpy(dtype=float)
    if end_length_um is None:
        end_length_um = end_fraction * (position.max() - position.min())
    in_ends = (position <= position.min() + end_length_um) | (position >= position.max() - end_length_um)
    usable = in_ends & np.isfinite(height)
    if usable.sum() < 3:
        raise ValueError("fewer than 3 measured points in the reference ends; use longer ends")

    slope, intercept = np.polyfit(position[usable], height[usable], deg=1)     # least-squares line
    reference_line = intercept + slope * position
    levelled = profile.copy()
    levelled["height_um"] = height - reference_line
    residuals = levelled["height_um"].to_numpy()[usable]
    levelled.attrs = dict(profile.attrs)
    levelled.attrs["levelling"] = {
        "method": "least-squares line through both ends",
        "end_length_um": float(end_length_um),
        "slope_um_per_um": float(slope),
        "intercept_um": float(intercept),
        "reference_rms_um": float(np.sqrt(np.mean(residuals ** 2))),    # roughness of the unworn ends
    }
    return levelled


def scar_size(levelled_profile, noise_threshold_um=None, rim_width_um=100.0):
    """Depth, width, worn and piled-up areas of the scar in a LEVELLED profile (dict of numbers).

    noise_threshold_um:  depth that counts as worn when finding the scar core
                         (default 3 x the RMS roughness of the reference ends)
    rim_width_um:        the areas are summed over the core plus this length on each side, µm
    """
    if "levelling" not in levelled_profile.attrs:
        raise ValueError("level the profile first: levelled = level_profile(profile)")
    position = levelled_profile["position_um"].to_numpy(dtype=float)
    height = levelled_profile["height_um"].to_numpy(dtype=float)
    measured = np.isfinite(height)
    position, height = position[measured], height[measured]      # leave out points that were not measured
    if noise_threshold_um is None:
        noise_threshold_um = 3.0 * levelled_profile.attrs["levelling"]["reference_rms_um"]

    deepest = int(np.argmin(height))
    if not height[deepest] < -noise_threshold_um:
        raise ValueError("no point is deeper than the noise threshold: no scar found in this profile")
    core_start, core_end = _run_around(height < -noise_threshold_um, deepest)
    left_edge_um, right_edge_um = _zero_crossings(position, height, core_start, core_end)

    in_zone = (position >= position[core_start] - rim_width_um) & (position <= position[core_end] + rim_width_um)
    zone_position, zone_height = position[in_zone], height[in_zone]
    worn_area = np.trapezoid(np.clip(-zone_height, 0, None), zone_position)
    piled_up_area = np.trapezoid(np.clip(zone_height, 0, None), zone_position)
    return {
        "max_depth_um": float(-height[deepest]),
        "deepest_point_position_um": float(position[deepest]),
        "width_um": float(right_edge_um - left_edge_um),
        "scar_left_edge_um": float(left_edge_um),
        "scar_right_edge_um": float(right_edge_um),
        "worn_area_um2": float(worn_area),
        "piled_up_area_um2": float(piled_up_area),
        "net_area_um2": float(worn_area - piled_up_area),
        "max_pile_up_height_um": float(max(np.max(zone_height), 0.0)),
        "noise_threshold_um": float(noise_threshold_um),
    }


def save_profile_figure(profiles, path, curve_labels=None, position_in_mm=True, y_label="Height (µm)",
                        x_limits=None, y_limits=None, title=None):
    """Save one or more profiles as the paper's cross-section plot (6 x 3 in, PNG + TIFF); returns the files.

    profiles:  one DataFrame (position_um, height_um) or a list of them
    """
    if isinstance(profiles, pd.DataFrame):
        profiles = [profiles]
    curve_labels = curve_labels or [None] * len(profiles)
    apply_journal_style()
    # 6 x 3 inches, the size of the paper's WearTrackCrossSection.py figures
    fig, ax = plt.subplots(figsize=(1.2 * PANEL_SIZE_IN, 0.6 * PANEL_SIZE_IN))
    for number, (profile, label) in enumerate(zip(profiles, curve_labels)):
        position = profile["position_um"] / 1000.0 if position_in_mm else profile["position_um"]
        colour = LINE_COLORS[(2 + number) % len(LINE_COLORS)]       # first curve crimson, as in the paper
        ax.plot(position, profile["height_um"], color=colour, label=label)
    ax.axhline(0, color="black", linewidth=1, linestyle="-.")      # the reference (unworn surface)
    ax.set_xlabel("Position (mm)" if position_in_mm else "Position (µm)")
    ax.set_ylabel(y_label)
    if x_limits:
        ax.set_xlim(*x_limits)
    if y_limits:
        ax.set_ylim(*y_limits)
    if title:
        ax.set_title(title)
    if any(curve_labels):
        ax.legend()
    return save_figure_png_and_tif(fig, path)


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _run_around(is_inside, index):
    """First and last index of the run of True values in is_inside that contains `index`."""
    start, end = index, index
    while start > 0 and is_inside[start - 1]:
        start -= 1
    while end < len(is_inside) - 1 and is_inside[end + 1]:
        end += 1
    return start, end


def _zero_crossings(position, height, core_start, core_end):
    """Positions where the profile comes back up to 0, walking outwards from the core (interpolated)."""
    below = height < -ROUNDING_UM
    left = core_start
    while left > 0 and below[left - 1]:
        left -= 1
    right = core_end
    while right < len(height) - 1 and below[right + 1]:
        right += 1
    left_edge = _crossing(position, height, left - 1, left) if left > 0 else position[0]
    right_edge = _crossing(position, height, right, right + 1) if right < len(height) - 1 else position[-1]
    return left_edge, right_edge


def _crossing(position, height, i, j):
    """Position between points i and j where the straight line between them passes height 0."""
    if height[i] == height[j]:
        return position[j] if height[j] < 0 else position[i]
    return position[i] + (0.0 - height[i]) * (position[j] - position[i]) / (height[j] - height[i])
