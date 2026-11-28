r"""
Surface roughness of a profile (Ra, Rq, Rz, Rp, Rv, Rt, Rsk, Rku) or of a 3-D map
(Sa, Sq, Sz, Sp, Sv, Ssk, Sku), after removing the form (a least-squares line or plane)
and, if you give a cutoff, the waviness (the standard Gaussian filter).

HOW TO USE

    import pandas as pd
    from tribology_contact_mechanics.file_readers.opdx import read_opdx                  # read_dektak_csv for an exported profile
    from tribology_contact_mechanics.surface_roughness.roughness_parameters import (
        profile_roughness, areal_roughness, gaussian_roughness_filter,
        suggested_cutoff_um, save_roughness_profile_figure)

    scan = read_opdx(r"C:\path\to\your\roughness_map.OPDx")           # a 3-D map -> HeightMap
    print(areal_roughness(scan, cutoff_um=None))                       # plane removed, no filter
    print(areal_roughness(scan, cutoff_um=2500.0))                     # roughness surface, cutoff 2.5 mm

    # one stylus trace of the map as a profile (column 500 = the 501st trace)
    trace = pd.DataFrame({"position_um": scan.y_positions_um(), "height_um": scan.heights_um[:, 500]})
    first_guess = profile_roughness(trace, cutoff_um=800.0)            # ISO 4288: measure with a guess,
    cutoff_um = suggested_cutoff_um(first_guess["Ra_um"])             # pick the cutoff from that Ra,
    result = profile_roughness(trace, cutoff_um=cutoff_um)            # and measure again with it
    print(cutoff_um, result["Ra_um"], result["Rz_um"], result["number_of_sampling_lengths"])
    print(suggested_cutoff_um(result["Ra_um"]) == cutoff_um)          # True = the cutoff fits the result
    roughness, waviness = gaussian_roughness_filter(trace, cutoff_um)  # the two parts, as profiles
    save_roughness_profile_figure(trace, cutoff_um, r"C:\path\to\results\roughness_profile")  # .png + .tif

WHAT IT CALCULATES
  1. FORM REMOVAL: a least-squares straight line (profile) or plane z = a + b x + c y (map)
     through all measured points is subtracted (the primary profile of ISO 4287:1997; the
     F-operator of ISO 25178-2:2012 / ISO 25178-3:2012). For a map you may pass a
     reference_mask to fit the plane to part of the map only.
  2. WAVINESS AND ROUGHNESS, with the Gaussian filter of ISO 16610-21:2011 (profiles) and
     ISO 16610-61:2015 (maps). The waviness (the "mean line") at each point is a weighted
     mean of the heights around it, with the weights
         s(x) = exp(-pi (x / (alpha lambda_c))^2) / (alpha lambda_c),   alpha = sqrt(ln 2 / pi) = 0.4697,
     i.e. a normal distribution with standard deviation 0.1874 lambda_c (lambda_c = cutoff_um).
     A sine of wavelength L keeps the fraction exp(-pi (alpha lambda_c / L)^2) of its amplitude
     in the waviness: exactly 50 % when L = lambda_c. Roughness = form-removed heights - waviness.
     On a map the same filter runs along x and along y, each with its own step in µm (the
     2-D Gaussian of ISO 16610-61 is the product of the two). The weights are cut off one
     cutoff from the centre, where they are below 1e-6 of the centre weight. At the ends and
     next to missing (NaN) points the weights are rescaled to add up to 1 over the measured
     points the filter sees (the zero-order Gaussian regression filter: J. Brinkmann,
     H. Bodschwinna, H.-W. Lemke, Int. J. Mach. Tools Manuf. 41 (2001) 2153-2161; Vision64's
     "Gaussian Regression Filter, order 0"), so the waviness is defined right up to the edges.
  3. PROFILE PARAMETERS (definitions of ISO 4287:1997, averaging rule of ISO 4288:1996):
     With a cutoff, HALF A CUTOFF IS LEFT OUT AT EACH END (there the filter sees only one
     side; ISO 4288 / ISO 3274 measure a longer "traversing length" for this). The rest is cut
     into as many whole sampling lengths as fit (each lambda_c long, i.e. lambda_c / point
     spacing points, rounded), starting right after the left-out end (ISO 4288 standard: 5);
     a remainder shorter than one sampling length at the far end is not used. The evaluation
     length is the number of sampling lengths x lambda_c.
     In EACH sampling length, with Z = roughness height above (+) or below (-) the mean line:
       Ra = mean |Z|, Rq = sqrt(mean Z^2), Rsk = mean Z^3 / Rq^3, Rku = mean Z^4 / Rq^4,
       Rp = the highest peak, Rv = the deepest valley (a positive depth), Rz = Rp + Rv;
     each is then AVERAGED over the sampling lengths (ISO 4288).
       Rt = highest peak + deepest valley over the whole evaluation length.
     Without a cutoff (cutoff_um=None): no filter, nothing is left out and there is ONE sampling
     length, the whole profile. These are then the primary-profile parameters of ISO 4287
     (Pa, Pq, Pp, Pv, Pz = Pt, Psk, Pku), returned under the R names.
  4. AREAL PARAMETERS (ISO 25178-2:2012) over every measured point of the map: Sa = mean |z|,
     Sq = sqrt(mean z^2), Ssk = mean z^3 / Sq^3, Sku = mean z^4 / Sq^4, Sp = the highest point,
     Sv = the depth of the lowest point (positive), Sz = Sp + Sv (the maximum height; not the
     older "ten-point" Sz). Every point stands for the same area (x_step x y_step), so these
     means are the area integrals of the standard, also when the steps differ.
  Heights are measured from the reference line / plane / mean line, as in the standards, and
  the moments divide by the number of points; Gaussian (normally distributed) heights give
  Rsk = Ssk = 0 and Rku = Sku = 3.
  Background: E.S. Gadelmawla, M.M. Koura, T.M.A. Maksoud, I.M. Elewa, H.H. Soliman, Roughness
  parameters, J. Mater. Process. Technol. 123 (2002) 133-145; J. Raja, B. Muralikrishnan, S. Fu,
  Recent advances in separation of roughness, waviness and form, Precis. Eng. 26 (2002) 222-235;
  R. Leach (ed.), Characterisation of Areal Surface Texture, Springer, Berlin, 2013.

NOTES
  - CHOOSE THE CUTOFF FROM THE ROUGHNESS (suggested_cutoff_um, ISO 4288) and always quote it
    with the values. A cutoff far below the suggested one counts most of the roughness as
    "waviness": on stylus maps with Sa 2-20 µm (where ISO 4288 asks for 0.8-8 mm) a 0.08 mm
    cutoff gave Sa 3-7 times lower than with the ISO cutoff or unfiltered, e.g. 0.28 µm instead of
    1.59 µm (ISO cutoff 0.8 mm) or 1.89 µm (unfiltered) for a wrought surface.
    Such values are not the standard roughness.
  - ISO 4287 / ISO 4288 (used here) evaluate Ra, Rq, Rsk and Rku in each sampling length and
    average them; the newer ISO 21920-2:2021 evaluates them once over the whole evaluation
    length. Ra is the same either way, but on a surface with a few isolated spikes Rq and
    especially Rku are larger the 2021 way, because a spike then counts against the whole
    length instead of one sampling length. On IN625 traces: as-built AM (cutoff 2.5 mm) Rq
    +0.4 %, Rku +2 %; wrought with debris spikes (cutoff 0.8 mm) Rq +16 %, Rku about 5 times.
    Say which rule you used when you compare with other instruments or papers.
  - Bruker Vision64 labels the values it computes on a 3-D MAP "Ra, Rq, Rp, Rv, Rt": they are
    AREAL values over the whole map, i.e. Sa, Sq, Sp, Sv, Sz (areal_roughness(scan, None)
    reproduces them to the printed digits, and areal_roughness(scan, 80.0) its "Gaussian
    regression, 0.08 mm" values). Vision64 prints Rv as a negative number (ISO's Rv and Sv are
    positive depths) and shows values above 100 µm with only 3 significant digits.
  - Vision64's Ssk and Sku of 18-million-point maps are 3-8 % LARGER than these. Ours equal
    exactly rounded sums (checked with math.fsum). Vision64's are reproduced within about 1 %
    (26 maps and filter settings) by adding up z^2, z^3, z^4 one after another in single
    precision (float32), where each small term is rounded away once the running sum is large;
    no standard alternative (sample moments, a smaller area, per-trace averages, no plane, ...)
    comes close. So Vision64's Ssk and Sku most likely carry a rounding error of its software;
    its Sa, Sq, Sp, Sv, Sz do not.
  - DIRECTION MATTERS for profiles: ISO 4288 measures across the lay (the direction of the
    machining or polishing marks). On a wrought surface whose marks ran along the stylus traces,
    traces gave Ra 0.31 µm but profiles across the traces (rows of the map) 1.58 µm, the same
    as the map's Sa. Compare a few traces with a few rows before choosing.
  - A profile needs at least 2 x the cutoff (one sampling length + half a cutoff at each end);
    ISO 4288 expects 6 x the cutoff (5 sampling lengths): fewer than 5 gives a warning.
    A 15 mm trace allows lambda_c = 2.5 mm (5 sampling lengths) but not 8 mm.
  - The point spacing must be much smaller than the cutoff (ISO 3274:1996: at most 0.5 µm for
    lambda_c = 0.08-0.8 mm, 1.5 µm for 2.5 mm, 5 µm for 8 mm). On a stylus map the traces
    are usually much further apart (5-20 µm) than the points along a trace: a cutoff of only a
    few trace spacings is poorly sampled across the traces (a warning is given below 10
    points per cutoff), and the filtered values then depend on the trace spacing.
  - No short-wavelength (lambda_s) filter is applied; the stylus tip is the only limit
    (ISO 3274: lambda_s = 2.5 µm for lambda_c up to 0.8 mm). Vision64's "Short Wavelength
    Cutoff: N/A" means the same.
  - The form removed is only a straight line or a plane: for a curved part (cylinder, ball),
    remove the curvature first.
  - Rp, Rv, Rt, Sp, Sv, Sz come from single points, so one dust particle, debris or stylus
    jump sets them; Rku and Sku are also very sensitive to a few spikes. Look at the figure.
  - Missing points (NaN) are left out of every parameter; the filter fills the waviness across
    small gaps from the measured points around them.
  - Profile points must be equally spaced (Dektak and Vision64 files are); otherwise an error.
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

from tribology_contact_mechanics.file_readers.height_map import HeightMap
from tribology_contact_mechanics.shared_figures.figures import save_figure_png_and_tif
from tribology_contact_mechanics.shared_figures.journal_style import LINE_COLORS, PANEL_SIZE_IN, apply_journal_style

# ISO 16610-21: alpha makes the filter pass exactly 50 % of a sine whose wavelength is the cutoff
GAUSSIAN_FILTER_ALPHA = np.sqrt(np.log(2.0) / np.pi)              # 0.4697
STANDARD_NUMBER_OF_SAMPLING_LENGTHS = 5                            # ISO 4288: evaluation length = 5 sampling lengths
MINIMUM_POINTS_PER_CUTOFF = 10                                     # fewer: warn that the filter is poorly sampled
# a point gets no waviness (NaN) if less than this fraction of the filter's weight falls on measured points
MINIMUM_WEIGHT_ON_MEASURED_POINTS = 1e-6

# ISO 4288:1996 Table 1, NON-PERIODIC profiles: (largest Ra of the row in µm, cutoff in µm)
CUTOFF_BY_RA_UM = [(0.02, 80.0), (0.1, 250.0), (2.0, 800.0), (10.0, 2500.0), (80.0, 8000.0)]
# ISO 4288:1996 Table 3, PERIODIC profiles: (largest mean spacing RSm of the row in µm, cutoff in µm)
CUTOFF_BY_MEAN_SPACING_UM = [(40.0, 80.0), (130.0, 250.0), (400.0, 800.0), (1300.0, 2500.0), (4000.0, 8000.0)]


def profile_roughness(profile, cutoff_um):
    """Ra, Rq, Rz, Rp, Rv, Rt (µm), Rsk and Rku of a profile, as a dict (ISO 4287 / ISO 4288).

    profile:    DataFrame with position_um and height_um (read_opdx line scan, read_dektak_csv, a map trace)
    cutoff_um:  cutoff lambda_c of the Gaussian filter in µm, which is also the sampling length
                (e.g. suggested_cutoff_um(Ra)); None = no filter, only the least-squares line is removed
    """
    position_um, heights_um = _profile_arrays(profile)
    spacing_um = _point_spacing_um(position_um)
    if cutoff_um is None:
        roughness_um = _remove_line(position_um, heights_um)
        points_left_out_per_end = 0
        points_per_sampling_length = len(roughness_um)        # one sampling length = the whole profile
        number_of_sampling_lengths = 1
    else:
        roughness, _ = gaussian_roughness_filter(profile, cutoff_um)
        roughness_um = roughness["height_um"].to_numpy()
        points_per_sampling_length = int(round(cutoff_um / spacing_um))
        points_left_out_per_end = int(round(0.5 * cutoff_um / spacing_um))     # half a cutoff at each end
        number_of_sampling_lengths = (len(roughness_um) - 2 * points_left_out_per_end) // points_per_sampling_length
        _check_profile_length(number_of_sampling_lengths, len(roughness_um) * spacing_um, cutoff_um)

    first = points_left_out_per_end
    last = first + number_of_sampling_lengths * points_per_sampling_length
    evaluated_um = roughness_um[first:last]
    # one row per sampling length: every parameter is found in each one, then averaged (ISO 4288)
    sampling_lengths = evaluated_um.reshape(number_of_sampling_lengths, points_per_sampling_length)
    values = [_sampling_length_values(heights) for heights in sampling_lengths
              if np.isfinite(heights).any()]                 # leave out sampling lengths with no measured point
    mean_of = {key: float(np.mean([value[key] for value in values])) for key in values[0]}
    return {
        "Ra_um": mean_of["Ra"],
        "Rq_um": mean_of["Rq"],
        "Rz_um": mean_of["Rp"] + mean_of["Rv"],               # = mean of (peak + valley) of each sampling length
        "Rp_um": mean_of["Rp"],
        "Rv_um": mean_of["Rv"],
        "Rt_um": float(np.nanmax(evaluated_um) - np.nanmin(evaluated_um)),    # over the whole evaluation length
        "Rsk": mean_of["Rsk"],
        "Rku": mean_of["Rku"],
        "cutoff_um": None if cutoff_um is None else float(cutoff_um),
        "sampling_length_um": float(points_per_sampling_length * spacing_um),
        "number_of_sampling_lengths": len(values),
        "evaluation_length_um": float(number_of_sampling_lengths * points_per_sampling_length * spacing_um),
        "measured_points": int(np.isfinite(evaluated_um).sum()),
    }


def areal_roughness(height_map, cutoff_um, reference_mask=None):
    """Sa, Sq, Sz, Sp, Sv (µm), Ssk and Sku of a HeightMap, as a dict (ISO 25178-2).

    cutoff_um:       None = no filter: only the least-squares plane is removed (Vision64's "unfiltered");
                     a number = also remove the waviness with the 2-D Gaussian filter (ISO 16610-61)
                     of this cutoff in µm, the same along x and y
    reference_mask:  True/False array shaped like heights_um: fit the plane to the True points only
                     (e.g. leave out a wear scar). The parameters still use every measured point;
                     to measure only part of the map, set the other heights to NaN first.
    """
    levelled_um, plane = _remove_plane(height_map, reference_mask)
    levelled = HeightMap(heights_um=levelled_um, x_step_um=height_map.x_step_um, y_step_um=height_map.y_step_um,
                         source_file=height_map.source_file)
    if cutoff_um is None:
        surface_um = levelled_um
    else:
        roughness, _ = gaussian_roughness_filter(levelled, cutoff_um, remove_form=False)
        surface_um = roughness.heights_um
    mean_absolute_um, root_mean_square_um, skewness, kurtosis = _height_distribution(surface_um)
    highest_um = float(np.nanmax(surface_um))
    deepest_um = float(-np.nanmin(surface_um))
    return {
        "Sa_um": mean_absolute_um,
        "Sq_um": root_mean_square_um,
        "Sz_um": highest_um + deepest_um,
        "Sp_um": highest_um,
        "Sv_um": deepest_um,
        "Ssk": skewness,
        "Sku": kurtosis,
        "cutoff_um": None if cutoff_um is None else float(cutoff_um),
        "measured_points": int(np.isfinite(surface_um).sum()),
        "plane_removed": plane,
    }


def gaussian_roughness_filter(profile_or_map, cutoff_um, remove_form=True):
    """Split a profile or a map into its roughness and waviness with the ISO Gaussian filter.

    profile_or_map:  a profile DataFrame (position_um, height_um) or a HeightMap
    cutoff_um:       cutoff wavelength lambda_c, µm (for a map the same along x and y)
    remove_form:     True = first subtract the least-squares straight line (profile) or plane (map)
    Returns (roughness, waviness), each of the same kind as the input (two profiles or two
    HeightMaps); roughness + waviness = the form-removed heights.
    """
    if cutoff_um is None or not cutoff_um > 0:
        raise ValueError("cutoff_um must be a positive length in µm, e.g. suggested_cutoff_um(Ra_um)")

    if isinstance(profile_or_map, HeightMap):
        height_map = profile_or_map
        heights_um = _remove_plane(height_map)[0] if remove_form else height_map.heights_um
        _warn_if_poorly_sampled(cutoff_um, {"y (rows)": height_map.y_step_um, "x (columns)": height_map.x_step_um})
        # the array axes are (rows = y, columns = x)
        waviness_um = _gaussian_weighted_mean(heights_um, cutoff_um, (height_map.y_step_um, height_map.x_step_um))
        filter_note = {"cutoff_um": float(cutoff_um), "form_removed": bool(remove_form),
                       "filter": "Gaussian, ISO 16610-61, weights rescaled at edges and missing points"}
        parts = []
        for part_um in (heights_um - waviness_um, waviness_um):
            metadata = dict(height_map.metadata, roughness_filter=filter_note)
            parts.append(HeightMap(heights_um=part_um, x_step_um=height_map.x_step_um,
                                   y_step_um=height_map.y_step_um, source_file=height_map.source_file,
                                   metadata=metadata))
        return parts[0], parts[1]

    position_um, heights_um = _profile_arrays(profile_or_map)
    spacing_um = _point_spacing_um(position_um)
    if remove_form:
        heights_um = _remove_line(position_um, heights_um)
    _warn_if_poorly_sampled(cutoff_um, {"the profile": spacing_um})
    waviness_um = _gaussian_weighted_mean(heights_um, cutoff_um, (spacing_um,))
    roughness = pd.DataFrame({"position_um": position_um, "height_um": heights_um - waviness_um})
    waviness = pd.DataFrame({"position_um": position_um, "height_um": waviness_um})
    for part, name in ((roughness, "roughness"), (waviness, "waviness (mean line)")):
        part.attrs = dict(profile_or_map.attrs)
        part.attrs["roughness_filter"] = {
            "part": name, "cutoff_um": float(cutoff_um), "form_removed": bool(remove_form),
            "filter": "Gaussian, ISO 16610-21, weights rescaled at ends and missing points"}
    return roughness, waviness


def suggested_cutoff_um(Ra_um, mean_spacing_um=None):
    """The cutoff (= sampling length) in µm that ISO 4288:1996 gives for this roughness.

    Ra_um:            Ra of the profile, µm (non-periodic profiles: ground, blasted, as-built ...; Table 1)
    mean_spacing_um:  for a PERIODIC profile (turned, milled, regular tracks) ISO 4288 uses the mean
                      spacing RSm of the profile elements instead (Table 3); give it in µm and Ra is ignored
    """
    if mean_spacing_um is not None:
        value, table, name = mean_spacing_um, CUTOFF_BY_MEAN_SPACING_UM, "RSm"
    else:
        value, table, name = Ra_um, CUTOFF_BY_RA_UM, "Ra"
    if not value > 0:
        raise ValueError(f"{name} must be a positive number of µm")
    for largest_in_row_um, cutoff_um in table:
        if value <= largest_in_row_um:
            return cutoff_um
    raise ValueError(f"{name} = {value} µm is above the last row of the ISO 4288 table "
                     f"({table[-1][0]} µm); the standard gives no cutoff for it")


def save_roughness_profile_figure(profile, cutoff_um, path, position_in_mm=True, x_limits=None, title=None):
    """Save the profile with its waviness (mean line) above and its roughness below (PNG + TIFF); returns the files.

    The grey bands at the two ends mark the half cutoff that profile_roughness leaves out.
    x_limits:  (start, end) of the position axis, in mm if position_in_mm else µm (e.g. to zoom in)
    """
    roughness, waviness = gaussian_roughness_filter(profile, cutoff_um)
    to_plot_units = 1e-3 if position_in_mm else 1.0
    position = roughness["position_um"].to_numpy() * to_plot_units
    form_removed_um = roughness["height_um"] + waviness["height_um"]
    half_cutoff = 0.5 * cutoff_um * to_plot_units

    apply_journal_style()
    # two 6 x 3 in panels, the size of the paper's cross-section figures
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(1.2 * PANEL_SIZE_IN, 1.2 * PANEL_SIZE_IN))
    top.plot(position, form_removed_um, color=LINE_COLORS[0], linewidth=1.0, label="Profile")
    top.plot(position, waviness["height_um"], color=LINE_COLORS[2], linewidth=2.0, label="Waviness (mean line)")
    bottom.plot(position, roughness["height_um"], color=LINE_COLORS[1], linewidth=1.0)
    bottom.axhline(0, color="black", linewidth=1, linestyle="-.")
    for ax in (top, bottom):
        ax.axvspan(position[0], position[0] + half_cutoff, facecolor="0.85", edgecolor="none", zorder=0)
        ax.axvspan(position[-1] - half_cutoff, position[-1], facecolor="0.85", edgecolor="none", zorder=0)
    top.set_ylabel("Height (µm)")
    bottom.set_ylabel("Roughness (µm)")
    bottom.set_xlabel("Position (mm)" if position_in_mm else "Position (µm)")
    if x_limits:
        bottom.set_xlim(*x_limits)
    # the legend sits above the top panel, so it never hides the profile
    top.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, borderaxespad=0.0, frameon=False,
               handlelength=1.5, columnspacing=1.0)
    if title:
        top.set_title(title, pad=40)
    fig.align_ylabels((top, bottom))
    return save_figure_png_and_tif(fig, path)


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _profile_arrays(profile):
    """position_um and height_um of a profile DataFrame as float arrays (clear error for anything else)."""
    if isinstance(profile, HeightMap):
        raise TypeError("this is a HeightMap: use areal_roughness, or take one trace as a profile DataFrame")
    if not isinstance(profile, pd.DataFrame) or not {"position_um", "height_um"} <= set(profile.columns):
        raise TypeError("profile must be a DataFrame with columns position_um and height_um "
                        "(from read_dektak_csv or read_opdx)")
    return profile["position_um"].to_numpy(dtype=float), profile["height_um"].to_numpy(dtype=float)


def _point_spacing_um(position_um):
    """The (equal) distance between neighbouring points of a profile, µm."""
    if len(position_um) < 3:
        raise ValueError("a profile needs at least 3 points")
    steps_um = np.diff(position_um)
    spacing_um = float(np.median(steps_um))
    if not spacing_um > 0 or not np.allclose(steps_um, spacing_um, rtol=0.01, atol=0):
        raise ValueError("the profile points must be equally spaced and in increasing position")
    return spacing_um


def _remove_line(position_um, heights_um):
    """Heights minus the least-squares straight line through all measured points."""
    measured = np.isfinite(heights_um)
    if measured.sum() < 3:
        raise ValueError("fewer than 3 measured points in the profile")
    slope, intercept = np.polyfit(position_um[measured], heights_um[measured], deg=1)
    return heights_um - (intercept + slope * position_um)


def _remove_plane(height_map, reference_mask=None):
    """Heights minus the least-squares plane a + b x + c y; returns (heights, description of the plane).

    The best plane solves 3 linear equations (the "normal equations" of least squares). They only
    need sums over the points, which are built here from row and column sums, so no big table
    of x and y values is made (a stylus map can have 72 million points).
    """
    heights = height_map.heights_um
    used = np.isfinite(heights)
    if reference_mask is not None:
        used &= np.asarray(reference_mask, dtype=bool)
    if used.sum() < 3:
        raise ValueError("fewer than 3 measured points to fit the plane")
    # positions measured from the middle of the map keep the equations well balanced
    x_um = height_map.x_positions_um() - 0.5 * (height_map.shape[1] - 1) * height_map.x_step_um
    y_um = height_map.y_positions_um() - 0.5 * (height_map.shape[0] - 1) * height_map.y_step_um
    used_heights = np.where(used, heights, 0.0)
    points_per_column = used.sum(axis=0)              # how many used points each column (x) has
    points_per_row = used.sum(axis=1)                 # ... and each row (y)
    heights_per_column = used_heights.sum(axis=0)
    heights_per_row = used_heights.sum(axis=1)
    sum_xy = float(y_um @ (used @ x_um))              # sum of x * y over the used points

    # sum over the used points of [1, x, y] * [1, x, y] (left) and of [1, x, y] * height (right)
    left = np.array([
        [used.sum(), points_per_column @ x_um, points_per_row @ y_um],
        [points_per_column @ x_um, points_per_column @ x_um ** 2, sum_xy],
        [points_per_row @ y_um, sum_xy, points_per_row @ y_um ** 2],
    ], dtype=float)
    right = np.array([heights_per_column.sum(), heights_per_column @ x_um, heights_per_row @ y_um])
    offset_um, slope_x, slope_y = np.linalg.solve(left, right)
    plane_um = offset_um + slope_x * x_um[np.newaxis, :] + slope_y * y_um[:, np.newaxis]
    description = {
        "fitted_to": "whole map" if reference_mask is None else "reference_mask",
        "points_used": int(used.sum()),
        "slope_x_um_per_um": float(slope_x),
        "slope_y_um_per_um": float(slope_y),
    }
    return heights - plane_um, description


def _iso_gaussian_weights(cutoff_um, step_um):
    """The ISO 16610-21 weights s(x) at the point offsets x = k * step_um, |x| <= cutoff_um, adding up to 1."""
    largest_offset = int(np.floor(cutoff_um / step_um))
    offsets_um = np.arange(-largest_offset, largest_offset + 1) * step_um
    weights = np.exp(-np.pi * (offsets_um / (GAUSSIAN_FILTER_ALPHA * cutoff_um)) ** 2)
    return weights / weights.sum()


def _gaussian_weighted_mean(heights_um, cutoff_um, steps_um):
    """Gaussian-weighted mean (the ISO waviness) of the measured heights around every point.

    steps_um: the point spacing along each array axis (rows, then columns for a map).
    The heights times their weights and the weights alone are both filtered; dividing the two
    rescales the weights to add up to 1 over the measured points the filter sees, which handles
    the ends and the missing (NaN) points (zero-order Gaussian regression). Away from them this
    is the ordinary Gaussian filter. A 2-D Gaussian is the product of 1-D ones, so filtering
    along each axis in turn gives the 2-D filter. The sums are done with fast Fourier
    transforms (scipy.signal.oaconvolve), which gives the same numbers as summing point by
    point (to about 1e-13 µm) but is much faster for long cutoffs.
    """
    measured = np.isfinite(heights_um)
    weighted_heights = np.where(measured, heights_um, 0.0)
    weight_seen = measured.astype(float)          # becomes: fraction of the filter's weight on measured points
    for axis, step_um in enumerate(steps_um):
        weights = _iso_gaussian_weights(cutoff_um, step_um)
        if heights_um.ndim == 2:                  # a column (axis 0) or a row (axis 1) of weights
            weights = weights[:, np.newaxis] if axis == 0 else weights[np.newaxis, :]
        weighted_heights = signal.oaconvolve(weighted_heights, weights, mode="same", axes=axis)
        weight_seen = signal.oaconvolve(weight_seen, weights, mode="same", axes=axis)
    # a point with (almost) no measured point within one cutoff gets no waviness (NaN)
    has_neighbours = weight_seen > MINIMUM_WEIGHT_ON_MEASURED_POINTS
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(has_neighbours, weighted_heights / weight_seen, np.nan)


def _height_distribution(heights_um):
    """(mean |z|, root-mean-square z, skewness, kurtosis) of the measured heights, z from the reference."""
    z = heights_um[np.isfinite(heights_um)]
    if z.size == 0:
        raise ValueError("no measured points to evaluate")
    mean_absolute = float(np.mean(np.abs(z)))
    z_squared = z * z
    root_mean_square = float(np.sqrt(np.mean(z_squared)))
    skewness = float(np.mean(z_squared * z) / root_mean_square ** 3)
    kurtosis = float(np.mean(z_squared * z_squared) / root_mean_square ** 4)
    return mean_absolute, root_mean_square, skewness, kurtosis


def _sampling_length_values(heights_um):
    """Ra, Rq, Rsk, Rku, Rp (highest peak) and Rv (deepest valley, positive) of ONE sampling length (ISO 4287)."""
    mean_absolute, root_mean_square, skewness, kurtosis = _height_distribution(heights_um)
    return {"Ra": mean_absolute, "Rq": root_mean_square, "Rsk": skewness, "Rku": kurtosis,
            "Rp": float(np.nanmax(heights_um)), "Rv": float(-np.nanmin(heights_um))}


def _check_profile_length(number_of_sampling_lengths, profile_length_um, cutoff_um):
    if number_of_sampling_lengths < 1:
        raise ValueError(f"the profile ({profile_length_um / 1000:.3g} mm) is too short for a cutoff of "
                         f"{cutoff_um / 1000:.3g} mm: it needs at least 2 x the cutoff (one sampling length "
                         f"plus half a cutoff at each end); ISO 4288 expects 6 x the cutoff")
    if number_of_sampling_lengths < STANDARD_NUMBER_OF_SAMPLING_LENGTHS:
        warnings.warn(f"only {number_of_sampling_lengths} sampling length(s) of {cutoff_um / 1000:.3g} mm fit in "
                      f"this profile; ISO 4288 uses {STANDARD_NUMBER_OF_SAMPLING_LENGTHS}", stacklevel=3)


def _warn_if_poorly_sampled(cutoff_um, steps_um):
    """Warn when the cutoff spans fewer than MINIMUM_POINTS_PER_CUTOFF points along some direction."""
    for direction, step_um in steps_um.items():
        if cutoff_um < MINIMUM_POINTS_PER_CUTOFF * step_um:
            warnings.warn(f"the cutoff ({cutoff_um:g} µm) spans only {cutoff_um / step_um:.1f} points along "
                          f"{direction} (step {step_um:g} µm): the Gaussian filter is poorly sampled there",
                          stacklevel=3)
