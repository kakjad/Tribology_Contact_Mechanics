r"""
Wear volume of a scar from a 3-D surface map (HeightMap): level the map on the
unworn surface around the scar, then measure the volume removed below that plane,
the volume piled up above it, the depth and the footprint of the scar.

HOW TO USE

    from tribology_contact_mechanics.file_readers.opdx import read_opdx
    from tribology_contact_mechanics.wear_scar.wear_volume import (level_height_map, wear_volume, save_height_map_figure,
                                       save_cross_sections_figure)

    scan = read_opdx(r"C:\path\to\your\scan.OPDx")
    levelled = level_height_map(scan)              # plane through a border frame (10 % of the map)
    result = wear_volume(levelled)
    print(result["worn_volume_um3"], result["piled_up_volume_um3"], result["net_volume_um3"])
    save_height_map_figure(levelled, r"C:\path\to\results\scar_map")              # .png + .tif
    save_cross_sections_figure(levelled, r"C:\path\to\results\scar_cross_sections")

WHAT IT CALCULATES
  level_height_map: the unworn surface is the REFERENCE. A plane z = a + b x + c y is
    fitted by least squares to the points of a border frame (border_width_um wide, default
    10 % of the shorter side of the map), or to your own reference_mask, and subtracted
    from the whole map. The unworn surface then lies at height 0, the scar is negative and
    the scar itself does not pull the plane down. (The least-squares plane is the
    reference surface of the areal surface-texture standards: ISO 25178-2:2012 and the
    F-operator of ISO 25178-3:2012; see R. Leach (ed.), Characterisation of Areal Surface
    Texture, Springer, Berlin, 2013.)
  find_scar: the FOOTPRINT is the largest connected patch of points deeper than
    noise_threshold_um (default 3 x the RMS roughness of the reference region), with any
    islands inside it filled in. The SCAR REGION is the footprint plus a band rim_width_um
    wide around it (default 100 µm), which holds the shallow scar edges and the pile-up rims.
  wear_volume, inside the scar region (sum over the measured points x point area,
    the discrete volume integral used for areal surface data):
    - worn_volume:      volume between the reference plane and the surface where the
                        surface is BELOW the plane (material removed);
    - piled_up_volume:  volume where the surface is ABOVE the plane (material pushed up
                        or transferred onto the flat);
    - net_volume = worn - piled_up;
    in µm³ and mm³ (1 mm³ = 1e9 µm³); plus the maximum depth, the footprint area, its
    size along x and y, and its centre.
  Wear volumes of fretting scars measured this way on the flat are what fretting studies
  relate to the dissipated energy, e.g. S. Fouvry, Ph. Kapsa, L. Vincent, Quantification
  of fretting damage, Wear 200 (1996) 186-205.

NOTES
  - The border frame must be UNWORN (no scar, no pile-up, little debris): look at the
    map figure. If the scar is off-centre, pass a narrower border_width_um or a
    reference_mask.
  - Report the worn volume (and the pile-up separately). The NET volume is a small
    difference of two large numbers: it can even be negative (more material above the
    plane than removed) and changes a lot with the levelling.
  - Bruker Vision64's volumes are NOT these: its Negative / Positive Volume are the volumes
    below / above a least-squares plane fitted to the WHOLE map (scar included) and summed
    over the whole field (checked on 15 IN625 scans: same values within Vision64's 3-decimal
    rounding, same colour-bar limits to 4 decimals). For such a plane, above and below are
    equal by construction, so Vision64's "Net Missing Volume" is close to 0 whatever the
    wear: it is not a wear volume.
  - The pile-up volume depends on rim_width_um when the rims are broad (IN625 700 °C scan
    0DEG-60MIC-TR1: 0.17, 0.31, 0.52 x 10^6 µm³ for 100, 150, 300 µm), while the worn
    volume changes by 0-6 % between 25 and 150 µm. Quote the pile-up with its rim width.
  - Points that were not measured (NaN) take the height of the nearest measured point
    (nearest-neighbour filling) before the volumes are summed.
  - Roughness in the flat part of the scar region adds about (that area x Ra / 2) to BOTH
    the worn and the piled-up volume (it cancels in the net volume): ~0.15 % of the worn
    volume in the synthetic test with Ra = 0.08 µm.
  - Single tall spikes (debris, stylus jumps) inside the scar region count as pile-up;
    check the map figure for them.
"""

import numpy as np
import pandas as pd
from scipy import ndimage

from tribology_contact_mechanics.file_readers.height_map import HeightMap
from tribology_contact_mechanics.shared_figures.figures import save_map_figure
from tribology_contact_mechanics.wear_scar.profiles import save_profile_figure

CUBIC_MICROMETRES_PER_CUBIC_MILLIMETRE = 1e9


def level_height_map(height_map, border_width_um=None, reference_mask=None):
    """Subtract the least-squares plane through the unworn reference region; returns a new HeightMap.

    border_width_um:  width of the border frame used as reference, µm (default: 10 % of the shorter side)
    reference_mask:   your own reference region instead of the frame, a True/False array shaped
                      like heights_um (True = unworn reference point)
    """
    heights = height_map.heights_um
    x_um = height_map.x_positions_um()[np.newaxis, :]      # a row of x values
    y_um = height_map.y_positions_um()[:, np.newaxis]      # a column of y values
    reference = "reference_mask given by the user"
    if reference_mask is None:
        reference = "border frame"
        if border_width_um is None:
            border_width_um = 0.1 * min(height_map.length_x_um, height_map.length_y_um)
        reference_mask = _border_frame(height_map, border_width_um)
    usable = reference_mask & np.isfinite(heights)
    if usable.sum() < 3:
        raise ValueError("fewer than 3 measured points in the reference region")

    # least squares: heights = a * 1 + b * x + c * y at every reference point
    x_values = np.broadcast_to(x_um, heights.shape)[usable]
    y_values = np.broadcast_to(y_um, heights.shape)[usable]
    design = np.column_stack([np.ones_like(x_values), x_values, y_values])
    (offset, slope_x, slope_y), *_ = np.linalg.lstsq(design, heights[usable], rcond=None)
    levelled_heights = heights - (offset + slope_x * x_um + slope_y * y_um)

    residuals = levelled_heights[usable]
    metadata = dict(height_map.metadata)
    metadata["levelling"] = {
        "method": "least-squares plane through the reference region",
        "reference": reference,
        "border_width_um": border_width_um if reference == "border frame" else None,
        "plane_offset_um": float(offset),
        "plane_slope_x_um_per_um": float(slope_x),
        "plane_slope_y_um_per_um": float(slope_y),
        "reference_points": int(usable.sum()),
        "reference_rms_um": float(np.sqrt(np.mean(residuals ** 2))),     # roughness of the unworn surface
    }
    return HeightMap(heights_um=levelled_heights, x_step_um=height_map.x_step_um, y_step_um=height_map.y_step_um,
                     source_file=height_map.source_file, metadata=metadata)


def find_scar(levelled_map, noise_threshold_um=None, rim_width_um=100.0):
    """Locate the scar in a LEVELLED map: returns (footprint, scar_region), True/False arrays like heights_um.

    noise_threshold_um:  points deeper than this are worn (default 3 x the RMS roughness of the reference)
    rim_width_um:        the scar region is the footprint plus a band this wide around it, µm
    """
    _check_levelled(levelled_map)
    if noise_threshold_um is None:
        noise_threshold_um = 3.0 * levelled_map.metadata["levelling"]["reference_rms_um"]
    deep = _fill_missing_points(levelled_map) < -noise_threshold_um
    patches, n_patches = ndimage.label(deep, structure=np.ones((3, 3)))   # number the connected patches
    if n_patches == 0:
        raise ValueError("no point is deeper than the noise threshold: no scar found")
    patch_sizes = ndimage.sum_labels(deep, patches, index=np.arange(1, n_patches + 1))
    footprint = patches == (np.argmax(patch_sizes) + 1)                   # the largest patch
    footprint = ndimage.binary_fill_holes(footprint)                       # islands inside the scar belong to it

    # distance (µm) of every point from the footprint; the scar region is everything within rim_width_um
    distance_um = ndimage.distance_transform_edt(~footprint,
                                                 sampling=(levelled_map.y_step_um, levelled_map.x_step_um))
    scar_region = distance_um <= rim_width_um
    return footprint, scar_region


def wear_volume(levelled_map, noise_threshold_um=None, rim_width_um=100.0, scar_region=None):
    """Worn, piled-up and net volume (µm³ and mm³), depth and footprint of the scar in a LEVELLED map.

    noise_threshold_um:  depth that counts as worn when finding the footprint
                         (default 3 x the RMS roughness of the reference region)
    rim_width_um:        width of the band around the footprint that is included, µm
    scar_region:         your own True/False region to integrate over (default: find_scar's region)
    """
    _check_levelled(levelled_map)
    if noise_threshold_um is None:
        noise_threshold_um = 3.0 * levelled_map.metadata["levelling"]["reference_rms_um"]
    heights = _fill_missing_points(levelled_map)
    if scar_region is None:
        footprint, scar_region = find_scar(levelled_map, noise_threshold_um, rim_width_um)
    else:
        footprint = scar_region & (heights < -noise_threshold_um)

    point_area_um2 = levelled_map.x_step_um * levelled_map.y_step_um
    in_region = heights[scar_region]
    worn_um3 = np.sum(np.clip(-in_region, 0, None)) * point_area_um2
    piled_up_um3 = np.sum(np.clip(in_region, 0, None)) * point_area_um2
    rows, columns = np.nonzero(footprint)
    return {
        "worn_volume_um3": float(worn_um3),
        "piled_up_volume_um3": float(piled_up_um3),
        "net_volume_um3": float(worn_um3 - piled_up_um3),
        "worn_volume_mm3": float(worn_um3 / CUBIC_MICROMETRES_PER_CUBIC_MILLIMETRE),
        "piled_up_volume_mm3": float(piled_up_um3 / CUBIC_MICROMETRES_PER_CUBIC_MILLIMETRE),
        "net_volume_mm3": float((worn_um3 - piled_up_um3) / CUBIC_MICROMETRES_PER_CUBIC_MILLIMETRE),
        "max_depth_um": float(-in_region.min()),
        "max_pile_up_height_um": float(max(in_region.max(), 0.0)),
        "footprint_area_um2": float(footprint.sum() * point_area_um2),
        "footprint_size_x_um": float((columns.max() - columns.min() + 1) * levelled_map.x_step_um),
        "footprint_size_y_um": float((rows.max() - rows.min() + 1) * levelled_map.y_step_um),
        "footprint_centre_x_um": float(columns.mean() * levelled_map.x_step_um),
        "footprint_centre_y_um": float(rows.mean() * levelled_map.y_step_um),
        "noise_threshold_um": float(noise_threshold_um),
        "rim_width_um": float(rim_width_um),
    }


def central_cross_sections(levelled_map, centre_um=None):
    """The two lines through the scar centre: (along_x, along_y), DataFrames with position_um, height_um.

    centre_um:  (x_um, y_um) of the crossing point (default: the centre of the scar footprint)
    """
    if centre_um is None:
        footprint, _ = find_scar(levelled_map)
        rows, columns = np.nonzero(footprint)
        centre_um = (columns.mean() * levelled_map.x_step_um, rows.mean() * levelled_map.y_step_um)
    column = int(round(centre_um[0] / levelled_map.x_step_um))
    row = int(round(centre_um[1] / levelled_map.y_step_um))
    along_x = pd.DataFrame({"position_um": levelled_map.x_positions_um(),
                            "height_um": levelled_map.heights_um[row, :]})
    along_y = pd.DataFrame({"position_um": levelled_map.y_positions_um(),
                            "height_um": levelled_map.heights_um[:, column]})
    y_of_cut_um, x_of_cut_um = row * levelled_map.y_step_um, column * levelled_map.x_step_um
    along_x.attrs.update(source_file=levelled_map.source_file, cut=f"along x at y = {y_of_cut_um:.1f} µm")
    along_y.attrs.update(source_file=levelled_map.source_file, cut=f"along y at x = {x_of_cut_um:.1f} µm")
    return along_x, along_y


def save_height_map_figure(height_map, path, title=None, value_limits=None):
    """Save the (levelled) map with a blue-white-crimson height scale centred on 0 (PNG + TIFF); returns the files.

    Row 0 (y = 0) is drawn at the top, so the picture is Vision64's top view upside down.
    """
    return save_map_figure(height_map.heights_um, path, x_step=height_map.x_step_um, y_step=height_map.y_step_um,
                           colorbar_label="Height (µm)", units="µm", title=title, value_limits=value_limits,
                           signed=True)


def save_cross_sections_figure(levelled_map, path, centre_um=None, title=None, y_limits=None):
    """Save the two cross-sections through the scar centre in the paper's style (PNG + TIFF); returns the files."""
    along_x, along_y = central_cross_sections(levelled_map, centre_um)
    return save_profile_figure([along_x, along_y], path, curve_labels=["along x", "along y"],
                               title=title, y_limits=y_limits)


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _border_frame(height_map, border_width_um):
    """True for the points within border_width_um of any edge of the map."""
    x_um = height_map.x_positions_um()
    y_um = height_map.y_positions_um()
    near_x_edge = (x_um <= x_um[0] + border_width_um) | (x_um >= x_um[-1] - border_width_um)
    near_y_edge = (y_um <= y_um[0] + border_width_um) | (y_um >= y_um[-1] - border_width_um)
    return near_y_edge[:, np.newaxis] | near_x_edge[np.newaxis, :]


def _fill_missing_points(height_map):
    """Heights with every NaN (not measured) replaced by the height of the nearest measured point."""
    heights = height_map.heights_um
    missing = np.isnan(heights)
    if not missing.any():
        return heights
    # for every point, the (row, column) of the nearest measured point, distances in µm
    nearest = ndimage.distance_transform_edt(missing, sampling=(height_map.y_step_um, height_map.x_step_um),
                                             return_distances=False, return_indices=True)
    return heights[tuple(nearest)]


def _check_levelled(levelled_map):
    if "levelling" not in levelled_map.metadata:
        raise ValueError("level the map first: levelled = level_height_map(scan)")
