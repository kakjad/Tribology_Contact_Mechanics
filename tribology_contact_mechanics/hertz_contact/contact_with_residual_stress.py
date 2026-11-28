r"""
Contact stresses combined with a measured residual-stress profile: the Hertz
stresses below the contact centre plus the residual stress at each depth, and the
resulting von Mises and Tresca (largest shear) stresses - to see where the material
yields first, and whether a compressive (peened) layer shields the surface.

HOW TO USE

    from tribology_contact_mechanics.file_readers.residual_stress_csv import read_residual_stress_csv
    from tribology_contact_mechanics.hertz_contact.hertz_contact import ball_on_flat_contact
    from tribology_contact_mechanics.hertz_contact.contact_with_residual_stress import (add_residual_stress_to_contact_stresses,
                                                            save_contact_and_residual_stress_figure)

    contact = ball_on_flat_contact(25, 9.525, 310, 0.27, 207.5, 0.278)   # N, mm, GPa, -, GPa, -
    residual = read_residual_stress_csv(r"C:\path\to\your\residual_stress_profile.csv")
    combined = add_residual_stress_to_contact_stresses(contact, residual, friction_coefficient=0.55)
    print(combined[["depth_um", "hertz_von_mises_MPa", "residual_stress_MPa", "combined_von_mises_MPa"]])
    print(combined.attrs["surface"])     # trailing-edge tension with and without the surface residual stress
    save_contact_and_residual_stress_figure(combined, r"C:\path\to\results\contact_and_residual_stress")

WHAT IT CALCULATES
  1. Hertz stresses on the axis below the contact centre (hertz_contact.py, Johnson 1985
     eq. 3.45): radial = hoop stress sigma_r and vertical stress sigma_z, at depths from 0 to
     max_depth_um (default 5 contact radii).
  2. The residual stress at each depth, interpolated linearly between the measured depths
     (constant beyond the deepest point, with a warning in attrs). It acts in the plane of the
     surface: sigma_x = residual in direction phi_0, sigma_y = residual in phi_90; with only
     one direction (or "unknown") the stress is taken as EQUAL in both (equi-biaxial). The
     residual stress normal to the surface is taken as zero. Above the shallowest measured
     depth the shallowest value is used (noted in attrs["notes"]).
  3. Because elastic stresses add (superposition), the stress on the axis is
         sigma_x = sigma_r + residual_x,  sigma_y = sigma_r + residual_y,  sigma_z = sigma_z.
     On the axis there is no shear stress, so these are the principal stresses, and
         von Mises = sqrt( ((sigma_x - sigma_y)² + (sigma_y - sigma_z)² + (sigma_z - sigma_x)²) / 2 )
         Tresca (largest shear) = (largest principal - smallest principal) / 2
     (e.g. Dieter, Mechanical Metallurgy, McGraw-Hill, 1986, Ch. 3). The Hertz-only columns
     are the same formulas with zero residual stress.
  4. With friction_coefficient: the trailing-edge surface tension of the sliding ball
     (Hamilton, Proc. Inst. Mech. Eng. C 197 (1983) 53-59) and the same plus the surface
     residual stress (a compressive residual stress lowers it), in attrs["surface"].

NOTES
  - attrs["largest_combined_von_mises"] can lie deep down, where only the residual stress acts
    (and it then depends on max_depth_um); attrs["largest_combined_von_mises_in_contact_zone"]
    looks only where the Hertz von Mises stress is at least 10 % of its peak.
  - Only the axis below the contact centre is computed (where the Hertz maximum shear lies
    for a pressing ball). With friction the most stressed point moves towards the surface and
    the trailing edge; the surface tension in attrs["surface"] covers that case.
  - The Hertz field is for the START of a test (unworn ball and flat), and superposition
    assumes both fields are elastic; once the combined von Mises stress passes the yield
    strength, the result only says where yielding starts.
  - Residual stresses measured by XRD are averages over the X-ray penetration depth (a few
    µm) and over the measured area; between measured depths the profile is interpolated.
"""

import numpy as np
import pandas as pd

from tribology_contact_mechanics.hertz_contact.hertz_contact import stresses_below_contact_centre, trailing_edge_tension_GPa
from tribology_contact_mechanics.shared_figures.figures import save_plot_figure

GPA_TO_MPA = 1000.0


def add_residual_stress_to_contact_stresses(contact, residual_profile, friction_coefficient=None,
                                            max_depth_um=None, number_of_depths=501):
    """Hertz + residual stress below the contact centre: a DataFrame (MPa) with depth_um, the Hertz stresses,
    the residual stresses, and von Mises and Tresca stresses with and without the residual stress."""
    max_depth_um = 5 * contact["contact_radius_um"] if max_depth_um is None else max_depth_um
    depths = np.linspace(0, max_depth_um, number_of_depths)
    hertz = stresses_below_contact_centre(contact, depths)
    radial = hertz["radial_stress_GPa"].to_numpy() * GPA_TO_MPA
    vertical = hertz["vertical_stress_GPa"].to_numpy() * GPA_TO_MPA

    residual_x, residual_y, notes = _in_plane_residual_stresses(residual_profile, depths)
    table = pd.DataFrame({"depth_um": depths, "hertz_radial_MPa": radial, "hertz_vertical_MPa": vertical,
                          "residual_stress_x_MPa": residual_x, "residual_stress_y_MPa": residual_y,
                          "residual_stress_MPa": (residual_x + residual_y) / 2})
    table["hertz_von_mises_MPa"], table["hertz_tresca_MPa"] = _von_mises_and_tresca(radial, radial, vertical)
    table["combined_von_mises_MPa"], table["combined_tresca_MPa"] = _von_mises_and_tresca(
        radial + residual_x, radial + residual_y, vertical)

    surface = {"surface_residual_x_MPa": residual_x[0], "surface_residual_y_MPa": residual_y[0]}
    if friction_coefficient is not None:
        tension = trailing_edge_tension_GPa(contact, friction_coefficient) * GPA_TO_MPA
        surface.update({"friction_coefficient": friction_coefficient, "trailing_edge_tension_MPa": tension,
                        # the sliding direction is not known here: give the tension with each in-plane residual stress
                        "trailing_edge_tension_with_residual_x_MPa": tension + residual_x[0],
                        "trailing_edge_tension_with_residual_y_MPa": tension + residual_y[0]})
    largest = _largest(table, "hertz_von_mises_MPa"), _largest(table, "combined_von_mises_MPa")
    # the contact-stress zone: where the Hertz von Mises stress is at least 10 % of its peak (deeper down only
    # the residual stress is left, and its own largest value is not a contact result)
    zone = table[table["hertz_von_mises_MPa"] >= 0.1 * table["hertz_von_mises_MPa"].max()]
    table.attrs.update({"surface": surface, "notes": notes,
                        "largest_hertz_von_mises": largest[0], "largest_combined_von_mises": largest[1],
                        "largest_combined_von_mises_in_contact_zone": _largest(zone, "combined_von_mises_MPa"),
                        "max_pressure_MPa": contact["max_pressure_GPa"] * GPA_TO_MPA,
                        "contact_radius_um": contact["contact_radius_um"]})
    return table


def save_contact_and_residual_stress_figure(combined, path, title=None):
    """Von Mises stress (MPa) against depth (µm): Hertz alone, residual stress, and both together (PNG + TIFF)."""
    depth = combined["depth_um"].to_numpy()
    curves = [(depth, combined["hertz_von_mises_MPa"].to_numpy()),
              (depth, combined["residual_stress_MPa"].to_numpy()),
              (depth, combined["combined_von_mises_MPa"].to_numpy())]
    labels = ["Hertz (von Mises)", "Residual stress", "Combined (von Mises)"]
    return save_plot_figure(curves, path, x_label="Depth (µm)", y_label="Stress (MPa)", curve_labels=labels,
                            zero_line=True, title=title)


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _in_plane_residual_stresses(profile, depths):
    """Residual stress in x (phi_0) and y (phi_90) at the given depths, interpolated; equi-biaxial if one direction."""
    notes = []
    directions = sorted(profile["direction"].unique())
    if "phi_0" in directions and "phi_90" in directions:
        x_rows, y_rows = profile[profile["direction"] == "phi_0"], profile[profile["direction"] == "phi_90"]
    else:
        if len(directions) > 1:
            raise ValueError(f"Directions {directions}: give phi_0 and phi_90, or one direction only")
        x_rows = y_rows = profile
        notes.append(f"only direction {directions[0]}: residual stress taken as equal in x and y (equi-biaxial)")
    deepest = min(x_rows["depth_um"].max(), y_rows["depth_um"].max())
    if depths.max() > deepest:
        notes.append(f"residual stress measured only to {deepest:g} µm; held constant below that depth")
    shallowest = max(x_rows["depth_um"].min(), y_rows["depth_um"].min())
    if shallowest > 0:
        notes.append(f"the shallowest measurement is at {shallowest:g} µm; its value is used from the surface down "
                     "to that depth (the 'surface' residual stress is really the value there)")
    residual_x = np.interp(depths, x_rows["depth_um"], x_rows["stress_MPa"])
    residual_y = np.interp(depths, y_rows["depth_um"], y_rows["stress_MPa"])
    return residual_x, residual_y, notes


def _von_mises_and_tresca(sigma_x, sigma_y, sigma_z):
    """Von Mises stress and largest shear stress from three principal stresses (same units)."""
    von_mises = np.sqrt(((sigma_x - sigma_y) ** 2 + (sigma_y - sigma_z) ** 2 + (sigma_z - sigma_x) ** 2) / 2)
    principal = np.stack([sigma_x, sigma_y, sigma_z])
    tresca = (principal.max(axis=0) - principal.min(axis=0)) / 2
    return von_mises, tresca


def _largest(table, column):
    """Depth and value of the largest entry of a column."""
    row = table.loc[table[column].idxmax()]
    return {"depth_um": float(row["depth_um"]), "stress_MPa": float(row[column])}
