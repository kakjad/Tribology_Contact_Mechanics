"""
Hertz contact of a ball pressed on a flat: contact radius, contact pressures, the
stresses below the contact centre, the tension at the trailing edge when the ball
slides, and the displacement needed for the whole contact to slide - at the START of
a test (before wear flattens the ball and the scar).

HOW TO USE

    import numpy as np
    from tribology_contact_mechanics.hertz_contact.hertz_contact import (ball_on_flat_contact, stresses_below_contact_centre,
                                             trailing_edge_tension_GPa, gross_slip_displacement_um)

    contact = ball_on_flat_contact(normal_force_N=25, ball_diameter_mm=9.525,
                                   ball_modulus_GPa=310, ball_poisson_ratio=0.27,       # Si3N4 ball
                                   flat_modulus_GPa=207.5, flat_poisson_ratio=0.278)    # IN625 flat
    print(contact["contact_radius_um"], contact["max_pressure_GPa"])
    stresses = stresses_below_contact_centre(contact, depths_um=np.linspace(0, 400, 801))
    print(trailing_edge_tension_GPa(contact, friction_coefficient=0.55))   # about 1.68 GPa
    print(gross_slip_displacement_um(contact, friction_coefficient=0.55))  # about 1.05 µm

WHAT IT CALCULATES (Hertz, J. reine angew. Math. 92 (1882) 156-171; formulas as in
K.L. Johnson, Contact Mechanics, Cambridge University Press, 1985, Ch. 3, 4 and 7)
  effective modulus      1/E* = (1 - nu_ball²)/E_ball + (1 - nu_flat²)/E_flat
  contact radius         a = (3 P R / (4 E*))^(1/3), R = ball radius
  maximum pressure       p0 = 3 P / (2 pi a²)       (at the centre)
  mean pressure          pm = P / (pi a²) = 2/3 p0
  approach               delta = a² / R             (how far ball and flat move together)
  stresses on the axis below the centre (Johnson eq. 3.45), at depth z, in the flat:
      sigma_z = -p0 / (1 + z²/a²)                                   (vertical)
      sigma_r = sigma_theta = -p0 [ (1 + nu)(1 - (z/a) arctan(a/z)) - 1 / (2 (1 + z²/a²)) ]
      tau = |sigma_z - sigma_r| / 2, the largest shear stress (Tresca), whose maximum
      (about 0.31 p0 at z = 0.48 a for nu = 0.3) is where plastic yield starts first.
      On the axis the von Mises stress is |sigma_z - sigma_r| = 2 tau.
  trailing_edge_tension_GPa: when the ball slides with friction coefficient mu, the
      largest tensile stress at the surface sits at the trailing edge of the contact:
      sigma_t = p0 [ (1 - 2 nu)/3 + (4 + nu) pi mu / 8 ]
      (Hamilton, Proc. Inst. Mech. Eng. C 197 (1983) 53-59). This tension opens cracks.
  gross_slip_displacement_um: Mindlin's tangential displacement at which the whole
      contact slides (Q = mu P), delta_t = 3 mu P / (16 a) [ (2 - nu_ball)/G_ball + (2 - nu_flat)/G_flat ],
      G = E / (2 (1 + nu)) (Mindlin, J. Appl. Mech. 16 (1949) 259-268; Johnson Ch. 7).
      A displacement amplitude larger than delta_t means gross slip.

NOTES
  - Valid for smooth, elastic contact. The stresses below the centre are for a ball that
    presses without sliding; friction moves the largest shear stress towards the surface
    (Hamilton 1983) - only the trailing-edge tension is given here.
  - After running-in the ball and the scar conform, so the real pressure drops quickly.
  - The UMT measures the displacement at the stage, which also deflects the set-up, so the
    measured amplitude needed for gross slip is much larger than Mindlin's delta_t.
"""

import numpy as np
import pandas as pd

MM_TO_M = 1e-3
GPA_TO_PA = 1e9
M_TO_UM = 1e6


def ball_on_flat_contact(normal_force_N, ball_diameter_mm, ball_modulus_GPa, ball_poisson_ratio,
                         flat_modulus_GPa, flat_poisson_ratio):
    """Hertz contact of a ball on a flat: a dict of radius (µm), pressures (GPa), max shear stress and its depth,
    plus the inputs (used by the other functions of this module)."""
    radius_m = ball_diameter_mm / 2 * MM_TO_M
    effective_modulus_Pa = 1 / ((1 - ball_poisson_ratio ** 2) / (ball_modulus_GPa * GPA_TO_PA)
                                + (1 - flat_poisson_ratio ** 2) / (flat_modulus_GPa * GPA_TO_PA))
    contact_radius_m = (3 * normal_force_N * radius_m / (4 * effective_modulus_Pa)) ** (1 / 3)
    max_pressure_Pa = 3 * normal_force_N / (2 * np.pi * contact_radius_m ** 2)
    shear_ratio, depth_ratio = _largest_shear_below_centre(flat_poisson_ratio)
    return {
        "effective_modulus_GPa": effective_modulus_Pa / GPA_TO_PA,
        "contact_radius_um": contact_radius_m * M_TO_UM,
        "max_pressure_GPa": max_pressure_Pa / GPA_TO_PA,
        "mean_pressure_GPa": normal_force_N / (np.pi * contact_radius_m ** 2) / GPA_TO_PA,
        "approach_um": contact_radius_m ** 2 / radius_m * M_TO_UM,
        "max_shear_stress_GPa": shear_ratio * max_pressure_Pa / GPA_TO_PA,
        "max_shear_depth_um": depth_ratio * contact_radius_m * M_TO_UM,
        # the inputs, so the stresses and slip can be computed from this dict alone
        "normal_force_N": normal_force_N, "ball_diameter_mm": ball_diameter_mm,
        "ball_modulus_GPa": ball_modulus_GPa, "ball_poisson_ratio": ball_poisson_ratio,
        "flat_modulus_GPa": flat_modulus_GPa, "flat_poisson_ratio": flat_poisson_ratio,
    }


def stresses_below_contact_centre(contact, depths_um):
    """Hertz stresses in the flat on the axis below the contact centre (GPa): a DataFrame with depth_um,
    radial_stress_GPa (= hoop stress), vertical_stress_GPa, max_shear_stress_GPa and von_mises_stress_GPa."""
    radial, vertical = _axis_stress_ratios(np.asarray(depths_um, dtype=float) / contact["contact_radius_um"],
                                           contact["flat_poisson_ratio"])
    p0 = contact["max_pressure_GPa"]
    return pd.DataFrame({"depth_um": depths_um, "radial_stress_GPa": radial * p0,
                         "vertical_stress_GPa": vertical * p0,
                         "max_shear_stress_GPa": np.abs(vertical - radial) / 2 * p0,
                         "von_mises_stress_GPa": np.abs(vertical - radial) * p0})


def trailing_edge_tension_GPa(contact, friction_coefficient):
    """Largest surface tensile stress (GPa) at the trailing edge of a sliding ball (Hamilton 1983)."""
    nu = contact["flat_poisson_ratio"]
    return contact["max_pressure_GPa"] * ((1 - 2 * nu) / 3 + (4 + nu) * np.pi * friction_coefficient / 8)


def gross_slip_displacement_um(contact, friction_coefficient):
    """Mindlin's tangential displacement (µm) at which the whole contact slides."""
    def shear_modulus_GPa(modulus, poisson_ratio):
        return modulus / (2 * (1 + poisson_ratio))
    compliance_per_GPa = ((2 - contact["ball_poisson_ratio"])
                          / shear_modulus_GPa(contact["ball_modulus_GPa"], contact["ball_poisson_ratio"])
                          + (2 - contact["flat_poisson_ratio"])
                          / shear_modulus_GPa(contact["flat_modulus_GPa"], contact["flat_poisson_ratio"]))
    force_over_radius_N_per_um = 3 * friction_coefficient * contact["normal_force_N"] / (16 * contact["contact_radius_um"])
    # N/µm divided by GPa (= 1000 N/mm² = 1e-3 N/µm²) gives 1e3 µm
    return force_over_radius_N_per_um * compliance_per_GPa * 1e3


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _axis_stress_ratios(depth_over_radius, poisson_ratio):
    """sigma_r / p0 and sigma_z / p0 on the axis (Johnson 1985, eq. 3.45); arctan2 keeps z = 0 finite."""
    zeta = np.abs(depth_over_radius)
    vertical = -1 / (1 + zeta ** 2)
    radial = -(1 + poisson_ratio) * (1 - zeta * np.arctan2(1, zeta)) + 0.5 / (1 + zeta ** 2)
    return radial, vertical


def _largest_shear_below_centre(poisson_ratio):
    """Largest tau / p0 on the axis below the contact centre, and its depth z / a."""
    depth = np.linspace(0, 3.0, 300001)              # z / a, fine enough for 4 significant digits
    radial, vertical = _axis_stress_ratios(depth, poisson_ratio)
    shear = np.abs(vertical - radial) / 2
    largest = np.argmax(shear)
    return shear[largest], depth[largest]
