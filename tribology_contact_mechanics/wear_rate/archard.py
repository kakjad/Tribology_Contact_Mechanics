r"""
Wear rates: the sliding distance of a reciprocating test, the specific wear rate
(Archard) and the energy wear coefficient (wear volume per joule dissipated).

HOW TO USE

    from tribology_contact_mechanics.file_readers.tst import read_tst
    from tribology_contact_mechanics.fretting_loops.fretting_loops import dissipated_energy_per_cycle
    from tribology_contact_mechanics.wear_rate.archard import sliding_distance_m, specific_wear_rate, energy_wear_coefficient

    test = read_tst(r"C:\path\to\your\WR_RT_TR1.tst")
    stage_distance = sliding_distance_m(test)                     # about 76 m (72 000 cycles of a 0.53 mm stroke)
    contact_distance = sliding_distance_m(test, at_contact=True)  # about 24 m: the slip at the contact
    k = specific_wear_rate(volume_um3=1.0e6, normal_force_N=25, sliding_distance_m=contact_distance)
    energy = dissipated_energy_per_cycle(test)["cumulative_dissipated_energy_J"].iloc[-1]
    alpha = energy_wear_coefficient(volume_um3=1.0e6, dissipated_energy_J=energy)
    print(f"k = {k:.3g} mm³/(N·m), alpha = {alpha:.3g} µm³/J")

WHAT IT CALCULATES
  sliding_distance_m(test): the distance the STAGE travels: in every complete cycle it
    goes 4 x its displacement amplitude delta* (there and back), with delta* from a sine fit
    of the stroke in each cycle (tribology_contact_mechanics/fretting_loops/cycles.py explains why).
  sliding_distance_m(test, at_contact=True): the distance the ball actually SLIDES over
    the sample. Part of the stage motion is taken up elastically (the set-up and the
    contact deflect before the ball slides), which slants the fretting loop. For a
    gross-slip loop shaped like a parallelogram (sliding at force Q*, elastic otherwise)
    the loop area is Ed = 4 Q* delta_0, where delta_0 is the half-opening of the loop, i.e.
    the slip amplitude at the contact (the opening is the basis of the sliding ratio
    B = delta_0 / delta*, Fouvry, Kapsa & Vincent, Wear 185 (1995) 35-46). So the slip per
    cycle is 4 delta_0 = Ed / Q*, summed over all cycles. In the IN625 tests this is only
    0.3-0.4 of the stage distance at room temperature (about 0.25 at 700 °C).
  specific_wear_rate: k = V / (F_N s) in mm³/(N·m), the wear volume per unit normal load
    and sliding distance (Archard, J. Appl. Phys. 24 (1953) 981-988: V = K F_N s / H; the
    dimensional coefficient k = K / H is the usual "specific wear rate").
  energy_wear_coefficient: alpha = V / sum(Ed) in µm³/J, the wear volume per joule of
    friction energy dissipated in the contact (Fouvry, Liskiewicz, Kapsa, Hannel & Sauger,
    Wear 255 (2003) 287-298). It joins tests with different displacement amplitudes and
    friction onto one line, which Archard's k often does not do in fretting.

NOTES
  - Say which distance you used: k from the stage distance is 2.5-4 times smaller than
    k from the contact slip for the IN625 tests.
  - The contact slip assumes a parallelogram-like gross-slip loop; it is meaningless for
    partial slip (energy ratio below about 0.2).
  - Use the NET wear volume of the scar (worn minus piled-up material) or the worn volume,
    and say which; volumes come from the wear_scar package.
"""

from tribology_contact_mechanics.fretting_loops.cycles import sine_fit_per_cycle
from tribology_contact_mechanics.fretting_loops.fretting_loops import dissipated_energy_per_cycle

UM_TO_M = 1e-6          # µm -> m (formula constant)
J_PER_N_TO_M = 1.0      # J / N = m: Ed / Q* is a length
UM3_TO_MM3 = 1e-9       # µm³ -> mm³ (formula constant)


def sliding_distance_m(test, at_contact=False):
    """Total sliding distance (m): of the stage (4 x displacement amplitude per cycle), or, with
    at_contact=True, of the ball over the sample (dissipated energy / force amplitude per cycle)."""
    if test["stroke_position_um"].isna().all():
        raise ValueError("This test has no stroke channel (LVDT): the sliding distance cannot be measured")
    if at_contact:
        energy = dissipated_energy_per_cycle(test)
        slip_per_cycle_m = energy["dissipated_energy_J"] / energy["tangential_force_amplitude_N"] * J_PER_N_TO_M
        return float(slip_per_cycle_m.sum())
    amplitudes_um = sine_fit_per_cycle(test, "stroke_position_um")["amplitude"]
    return float(4 * amplitudes_um.sum() * UM_TO_M)


def specific_wear_rate(volume_um3, normal_force_N, sliding_distance_m):
    """Archard specific wear rate k = V / (F_N s), in mm³/(N·m)."""
    return volume_um3 * UM3_TO_MM3 / (normal_force_N * sliding_distance_m)


def energy_wear_coefficient(volume_um3, dissipated_energy_J):
    """Energy wear coefficient alpha = V / (total dissipated energy), in µm³/J."""
    return volume_um3 / dissipated_energy_J
