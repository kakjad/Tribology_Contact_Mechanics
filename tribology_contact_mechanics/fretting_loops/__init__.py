"""
fretting_loops: fretting loops, dissipated energy and the sliding regime. See tribology_contact_mechanics/fretting_loops/fretting_loops.py.

    from tribology_contact_mechanics.fretting_loops.cycles import (
        cycle_numbers,                   # which cycle every sample belongs to
        sine_fit_per_cycle,              # sine fit of a column within every cycle (mean, amplitude, ...)
        averaging_factor,                # how much the recorder's averaging shrinks a sine
        measured_cycle_frequency_Hz,     # cycle frequency from the data
    )
    from tribology_contact_mechanics.fretting_loops.fretting_loops import (
        loop_for_cycle,                  # tangential force against displacement for one cycle
        dissipated_energy_per_cycle,     # loop energy (J) per cycle, cumulative energy, energy ratio, energy COF
        slip_regime,                     # gross or partial slip from the energy ratio (Fouvry et al. 1995)
        save_fretting_loop_figure,       # loops of chosen cycles
        save_dissipated_energy_figure,   # cumulative (or per-cycle) energy against cycles
    )
"""
