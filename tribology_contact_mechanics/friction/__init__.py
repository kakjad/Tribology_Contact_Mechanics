"""
friction: coefficient of friction (COF) of reciprocating / fretting tests. See tribology_contact_mechanics/friction/friction_coefficient.py.

    from tribology_contact_mechanics.friction.friction_coefficient import (
        friction_per_cycle,        # one row per cycle: forces, COF as mean |Q|/P and as Q*/P
        steady_state_friction,     # mean and SD of the COF after the running-in period
        average_over_time,         # average a per-cycle column over 2-s blocks (for plots)
        save_friction_figure,      # COF against time for one or more tests
    )
"""
