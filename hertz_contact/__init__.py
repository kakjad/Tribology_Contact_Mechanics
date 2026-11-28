"""
hertz_contact: elastic (Hertz) contact of a ball on a flat, alone and combined with a measured
residual-stress profile. See hertz_contact/hertz_contact.py and hertz_contact/contact_with_residual_stress.py.

    from hertz_contact.hertz_contact import (
        ball_on_flat_contact,             # contact radius, max/mean pressure, approach, max shear stress and its depth
        stresses_below_contact_centre,    # radial, vertical, shear and von Mises stress against depth
        trailing_edge_tension_GPa,        # surface tension at the trailing edge of a sliding ball (Hamilton 1983)
        gross_slip_displacement_um,       # displacement at which the whole contact slides (Mindlin)
    )
    from hertz_contact.contact_with_residual_stress import (
        add_residual_stress_to_contact_stresses,    # Hertz + residual stress: von Mises and Tresca against depth
        save_contact_and_residual_stress_figure,    # stress against depth: Hertz, residual, combined
    )
"""
