"""
wear_scar: size and volume of a wear scar from surface-profiler data (Dektak / Vision64),
measured against the unworn surface around it.

    from tribology_contact_mechanics.wear_scar.profiles import (            # one 2-D cross-section (DataFrame position_um, height_um)
        level_profile,                          # subtract the straight line through the unworn ends
        scar_size,                              # max depth, width, worn and piled-up cross-section areas
        save_profile_figure,                    # paper-style cross-section plot (PNG + TIFF)
    )
    from tribology_contact_mechanics.wear_scar.wear_volume import (         # a 3-D map (HeightMap)
        level_height_map,                       # subtract the plane through the unworn border frame
        find_scar,                              # footprint of the scar and the region around it
        wear_volume,                            # worn, piled-up, net volume (µm³, mm³), depth, footprint
        central_cross_sections,                 # the two lines through the scar centre, as profiles
        save_height_map_figure,                 # map with a height scale centred on 0 (PNG + TIFF)
        save_cross_sections_figure,             # plot of the two central cross-sections (PNG + TIFF)
    )
"""
