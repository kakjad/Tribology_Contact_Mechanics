"""
shared_figures: the figure style and figure-saving code used by every package,
so all figures look the same and are ready for a journal (300 dpi, PNG + TIFF).

    from tribology_contact_mechanics.shared_figures.journal_style import apply_journal_style    # the paper's style settings
    from tribology_contact_mechanics.shared_figures.figures import (
        save_plot_figure,           # curves, each its own (x, y) pair
        save_bar_figure,            # grouped bars with error bars (samples x temperatures)
        save_map_figure,            # a 2-D map (surface heights) with a colour bar
        save_scatter_map_figure,    # one value at scattered points (hardness of each indent)
        save_figure_png_and_tif,    # save any matplotlib figure as PNG + TIFF, 300 dpi
    )
"""
