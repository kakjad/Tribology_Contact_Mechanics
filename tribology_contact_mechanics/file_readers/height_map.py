"""
HeightMap: a 2-D surface scan (e.g. of a wear scar) in micrometres. Returned by
read_opdx for 3-D scans; used by tribology_contact_mechanics.wear_scar.wear_volume.

HOW TO USE

    import numpy as np
    from tribology_contact_mechanics.file_readers.height_map import HeightMap

    scan = HeightMap(heights_um=np.zeros((300, 400)), x_step_um=5.0, y_step_um=5.0)
    print(scan.shape, scan.length_x_um, scan.length_y_um)   # (300, 400) 2000.0 1500.0
    x_um, y_um = scan.x_positions_um(), scan.y_positions_um()

NOTES
  - heights_um[row, column]: rows run along y, columns along x, starting at the
    first point the profiler measured. Missing points are NaN.
  - x_step_um and y_step_um may differ (a stylus profiler often scans lines
    further apart than the points along a line).
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class HeightMap:
    heights_um: np.ndarray          # (n_rows = y, n_columns = x), µm, NaN = not measured
    x_step_um: float                # distance between neighbouring columns, µm
    y_step_um: float                # distance between neighbouring rows, µm
    source_file: str = ""
    metadata: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.heights_um.shape

    @property
    def length_x_um(self):
        """Size of the map along x: number of columns x step (each point counts as one step wide)."""
        return self.heights_um.shape[1] * self.x_step_um

    @property
    def length_y_um(self):
        """Size of the map along y: number of rows x step (each point counts as one step wide)."""
        return self.heights_um.shape[0] * self.y_step_um

    def x_positions_um(self):
        """x of every column, µm, starting at 0."""
        return np.arange(self.heights_um.shape[1]) * self.x_step_um

    def y_positions_um(self):
        """y of every row, µm, starting at 0."""
        return np.arange(self.heights_um.shape[0]) * self.y_step_um
