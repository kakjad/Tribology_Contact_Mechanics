r"""
Split a reciprocating (fretting) test into single back-and-forth cycles, and fit a
sine to any signal within each cycle. Used by the friction, fretting_loops and
wear_rate packages.

HOW TO USE

    from tribology_contact_mechanics.file_readers.tst import read_tst
    from tribology_contact_mechanics.fretting_loops.cycles import cycle_numbers, sine_fit_per_cycle

    test = read_tst(r"C:\path\to\your\WR_RT_TR1.tst")
    numbers = cycle_numbers(test)          # one number per record: 1, 1, ..., 2, 2, ...; 0 = not in a full cycle
    print(numbers.max(), "complete cycles")
    stroke = sine_fit_per_cycle(test, "stroke_position_um")
    print(stroke["amplitude"].median(), "µm displacement amplitude")

WHAT IT CALCULATES
  cycle_numbers: a cycle starts every time the stage crosses the middle of its stroke
  moving in the + direction (stroke position minus its median goes from below 0 to 0 or
  above). Every record from one such crossing up to the record before the next belongs
  to one cycle. Records before the first crossing and after the last one are not part of
  a complete cycle and get 0. Two checks stop with a clear message instead of giving
  wrong numbers:
    - at least MINIMUM_RECORDS_PER_CYCLE (6) records per cycle: fewer cannot describe a
      loop (e.g. 10 Hz fretting recorded at 10 records per second);
    - regular cycles (their lengths vary by less than 25 %): noise on a flat stroke signal
      (a pin-on-disk test, a stage that did not move) gives irregular "cycles".
  If the file has no stroke channel, cycles are counted from time x oscillation
  frequency instead (assumes the drive started at time 0).

  sine_fit_per_cycle: for every cycle, the least-squares fit
      value(t) = mean + cosine_part cos(2 pi f t) + sine_part sin(2 pi f t)
  through that cycle's records, where f = (number of cycle starts - 1) / (time between
  the first and the last start), the average cycle frequency. amplitude =
  sqrt(cosine_part² + sine_part²). It is the same as running numpy.linalg.lstsq on each
  cycle's records separately; the code just does all cycles at once.
  Why a fit: with only 10 records per cycle (100 records/s, 10 Hz fretting) the records
  usually miss the turning points, so (max - min) / 2 reads up to cos(18°) = 0.951 of the
  real amplitude. The UMT drive moves sinusoidally (fit residual about 1.3 % of the
  amplitude in the IN625 tests), so the fit recovers the amplitude from any 10 records.
  Averaging correction: every record is the mean of FilterWidth raw samples taken at
  SamplingRate (see tribology_contact_mechanics/file_readers/tst.py), which shrinks a sine of frequency f by
      sin(pi f N / fs) / (N sin(pi f / fs))       (N = FilterWidth, fs = SamplingRate)
  = 0.984 for 10 Hz, N = 10, fs = 1000 Hz. The fitted cosine and sine parts are divided by
  this factor, so the amplitudes describe the real motion and force.

NOTES
  - The middle of the stroke is the median of the whole test, so a slow drift of the
    stroke centre smaller than the stroke amplitude does no harm.
  - The UMT drive is locked to the recorder (exactly 10.000 Hz in the IN625 tests), so the
    records fall at the same points of every cycle for a whole test.
"""

import numpy as np
import pandas as pd

MINIMUM_RECORDS_PER_CYCLE = 6
MAXIMUM_CYCLE_LENGTH_SCATTER = 0.25     # standard deviation / mean of the cycle lengths


def cycle_numbers(test):
    """Cycle number (1, 2, ...) of every record of a TRIBOLOGY TEST table; 0 = outside a complete cycle."""
    stroke = test["stroke_position_um"].to_numpy()
    if np.all(np.isnan(stroke)):
        return _cycle_numbers_from_time(test)

    centred = stroke - np.nanmedian(stroke)
    # index of the first record of every new cycle: centred goes from < 0 to >= 0
    starts = np.flatnonzero((centred[:-1] < 0) & (centred[1:] >= 0)) + 1
    if len(starts) < 2:
        raise ValueError("Fewer than one complete stroke cycle found in this test")
    _check_cycles(np.diff(starts), test)

    # for every record: how many cycle starts are at or before it  ->  1 in the first cycle, 2 in the second, ...
    numbers = np.searchsorted(starts, np.arange(len(stroke)), side="right")
    numbers[numbers == len(starts)] = 0          # after the last start: the cycle is not complete
    return numbers


def measured_cycle_frequency_Hz(test, numbers=None):
    """Average cycle frequency from the data: (number of cycle starts - 1) / (time from the first to the last start)."""
    numbers = cycle_numbers(test) if numbers is None else numbers
    time = test["time_s"].to_numpy()
    # first record of every cycle: where the cycle number goes up (cycle 1 starts where 0 changes to 1)
    first_record_times = time[np.flatnonzero(np.diff(numbers) > 0) + 1]
    return (len(first_record_times) - 1) / (first_record_times[-1] - first_record_times[0])


def averaging_factor(test, frequency_Hz):
    """How much the recorder's averaging shrinks a sine of this frequency (1 = not at all)."""
    samples_per_record = test.attrs.get("recorder_filter_width", 1.0)
    raw_rate = test.attrs.get("recorder_sampling_rate_Hz", np.nan)
    if not np.isfinite(raw_rate) or samples_per_record <= 1:
        return 1.0
    angle = np.pi * frequency_Hz / raw_rate
    return np.sin(samples_per_record * angle) / (samples_per_record * np.sin(angle))


def sine_fit_per_cycle(test, column, numbers=None):
    """Least-squares sine fit of `column` within every cycle, corrected for the recorder's averaging:
    one row per cycle with mean, cosine_part, sine_part and amplitude (same units as the column)."""
    numbers = cycle_numbers(test) if numbers is None else numbers
    frequency = measured_cycle_frequency_Hz(test, numbers)
    angular_frequency = 2 * np.pi * frequency
    inside = numbers > 0
    cycle = numbers[inside]
    time = test["time_s"].to_numpy()[inside]
    values = test[column].to_numpy()[inside]
    if np.any(np.isnan(values)):
        raise ValueError(f"Column {column} has missing values (NaN) inside the cycles; cannot fit them")
    # the three fitted shapes, evaluated at every record
    shapes = [np.ones_like(time), np.cos(angular_frequency * time), np.sin(angular_frequency * time)]

    # least squares for every cycle at once: build each cycle's 3 x 3 normal equations from sums over its records
    n_cycles = numbers.max()
    matrix = np.zeros((n_cycles, 3, 3))
    right_side = np.zeros((n_cycles, 3))
    for i in range(3):
        right_side[:, i] = np.bincount(cycle, weights=shapes[i] * values, minlength=n_cycles + 1)[1:]
        for j in range(3):
            matrix[:, i, j] = np.bincount(cycle, weights=shapes[i] * shapes[j], minlength=n_cycles + 1)[1:]
    mean, cosine_part, sine_part = np.linalg.solve(matrix, right_side[..., None])[..., 0].T

    shrink = averaging_factor(test, frequency)          # undo the recorder's averaging
    cosine_part, sine_part = cosine_part / shrink, sine_part / shrink
    fit = pd.DataFrame({"cycle": np.arange(1, n_cycles + 1), "mean": mean, "cosine_part": cosine_part,
                        "sine_part": sine_part, "amplitude": np.hypot(cosine_part, sine_part)})
    fit.attrs.update({"frequency_Hz": frequency, "averaging_factor": shrink})
    return fit


def _check_cycles(cycle_lengths, test):
    """Stop with a clear message if the 'cycles' are too short or irregular to be real stroke cycles."""
    rate = test.attrs.get("sampling_rate_Hz", np.nan)
    set_frequency = test.attrs.get("oscillation_frequency_Hz", np.nan)
    too_slow = (f"at least {MINIMUM_RECORDS_PER_CYCLE} records per cycle are needed to analyse single cycles. "
                "Record the test faster (smaller FilterWidth on the UMT).")
    if np.isfinite(set_frequency) and set_frequency > 0 and rate / set_frequency < MINIMUM_RECORDS_PER_CYCLE:
        raise ValueError(f"The test was recorded at {rate:g} records per second for {set_frequency:g} Hz fretting, "
                         f"only {rate / set_frequency:.1f} records per cycle: " + too_slow)
    scatter = np.std(cycle_lengths) / np.mean(cycle_lengths)
    if scatter > MAXIMUM_CYCLE_LENGTH_SCATTER:
        raise ValueError(
            f"The stroke signal does not oscillate regularly (cycle lengths vary by {100 * scatter:.0f} %). "
            "Is this a reciprocating test? (In a pin-on-disk test the LVDT channel is not a stroke.)")
    typical = np.median(cycle_lengths)
    if typical < MINIMUM_RECORDS_PER_CYCLE:
        raise ValueError(f"Only about {typical:.0f} records per stroke cycle: " + too_slow)


def _cycle_numbers_from_time(test):
    frequency = test.attrs.get("oscillation_frequency_Hz", np.nan)
    if not frequency or np.isnan(frequency):
        raise ValueError("No stroke channel and no oscillation frequency: cannot find cycles")
    numbers = np.floor(test["time_s"].to_numpy() * frequency).astype(int) + 1
    numbers[numbers == numbers.max()] = 0        # the last, probably incomplete, cycle
    return numbers
