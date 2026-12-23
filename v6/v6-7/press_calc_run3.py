# pressure sensor calc  v3 (do not touch!!)
"""Pressure sensor calibration: line fits, conversion, smoothing, reporting.

Sensor model: voltage = gain * pressure + offset  (kPa, V).
A voltage equal to BAD marks an invalid sample.
"""
import math

import numpy as np

BAD = -999                      # marker for an invalid voltage sample
V_MIN, V_MAX = 0.0, 5.0         # valid voltage range [V]

MODE_BATCH = 0
MODE_RLS = 1
MODE_CONVERT = 2
MODE_SMOOTH = 3

RLS_P0 = 10000.0                # initial covariance (diagonal)
DEFAULT_WINDOW = 5              # moving-average window when n == 0
MAX_RECORDS = 100               # addrec() keeps only this many entries

NOMINAL_GAIN = 0.04             # [V/kPa]
NOMINAL_OFFSET = 0.5            # [V]
GAIN_TOLERANCE = 0.002          # report() flags a larger deviation
SIM_NOISE = 0.02                # simulated noise, standard deviation [V]

# Module state, readable by callers.
DATA = []                       # default store of addrec()
flag = 0                        # set to 1 by an unknown proc() mode, never reset
lastgain = None                 # gain from the latest successful fit


def proc(a, b, mode=0, n=0, lam=1.0, out=None, dbg=False):
    """Run one calculation, selected by mode.

    mode 0: batch least squares. a = pressures, b = voltages.
            Returns [gain, offset, samples used], or None if no fit is possible.
            Overwrites out-of-range voltages in b with BAD.
    mode 1: recursive least squares with forgetting factor lam.
            Returns [gain, offset, len(a)]; if n > 0, returns instead the
            history [[index, gain, offset], ...] at every n-th index.
    mode 2: voltage to pressure. a = [gain, offset, ...], b = voltages.
            Returns pressures; BAD samples become NaN.
    mode 3: moving average of b over n samples (0 means DEFAULT_WINDOW).
    Any other mode sets flag to 1 and returns -1.

    out and dbg are unused; they are kept for existing callers.
    """
    global flag
    if mode == MODE_BATCH:
        return _fit_batch(a, b)
    if mode == MODE_RLS:
        return _fit_rls(a, b, n, lam)
    if mode == MODE_CONVERT:
        return _to_pressure(b, gain=a[0], offset=a[1])
    if mode == MODE_SMOOTH:
        return _moving_average(b, n)
    flag = 1
    return -1


def _fit_batch(pressures, voltages):
    """Least-squares line fit. Marks out-of-range voltages BAD in place."""
    global lastgain
    sum_p = sum_v = sum_pp = sum_pv = 0.0
    count = 0
    for i, p in enumerate(pressures):
        v = voltages[i]
        if v == BAD:
            continue
        if v < V_MIN or v > V_MAX:
            voltages[i] = BAD   # report() relies on this
            continue
        sum_p += p
        sum_v += v
        sum_pp += p * p
        sum_pv += p * v
        count += 1

    if count < 2:
        return None
    det = count * sum_pp - sum_p * sum_p
    if det == 0:
        return None
    gain = (count * sum_pv - sum_p * sum_v) / det
    offset = (sum_v - gain * sum_p) / count
    lastgain = gain
    return [gain, offset, count]


def _fit_rls(pressures, voltages, every, lam):
    """Recursive least-squares line fit. Skips BAD, does no range check."""
    global lastgain
    gain = offset = 0.0
    # Symmetric 2x2 covariance matrix [[p00, p01], [p01, p11]].
    p00, p01, p11 = RLS_P0, 0.0, RLS_P0
    history = []
    for i, p in enumerate(pressures):
        v = voltages[i]
        if v == BAD:
            continue
        # Covariance times the regressor [p, 1].
        q0 = p00 * p + p01
        q1 = p01 * p + p11
        den = lam + p * q0 + q1
        k0 = q0 / den
        k1 = q1 / den

        error = v - (gain * p + offset)
        gain = gain + k0 * error
        offset = offset + k1 * error

        p00 = (p00 - k0 * q0) / lam
        p01 = (p01 - k0 * q1) / lam
        p11 = (p11 - k1 * q1) / lam

        if every > 0 and i % every == 0:
            history.append([i, gain, offset])

    lastgain = gain
    if every > 0:
        return history
    return [gain, offset, len(pressures)]


def _to_pressure(voltages, gain, offset):
    """Convert voltages to kPa, clipped at 0 and rounded to 2 decimals."""
    pressures = []
    for v in voltages:
        if v == BAD:
            pressures.append(float("nan"))
            continue
        p = (v - offset) / gain
        if p < 0:
            p = 0.0
        pressures.append(round(p, 2))
    return pressures


def _moving_average(voltages, window):
    """Trailing mean that ignores BAD samples.

    A window without valid samples repeats the previous output (0.0 at start).
    """
    if window == 0:
        window = DEFAULT_WINDOW
    averages = []
    for i in range(len(voltages)):
        # Plain loop: sum() rounds differently from Python 3.12 on.
        total = 0.0
        count = 0
        for j in range(max(0, i - window + 1), i + 1):
            if voltages[j] != BAD:
                total += voltages[j]
                count += 1
        if count > 0:
            averages.append(total / count)
        else:
            averages.append(averages[-1] if averages else 0.0)
    return averages


def addrec(name, val, store=DATA):
    """Append (name, val), drop the oldest beyond MAX_RECORDS, return the size.

    The default store is deliberately the shared DATA list.
    """
    store.append((name, val))
    if len(store) > MAX_RECORDS:
        store.pop(0)
    return len(store)


def stat(v):
    """Return (mean, sample standard deviation), ignoring BAD values."""
    # Welford's method.
    count = 0
    mean = 0.0
    sq_dev = 0.0
    for x in v:
        if x == BAD:
            continue
        count += 1
        delta = x - mean
        mean = mean + delta / count
        sq_dev = sq_dev + delta * (x - mean)
    if count < 2:
        return (mean, 0.0)
    return (mean, math.sqrt(sq_dev / (count - 1)))


def report(a, b):
    """Fit a (pressures) and b (voltages), record and return a summary line.

    Returns "NO FIT", without recording it, if no fit is possible.
    Overwrites out-of-range voltages in b with BAD, as proc() mode 0 does.
    """
    fit = proc(a, b, MODE_BATCH)
    if fit is None:
        return "NO FIT"
    gain, offset, count = fit

    converted = proc([gain, offset], b, MODE_CONVERT)
    errors = [p - a[i] for i, p in enumerate(converted) if p == p]  # skip NaN
    err_mean, err_std = stat(errors)

    txt = "GAIN %.5f OFFSET %.4f N %d" % (gain, offset, count)
    txt += " ERR %.3f +- %.3f" % (err_mean, err_std)
    if abs(gain - NOMINAL_GAIN) > GAIN_TOLERANCE:
        txt += " *CHECK*"
    addrec("report", txt)
    return txt


def simdata(n, seed=1, bad=0):
    """Return n simulated (pressures, voltages); bad = probability of BAD."""
    rng = np.random.RandomState(seed)
    pressures = []
    voltages = []
    for _ in range(n):
        # The order of random draws fixes the data for a given seed.
        p = 5.0 * rng.randint(0, 21)
        v = NOMINAL_GAIN * p + NOMINAL_OFFSET + SIM_NOISE * rng.randn()
        if bad > 0 and rng.rand() < bad:
            v = BAD
        pressures.append(p)
        voltages.append(v)
    return pressures, voltages
