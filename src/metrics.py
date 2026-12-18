import numpy as np

def detection_rate(alarm, onset):
    """Fraction of samples after fault onset that raise an alarm (%)."""
    return 100.0 * np.mean(alarm[onset:])

def false_alarm_rate(alarm, start=0, end=None):
    """Fraction of fault-free samples that raise an alarm (%)."""
    a = alarm[start:end]
    a = a[~np.isnan(a.astype(float))] if a.dtype != bool else a
    return 100.0 * np.mean(a)

def detection_delay(alarm, onset, consecutive=6, dt_min=3.0):
    """Minutes from onset to the first of `consecutive` alarms in a row (None = missed)."""
    a = alarm[onset:].astype(int)
    if len(a) < consecutive:
        return None
    run = np.convolve(a, np.ones(consecutive, int), "valid")
    idx = np.flatnonzero(run == consecutive)
    return None if idx.size == 0 else float(idx[0] * dt_min)
