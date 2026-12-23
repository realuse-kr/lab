import struct
import zlib

DT = 0.010
DEFAULT_GAINS = (2.0, 20.0)


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


# REQ-02
def limit_command(cmd_deg):
    return clamp(cmd_deg, -180.0, 180.0)


def shape_command(cmd_deg, prev_deg):
    step = 120.0 * DT
    return prev_deg + clamp(cmd_deg - prev_deg, -step, step)


class Controller:
    def __init__(self, gains=DEFAULT_GAINS):
        self.kp, self.ki = gains
        self.integral = 0.0

    def update(self, error_deg):
        candidate = self.integral + self.ki * DT * error_deg
        raw = self.kp * error_deg + candidate
        out = limit_output(raw)
        if out == raw:
            self.integral = candidate
        return out


def limit_output(volt):
    return clamp(volt, -10.0, 10.0)


class Smoother:
    def __init__(self, tau=0.005):
        self.a = DT / (tau + DT)
        self.y = None

    def update(self, x):
        self.y = x if self.y is None else self.y + self.a * (x - self.y)
        return self.y


class RangeMonitor:
    def __init__(self):
        self.count = 0
        self.last = None

    def update(self, meas_deg):
        bad = meas_deg < -180.0 or meas_deg > 180.0
        if bad and meas_deg == self.last:
            self.count += 1
        else:
            self.count = 1 if bad else 0
        self.last = meas_deg
        return self.count >= 3


class LimitMonitor:
    def __init__(self):
        self.t = 0.0
        self.latched = False

    def update(self, amp):
        self.t = self.t + DT if amp > 10.0 else 0.0
        if self.t > 0.100:
            self.latched = True
        return self.latched

    def reset(self):
        self.t, self.latched = 0.0, False


def select_output(volt, range_fault, limit_fault):
    if limit_fault:
        return 0.0
    return volt


def pack_status(pos_deg, amp, code):
    return struct.pack("<ffB", pos_deg, amp, code)


def load_gains(blob):
    body, crc = blob[:8], struct.unpack("<I", blob[8:12])[0]
    if zlib.crc32(body) != crc:
        return DEFAULT_GAINS
    return struct.unpack("<ff", body)
