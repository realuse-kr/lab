TS = 0.010


class RateLimiter:
    def __init__(self, max_step=0.05):
        self.max_step = max_step
        self.value = 0.0

    def update(self, command):
        delta = command - self.value
        if delta > self.max_step:
            delta = self.max_step
        elif delta < -self.max_step:
            delta = -self.max_step
        self.value += delta
        return self.value


class LowPass:
    def __init__(self, tau=0.030):
        self.a = TS / (tau + TS)
        self.y = None

    def update(self, x):
        if self.y is None:
            self.y = x
        else:
            self.y += self.a * (x - self.y)
        return self.y


class PI:
    def __init__(self, kp=2.0, ki=20.0, limit=1.8):
        self.kp = kp
        self.ki = ki
        self.limit = limit
        self.integral = 0.0

    def update(self, error):
        raw = self.kp * error + self.integral
        out = max(-self.limit, min(self.limit, raw))
        if raw == out or (raw - out) * error < 0:
            self.integral += self.ki * TS * error
        return out

    def reset(self):
        self.integral = 0.0


class OverCurrent:
    def __init__(self, threshold=10.0, count=5):
        self.threshold = threshold
        self.limit_count = count
        self.count = 0
        self.fault = False

    def update(self, current):
        if abs(current) > self.threshold:
            self.count += 1
        else:
            self.count = 0
        if self.count >= self.limit_count:
            self.fault = True
        return self.fault

    def reset(self):
        self.count = 0
        self.fault = False


class ServoController:
    def __init__(self):
        self.rate = RateLimiter()
        self.filter = LowPass()
        self.pi = PI()
        self.oc = OverCurrent()

    def update(self, command, position, current):
        ref = self.rate.update(command)
        meas = self.filter.update(position)
        out = self.pi.update(ref - meas)
        if self.oc.update(current):
            return 0.0
        return out

    def reset(self):
        self.oc.reset()
        self.pi.reset()
