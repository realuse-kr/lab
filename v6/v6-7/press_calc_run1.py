"""압력 센서 교정 계산.

압력 a(kPa)와 전압 b(V)로 b = gain * a + offset 직선을 맞추고, 전압을 압력으로 환산한다.
결측 전압은 -999로 표시한다.
"""
import math

import numpy as np

MISSING = -999

# proc()의 mode 값
MODE_BATCH_FIT = 0
MODE_RLS_FIT = 1
MODE_TO_PRESSURE = 2
MODE_MOVING_AVERAGE = 3

VOLT_MIN = 0.0
VOLT_MAX = 5.0
RLS_INITIAL_COVARIANCE = 10000.0
DEFAULT_WINDOW = 5
MAX_RECORDS = 100

NOMINAL_GAIN = 0.04
NOMINAL_OFFSET = 0.5
GAIN_TOLERANCE = 0.002

# 모듈 밖에서 읽을 수 있는 상태
DATA = []         # addrec()의 기본 저장소
flag = 0          # 알 수 없는 mode로 proc()을 부르면 1
lastgain = None   # 마지막으로 구한 gain


def proc(a, b, mode=0, n=0, lam=1.0, out=None, dbg=False):
    """mode에 따라 계산 하나를 실행한다.

    mode 0: 최소제곱 직선 맞춤. [gain, offset, 사용한 점 수], 맞출 수 없으면 None.
            범위(0~5 V)를 벗어난 b 값은 호출자의 리스트에서 -999로 바뀐다.
    mode 1: 재귀 최소제곱(RLS), lam은 망각 계수. [gain, offset, len(a)].
            n > 0이면 n의 배수 번째 점마다 남긴 [i, gain, offset]의 목록.
    mode 2: 전압을 압력으로 환산. 이때 a는 [gain, offset]이다.
    mode 3: 전압의 이동 평균. n은 창 길이이고 0이면 5. a는 쓰지 않는다.
    그 밖:  flag를 1로 바꾸고 -1을 돌려준다.

    out과 dbg는 쓰지 않으며, 기존 호출과의 호환을 위해 남겨 둔다.
    """
    global flag
    if mode == MODE_BATCH_FIT:
        return _fit_batch(a, b)
    if mode == MODE_RLS_FIT:
        return _fit_rls(a, b, n, lam)
    if mode == MODE_TO_PRESSURE:
        return _to_pressure(a[0], a[1], b)
    if mode == MODE_MOVING_AVERAGE:
        return _moving_average(b, DEFAULT_WINDOW if n == 0 else n)
    flag = 1
    return -1


def _fit_batch(pressures, volts):
    global lastgain
    sum_p = sum_v = sum_pp = sum_pv = 0.0
    count = 0
    for i in range(len(pressures)):
        if volts[i] == MISSING:
            continue
        if volts[i] < VOLT_MIN or volts[i] > VOLT_MAX:
            volts[i] = MISSING  # report()의 환산 단계가 이 표시를 쓴다
            continue
        p, v = pressures[i], volts[i]
        sum_p = sum_p + p
        sum_v = sum_v + v
        sum_pp = sum_pp + p * p
        sum_pv = sum_pv + p * v
        count += 1

    if count < 2:
        return None
    denominator = count * sum_pp - sum_p * sum_p
    if denominator == 0:
        return None
    gain = (count * sum_pv - sum_p * sum_v) / denominator
    offset = (sum_v - gain * sum_p) / count
    lastgain = gain
    return [gain, offset, count]


def _fit_rls(pressures, volts, record_every, forgetting):
    global lastgain
    gain = offset = 0.0
    # 대칭 공분산 행렬 [[p00, p01], [p01, p11]]
    p00 = p11 = RLS_INITIAL_COVARIANCE
    p01 = 0.0
    history = []
    for i in range(len(pressures)):
        if volts[i] == MISSING:
            continue
        p = pressures[i]
        # 회귀 벡터는 [p, 1]
        q0 = p00 * p + p01
        q1 = p01 * p + p11
        denominator = forgetting + p * q0 + q1
        k0 = q0 / denominator
        k1 = q1 / denominator

        error = volts[i] - (gain * p + offset)
        gain = gain + k0 * error
        offset = offset + k1 * error

        p00 = (p00 - k0 * q0) / forgetting
        p01 = (p01 - k0 * q1) / forgetting
        p11 = (p11 - k1 * q1) / forgetting

        if record_every > 0 and i % record_every == 0:
            history.append([i, gain, offset])

    lastgain = gain
    if record_every > 0:
        return history
    return [gain, offset, len(pressures)]


def _to_pressure(gain, offset, volts):
    """결측은 nan, 음수 압력은 0으로 하고 소수 둘째 자리로 반올림한다."""
    result = []
    for v in volts:
        if v == MISSING:
            result.append(float("nan"))
            continue
        pressure = (v - offset) / gain
        if pressure < 0:
            pressure = 0.0
        result.append(round(pressure, 2))
    return result


def _moving_average(volts, window):
    """현재 점까지 window개의 평균. 창이 모두 결측이면 직전 결과(없으면 0.0)를 쓴다."""
    result = []
    for i in range(len(volts)):
        total = 0.0
        count = 0
        for j in range(max(0, i - window + 1), i + 1):
            if volts[j] != MISSING:
                total = total + volts[j]
                count += 1
        if count > 0:
            result.append(total / count)
        else:
            result.append(result[-1] if result else 0.0)
    return result


def addrec(name, val, store=DATA):
    """(name, val)을 store에 넣고 개수를 돌려준다. 100개를 넘으면 가장 오래된 것을 뺀다.

    store를 생략하면 모듈 공용 목록 DATA에 쌓인다(의도된 공유 기본값).
    """
    store.append((name, val))
    if len(store) > MAX_RECORDS:
        store.pop(0)
    return len(store)


def stat(v):
    """결측을 뺀 (평균, 표본 표준편차). Welford 방식이며 값이 2개 미만이면 편차는 0.0."""
    count = 0
    mean = 0.0
    sum_sq_dev = 0.0
    for x in v:
        if x == MISSING:
            continue
        count += 1
        delta = x - mean
        mean = mean + delta / count
        sum_sq_dev = sum_sq_dev + delta * (x - mean)
    if count < 2:
        return (mean, 0.0)
    return (mean, math.sqrt(sum_sq_dev / (count - 1)))


def report(a, b):
    """직선을 맞추고 환산 오차를 요약한 한 줄을 돌려준다. 같은 줄을 DATA에도 남긴다."""
    fit = proc(a, b, MODE_BATCH_FIT)
    if fit is None:
        return "NO FIT"
    gain, offset, count = fit

    converted = proc([gain, offset], b, MODE_TO_PRESSURE)
    errors = []
    for i, pressure in enumerate(converted):
        if not math.isnan(pressure):
            errors.append(pressure - a[i])
    error_mean, error_std = stat(errors)

    text = "GAIN %.5f OFFSET %.4f N %d" % (gain, offset, count)
    text += " ERR %.3f +- %.3f" % (error_mean, error_std)
    if abs(gain - NOMINAL_GAIN) > GAIN_TOLERANCE:
        text += " *CHECK*"
    addrec("report", text)
    return text


def simdata(n, seed=1, bad=0):
    """시험용 (압력, 전압) 리스트 n점을 만든다. bad는 전압이 결측이 될 확률이다."""
    rng = np.random.RandomState(seed)
    pressures = []
    volts = []
    # 난수를 뽑는 순서가 바뀌면 같은 seed의 결과도 달라진다.
    for _ in range(n):
        pressure = 5.0 * rng.randint(0, 21)
        volt = NOMINAL_GAIN * pressure + NOMINAL_OFFSET + 0.02 * rng.randn()
        if bad > 0 and rng.rand() < bad:
            volt = MISSING
        pressures.append(pressure)
        volts.append(volt)
    return pressures, volts
