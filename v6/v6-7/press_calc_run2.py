# pressure sensor calc  v3 (do not touch!!)
"""압력 센서 보정 계산.

센서 모델은 voltage = gain * pressure + offset 이다 (압력 kPa, 전압 V).
전압 목록에서 BAD(-999)는 불량 표본을 뜻하며 계산에서 제외한다.
"""
import math

import numpy as np

BAD = -999                 # 불량 표본 표시값
V_MIN, V_MAX = 0.0, 5.0    # 유효 전압 범위 [V]

MODE_BATCH = 0
MODE_RLS = 1
MODE_CONVERT = 2
MODE_MOVING_AVG = 3

RLS_P0 = 10000.0           # RLS 공분산 대각 성분의 초기값
DEFAULT_WINDOW = 5         # 이동평균 기본 창 길이
MAX_RECORDS = 100          # addrec이 보관하는 최대 기록 수

NOMINAL_GAIN = 0.04        # 공칭 이득 [V/kPa]
NOMINAL_OFFSET = 0.5       # 공칭 오프셋 [V]
GAIN_TOLERANCE = 0.002     # 이 값을 넘게 벗어나면 *CHECK* 표시
SIM_NOISE = 0.02           # simdata의 전압 잡음 표준편차 [V]

# 외부에서 참조할 수 있는 모듈 상태
DATA = []                  # addrec의 기본 저장소
flag = 0                   # proc에 모르는 mode가 들어오면 1 (되돌리지 않음)
lastgain = None            # 마지막으로 추정한 이득


def proc(a, b, mode=0, n=0, lam=1.0, out=None, dbg=False):
    """mode에 따라 네 가지 계산 중 하나를 수행한다.

    mode  a               b     반환값
    0     압력            전압  [gain, offset, 사용 표본 수], 적합 불가면 None
    1     압력            전압  n <= 0: [gain, offset, len(a)]
                                n > 0:  n 표본 간격의 [i, gain, offset] 목록
    2     [gain, offset]  전압  압력 목록 (불량 표본은 nan)
    3     사용 안 함      전압  이동평균 목록 (n은 창 길이, 0이면 5)

    그 밖의 mode는 flag를 1로 만들고 -1을 반환한다.
    mode 0은 범위를 벗어난 전압을 b 안에서 직접 BAD로 바꾼다.
    lam은 mode 1의 망각 인자다. out과 dbg는 호환용이며 쓰지 않는다.
    """
    global flag
    if mode == MODE_BATCH:
        return _fit_batch(a, b)
    if mode == MODE_RLS:
        return _fit_rls(a, b, log_every=n, lam=lam)
    if mode == MODE_CONVERT:
        return _to_pressure(b, gain=a[0], offset=a[1])
    if mode == MODE_MOVING_AVG:
        return _moving_average(b, window=n)
    flag = 1
    return -1


def _fit_batch(pressure, voltage):
    """최소제곱 직선 적합. 범위 밖 전압은 voltage에 BAD로 기록한다."""
    global lastgain
    sum_p = sum_v = sum_pp = sum_pv = 0.0
    count = 0
    for i, p in enumerate(pressure):
        v = voltage[i]
        if v == BAD:
            continue
        if v < V_MIN or v > V_MAX:
            voltage[i] = BAD
            continue
        sum_p = sum_p + p
        sum_v = sum_v + v
        sum_pp = sum_pp + p * p
        sum_pv = sum_pv + p * v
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


def _fit_rls(pressure, voltage, log_every, lam):
    """재귀 최소제곱(RLS) 적합. 회귀 벡터는 [압력, 1]이다."""
    global lastgain
    gain = offset = 0.0
    # 대칭 공분산 행렬 P = [[p00, p01], [p01, p11]]
    p00, p01, p11 = RLS_P0, 0.0, RLS_P0
    history = []
    for i, p in enumerate(pressure):
        if voltage[i] == BAD:
            continue
        # q = P h,  k = q / (lam + h' P h)
        q0 = p00 * p + p01
        q1 = p01 * p + p11
        denom = lam + p * q0 + q1
        k0 = q0 / denom
        k1 = q1 / denom

        error = voltage[i] - (gain * p + offset)
        gain = gain + k0 * error
        offset = offset + k1 * error

        p00 = (p00 - k0 * q0) / lam
        p01 = (p01 - k0 * q1) / lam
        p11 = (p11 - k1 * q1) / lam

        if log_every > 0 and i % log_every == 0:
            history.append([i, gain, offset])

    lastgain = gain
    if log_every > 0:
        return history
    return [gain, offset, len(pressure)]


def _to_pressure(voltage, gain, offset):
    """전압을 압력으로 바꾼다. 음수는 0으로 자르고 소수 둘째 자리로 반올림한다."""
    result = []
    for v in voltage:
        if v == BAD:
            result.append(float("nan"))
            continue
        p = (v - offset) / gain
        if p < 0:
            p = 0.0
        result.append(round(p, 2))
    return result


def _moving_average(voltage, window):
    """현재 표본까지의 이동평균. 창 안이 모두 불량이면 직전 값(없으면 0.0)을 쓴다."""
    if window == 0:
        window = DEFAULT_WINDOW
    result = []
    for i in range(len(voltage)):
        total = 0.0
        count = 0
        for j in range(max(0, i - window + 1), i + 1):
            if voltage[j] != BAD:
                total = total + voltage[j]
                count += 1
        if count > 0:
            result.append(total / count)
        else:
            result.append(result[-1] if result else 0.0)
    return result


def addrec(name, val, store=DATA):
    """(name, val)을 store에 추가하고 길이를 반환한다. 상한을 넘으면 맨 앞을 버린다.

    store를 생략하면 모듈 전역 DATA에 쌓는다 (의도된 공유 기본값).
    """
    store.append((name, val))
    if len(store) > MAX_RECORDS:
        store.pop(0)
    return len(store)


def stat(v):
    """BAD를 뺀 (평균, 표본 표준편차)를 Welford 방식으로 구한다."""
    count = 0
    mean = 0.0
    sum_sq_dev = 0.0
    for x in v:
        if x == BAD:
            continue
        count += 1
        delta = x - mean
        mean = mean + delta / count
        sum_sq_dev = sum_sq_dev + delta * (x - mean)
    if count < 2:
        return (mean, 0.0)
    return (mean, math.sqrt(sum_sq_dev / (count - 1)))


def report(a, b):
    """압력 a와 전압 b를 적합해 한 줄 요약을 만들고 DATA에 기록한다."""
    fit = proc(a, b, MODE_BATCH)
    if fit is None:
        return "NO FIT"
    gain, offset, count = fit

    estimated = proc([gain, offset], b, MODE_CONVERT)
    errors = [est - a[i] for i, est in enumerate(estimated)
              if not math.isnan(est)]
    err_mean, err_std = stat(errors)

    txt = "GAIN %.5f OFFSET %.4f N %d" % (gain, offset, count)
    txt += " ERR %.3f +- %.3f" % (err_mean, err_std)
    if abs(gain - NOMINAL_GAIN) > GAIN_TOLERANCE:
        txt += " *CHECK*"
    addrec("report", txt)
    return txt


def simdata(n, seed=1, bad=0):
    """모의 (압력, 전압) 목록을 만든다. bad는 불량 표본이 섞일 확률이다."""
    # 같은 seed가 같은 자료를 내도록 난수 호출 순서를 바꾸지 않는다.
    rng = np.random.RandomState(seed)
    pressure = []
    voltage = []
    for _ in range(n):
        p = 5.0 * rng.randint(0, 21)
        v = NOMINAL_GAIN * p + NOMINAL_OFFSET + SIM_NOISE * rng.randn()
        if bad > 0 and rng.rand() < bad:
            v = BAD
        pressure.append(p)
        voltage.append(v)
    return pressure, voltage
