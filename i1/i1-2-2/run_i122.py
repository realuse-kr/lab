"""I1-2.2 전체 계산: 되먹임 단에 따른 주기, 한 주기의 성질, 유지 시간과 단 수에 따른 스펙트럼."""
import io
import json
from contextlib import redirect_stdout
import numpy as np
from scipy.signal import freqz, lfilter
import i1_inputs as c
with redirect_stdout(io.StringIO()):
    from prbs_i122 import prbs

Ts, R = c.Ts, {}
fn = c.wn / (2 * np.pi)                                    # 고유 진동수 [Hz]


def orbit(state, taps):
    """state에서 시작해 되풀이되는 상태의 집합"""
    s, seen = state, []
    while s not in seen:
        seen.append(s)
        s = (s[taps[0] - 1] ^ s[taps[1] - 1],) + s[:-1]
    return seen


# 1. 3단 예
s, rows = (1, 1, 1), []
for _ in range(8):
    rows.append("".join(map(str, s)))
    s = (s[2] ^ s[1],) + s[:-1]
R["three_stage_states"] = rows
print("3단(3단과 2단의 XOR) 상태:", " → ".join(rows))

# 2. 되먹임 단과 주기: 시작값 127가지(모두 0 제외)를 모두 확인
R["taps"] = {}
for j in range(6, 0, -1):
    left = {tuple(int(q) for q in f"{i:07b}") for i in range(1, 128)}
    periods = {}
    while left:
        o = orbit(next(iter(left)), (7, j))
        left -= set(o)
        periods[len(o)] = periods.get(len(o), 0) + len(o)
    R["taps"][j] = {"ones_start": len(prbs((7, j))), "starts_by_period": {str(k): v for k, v in sorted(periods.items())}}
    print(f"7단과 {j}단: 모두 1에서 시작하면 {len(prbs((7, j)))}비트, 주기별 시작값의 수 {dict(sorted(periods.items()))}")
print("모두 0에서 시작하면 주기", len(prbs((7, 6), (0,) * 7)), "비트, 출력", prbs((7, 6), (0,) * 7))

# 3. 한 주기의 성질
bits = prbs((7, 6)); x = 2.0 * bits - 1
assert np.array_equal(bits, c.prbs_bits()) and np.array_equal(np.repeat(x, 4), c.prbs_input())
ac = np.array([np.mean(x * np.roll(x, m)) for m in range(127)])
i0 = next(i for i in range(127) if bits[i] != bits[i - 1])
r = np.roll(bits, -i0); edges = np.flatnonzero(np.diff(np.r_[-1, r, -1]))
runs = np.diff(edges); vals = r[edges[:-1]]
R["period"] = {"bits": "".join(map(str, bits)), "ones": int(bits.sum()), "zeros": int(127 - bits.sum()), "mean": x.mean(),
               "ac0": ac[0], "ac_min": ac[1:].min(), "ac_max": ac[1:].max(), "runs": {str(k): int((runs == k).sum()) for k in range(1, 8)},
               "longest_one": int(runs[vals == 1].max()), "longest_zero": int(runs[vals == 0].max())}
R["period"] = {k: round(float(v), 9) if isinstance(v, np.floating) else v for k, v in R["period"].items()}
print("한 주기:", R["period"])

# 비교: 7단과 5단을 고른 93비트
z = 2.0 * prbs((7, 5)) - 1; az = np.array([np.mean(z * np.roll(z, m)) for m in range(93)])
R["bad_tap"] = {"bits": 93, "ones": int((z > 0).sum()), "ac_absmax": float(abs(az[1:]).max())}
print("7단과 5단:", R["bad_tap"])

# 비교: 같은 길이의 무작위 비트 1,000벌에서 이동 1~126의 자기상관 절댓값 최댓값
rng = np.random.default_rng(1); mx = []
for _ in range(1000):
    w = rng.choice([-1.0, 1.0], 127); W = np.abs(np.fft.fft(w)) ** 2
    mx.append(np.abs(np.fft.ifft(W).real[1:] / 127).max())
R["random_ac_max"] = {"median": float(np.median(mx)), "min": float(min(mx))}
print("무작위 비트 1,000벌의 자기상관 최댓값(이동 0 제외): 중앙값", round(float(np.median(mx)), 3), "최솟값", round(float(min(mx)), 3))


# 4. 스펙트럼
def spectrum(n, taps, hold):
    x = 2.0 * prbs(taps, (1,) * n) - 1
    u = np.repeat(x, hold); L = len(u)
    f = np.fft.rfftfreq(L, Ts); U = np.abs(np.fft.rfft(u)) / L
    P = 2 * U ** 2; P[0] = 0
    if L % 2 == 0: P[-1] /= 2
    y = lfilter(c.b, c.a, np.tile(u, 1 + int(np.ceil(2000 / L)) ))[-L:]        # 과도 응답이 끝난 한 주기
    return x, u, f, 2 * U, P, y


def gain(f):
    """ZOH로 이산화한 플랜트의 출력 진폭 / 입력 진폭"""
    return abs(freqz(c.b, c.a, worN=[f], fs=1 / Ts)[1][0])


R["fn_hz"], R["gain"] = fn, {k: float(gain(v)) for k, v in {"2fn": 2 * fn, "5Hz": 5.0}.items()}
print(f"고유 진동수 {fn:.3f} Hz, 플랜트 이득: 2배 주파수 {gain(2*fn):.3f}, 5 Hz {gain(5):.4f}")
A1 = spectrum(7, (7, 6), 1)[3][1:]
R["hold1_amp"] = {"lines": len(A1), "min": A1.min(), "max": A1.max()}
print("비트마다 1샘플:", {k: round(float(v), 4) for k, v in R["hold1_amp"].items()})
R["hold"] = {}
for hold in (2, 4, 8, 16):
    x, u, f, A, P, y = spectrum(7, (7, 6), hold); Th = hold * Ts
    null = f[1:][A[1:] < 1e-12][0]
    fine = np.linspace(1e-6, null, 200001); D = np.abs(np.sin(np.pi * fine * Th) / (hold * np.sin(np.pi * fine * Ts)))
    near, upper = (f >= 0.6) & (f <= 1.0), (f > 1.0) & (f <= 2 * fn)      # 고유 진동수 근처, 1.0 Hz부터 고유 진동수의 두 배까지
    d = {"hold_s": Th, "period_s": len(u) * Ts, "df_hz": f[1], "null_hz": null, "half_power_hz": float(fine[np.argmin(abs(D - np.sqrt(.5)))]),
         "lines_near_fn": int(near.sum()), "share_near_fn": P[near].sum() / P.sum(), "share_upper": P[upper].sum() / P.sum(), "power_total": P.sum(), "share_2fn": P[f <= 2 * fn].sum() / P.sum(),
         "ystd": y.std(), "f": f.round(5).tolist(), "amp": A.round(6).tolist()}
    R["hold"][str(hold)] = d
    print(f"유지 {Th:.1f}초:", {k: round(float(v), 4) for k, v in d.items() if not isinstance(v, list)})
R["stages"] = {}
for n, taps in ((5, (5, 3)), (6, (6, 5)), (7, (7, 6)), (9, (9, 5))):
    x, u, f, A, P, y = spectrum(n, taps, 4)
    R["stages"][n] = {"taps": taps, "bits": len(x), "period_s": len(u) * Ts, "df_hz": f[1], "lines_to_2fn": int(((f > 0) & (f <= 2 * fn)).sum()), "share_2fn": P[f <= 2 * fn].sum() / P.sum(), "ystd": y.std()}
    print(f"{n}단:", {k: (v if isinstance(v, (tuple, int)) else round(float(v), 4)) for k, v in R["stages"][n].items()})

# 5. 플랜트의 단위 계단 응답이 최종값 1의 2% 안으로 들어와 머무는 시각
st = lfilter(c.b, c.a, np.ones(400)); R["settling_s"] = round(float((np.flatnonzero(abs(st - 1) > 0.02)[-1] + 1) * Ts), 2)
print("2% 정착 시간", R["settling_s"], "초")
x, u, f, A, P, y = spectrum(6, (6, 5), 8)                  # README 연습문제
R["exercise"] = {"bits": len(x), "period_s": len(u) * Ts, "df_hz": f[1], "null_hz": f[1:][A[1:] < 1e-12][0]}
print("연습문제(6단과 5단, 비트마다 8샘플):", {k: round(float(v), 4) for k, v in R["exercise"].items()})
json.dump(R, open("results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
