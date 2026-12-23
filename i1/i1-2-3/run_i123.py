"""I1-2.3 전체 계산: 위상별 파고율, 주파수 선택, PRBS와의 스펙트럼 비교. results.json을 쓴다."""
import json
import numpy as np
from i1_inputs import N, Ts, wn, multisine_input, prbs_input

T0, k = N * Ts, np.arange(N)
rms = lambda x: float(np.sqrt(np.mean(x**2)))


def raw(h, phase):
    return np.cos(2 * np.pi * np.outer(k, h) / N + phase).sum(axis=1)


def schroeder(M):
    m = np.arange(1, M + 1)
    return -np.pi * m * (m - 1) / M


def amplitude(u):
    """주파수 0, 1/T0, 2/T0, ... 10 Hz 성분의 진폭"""
    A = 2 * np.abs(np.fft.rfft(u)) / N
    A[0] /= 2
    A[-1] /= 2
    return A


def summary(u):
    c = np.abs(u).max()
    return {"raw_max": float(c), "crest": float(c) / rms(u), "rms_at_max1": rms(u) / float(c), "line_amplitude": 1 / float(c)}


R, h, M = {}, np.arange(1, 61), 60
R["T0_s"], R["spacing_Hz"], R["band_Hz"] = T0, 1 / T0, [1 / T0, 60 / T0]

print("[1] 위상별 비교: 사인파 60개, 절댓값의 최댓값 1")
rand = [summary(raw(h, np.random.default_rng(s).uniform(0, 2 * np.pi, M))) for s in range(1000)]
c = np.array([r["crest"] for r in rand])
med = float(np.median(c))
R["phase"] = {"zero": summary(raw(h, 0)), "schroeder": summary(raw(h, schroeder(M))),
              "random": {"seeds": [0, 999], "min": float(c.min()), "min_seed": int(c.argmin()), "median": med, "max": float(c.max()), "seed0": float(c[0]),
                         "median_rms_at_max1": 1 / med, "median_line_amplitude": float(np.sqrt(2 / M)) / med,
                         "min_rms_at_max1": 1 / float(c.min()), "min_line_amplitude": float(np.sqrt(2 / M)) / float(c.min())}}
for q in ("zero", "schroeder"):
    print(q, {a: round(v, 4) for a, v in R["phase"][q].items()})
print("random", {a: (round(v, 4) if isinstance(v, float) else v) for a, v in R["phase"]["random"].items()})
R["amplitude_gain"] = R["phase"]["schroeder"]["line_amplitude"] / R["phase"]["zero"]["line_amplitude"]
print("Schroeder / 위상 0 진폭의 비", round(R["amplitude_gain"], 3))

print("[2] Schroeder 위상의 파형: 한 주기를 넷으로 나눈 구간마다 0을 지나는 횟수로 본 주파수 [Hz]")
um, up = multisine_input(), prbs_input()
assert np.allclose(um, raw(h, schroeder(M)) / np.abs(raw(h, schroeder(M))).max())
q = N // 4
R["quarter_freq_Hz"] = [float(np.sum(np.diff(np.sign(um[i * q:(i + 1) * q])) != 0) / 2 / (q * Ts)) for i in range(4)]
R["quarter_max_abs"] = [float(np.abs(um[i * q:(i + 1) * q]).max()) for i in range(4)]
print(np.round(R["quarter_freq_Hz"], 2), "구간별 절댓값의 최댓값", np.round(R["quarter_max_abs"], 2))

print("[3] 한 주기에 정수 번 들어가지 않는 주파수")
R["leak"] = {"natural_Hz": wn / (2 * np.pi), "cycles": wn / (2 * np.pi) * T0}
for name, cyc in (("integer", 20.0), ("non_integer", R["leak"]["cycles"])):
    x = np.cos(2 * np.pi * cyc * k / N)
    A = amplitude(x)
    R["leak"][name] = {"cycles": cyc, "freq_Hz": cyc / T0, "amp_line20": float(A[20]), "lines_over_1pct": int(np.sum(A[1:] > 0.01)),
                       "power_outside_line20_pct": float(100 * (1 - A[20]**2 / 2 / np.mean(x**2)))}
    print(name, {a: round(v, 4) for a, v in R["leak"][name].items()})

print("[4] PRBS와 스펙트럼 비교: 둘 다 절댓값의 최댓값 1")
Am, Ap = amplitude(um), amplitude(up)
R["f_Hz"], R["amp_multisine"], R["amp_prbs"] = (np.arange(N // 2 + 1) / T0).tolist(), Am.tolist(), Ap.tolist()
over = lambda A, u: float(100 * (np.sum(A[61:-1]**2) / 2 + A[-1]**2) / np.mean(u**2))
R["compare"] = {"multisine": {"crest": 1 / rms(um), "rms": rms(um), "amp_band": [float(Am[1:61].min()), float(Am[1:61].max())], "power_above_pct": over(Am, um), "band_mean_square": float(np.sum(Am[1:61]**2) / 2)},
                "prbs": {"crest": 1 / rms(up), "rms": rms(up), "amp_band": [float(Ap[1:61].min()), float(Ap[1:61].max())], "power_above_pct": over(Ap, up), "band_mean_square": float(np.sum(Ap[1:61]**2) / 2),
                         "amp_5Hz": float(Ap[127]), "amp_10_40": [float(Ap[10:41].min()), float(Ap[10:41].max())], "max_line": int(Ap[1:].argmax() + 1)},
                "multisine_rms1_line_amplitude": float(np.sqrt(2 / M))}
for a, v in R["compare"].items():
    print(a, v)

print("[5] 넣을 주파수를 바꾼 멀티사인: Schroeder 위상, 절댓값의 최댓값 1")
R["choice"] = {}
for name, hh in (("1-30", np.arange(1, 31)), ("1-60", h), ("1-120", np.arange(1, 121)), ("10-40", np.arange(10, 41)), ("odd 1-59", np.arange(1, 60, 2))):
    s, z = summary(raw(hh, schroeder(len(hh)))), summary(raw(hh, 0))
    R["choice"][name] = {"M": len(hh), "band_Hz": [hh[0] / T0, hh[-1] / T0], "crest": s["crest"], "crest_phase0": z["crest"], "line_amplitude": s["line_amplitude"]}
    print(name, f"{len(hh)}개, {hh[0] / T0:.3f}~{hh[-1] / T0:.3f} Hz, 파고율 {s['crest']:.3f} (위상 0: {z['crest']:.3f}), 사인파 하나의 진폭 {s['line_amplitude']:.4f}")
hh = np.array([5, 10, 20, 40, 60])
cr = np.array([summary(raw(hh, np.random.default_rng(s).uniform(0, 2 * np.pi, 5)))["crest"] for s in range(1000)])
R["uneven"] = {"h": hh.tolist(), "crest_phase0": summary(raw(hh, 0))["crest"], "crest_schroeder": summary(raw(hh, schroeder(5)))["crest"],
               "crest_random_min": float(cr.min()), "random_better_than_schroeder": int(np.sum(cr < summary(raw(hh, schroeder(5)))["crest"]))}
print("간격이 고르지 않은 5개", {a: (round(v, 4) if isinstance(v, float) else v) for a, v in R["uneven"].items()})
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
