"""F-6C: 계수가 좌우 대칭인 FIR 저역통과 필터의 지연은 (N-1)/2 샘플인가."""
import json
import numpy as np
from scipy.signal import kaiserord, firwin, group_delay, lfilter

FS, B, A = 1000.0, 20.0, 60.0  # 샘플링 주파수 [Hz], 통과대역 끝 [Hz], 목표 감쇠량 [dB]


def design(M):
    f_stop = FS / M - B
    numtaps, beta = kaiserord(A, (f_stop - B) / (FS / 2))
    return firwin(numtaps, (B + f_stop) / 2, window=("kaiser", beta), fs=FS)


res = {"fs": FS, "filters": []}
for M in (5, 10, 20):
    h = design(M)
    N = len(h)
    sym = float(np.max(np.abs(h - h[::-1])))
    w, gd = group_delay((h, [1.0]), w=np.linspace(0.5, B, 40), fs=FS)
    # 5 Hz 사인을 넣고 정상상태 출력이 입력보다 몇 초 늦는지 위상으로 잰다
    t = np.arange(int(4 * FS)) / FS
    x = np.sin(2 * np.pi * 5 * t)
    y = lfilter(h, [1.0], x)
    k = t > 1.0
    ref = np.exp(-1j * 2 * np.pi * 5 * t[k])
    ph = np.angle(np.sum(y[k] * ref)) - np.angle(np.sum(x[k] * ref))
    lag = (-ph % (2 * np.pi)) / (2 * np.pi * 5)
    # 계단 입력의 50 % 도달 시점
    s = lfilter(h, [1.0], np.ones(N + 50))
    i50 = int(np.argmax(s >= 0.5 * s[-1]))
    res["filters"].append({
        "M": M, "taps": N, "symmetry_maxdiff": sym,
        "gd_theory_samples": (N - 1) / 2, "gd_theory_ms": (N - 1) / 2 / FS * 1000,
        "gd_band_min": float(gd.min()), "gd_band_max": float(gd.max()),
        "sine5_lag_ms": lag * 1000, "step50_sample": i50})

# 쓰는 법: 루프 교차 주파수 fc에서 지연이 깎는 위상 [deg] = 360·fc·tau
for f in res["filters"]:
    f["phase_loss_deg_fc2Hz"] = 360 * 2.0 * f["gd_theory_ms"] / 1000
# 위상 여유 예산 10도, fc 2 Hz일 때 허용 지연과 탭 수
tau_max = 10 / (360 * 2.0)
res["budget"] = {"fc_hz": 2.0, "phase_budget_deg": 10.0, "tau_max_ms": tau_max * 1000,
                 "N_max": int(np.floor(2 * tau_max * FS + 1))}
for f in res["filters"]:
    print(f"M {f['M']:2d}: 탭 {f['taps']:3d}, 대칭오차 {f['symmetry_maxdiff']:.1e}, "
          f"(N-1)/2 {f['gd_theory_samples']:.1f} 샘플 = {f['gd_theory_ms']:.1f} ms, "
          f"0.5~20 Hz 군지연 {f['gd_band_min']:.3f}~{f['gd_band_max']:.3f} 샘플, "
          f"5 Hz 사인 지연 {f['sine5_lag_ms']:.2f} ms, 계단 50 % 도달 {f['step50_sample']} 샘플, "
          f"fc 2 Hz 위상 손실 {f['phase_loss_deg_fc2Hz']:.1f}도")
print("예산", res["budget"])
json.dump(res, open("results_f6c.json", "w"), ensure_ascii=False, indent=1)
