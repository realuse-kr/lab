"""I1-3 전체 계산. 본문과 그림에 쓴 값을 results.json에 저장한다."""
import json
import numpy as np
from scipy import signal

P = json.load(open("i1_params.json", encoding="utf-8"))
wn, zeta, Ts = P["wn_rad_s"], P["zeta"], P["Ts_s"]
A, B = np.array([1, -1.762378, 0.818731]), np.array([0, 0.029117, 0.027236])
STD, SEED, N = 0.02, 1, 200
rms = lambda x: float(np.sqrt(np.mean(np.square(x))))
R = {"A": A.tolist(), "B": B.tolist(), "Ts_s": Ts, "N": N, "e_std": STD, "seed": SEED}

# 1. 소수 여섯째 자리 계수가 ZOH 이산화 결과와 같은지 확인
Bz, Az, _ = signal.cont2discrete(([wn**2], [1, 2*zeta*wn, wn**2]), Ts, method="zoh")
assert np.array_equal(np.round(Az, 6), A) and np.array_equal(np.round(Bz.ravel(), 6), B)
print("ZOH 이산화 결과와 소수 여섯째 자리까지 같음: a =", A, " b =", B)

# 2. 손계산: 매 샘플 소수 여섯째 자리로 반올림해 이어 간다
u = np.ones(N); step = signal.lfilter(B, A, u)
hand = [0.0]
for k in range(1, 6):
    y1, y2 = hand[k-1], hand[k-2] if k >= 2 else 0.0
    hand.append(round(1.762378*y1 - 0.818731*y2 + 0.029117 + (0.027236 if k >= 2 else 0), 6))
R["hand"], R["step"] = hand, step.tolist()
print("손계산 k=0~5:", hand); print("코드   k=0~5:", np.round(step[:6], 6))
wd, s = wn*np.sqrt(1 - zeta**2), zeta*wn
t = np.arange(N)*Ts
exact = 1 - np.exp(-s*t)*(np.cos(wd*t) + s/wd*np.sin(wd*t))
R["max_gap_continuous"] = float(np.max(abs(step - exact)))
print(f"연속 시간 플랜트의 계단 응답과 최대 차이(200샘플) {R['max_gap_continuous']:.1e}")
raw = signal.lfilter(Bz.ravel(), Az, u); R["max_gap_unrounded"] = float(np.max(abs(raw - exact)))
print(f"계수를 반올림하지 않았을 때의 최대 차이 {R['max_gap_unrounded']:.1e}")
R["wrong_sign_y2"] = 1.762378*-hand[1] + 0.029117 + 0.027236
print(f"a1의 부호를 반대로 넣은 y[2] {R['wrong_sign_y2']:.4f}")
R["peak"], R["peak_k"], R["gain"] = float(step.max()), int(step.argmax()), float(B.sum()/A.sum())
print(f"최댓값 {R['peak']:.4f} (k={R['peak_k']}, {R['peak_k']*Ts:.2f}초), 정상 상태 이득 {R['gain']:.6f}")

# 3. 항마다 더한 값
d = lambda x, n: np.r_[np.zeros(n), x[:-n]]
R["terms"] = {"a1": (-A[1]*d(step, 1)).tolist(), "a2": (-A[2]*d(step, 2)).tolist(), "b": (B[1]*d(u, 1) + B[2]*d(u, 2)).tolist()}
for k in (1, 5, 14, 199):
    print(f"k={k}: a1 항 {R['terms']['a1'][k]:.4f}, a2 항 {R['terms']['a2'][k]+0.0:.4f}, 입력 항 {R['terms']['b'][k]:.4f}, 합 {step[k]:.4f}")

# 4. 입력 지연 nk를 3으로
step3 = signal.lfilter(np.r_[0, 0, B], A, u); R["step_nk3"] = step3[:9].tolist()
print("nk=3의 계단 응답 k=0~8:", np.round(step3[:9], 4), " 2샘플 밀린 응답과 같음:", np.allclose(step3[2:], step[:-2]))

# 5. 극점
p = np.roots(A); R["pole"] = [float(p[0].real), float(abs(p[0].imag)), float(abs(p[0]))]
print(f"극점 {p[0].real:.4f} ± {abs(p[0].imag):.4f}j, 크기 {abs(p[0]):.4f}, exp(-zeta wn Ts) = {np.exp(-s*Ts):.4f}")

# 6. 1스텝 앞 예측과 시뮬레이션
e = STD*np.random.default_rng(SEED).standard_normal(N)
v = signal.lfilter([1], A, e); y = step + v
one = -A[1]*d(y, 1) - A[2]*d(y, 2) + B[1]*d(u, 1) + B[2]*d(u, 2)
R.update(e=e.tolist(), y=y.tolist(), one_step=one.tolist(), rms_e=rms(e), rms_one=rms(y - one), rms_sim=rms(y - step))
print(f"예측 오차 RMS {R['rms_one']:.4f}, e의 RMS {R['rms_e']:.4f}, 최대 차이 {np.max(abs(y - one - e)):.1e}, 시뮬레이션 오차 RMS {R['rms_sim']:.4f}, 비율 {R['rms_sim']/R['rms_one']:.2f}")
print(f"예측 오차 최대 크기 {abs(y-one).max():.4f}, 시뮬레이션 오차 최대 크기 {abs(y-step).max():.4f}")
K = 40; R["example"] = {"k": K, "y1": y[K-1], "y2": y[K-2], "s1": step[K-1], "s2": step[K-2], "one": one[K], "sim": step[K], "y": y[K], "e": e[K]}
print("한 샘플 비교:", {a: round(float(b), 4) for a, b in R["example"].items()})

# 7. e 하나가 출력에 남는 모양과 v의 표준편차
h = signal.lfilter([1], A, np.r_[1, np.zeros(1999)]); R["h"] = h[:80].tolist()
R["h_peak"], R["h_peak_k"] = float(h.max()), int(h.argmax())
R["h_last_over_0.1"] = int(np.where(abs(h) >= 0.1)[0].max())
R["v_ratio"] = float(np.sqrt(np.sum(h**2)))
print("e[0]=1이 남긴 출력 k=0~5:", np.round(h[:6], 3), f"최댓값 {h.max():.3f} (k={h.argmax()}), 0.1 이상인 마지막 k={R['h_last_over_0.1']}")
long = signal.lfilter([1], A, STD*np.random.default_rng(SEED).standard_normal(200_000))
R["v_std_theory"], R["v_std_long"] = STD*R["v_ratio"], float(long[1000:].std())
print(f"v의 표준편차: 계산식 {R['v_std_theory']:.4f} (e의 {R['v_ratio']:.2f}배), 20만 샘플 {R['v_std_long']:.4f}")

draws = [STD*np.random.default_rng(j).standard_normal(N) for j in range(500)]
many = [rms(signal.lfilter([1], A, x)) for x in draws]
ratio = [m/rms(x) for m, x in zip(many, draws)]          # 예측 오차는 e와 같다
R["sim_500"] = {"median": float(np.median(many)), "p5": float(np.percentile(many, 5)), "p95": float(np.percentile(many, 95))}
print("seed 0~499의 시뮬레이션 오차 RMS(200샘플):", {a: round(b, 5) for a, b in R["sim_500"].items()})
R["ratio_500"] = {"median": float(np.median(ratio)), "p5": float(np.percentile(ratio, 5)), "p95": float(np.percentile(ratio, 95))}
print("seed 0~499의 시뮬레이션 오차 RMS / 예측 오차 RMS:", {a: round(b, 3) for a, b in R["ratio_500"].items()})

# 8. 같은 e를 출력에 바로 더한 경우
yo = step + e; one_o = -A[1]*d(yo, 1) - A[2]*d(yo, 2) + B[1]*d(u, 1) + B[2]*d(u, 2)
R["direct"] = {"rms_one": rms(yo - one_o), "rms_sim": rms(yo - step), "ratio_theory": float(np.sqrt(np.sum(A**2)))}
print(f"출력에 바로 더한 경우: 예측 오차 RMS {R['direct']['rms_one']:.4f}, 시뮬레이션 오차 RMS {R['direct']['rms_sim']:.4f}, 이론 비율 {R['direct']['ratio_theory']:.3f}")

# 9. 연습문제
A9 = [1, -1.762378, 0.9]; y9 = signal.lfilter(B, A9, np.ones(2000))
R["exercise"] = {"final": float(B.sum()/np.sum(A9)), "peak": float(y9.max()), "peak_k": int(y9.argmax())}
print(f"연습문제 a2=0.9: 정상 상태 {R['exercise']['final']:.4f}, 최댓값 {y9.max():.4f} (k={y9.argmax()})")
json.dump(R, open("results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
