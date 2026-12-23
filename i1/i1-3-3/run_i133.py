"""I1-3.3 전체 계산. 본문과 그림에 쓴 값을 results.json에 저장한다."""
import json
import numpy as np
from scipy.optimize import brentq
from i1_arx import (N, Ts, TRUE, V_STD, a, clean_output, e_std, least_squares, lfilter,
                    noise, prbs_input, regressors)

SEED, L, NAMES = 5000, (1, 10, 100, 1000), ("a1", "a2", "b1", "b2")
gain = lambda t: float((t[2] + t[3]) / (1 + t[0] + t[1]))
step = lambda t: lfilter([0, t[2], t[3]], [1, t[0], t[1]], np.ones(401))
f = lambda x: "[" + ", ".join(f"{v:.6f}" for v in x) + "]"


def model(t):
    """계수에서 극점, 정상 상태 이득, 계단 응답의 오버슈트를 구한다"""
    p, s, g = np.roots([1, t[0], t[1]]), step(t), gain(t)
    return dict(theta=np.asarray(t).tolist(), poles=[[float(z.real), float(z.imag)] for z in p], gain=g,
                peak=float(s.max()), peak_k=int(s.argmax()), overshoot_pct=float(100 * (s.max() / g - 1)),
                monotone=bool(np.all(np.diff(s) > -1e-12)), step=s[:121].tolist())


# 1. 조건
y0 = clean_output(prbs_input(2))[N:]
R = {"true": TRUE.tolist(), "N": N, "Ts_s": Ts, "v_std": V_STD, "seed": SEED, "clean_std": float(y0.std()), "clean_std_first508": float(clean_output(prbs_input()).std()),
     "e_std_arx": float(e_std([1.0])), "eps_std_white": float(V_STD * np.sqrt(np.sum(a**2)))}
print("참 계수", f(TRUE))
print(f"잡음 없는 출력의 표준편차: 처음 508샘플 {R['clean_std_first508']:.4f}, 되풀이되는 한 주기 {R['clean_std']:.4f}, 잡음 v의 표준편차 {V_STD}")
print(f"식 오차의 표준편차: ARX에 맞는 잡음 {R['e_std_arx']:.4f}, 백색 측정 잡음 {R['eps_std_white']:.4f}, 비율 {R['eps_std_white']/R['e_std_arx']:.1f}")

# 2. 데이터 길이. 짧은 데이터는 긴 데이터의 앞부분과 같다
R["by_length"] = {}
for per in L:
    u = prbs_input(per); yc = clean_output(u); d = {}
    for name, C in (("arx_noise", [1.0]), ("white_meas", a)):
        v = noise(SEED, len(u), C); t = least_squares(u, yc + v)
        P, Y = regressors(u, yc + v); eps = Y - P @ TRUE        # 참 계수를 넣었을 때의 식 오차
        d[name] = dict(theta=t.tolist(), v_std=float(v.std()), mean_phi_eps=(P.T @ eps / len(eps)).tolist())
        print(f"{len(u):6d}샘플 {name:10s} 추정 {f(t)}  추정-참값 {f(t - TRUE)}")
        print(f"       v의 표준편차 {v.std():.4f}  설명 변수와 식 오차를 곱한 평균 {f(P.T @ eps / len(eps))}")
    R["by_length"][len(u)] = d

# 과거 출력에만 잡음 없는 값을 넣고, 왼쪽의 측정 출력에는 백색 측정 잡음을 그대로 둔다(508000샘플)
P, _ = regressors(u, yc); t = np.linalg.lstsq(P, (yc + v)[2:], rcond=None)[0]; R["clean_past_508000"] = t.tolist()
print("과거 출력에만 잡음 없는 값을 넣은 추정", f(t), " 추정-참값", f(t - TRUE))

# 3. 이론 편향
u = prbs_input(2); P = regressors(u, clean_output(u))[0][-N:]; M0 = P.T @ P / N


def limit(sigma):
    var = sigma**2; rhs = np.array([-a[1], -a[2], 0, 0]) * var
    return TRUE + np.linalg.solve(M0 + var * np.diag([1, 1, 0, 0]), rhs), rhs


t, rhs = limit(V_STD); long = np.array(R["by_length"][508000]["white_meas"]["theta"])
R["theory"] = dict(M0=M0.tolist(), rhs=rhs.tolist(), bias=(t - TRUE).tolist(), limit=t.tolist(), max_gap_508000=float(abs(long - t).max()))
print("설명 변수와 식 오차를 곱한 평균의 이론값", f(rhs))
print("이론 편향", f(t - TRUE)); print("모이는 값", f(t))
print(f"508000샘플 추정값과의 차이 {f(long - t)}, 최대 {abs(long - t).max():.4f}")
# 잡음 없는 데이터에서 얻은 M0의 네 원소가 충분히 정확한지: 한 주기를 더 지나서 다시 계산
u3 = prbs_input(3); P3 = regressors(u3, clean_output(u3))[0][-N:]
print(f"한 주기 뒤에서 계산한 행렬과의 최대 차이 {abs(P3.T @ P3 / N - M0).max():.1e}")

# 4. 모델의 극점, 정상 상태 이득, 계단 응답
R["models"] = {"true": model(TRUE), "arx_508000": model(np.array(R["by_length"][508000]["arx_noise"]["theta"])),
               "white_508000": model(long), "white_508": model(np.array(R["by_length"][508]["white_meas"]["theta"]))}
R["by_sigma"] = {str(s): model(limit(s)[0]) for s in (0.01, 0.02, 0.05, 0.1, 0.14)}
for title, group in (("모델", R["models"]), ("sigma", R["by_sigma"])):
    for k, m in group.items():
        pol = ", ".join(f"{x:.4f}{y:+.4f}j" for x, y in m["poles"])
        print(f"{title} {k:12s} {f(m['theta'])} 극점 {pol} 이득 {m['gain']:.4f} 최댓값 {m['peak']:.4f}(k={m['peak_k']}) 오버슈트 {m['overshoot_pct']:.2f}% 계속 커짐 {m['monotone']}")
disc = lambda s: (lambda t: t[0]**2 - 4 * t[1])(limit(s)[0])
R["sigma_real_poles"] = float(brentq(disc, 0.02, 0.05)); grid = np.linspace(R["sigma_real_poles"] + 1e-4, 0.14, 300)
print(f"극점이 실수가 되는 sigma {R['sigma_real_poles']:.4f}, 그보다 큰 0.14까지 모두 실수: {all(disc(s) > 0 for s in grid)}")

json.dump(R, open("results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
