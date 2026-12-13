"""F-8.3: RLS의 초기 공분산 P0 = delta*I가 21점 뒤 추정값을 얼마나 바꾸는지 계산한다."""
import json
import numpy as np

G, C, SIGMA = 0.040, 0.500, 0.020          # 참 게인 [V/kPa], 참 오프셋 [V], 출력 잡음 [V]
x = np.arange(0.0, 100.0 + 1e-9, 5.0)      # 기준 압력 21점 [kPa]
rng = np.random.default_rng(8)             # F-8, F-8.2와 같은 데이터
y = G * x + C + SIGMA * rng.standard_normal(x.size)

def rls(x, y, theta0, P0):
    theta, P = np.array(theta0, float), np.array(P0, float)
    hist = []
    for xi, yi in zip(x, y):
        f = np.array([xi, 1.0])
        K = P @ f / (1.0 + f @ P @ f)
        theta = theta + K * (yi - f @ theta)
        P = P - np.outer(K, f @ P)
        hist.append(theta.copy())
    return np.array(hist)

def batch(x, y):
    phi = np.column_stack([x, np.ones_like(x)])
    return np.linalg.lstsq(phi, y, rcond=None)[0]

b = batch(x, y)
rows = []
for d in [1e-4, 1e-2, 1.0, 1e2, 1e4, 1e6]:
    h = rls(x, y, [0.0, 0.0], d * np.eye(2))
    g, c = h[-1]
    rows.append({"delta": d, "gain": g, "offset": c,
                 "gain_err_pct_vs_batch": 100 * (g - b[0]) / b[0],
                 "offset_err_mV_vs_batch": 1000 * (c - b[1])})
# 이론: 21점 뒤 RLS = (PhiT Phi + P0^-1)^-1 (PhiT y + P0^-1 theta0)
phi = np.column_stack([x, np.ones_like(x)])
theory = {}
for d in [1e-4, 1e-2, 1.0, 1e2, 1e4, 1e6]:
    t = np.linalg.solve(phi.T @ phi + np.eye(2) / d, phi.T @ y)
    theory[str(d)] = t.tolist()
# 단위 함정: 같은 delta=1에서 x를 Pa로 바꾸면
x_pa = x * 1000.0
h_pa = rls(x_pa, y, [0.0, 0.0], 1.0 * np.eye(2))
b_pa = batch(x_pa, y)
unit = {"delta": 1.0,
        "kPa": {"gain_err_pct": rows[2]["gain_err_pct_vs_batch"], "offset_err_mV": rows[2]["offset_err_mV_vs_batch"]},
        "Pa": {"gain_err_pct": 100 * (h_pa[-1, 0] - b_pa[0]) / b_pa[0], "offset_err_mV": 1000 * (h_pa[-1, 1] - b_pa[1])}}
info = {"sum_x2_kPa2": float(x @ x), "N": int(x.size), "sum_x2_Pa2": float(x_pa @ x_pa)}
# 오프셋 궤적(그림용)
traj = {str(d): rls(x, y, [0.0, 0.0], d * np.eye(2))[:, 1].tolist() for d in [1e-2, 1.0, 1e2, 1e6]}

print(f"배치 최소제곱: 게인 {b[0]:.6f} V/kPa, 오프셋 {b[1]:.5f} V")
print("delta     게인 차이[%]   오프셋 차이[mV]")
for r in rows:
    print(f"{r['delta']:<9.0e} {r['gain_err_pct_vs_batch']:>12.4f} {r['offset_err_mV_vs_batch']:>14.3f}")
print("이론 일치 최대차:", max(abs(np.array(theory[str(r['delta'])]) - [r['gain'], r['offset']]).max() for r in rows))
print("단위(delta=1): kPa", unit["kPa"], " Pa", unit["Pa"])
print("정보량:", info)
json.dump({"batch": b.tolist(), "rows": rows, "theory": theory, "unit_trap": unit, "info": info,
           "offset_traj": traj, "settings": {"theta0": [0, 0], "seed": 8}},
          open("results_f83.json", "w"), ensure_ascii=False, indent=1)

# 쓰는 법 검증: 끌려간 양을 RLS 결과만으로 어림하기  P_N P0^-1 (theta0 - theta_RLS)
def rls_full(x, y, theta0, P0):
    theta, P = np.array(theta0, float), np.array(P0, float)
    for xi, yi in zip(x, y):
        f = np.array([xi, 1.0]); K = P @ f / (1.0 + f @ P @ f)
        theta = theta + K * (yi - f @ theta); P = P - np.outer(K, f @ P)
    return theta, P
check = {}
for unit, s in (("kPa", 1.0), ("MPa", 1e-3)):
    xs = x * s; bb = batch(xs, y)
    th, PN = rls_full(xs, y, [0.0, 0.0], 1e4 * np.eye(2))
    est = PN @ (np.zeros(2) - th) / 1e4
    std = SIGMA * np.sqrt(np.diag(PN))
    check[unit] = {"actual_pull": (th - bb).tolist(), "estimated_pull": est.tolist(),
                   "std_of_estimate": std.tolist(), "pull_over_std": (np.abs(th - bb) / std).tolist(),
                   "gain_pull_pct": 100 * (th[0] - bb[0]) / bb[0], "offset_pull_mV": 1000 * (th[1] - bb[1])}
    print(f"{unit} delta=1e4: 게인 {check[unit]['gain_pull_pct']:+.4f}%, 오프셋 {check[unit]['offset_pull_mV']:+.3f} mV, "
          f"끌려간 양/표준편차 {check[unit]['pull_over_std'][0]:.3f}, {check[unit]['pull_over_std'][1]:.3f}, "
          f"어림 {est}, 실제 {th - bb}")
r = json.load(open("results_f83.json")); r["delta_1e4_kPa_vs_MPa"] = check
json.dump(r, open("results_f83.json", "w"), ensure_ascii=False, indent=1)
