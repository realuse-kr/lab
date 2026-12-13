"""F-8.2: 측정값이 하나씩 올 때 RLS로 갱신한 값이 배치 최소제곱 해와 같은지 확인한다."""
import json
import numpy as np

G, C, SIGMA = 0.040, 0.500, 0.020          # 참 게인 [V/kPa], 참 오프셋 [V], 출력 잡음 [V]
x = np.arange(0.0, 100.0 + 1e-9, 5.0)      # 기준 압력 21점 [kPa]
rng = np.random.default_rng(8)             # F-8의 한 번 보정 데이터와 같은 seed
y = G * x + C + SIGMA * rng.standard_normal(x.size)
phi = np.column_stack([x, np.ones_like(x)])

def rls(x, y, theta0, P0):
    theta, P = np.array(theta0, float), np.array(P0, float)
    hist = []
    for xi, yi in zip(x, y):
        f = np.array([xi, 1.0])                 # 회귀 벡터 [x_k, 1]
        K = P @ f / (1.0 + f @ P @ f)           # 이득
        theta = theta + K * (yi - f @ theta)    # 예측 오차만큼 고친다
        P = P - np.outer(K, f @ P)              # P 갱신
        hist.append(theta.copy())
    return np.array(hist), P

hist, P = rls(x, y, [0.0, 0.0], 1e6 * np.eye(2))
batch = np.linalg.lstsq(phi, y, rcond=None)[0]
# k점까지의 배치 해(k>=2)와 RLS 중간값 비교
diffs = []
for k in range(2, x.size + 1):
    bk = np.linalg.lstsq(phi[:k], y[:k], rcond=None)[0]
    diffs.append(np.abs(hist[k - 1] - bk))
diffs = np.array(diffs)
res = {
    "batch_gain": batch[0], "batch_offset": batch[1],
    "rls_gain": hist[-1, 0], "rls_offset": hist[-1, 1],
    "final_abs_diff_gain": abs(hist[-1, 0] - batch[0]),
    "final_abs_diff_offset": abs(hist[-1, 1] - batch[1]),
    "max_abs_diff_gain_k2_to_21": diffs[:, 0].max(),
    "max_abs_diff_offset_k2_to_21": diffs[:, 1].max(),
    "rls_after_1_point": hist[0].tolist(),
    "P_final": P.tolist(),
    "inv_PhiTPhi": np.linalg.inv(phi.T @ phi).tolist(),
    "settings": {"theta0": [0, 0], "P0": "1e6*I", "seed": 8, "points": int(x.size)},
}
print(f"배치 최소제곱: 게인 {batch[0]:.6f} V/kPa, 오프셋 {batch[1]:.5f} V")
print(f"RLS 21점 뒤:  게인 {hist[-1,0]:.6f} V/kPa, 오프셋 {hist[-1,1]:.5f} V")
print(f"최종 차이: 게인 {res['final_abs_diff_gain']:.1e}, 오프셋 {res['final_abs_diff_offset']:.1e}")
print(f"2~21점 중간값 최대 차이: 게인 {res['max_abs_diff_gain_k2_to_21']:.1e}, 오프셋 {res['max_abs_diff_offset_k2_to_21']:.1e}")
print("1점 뒤 RLS:", hist[0])
print("P final", P, "\ninv(PhiTPhi)", np.linalg.inv(phi.T @ phi))
json.dump(res, open("results_f82.json", "w"), ensure_ascii=False, indent=1)
np.savetxt("rls_history_f82.csv", np.column_stack([np.arange(1, x.size + 1), x, y, hist]),
           delimiter=",", header="k,x_kPa,y_V,gain_rls,offset_rls", comments="", fmt="%.10g")

# P가 같은 점까지의 (Phi^T Phi)^-1 와 같은지, 끝난 뒤 sigma*sqrt(diag P)가 F-8의 이론 표준편차와 같은지
theta, P = np.zeros(2), 1e6 * np.eye(2); pmax = 0.0
for k, (xk, yk) in enumerate(zip(x, y), 1):
    f = np.array([xk, 1.0]); K = P @ f / (1.0 + f @ P @ f)
    theta = theta + K * (yk - f @ theta); P = P - np.outer(K, f @ P)
    if k >= 2:
        inv = np.linalg.inv(phi[:k].T @ phi[:k])
        pmax = max(pmax, np.abs(P - inv).max() / np.abs(inv).max())
std = SIGMA * np.sqrt(np.diag(P))
res.update({"max_rel_diff_P_vs_invPhiTPhi_k2_to_21": pmax, "sigma_sqrt_P_gain_pct": 100 * std[0] / G,
            "sigma_sqrt_P_offset_mV": 1000 * std[1], "memory_numbers_rls": 6})
print(f"P와 (ΦᵀΦ)⁻¹ 최대 상대 차이(2~21점): {pmax:.1e}")
print(f"σ√P: 게인 {100 * std[0] / G:.2f}%, 오프셋 {1000 * std[1]:.2f} mV")
json.dump(res, open("results_f82.json", "w"), ensure_ascii=False, indent=1)
