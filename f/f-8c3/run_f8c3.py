"""F-8C.3 전체 계산: 비례 Q와 λ RLS의 일치, 상수 Q와의 오차 비교, 압력이 고정된 구간의 P와 이후 오차."""
import json
import numpy as np

N, REPEAT, SIGMA, DRIFT = 1000, 2000, 0.020, 0.05e-3
R = SIGMA**2
p = 5.0 * np.random.default_rng(1).integers(0, 21, N)
offset = 0.500 + DRIFT * np.arange(1, N + 1)
noise = SIGMA * np.random.default_rng(2).standard_normal((REPEAT, N))
hold = p.copy(); hold[500:800] = 50.0


def rls(p, lam):
    Y = 0.040 * p + offset + noise; X, P = np.zeros((REPEAT, 2)), 1e4 * np.eye(2); xs, ps = [], []
    for k in range(N):
        H = np.array([p[k], 1.0]); K = P @ H / (lam + H @ P @ H)
        X = X + np.outer(Y[:, k] - X @ H, K); P = (P - np.outer(K, H @ P)) / lam; P = (P + P.T) / 2
        xs.append(X); ps.append(P)
    return np.array(xs), np.array(ps)


def kalman(p, R, P0, Q=None, lam=None):
    """Q가 None이면 Q_k = (1/λ - 1) P_{k-1}."""
    Y = 0.040 * p + offset + noise; X, P = np.zeros((REPEAT, 2)), P0 * np.eye(2); xs, ps, qs = [], [], []
    for k in range(N):
        Qk = (1 / lam - 1) * P if Q is None else Q
        P = P + Qk; H = np.array([p[k], 1.0]); K = P @ H / (H @ P @ H + R)
        X = X + np.outer(Y[:, k] - X @ H, K); P = P - np.outer(K, H @ P); P = (P + P.T) / 2
        xs.append(X); ps.append(P); qs.append(Qk)
    return np.array(xs), np.array(ps), np.array(qs)


def rms(v): return float(np.sqrt((v**2).mean()))
def eo(X): return 1e3 * (X[..., 1] - offset[:, None])
def eg(X): return 100 / 0.040 * (X[..., 0] - 0.040)


out = {"equal": [], "error": {}, "hold": {}}
QO, QB = np.diag([0.0, 0.6e-3**2]), np.diag([1.2e-5**2, 0.6e-3**2])
for lam in (0.995, 0.98, 0.9):
    X, P = rls(p, lam)
    for name, r, p0 in (("R=1", 1.0, 1e4), ("R=sigma^2, P0=1e4*sigma^2", R, 1e4 * R), ("R=sigma^2, P0=1e4", R, 1e4)):
        X2, P2, Qk = kalman(p, r, p0, lam=lam); ratio = P2 / P / r
        d = np.abs(X - X2)
        row = {"lam": lam, "case": name, "max_diff_offset_V": float(d[..., 1].max()), "max_diff_gain": float(d[..., 0].max()),
               "max_diff_offset_after500_V": float(d[500:, :, 1].max()),
               "P_ratio_over_R_min": float(ratio.min()), "P_ratio_over_R_max": float(ratio.max())}
        if lam == 0.98 and "P0=1e4*" in name:
            s = 1e3 * np.sqrt(Qk[500:, 1, 1]); g = np.sqrt(Qk[500:, 0, 0])
            row |= {"sqrtQk_offset_mV_min_mean_max": [float(s.min()), float(s.mean()), float(s.max())],
                    "sqrtQk_gain_min_mean_max": [float(g.min()), float(g.mean()), float(g.max())],
                    "sqrtQk_offset_mV_at_k": {k: float(1e3 * np.sqrt(Qk[k - 1, 1, 1])) for k in (3, 10, 100, 1000)}}
        out["equal"].append(row); print(row)

for lam in (0.995, 0.99, 0.985, 0.98, 0.975, 0.97, 0.95):
    X, _ = rls(p, lam); o, g = eo(X)[500:], eg(X)[500:]
    out["error"][f"lam={lam}"] = {"mean": float(o.mean()), "std": float(np.sqrt(o.var(axis=1).mean())), "rms": rms(o), "gain_rms_pct": rms(g)}
for name, Q in (("q offset", QO), ("q both", QB)):
    X, _, _ = kalman(p, R, 1e4 * R, Q); o, g = eo(X)[500:], eg(X)[500:]
    out["error"][name] = {"mean": float(o.mean()), "std": float(np.sqrt(o.var(axis=1).mean())), "rms": rms(o), "gain_rms_pct": rms(g)}
for k, v in out["error"].items(): print(k, v)

marks = (500, 600, 700, 800, 801, 805, 810, 820, 900, 1000)
for name in ("lam=0.98", "q offset", "q both"):
    if name == "lam=0.98":
        X, P = rls(hold, 0.98); P = R * P
    else:
        X, P, _ = kalman(hold, R, 1e4 * R, QO if name == "q offset" else QB)
    o, g = eo(X), eg(X); so, sg = 1e3 * np.sqrt(P[:, 1, 1]), 100 / 0.040 * np.sqrt(P[:, 0, 0]); ro = np.sqrt((o**2).mean(axis=1))
    r = {"sqrtP_offset_mV": {k: float(so[k - 1]) for k in marks}, "sqrtP_gain_pct": {k: float(sg[k - 1]) for k in marks},
         "P_offset_mV2": {k: float(so[k - 1]**2) for k in marks},
         "rms_offset_mV": {k: float(ro[k - 1]) for k in marks}, "rms_gain_pct": {k: rms(g[k - 1]) for k in marks},
         "P_offset_growth_700_800": float(so[799]**2 / so[699]**2),
         "P_offset_added_per_step_mV2": {"501-600": float((so[599]**2 - so[499]**2) / 100), "601-700": float((so[699]**2 - so[599]**2) / 100), "701-800": float((so[799]**2 - so[699]**2) / 100)},
         "rms_offset_401_500": rms(o[400:500]), "rms_offset_701_800": rms(o[700:800]), "rms_offset_801_820": rms(o[800:820]), "rms_offset_901_1000": rms(o[900:]),
         "rms_gain_801_820": rms(g[800:820]), "rms_peak_after_800": [float(ro[800:].max()), int(ro[800:].argmax()) + 801],
         "curve_sqrtP": [round(float(v), 4) for v in so], "curve_rms": [round(float(v), 4) for v in ro]}
    out["hold"][name] = r; print(name, {k: v for k, v in r.items() if "curve" not in k})
out["lam_pow"] = {"(1/0.98)^100": 0.98**-100, "(1/0.98)^300": 0.98**-300}; print(out["lam_pow"]); print("재변화 뒤 압력", hold[800:810])
json.dump(out, open("results_f8c3.json", "w"), ensure_ascii=False, indent=1)
