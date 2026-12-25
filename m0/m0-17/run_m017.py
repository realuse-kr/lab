"""M0-17 전체 계산. IPM 변형(가정)의 전류각별 토크, 최대 토크 각과 두 토크의 몫,
같은 전류의 표면 부착형 VM-L과의 비교, 3상 좌표에서 다시 계산한 토크 확인. 결과는 results.json."""
import json, math
import numpy as np
from scipy.optimize import brentq, minimize_scalar
import m0_motor as mm
import ipm_torque_m017 as body
from ipm_torque_m017 import Ipk, L_spm, Ld, Lq, p, psi_f, psi_spm, torque

print("[본문 코드 ipm_torque_m017.py의 main()]")
body.main()
print()
print("[이어지는 계산]")

prm = mm.load()
VM = mm.motor(prm, "VM-L")
dL = Lq - Ld                                           # L_q − L_d > 0
total = lambda b, amp=Ipk: float(np.sum(torque(b, psi_f, Ld, Lq, amp), axis=0)) if np.ndim(b) == 0 \
    else np.sum(torque(b, psi_f, Ld, Lq, amp), axis=0)

# 1) 최대 토크 각: 닫힌 식(식을 풀어 바로 얻는 값), 0.01° 격자, 수치 최적화
def beta_max(amp):
    s = (-psi_f + math.sqrt(psi_f**2 + 8 * dL**2 * amp**2)) / (4 * dL * amp)
    return math.degrees(math.asin(s))

b_closed = beta_max(Ipk)
s_max = math.sin(math.radians(b_closed))
grid = np.arange(0, 90.001, 0.01)
b_grid = float(grid[np.argmax(total(grid))])
b_opt = float(minimize_scalar(lambda b: -total(b), bounds=(0, 90), method="bounded",
                              options={"xatol": 1e-10}).x)
mag, rel = (float(x) for x in torque(b_closed, psi_f, Ld, Lq))
Tmax = mag + rel
mag0, rel0 = (float(x) for x in torque(0.0, psi_f, Ld, Lq))
spm0 = float(sum(torque(0.0, psi_spm, L_spm, L_spm)))
b_r = math.radians(b_closed)

# 2) 0°보다 토크가 큰 전류각 구간의 끝: total(b) = total(0)
b_equal0 = brentq(lambda b: total(b) - total(0.0), 1.0, 89.0)

# 3) 토크 상수 k와의 대조: 상전류 최댓값 → 실효값 → 그 √3배
I_rms = Ipk / math.sqrt(2)
I_eq = math.sqrt(3) * I_rms
T_k = VM["k"] * I_eq

# 4) 같은 전류에서 IPM 변형과 표면 부착형 VM-L의 최대 토크가 같아지는 상전류 최댓값(인덕턴스 일정)
def tmax_ipm(amp):
    return total(beta_max(amp), amp)

I_cross = brentq(lambda a: tmax_ipm(a) - 1.5 * p * psi_spm * a, 100.0, 5000.0)
cross_grid = np.arange(1.0, 448.0, 1.0)                                       # 1~447 A에서 부호 확인
cross_below = bool(all(tmax_ipm(a) < 1.5 * p * psi_spm * a for a in cross_grid))
peak_phase = prm["motors"]["VM-L"]["I_peak_A"] / math.sqrt(3) * math.sqrt(2)   # 순시 최대 전류를 상전류 최댓값으로

# 5) 3상(a, b, c) 좌표에서 코에너지(쇄교자속의 에너지)를 전기각으로 미분해 토크를 다시 구한다
def park(th):
    a = np.array([0.0, -2 * np.pi / 3, 2 * np.pi / 3])
    return (2.0 / 3.0) * np.vstack([np.cos(th + a), -np.sin(th + a)])   # 진폭 불변 변환

def coenergy(th, i_abc):
    K = park(th)
    L_abc = 1.5 * K.T @ np.diag([Ld, Lq]) @ K                           # 상 인덕턴스 행렬
    psi_m = 1.5 * K.T @ np.array([psi_f, 0.0])                          # 자석이 각 상에 주는 쇄교자속
    return 0.5 * i_abc @ L_abc @ i_abc + i_abc @ psi_m

check = []
for th0, bdeg in ((0.3, 0.0), (1.1, b_closed), (2.0, 45.0), (4.0, 70.0)):
    bb = math.radians(bdeg)
    i_abc = 1.5 * park(th0).T @ np.array([-Ipk * math.sin(bb), Ipk * math.cos(bb)])
    h = 1e-6
    T_ce = p * (coenergy(th0 + h, i_abc) - coenergy(th0 - h, i_abc)) / (2 * h)
    check.append({"theta_e_rad": th0, "beta_deg": bdeg, "T_dq": total(bdeg), "T_coenergy": float(T_ce)})

# 6) 표: 전류각별 두 토크
rows = [0.0, 10.0, b_closed, 30.0, 45.0, 60.0, 90.0]
table = [{"beta_deg": bd, "T_magnet": float(torque(bd, psi_f, Ld, Lq)[0]),
          "T_reluctance": float(torque(bd, psi_f, Ld, Lq)[1]), "T_total": total(bd)} for bd in rows]

# 7) 연습문제: L_q = 60 µH(0.01° 격자, 본문 코드와 같은 방법)
em, er = torque(grid, psi_f, Ld, 60e-6)
je = int(np.argmax(em + er))
exercise = {"Lq_H": 60e-6, "beta_deg": float(grid[je]), "T_total": float(em[je] + er[je]), "T_magnet": float(em[je]),
            "T_reluctance": float(er[je]), "share_reluctance_pct": float(100 * er[je] / (em[je] + er[je]))}

curve = np.arange(0, 90.001, 0.5)
cm, cr = torque(curve, psi_f, Ld, Lq)
tolist = lambda x: np.asarray(x, float).tolist()
res = {
    "inputs": {"p": p, "psi_f_ipm_Wb": psi_f, "psi_f_spm_Wb": psi_spm, "Ld_H": Ld, "Lq_H": Lq,
               "L_spm_H": L_spm, "I_amp_A": Ipk},
    "torque_amplitudes": {"magnet_Nm": 1.5 * p * psi_f * Ipk, "reluctance_Nm": 0.75 * p * dL * Ipk**2,
                          "spm_Nm": 1.5 * p * psi_spm * Ipk},
    "dTdbeta_quadratic": {"a_sin2": 2 * 0.75 * p * dL * Ipk**2 * 2, "b_sin": 1.5 * p * psi_f * Ipk,
                          "c": -2 * 0.75 * p * dL * Ipk**2, "sin_beta_max": s_max,
                          "note": "dT/dβ = −A sinβ + 2B cos2β = 0, A = 1.5pψ_f·Ipk, B = 0.75pΔL·Ipk²"},
    "beta_max_deg": {"closed": b_closed, "grid_0p01": b_grid, "bounded_opt": b_opt},
    "at_max": {"beta_deg": b_closed, "i_d_A": -Ipk * math.sin(b_r), "i_q_A": Ipk * math.cos(b_r),
               "T_total": Tmax, "T_magnet": mag, "T_reluctance": rel,
               "share_magnet_pct": 100 * mag / Tmax, "share_reluctance_pct": 100 * rel / Tmax},
    "at_beta0": {"T_total": mag0 + rel0, "T_magnet": mag0, "T_reluctance": rel0},
    "at_beta90_T_total": total(90.0),
    "beta_where_T_equals_beta0_deg": b_equal0,
    "gain_over_beta0_pct": 100 * (Tmax / (mag0 + rel0) - 1),
    "spm": {"T_max": spm0, "beta_deg": 0.0, "ipm_over_spm": Tmax / spm0, "ipm_minus_spm": Tmax - spm0,
            "ipm_below_spm_pct": 100 * (1 - Tmax / spm0),
            "magnet_loss_from_psi": spm0 - mag0, "magnet_loss_from_angle": mag0 - mag, "magnet_loss_total": spm0 - mag, "reluctance_gain": rel},
    "k_check": {"I_rms_A": I_rms, "I_eq_A": I_eq, "k": VM["k"], "T_k_times_I_eq": T_k,
                "difference": T_k - spm0},
    "crossover": {"I_amp_A": I_cross, "T_Nm": 1.5 * p * psi_spm * I_cross, "beta_deg": beta_max(I_cross),
                  "ipm_below_spm_for_1_to_447A": cross_below, "vm_l_I_peak_as_phase_amp_A": peak_phase},
    "table": table,
    "exercise_Lq_60uH": exercise,
    "coenergy_check": check,
    "coenergy_max_abs_diff": max(abs(c["T_dq"] - c["T_coenergy"]) for c in check),
    "ref_check": {"psi_f_spm": psi_spm, "k": VM["k"], "L": L_spm},
    "curve": {"beta_deg": tolist(curve), "T_magnet": tolist(cm), "T_reluctance": tolist(cr),
              "T_total": tolist(cm + cr), "T_spm": tolist(1.5 * p * psi_spm * Ipk * np.cos(np.radians(curve)))},
}
for key, x in res.items():
    if key != "curve":
        print(key, x)
with open("results.json", "w", encoding="utf-8") as f:
    json.dump(res, f, indent=1, ensure_ascii=False)
