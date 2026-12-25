"""M0 고정 계산 모듈 (총괄 창, 2026-12-25). m0_params.json을 읽어 파생값을 계산한다.
이 파일과 m0_params.json은 고치지 않는다. 각 편은 필요하면 그대로 복사해 쓴다."""
import json, math, os

_HERE = os.path.dirname(os.path.abspath(__file__))

def load(path=None):
    with open(path or os.path.join(_HERE, "m0_params.json"), encoding="utf-8") as f:
        return json.load(f)

def rpm_to_rads(n):
    return n * 2.0 * math.pi / 60.0

def rads_to_rpm(w):
    return w * 60.0 / (2.0 * math.pi)

def gap_flux_density(Br, mu_r, g, hm):
    """철심 자기저항·누설 0, 자석 선형 구간: Bg = Br / (1 + mu_r*g/hm)."""
    return Br / (1.0 + mu_r * g / hm)

def Br_at(P, T_C):
    m = P["magnet"]
    return m["Br20_T"] * (1.0 + m["alpha_Br_per_K"] * (T_C - 20.0))

def R_at(R20, P, T_C):
    c = P["copper"]
    return R20 * (1.0 + c["alpha_R_per_K"] * (T_C - c["T_ref_C"]))

def motor(P, name, T_mag_C=20.0):
    """등가 DC 모델의 파생값. 자석 온도 T_mag_C에서의 k."""
    m = P["motors"][name]; mg = P["magnet"]
    Bg = gap_flux_density(Br_at(P, T_mag_C), mg["mu_r"], mg["g_m"], mg["hm_m"])
    k = m["N_eff"] * Bg * m["l_stack_m"] * m["r_gap_m"]
    Umax = m["Vdc"] / math.sqrt(2.0)
    R = m["R20_ohm"]; L = m["L_H"]; J = m["J_kgm2"]
    psi_f = k / (math.sqrt(1.5) * m["p"])
    d = dict(name=name, Bg=Bg, k=k, psi_f=psi_f, Umax=Umax, R=R, L=L, J=J,
             tau_e=L / R, tau_m=J * R / k**2, w0=Umax / k, n0_rpm=rads_to_rpm(Umax / k),
             I_stall_volt=Umax / R, T_stall_volt=k * Umax / R, Km=k / math.sqrt(R),
             T_peak=k * m["I_peak_A"], I_peak=m["I_peak_A"])
    return d

def target_motor_point(P, key):
    """직선형 목표 L/S를 모터 축 값으로 바꾼다."""
    t = P["targets"][key]
    eta = t["eta_screw"] * t["eta_gear"]
    def torque(F):
        return F * t["lead_m"] / (2.0 * math.pi * eta) / t["ratio"]
    def speed_rpm(v):
        return v / t["lead_m"] * t["ratio"] * 60.0
    Tw = torque(t["work_N"]); nw = speed_rpm(t["work_v_mps"])
    return dict(T_work=Tw, T_stall=torque(t["stall_N"]), n_work=nw, n_noload=speed_rpm(t["noload_v_mps"]),
                P_work=Tw * rpm_to_rads(nw), P_load_work=t["work_N"] * t["work_v_mps"])

def continuous_current(P, name, T_mag_C=20.0):
    """권선 온도가 T_wmax에 닿는 연속 전류(정상상태, 저항 온도 보정)."""
    m = P["motors"][name]
    Rh = R_at(m["R20_ohm"], P, m["T_wmax_C"])
    Ploss = (m["T_wmax_C"] - m["T_amb_C"]) / m["Rth_KperW"]
    I = math.sqrt(Ploss / Rh)
    return dict(I_cont=I, T_cont=motor(P, name, T_mag_C)["k"] * I, R_hot=Rh, P_loss=Ploss)
