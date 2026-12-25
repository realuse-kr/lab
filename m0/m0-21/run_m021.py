"""M0-21 전체 계산. 가상 데이터시트 표, 토크-속도 한계 직선, 요구 세 점의 판정, 권선 온도 곡선.
datasheet_m021.py(본문 코드)를 먼저 실행하고, 본문과 그림에 쓴 값을 results.json에 저장한다."""
import copy, json, math
import numpy as np
from scipy.integrate import solve_ivp
import m0_motor as mm
import datasheet_m021 as ds

P = mm.load()
SQ3 = math.sqrt(3.0)
POINTS = (("work", "T_work", "n_work"), ("stall", "T_stall", None), ("noload", None, "n_noload"))


def theta_ss_and_c(m, I, PP=P):
    """1차 열 모델 dθ/dt = [P_cu(θ)·R_th − (θ − θ_amb)]/τ_th, P_cu(θ) = I²·R20·(1 + α(θ − 20))"""
    a = PP["copper"]["alpha_R_per_K"]; P20 = I**2 * m["R20_ohm"]; Rth = m["Rth_KperW"]
    c = 1 - P20 * Rth * a
    return (P20 * Rth * (1 - 20 * a) + m["T_amb_C"]) / c, c


def theta_closed(m, I, theta0, t):
    th, c = theta_ss_and_c(m, I)
    return th + (theta0 - th) * np.exp(-c * np.asarray(t) / m["tau_th_s"])


def seconds_ode(m, I, theta0):
    """같은 열 모델을 수치 적분해 155 °C에 닿는 시간을 구한다(닫힌 식 확인용)"""
    a = P["copper"]["alpha_R_per_K"]
    f = lambda t, y: [((I**2 * m["R20_ohm"] * (1 + a * (y[0] - 20))) * m["Rth_KperW"] - (y[0] - m["T_amb_C"])) / m["tau_th_s"]]
    ev = lambda t, y: y[0] - m["T_wmax_C"]; ev.terminal = True
    s = solve_ivp(f, (0, 20000), [theta0], events=ev, rtol=1e-11, atol=1e-11)
    return float(s.t_events[0][0]) if len(s.t_events[0]) else None


def analyse(PP, name, key):
    """한 모터의 데이터시트 값과 요구 세 점의 판정"""
    m = PP["motors"][name]; t = mm.target_motor_point(PP, key); T0 = m["T0_Nm"]
    cc = mm.continuous_current(PP, name); I_c = cc["I_cont"]; I_pk = m["I_peak_A"]
    d20 = mm.motor(PP, name, 20.0); R20 = d20["R"]; Rh = cc["R_hot"]; U = d20["Umax"]
    out = {"p": m["p"], "poles": 2 * m["p"], "Vdc": m["Vdc"], "Umax": U, "R20": R20, "R_hot": Rh, "L": d20["L"], "J": d20["J"],
           "Rth": m["Rth_KperW"], "tau_th": m["tau_th_s"], "T_amb": m["T_amb_C"], "T_wmax": m["T_wmax_C"], "T0": T0,
           "Km": d20["Km"], "n0_rpm_no_T0": d20["n0_rpm"], "I_cont": I_c, "I_cont_phase_rms": I_c / SQ3,
           "I_peak": I_pk, "I_peak_phase_rms": I_pk / SQ3, "P_loss_cont": cc["P_loss"], "target": t, "by_magnet": {}}
    for T_mag in (20.0, 100.0):
        d = mm.motor(PP, name, T_mag); k = d["k"]
        b = {"k": k, "k_phase_rms": SQ3 * k, "T_cont": k * I_c, "T_peak": k * I_pk,
             "n0_rpm_with_T0": mm.rads_to_rpm((U - R20 * T0 / k) / k),
             # 전압 한계 직선 T = k(U_max − kω)/R20 이 연속 토크 선·순시 최대 토크 선과 만나는 속도
             "n_corner_cont": mm.rads_to_rpm((U - R20 * I_c) / k), "n_corner_peak": mm.rads_to_rpm((U - R20 * I_pk) / k),
             "points": {}}
        b["noload_margin_percent"] = (b["n0_rpm_with_T0"] / t["n_noload"] - 1) * 100
        b["T_volt_at_noload_req"] = k * (U - k * mm.rpm_to_rads(t["n_noload"])) / R20
        b["T_volt_at_noload_req_Rhot"] = k * (U - k * mm.rpm_to_rads(t["n_noload"])) / Rh
        for pk, Tk, nk in POINTS:
            T = t[Tk] if Tk else 0.0; n = t[nk] if nk else 0.0; I = (T + T0) / k; w = mm.rpm_to_rads(n)
            th, c = theta_ss_and_c(m, I, PP)
            inside = bool(I <= I_c and R20 * I + k * w <= U)
            q = {"T_load": T, "T_need": T + T0, "n_rpm": n, "I": I, "I_phase_rms": I / SQ3, "U_need_R20": R20 * I + k * w,
                 "U_need_Rhot": Rh * I + k * w, "theta_ss": th, "inside_continuous": inside,
                 "inside_peak": bool(I <= I_pk), "T_need_over_T_cont": (T + T0) / (k * I_c)}
            q["seconds_from_amb"] = None if inside else -m["tau_th_s"] / c * math.log((th - m["T_wmax_C"]) / (th - m["T_amb_C"]))
            b["points"][pk] = q
        out["by_magnet"][f"{T_mag:.0f}C"] = b
    th_pk, c_pk = theta_ss_and_c(m, I_pk, PP)
    out["peak_seconds_from_amb"] = -m["tau_th_s"] / c_pk * math.log((th_pk - m["T_wmax_C"]) / (th_pk - m["T_amb_C"]))
    return out


print("$ python3 datasheet_m021.py")
ds.main()
print("$ python3 run_m021.py  (전체 계산)")
R = {"conditions": {"alpha_R_per_K": P["copper"]["alpha_R_per_K"], "alpha_Br_per_K": P["magnet"]["alpha_Br_per_K"],
                    "magnet_temps_C": [20.0, 100.0], "voltage_line_R": "R20", "T0_added_to_every_point": True}}
for name, key in (("VM-S", "S"), ("VM-L", "L")):
    R[name] = analyse(P, name, key)
S, Lm = R["VM-S"], R["VM-L"]
mS, mL = P["motors"]["VM-S"], P["motors"]["VM-L"]

# 닫힌 식의 시간을 본문 코드의 함수, 수치 적분과 대조한다
R["body_function_check"] = abs(ds.seconds_to_limit(mS, S["by_magnet"]["100C"]["points"]["stall"]["I"], mS["T_amb_C"])
                               - S["by_magnet"]["100C"]["points"]["stall"]["seconds_from_amb"])
chk = {"S_stall_100C_from_amb": (S["by_magnet"]["100C"]["points"]["stall"]["seconds_from_amb"],
                                 seconds_ode(mS, S["by_magnet"]["100C"]["points"]["stall"]["I"], mS["T_amb_C"])),
       "S_peak_from_amb": (S["peak_seconds_from_amb"], seconds_ode(mS, mS["I_peak_A"], mS["T_amb_C"])),
       "L_peak_from_amb": (Lm["peak_seconds_from_amb"], seconds_ode(mL, mL["I_peak_A"], mL["T_amb_C"]))}
R["ode_check"] = {k: {"closed": a, "ode": b, "abs_diff": abs(a - b)} for k, (a, b) in chk.items()}

# VM-S, 자석 100 °C: 일하는 점에서 정상상태에 이른 권선에서 정지 요구로 바꿨을 때
I_w = S["by_magnet"]["100C"]["points"]["work"]["I"]; I_s = S["by_magnet"]["100C"]["points"]["stall"]["I"]
th_w = theta_ss_and_c(mS, I_w)[0]; th_s, c_s = theta_ss_and_c(mS, I_s)
hot = -mS["tau_th_s"] / c_s * math.log((th_s - mS["T_wmax_C"]) / (th_s - th_w))
R["VM-S_hot_start"] = {"theta_start": th_w, "seconds": hot, "seconds_ode": seconds_ode(mS, I_s, th_w),
                       "ratio_amb_over_hot": S["by_magnet"]["100C"]["points"]["stall"]["seconds_from_amb"] / hot}

# 그림 v2: VM-S 권선 온도 곡선
tg = np.linspace(0, 1800, 361)
I_s20 = S["by_magnet"]["20C"]["points"]["stall"]["I"]
R["curves_VM-S"] = {"t": tg.tolist(),
                    "stall_20C_from_amb": theta_closed(mS, I_s20, mS["T_amb_C"], tg).tolist(),
                    "stall_100C_from_amb": theta_closed(mS, I_s, mS["T_amb_C"], tg).tolist(),
                    "stall_100C_from_work": theta_closed(mS, I_s, th_w, tg).tolist(),
                    "peak_from_amb": theta_closed(mS, mS["I_peak_A"], mS["T_amb_C"], tg).tolist(),
                    "theta_ss_stall_20C": theta_ss_and_c(mS, I_s20)[0], "theta_ss_stall_100C": th_s}

# ref_m0.json과 같은 이름의 값(T0를 더하지 않은 기준 계산)
R["ref_compare"] = {}
for name, key in (("VM-S", "S"), ("VM-L", "L")):
    d = mm.motor(P, name); cc = mm.continuous_current(P, name); t = mm.target_motor_point(P, key)
    I_w0 = t["T_work"] / d["k"]
    R["ref_compare"][name] = {"k": d["k"], "k_at_100C": mm.motor(P, name, 100.0)["k"], "Umax": d["Umax"], "n0_rpm": d["n0_rpm"],
                              "T_peak": d["T_peak"], "Km": d["Km"], "R": d["R"], "L": d["L"], "J": d["J"], "tau_e": d["tau_e"],
                              "tau_m": d["tau_m"], "cont_I_cont": cc["I_cont"], "cont_T_cont": cc["T_cont"], "cont_R_hot": cc["R_hot"],
                              "cont_P_loss": cc["P_loss"], "work_I": I_w0,
                              "work_U_dc_model": d["R"] * I_w0 + d["k"] * mm.rpm_to_rads(t["n_work"]),
                              "stall_I": t["T_stall"] / d["k"], "stall_loss_W": (t["T_stall"] / d["k"]) ** 2 * d["R"]}
    R["ref_compare"][f"target_{key}"] = t

# 연습: 주위 온도를 50 °C로 바꾼다
P50 = copy.deepcopy(P)
for name in ("VM-S", "VM-L"):
    P50["motors"][name]["T_amb_C"] = 50.0
E = {name: analyse(P50, name, key) for name, key in (("VM-S", "S"), ("VM-L", "L"))}
R["exercise_amb50"] = {name: {"I_cont": E[name]["I_cont"],
                              "T_cont": {m: E[name]["by_magnet"][m]["T_cont"] for m in ("20C", "100C")},
                              "points": {m: {p: {"inside": E[name]["by_magnet"][m]["points"][p]["inside_continuous"],
                                                 "seconds_from_amb": E[name]["by_magnet"][m]["points"][p]["seconds_from_amb"]}
                                             for p in ("work", "stall")} for m in ("20C", "100C")}} for name in E}

with open("results.json", "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1, sort_keys=True)


def show(name):
    r = R[name]
    print(f"[{name}] 극수 {r['poles']}, V_dc {r['Vdc']:.0f} V, U_max {r['Umax']:.2f} V, R20 {r['R20']:.3f} Ω, "
          f"R(155 °C) {r['R_hot']:.4f} Ω, L {r['L'] * 1e6:.0f} µH, J {r['J']:.1e} kg·m², K_m {r['Km']:.3f} N·m/√W, T0 {r['T0']:.2f} N·m")
    print(f"  연속 전류 {r['I_cont']:.2f} A (상전류 실효값 {r['I_cont_phase_rms']:.2f} A), 순시 최대 전류 {r['I_peak']:.0f} A "
          f"(상전류 실효값 {r['I_peak_phase_rms']:.2f} A), 순시 최대 전류로 155 °C까지 {r['peak_seconds_from_amb']:.1f} s")
    for mk, b in r["by_magnet"].items():
        print(f"  자석 {mk}: k {b['k']:.4f} N·m/A (상전류 실효값 기준 {b['k_phase_rms']:.4f}), 연속 {b['T_cont']:.2f} N·m, "
              f"순시 {b['T_peak']:.2f} N·m, 무부하(T0 포함) {b['n0_rpm_with_T0']:.1f} rpm, 여유 {b['noload_margin_percent']:.1f} %, "
              f"모서리 속도(연속/순시) {b['n_corner_cont']:.0f}/{b['n_corner_peak']:.0f} rpm")
        for pk, q in b["points"].items():
            s = "" if q["seconds_from_amb"] is None else f", 155 °C까지 {q['seconds_from_amb']:.1f} s"
            print(f"    {pk}: 필요 토크 {q['T_need']:.2f} N·m (연속 토크의 {q['T_need_over_T_cont'] * 100:.1f} %), "
                  f"{q['I']:.2f} A, 전압 {q['U_need_R20']:.2f} V (155 °C 저항 {q['U_need_Rhot']:.2f} V), "
                  f"정상상태 권선 {q['theta_ss']:.1f} °C, 연속 영역 {'안' if q['inside_continuous'] else '밖'}{s}")


show("VM-S"); show("VM-L")
h = R["VM-S_hot_start"]
print(f"VM-S 자석 100 °C 정지 요구, 일하는 점의 정상상태 권선 {h['theta_start']:.1f} °C에서 출발: {h['seconds']:.1f} s "
      f"(40 °C 출발의 1/{h['ratio_amb_over_hot']:.2f})")
for k, v in R["ode_check"].items():
    print(f"닫힌 식과 수치 적분 {k}: {v['closed']:.3f} s, {v['ode']:.3f} s, 차이 {v['abs_diff']:.1e} s")
print(f"본문 함수와 닫힌 식의 차이 {R['body_function_check']:.1e} s")
for name, v in R["exercise_amb50"].items():
    print(f"연습(주위 50 °C) {name}: 연속 전류 {v['I_cont']:.2f} A, 연속 토크 {v['T_cont']['20C']:.2f}/{v['T_cont']['100C']:.2f} N·m (자석 20/100 °C)")
    for mk, pts in v["points"].items():
        for pk, q in pts.items():
            s = "안" if q["inside"] else f"밖, 155 °C까지 {q['seconds_from_amb']:.1f} s"
            print(f"  자석 {mk} {pk}: 연속 영역 {s}")
