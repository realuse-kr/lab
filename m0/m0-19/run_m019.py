"""M0-19 전체 계산. 스텝률마다 부하 토크를 0.01 N·m씩 올려 탈조가 시작되는 부하를 찾는다."""
import json, math
import stepper_m019 as sm
from stepper_m019 import simulate, coil, K, NR, R, LH, VDC, I0, JT, B, STEP

LOADS = [round(0.01 * j, 2) for j in range(201)]     # 0 ~ 2.00 N·m (유지 토크까지)
MAIN = (300, 500, 700)                               # 표로 보이는 세 스텝률
SWEEP = list(range(100, 1001, 50))                   # 그림으로 보이는 스텝률
R6 = lambda x: round(x, 6)


def first_lost(rate):
    """부하를 0부터 0.01 N·m씩 올리며 처음 탈조 판정이 나온 부하"""
    for l in LOADS:
        if simulate(rate, l, stop=True)["lost"]:
            return l
    return None


def single_step(t_end=0.03, dt=1e-6):
    """부하 0, A상 4 A로 정지한 회전자에 B상 지령 하나를 주고 30 ms 동안 본다(위치는 스텝 단위)"""
    th = w = iB = 0.0; iA = I0; lo, hi, t_rise, ups, prev = 9.0, -9.0, None, [], 0.0
    lo2, hi2 = 9.0, -9.0                                 # 마지막 10 ms의 범위
    for j in range(1, int(t_end / dt + 1e-9) + 1):
        s, c = math.sin(NR * th), math.cos(NR * th)
        iA, iB = coil(iA, 0.0, -K * s * w, dt), coil(iB, I0, K * c * w, dt)
        w += (-K * iA * s + K * iB * c - B * w) / JT * dt
        th += w * dt
        lo, hi = min(lo, th / STEP), max(hi, th / STEP)
        if j * dt > t_end - 0.01:
            lo2, hi2 = min(lo2, th / STEP), max(hi2, th / STEP)
        if t_rise is None and iB >= I0:
            t_rise = j * dt
        if prev < 0 <= w:
            ups.append(j * dt)
        prev = w
    return {"min_steps": R6(lo), "max_steps": R6(hi), "min_steps_last10ms": R6(lo2), "max_steps_last10ms": R6(hi2), "current_rise_ms": R6(t_rise * 1e3),
            "swing_period_ms": R6((ups[1] - ups[0]) * 1e3)}


def trace(rate, load_Nm, n_cmd=12, every=50, dt=1e-6):
    """그림용: simulate와 같은 순서로 계산하며 실제 위치와 지령 위치(스텝)를 약 every×dt 간격으로 기록"""
    th, w, iA, iB = -math.asin(load_Nm / (K * I0)) / NR, 0.0, I0, 0.0
    t, cnt, t_ms, pos, cmd, ends = 0.0, 0, [0.0], [R6(th / STEP)], [1], []
    for k in range(1, n_cmd + 1):
        rA, rB = sm.ORDER[k % 4]
        span = 1.0 / rate; n = int(span / dt + 1e-9)
        for h in [dt] * n + ([span - n * dt] if span - n * dt > 1e-12 else []):
            s, c = math.sin(NR * th), math.cos(NR * th)
            iA, iB = coil(iA, rA, -K * s * w, h), coil(iB, rB, K * c * w, h)
            w += (-K * iA * s + K * iB * c - B * w - load_Nm) / JT * h
            th += w * h; t += h; cnt += 1
            if cnt % every == 0:
                t_ms.append(R6(t * 1e3)); pos.append(R6(th / STEP)); cmd.append(k)
        ends.append(k - th / STEP)
    sim = simulate(rate, load_Nm)["diffs"][:n_cmd]
    return {"t_ms": t_ms, "position_steps": pos, "command_steps": cmd, "diffs": [R6(d) for d in ends],
            "max_gap_vs_simulate": max(abs(a - b) for a, b in zip(ends, sim))}


res = {"model": {"K_NmperA": K, "rotor_teeth": NR, "R_ohm": R, "L_H": LH, "V_supply": VDC, "I_limit_A": I0,
                 "J_total_kgm2": JT, "b_Nms": B, "step_deg": math.degrees(STEP), "holding_torque_Nm": K * I0,
                 "tau_e_ms": R6(LH / R * 1e3),
                 "current_rise_formula_ms": R6(-LH / R * math.log(1 - I0 * R / VDC) * 1e3)},
       "rule": {"n_steps": 200, "dt_s": 1e-6, "hold_s": 0.02, "loads_Nm": [LOADS[0], LOADS[-1], 0.01],
                "lost_if": "다음 지령 직전의 (지령 위치 - 실제 위치) > 1 step",
                "end_off_if": "지령을 멈추고 20 ms 뒤 |지령 위치 - 실제 위치| > 2 step"}}
res["single_step"] = single_step()

main = {}
for rate in MAIN:
    runs = [simulate(rate, l) for l in LOADS]
    lost = [r["lost"] for r in runs]
    fin = [r["diffs"][-1] for r in runs]
    i0 = lost.index(True)
    off = [abs(f) > 2 for f in fin]
    j0 = off.index(True)
    main[str(rate)] = {
        "step_period_ms": R6(1e3 / rate), "command_speed_radps": R6(rate * STEP), "command_speed_rpm": R6(rate * 60 / 200),
        "rise_over_period": R6(res["model"]["current_rise_formula_ms"] * rate / 1e3),
        "lost_load_Nm": LOADS[i0], "last_ok_load_Nm": LOADS[i0 - 1], "lost_all_above": all(lost[i0:]),
        "n_lost": sum(lost), "first_step_at_lost_load": runs[i0]["first_step"],
        "max_lag_last_ok": R6(max(runs[i0 - 1]["diffs"][:-1])), "max_lag_lost": R6(max(runs[i0]["diffs"][:200])),
        "end_off_load_Nm": LOADS[j0], "end_off_all_above": all(off[j0:]),
        "end_diff_at_end_off_load": R6(fin[j0]), "end_diff_last_ok": R6(fin[i0 - 1]),
        "missed": [LOADS[j] for j in range(201) if off[j] and not lost[j]],
        "lost_but_back_in_place": [LOADS[j] for j in range(201) if lost[j] and abs(fin[j]) <= 1],
        "max_lead_steps_all_ok": R6(max(-min(r["diffs"][:-1]) for r, x in zip(runs, lost) if not x))}
res["main"] = main
res["sweep"] = {"rates": SWEEP, "lost_load_Nm": [main[str(r)]["lost_load_Nm"] if r in MAIN else first_lost(r) for r in SWEEP]}

check = {}
for rate in MAIN:
    m = main[str(rate)]
    for l in (m["last_ok_load_Nm"], m["lost_load_Nm"]):
        check[f"{rate}@{l}"] = {"dt_0.5us": simulate(rate, l, dt=0.5e-6)["lost"], "dt_2us": simulate(rate, l, dt=2e-6)["lost"],
                                "n_steps_400": simulate(rate, l, n_steps=400)["lost"]}
res["check"] = check
res["trace_300"] = {f"{l:.2f}": trace(300, l) for l in (1.22, 1.23, 1.24)}

json.dump(res, open("results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

m0 = res["model"]; ss = res["single_step"]
print(f"토크 계수 K = {m0['K_NmperA']} N·m/A, 유지 토크 {m0['holding_torque_Nm']} N·m, 1스텝 {m0['step_deg']:.1f}°, 관성 {JT:.1e} kg·m²")
print(f"전기 시정수 {m0['tau_e_ms']:.3f} ms, 4 A까지 오르는 시간(식, 역기전력 0) {m0['current_rise_formula_ms']:.3f} ms")
print(f"지령 하나(부하 0): 위치 {ss['min_steps']:.3f}~{ss['max_steps']:.3f} 스텝(마지막 10 ms {ss['min_steps_last10ms']:.3f}~{ss['max_steps_last10ms']:.3f}), 진동 주기 {ss['swing_period_ms']:.2f} ms, 전류 상승 {ss['current_rise_ms']:.3f} ms")
for rate in MAIN:
    m = main[str(rate)]
    print(f"{rate} 스텝/s: 탈조 시작 {m['lost_load_Nm']:.2f} N·m, {m['last_ok_load_Nm']:.2f} N·m의 최대 뒤처짐 {m['max_lag_last_ok']:.3f} 스텝, "
          f"처음 넘은 지령 {m['first_step_at_lost_load']}번, 더 큰 부하도 탈조 {m['lost_all_above']}, 멈춘 뒤 어긋남 시작 {m['end_off_load_Nm']:.2f} N·m")
print("스텝률별 탈조 시작 부하:", ", ".join(f"{r} {l:.2f}" for r, l in zip(SWEEP, res["sweep"]["lost_load_Nm"])))
same = all(f == (float(key.split("@")[1]) == main[key.split("@")[0]]["lost_load_Nm"]) for key, v in check.items() for f in v.values())
print("시간 스텝 0.5·2 µs, 지령 400번으로 바꿔도 경계 두 부하의 판정이 같음:", same)
for l, tr in res["trace_300"].items():
    print(f"300 스텝/s, {l} N·m: 지령 직전 위치 차이 " + " ".join(f"{d:.3f}" for d in tr["diffs"]))
