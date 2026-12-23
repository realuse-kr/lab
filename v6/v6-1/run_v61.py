"""요구사항 10개 자동 확인, 기준 계산 비교, 적지 않은 조건의 영향 계산."""
import contextlib, io, json, types
import numpy as np
from scipy.linalg import expm
from reference import sim, met
with contextlib.redirect_stdout(io.StringIO()):
    from check_v61 import replay

CASES = [(r, d) for r in ("forward", "tustin", "backward") for d in (0, 1)]
near = lambda a, b, tol: len(a) == len(b) and float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) < tol


def load(src, name="servo"):
    m = types.ModuleType(name); exec(compile(src, name, "exec"), m.__dict__); return m


def raises(f, *a):
    try: f(*a)
    except ValueError: return True
    except Exception: return False
    return False


def grade(m):
    """요구사항별 (통과 여부, 근거 값). 적분 규칙과 출력 시점은 어느 쪽이든 통과시킨다."""
    S = {s: m.simulate(s, 1.0) for s in (0.5, 1.0, -1.0, 1.5)}
    out = {}
    pre = {s: float(np.max(np.abs((v[2] - replay(v[0], v[3]))[:501]))) for s, v in S.items()}
    out["REQ-01"] = (max(pre.values()) < 1e-8, pre)                    # 외란 전 구간
    # REQ-02: 제한에 걸리지 않는 step 0.5에서 기록된 u, e로 Kp, Ki를 최소제곱으로 되찾는다
    t, r, y, u = S[0.5]; e = (r - y)[::10][:50]; uc = u[::10][:50]; fits = []
    for rule in ("forward", "tustin", "backward"):
        c = np.cumsum(e); q = {"forward": c - e, "tustin": c - e / 2, "backward": c}[rule]
        for d in (0, 1):
            X = np.c_[e, 0.01 * q][:50 - d]; b = uc[d:]
            g = np.linalg.lstsq(X, b, rcond=None)[0]; res = float(np.max(np.abs(X @ g - b)))
            fits.append(dict(rule=rule, delay=d, Kp=float(g[0]), Ki=float(g[1]), residual=res))
    hit = [f for f in fits if f["residual"] < 1e-9 and abs(f["Kp"] - 2) < 1e-6 and abs(f["Ki"] - 20) < 1e-5]
    out["REQ-02"] = (bool(hit), hit or fits)
    hold = max(float(np.ptp(v[3][:1000].reshape(-1, 10), axis=1).max()) for v in S.values())
    chg = int(np.count_nonzero(np.diff(S[0.5][3][:501:10])))
    out["REQ-03"] = (hold == 0 and chg >= 49, {"max_change_in_10ms": hold, "updates_0_to_0.5s": chg})
    out["REQ-04"] = (all(np.all(v[1] == s) and v[2][0] == 0 for s, v in S.items()), "r = step (t >= 0), y(0) = 0")
    lim = {s: [float(v[3].min()), float(v[3].max())] for s, v in S.items()}
    out["REQ-05"] = (all(a >= -1.8 and b <= 1.8 for a, b in lim.values()) and lim[1.0][1] == 1.8 and lim[-1.0][0] == -1.8, lim)
    # REQ-06: 적분을 멈춘 기준 계산과 일치하고, 멈추지 않은 기준 계산과는 달라야 한다
    aw = {}
    for s in (1.0, -1.0, 1.5):
        dif = lambda on, late: min(float(np.abs(S[s][2] - variant(s, c, on, late)).max()) for c in CASES)
        aw[s] = {"멈춘 계산": min(dif(True, True), dif(True, False)), "멈추지 않은 계산": dif(False, True)}
    out["REQ-06"] = (all(a["멈춘 계산"] < 1e-9 and a["멈추지 않은 계산"] > 1e-3 for a in aw.values()), aw)
    # REQ-07: 외란 시작 시각과 크기를 바꾼 재계산과 비교
    full = float(np.max(np.abs(y - replay(t, u))))
    noD = float(np.max(np.abs(y - replay(t, u + np.where(np.arange(len(t)) >= 500, 0.2, 0)))))
    late = float(np.max(np.abs(y - replay(t, u + np.where(np.arange(len(t)) == 500, 0.2, 0)))))
    early = float(np.max(np.abs(y - replay(t, u + np.where(np.arange(len(t)) == 499, -0.2, 0)))))
    out["REQ-07"] = (full < 1e-8 and min(noD, late, early) > 1e-4, {"as_written": full, "no_disturbance": noD, "1ms_late": late, "1ms_early": early})
    g = {}
    for te in (0.3, 0.7, 1.0, 2.0):
        w = m.simulate(1.0, te); n = round(te * 1000) + 1
        g[te] = all(len(a) == n for a in w) and near(w[0], np.arange(n) / 1000, 1e-12)
    out["REQ-08"] = (all(g.values()), g)
    # REQ-09: 답을 아는 응답(기준 계산, 외란 뒤 크게 벗어나는 응답)으로 metrics를 확인
    ok, val = True, {}
    for s in (0.5, 1.0):
        for c in CASES:
            tt, yy, _ = sim(s, 1.0, *c); a = m.metrics(tt, yy, s); b = met(tt, yy, s)
            ok &= abs(a["overshoot_pct"] - b[0]) < 1e-9 and abs(a["settling_s"] - b[1]) < 1e-9
        a = m.metrics(S[s][0], S[s][2], s); val[s] = [a["overshoot_pct"], a["settling_s"]]
    tt = np.arange(1001) / 1000; yy = np.where(tt < 0.1, 0.0, np.where(tt < 0.2, 1.1, 1.0)); yy[500:] = 3.0
    a = m.metrics(tt, yy, 1.0); ok &= abs(a["overshoot_pct"] - 10) < 1e-9 and abs(a["settling_s"] - 0.2) < 1e-9
    out["REQ-09"] = (bool(ok), val)
    out["REQ-10"] = (raises(m.simulate, 1.0, 0) and raises(m.simulate, 1.0, -1) and not raises(m.simulate, 1.0, 0.01), "t_end 0, -1")
    return out


def variant(step, c, on=True, late=True, y0=0.0, plant="exact", h=1e-3):
    """reference.py와 같은 제어기를 따로 쓴 계산. 음의 계단, 초기 위치, 플랜트 계산 방법을 바꿀 수 있다.

    late: Forward Euler에서 직전 오차의 적분을 멈출지 언제 판정하나.
          True는 그 오차를 더하는 다음 제어 시각(reference.py), False는 그 오차를 읽은 제어 시각.
    """
    rule, d = c; A = np.array([[-10., 0], [50., -50.]]); B = np.array([10., 0])
    if plant == "exact":
        E = expm(np.block([[A, B[:, None]], [np.zeros((1, 3))]]) * h); Ad, Bd = E[:2, :2], E[:2, 2]
    else: Ad, Bd = np.eye(2) + h * A, h * B
    per = round(0.01 / h); x = np.array([y0, y0]); I = ep = u = pend = 0.0; Y = []
    for k in range(round(1 / h) + 1):
        if k % per == 0:
            e = step - x[1]
            if rule == "forward" and not late:
                raw = 2 * e + I; new = min(1.8, max(-1.8, raw))
                if not (on and raw != new and (raw - new) * e > 0): I += .2 * e
            else:
                inc = {"backward": .2 * e, "forward": .2 * ep if k else 0, "tustin": .1 * (e + ep) if k else .1 * e}[rule]
                raw = 2 * e + I + inc; new = min(1.8, max(-1.8, raw))
                if on and raw != new and (raw - new) * e > 0: new = min(1.8, max(-1.8, 2 * e + I))
                else: I += inc
            ep = e
            if d: u, pend = pend, new
            else: u = new
        Y.append(x[1]); x = Ad @ x + Bd * (u + (-.2 if k * h >= .5 - 1e-9 else 0))
    return np.array(Y)


MUTANTS = {  # 요구사항마다 한 곳씩 틀리게 고친 코드. 확인 코드가 잡아내는지 본다
    "REQ-01": ("TAU1, TAU2 = 0.1, 0.02", "TAU1, TAU2 = 0.1, 0.03"),
    "REQ-02": ("KP, KI = 2.0, 20.0", "KP, KI = 2.0, 10.0"),
    "REQ-03": ("CTRL_EVERY = 10 ", "CTRL_EVERY = 20 "),
    "REQ-04": ("r = np.full(n, float(step))", "r = np.full(n, 1.0)"),
    "REQ-05": ("U_MAX = 1.8", "U_MAX = 2.8"),
    "REQ-06": ("if not winding_up:", "if True:"),
    "REQ-07": ("K_DIST = round(T_DIST / DT)", "K_DIST = round(T_DIST / DT) + 1"),
    "REQ-08": ("t = np.arange(n) / 1000.0", "t = (np.arange(n) + 1) / 1000.0"),
    "REQ-09": ("pre = t < T_DIST - DT / 2", "pre = t < 9.0"),
    "REQ-10": ("and t_end > 0)", ")"),
}

if __name__ == "__main__":
    R = {"runs": {}, "references": [], "mutants": {}, "unwritten": []}
    src = {i: open(f"servo_run{i}.py", encoding="utf-8").read() for i in (1, 2, 3)}
    for i in (1, 2, 3):
        g = grade(load(src[i])); R["runs"][i] = {k: {"pass": bool(a), "evidence": b} for k, (a, b) in g.items()}
        print(f"실행 {i}:", " ".join(f"{k} {'통과' if a else '실패'}" for k, (a, _) in g.items()))
        for k, (_, b) in g.items(): print("   ", k, b)
    ys = {(i, s): load(src[i]).simulate(s)[2] for i in (1, 2, 3) for s in (0.5, 1.0)}
    R["max_diff_between_runs"] = max(float(np.abs(ys[i, s] - ys[1, s]).max()) for i, s in ys)
    print("실행끼리 y 최대 차이", R["max_diff_between_runs"])
    print("\n기준 계산 6가지")
    for s in (0.5, 1.0):
        for c in CASES:
            t, y, u = sim(s, 1.0, *c); o, st = met(t, y, s)
            chk = float(np.abs(variant(s, c) - y).max()); gap = [float(np.abs(ys[i, s] - y).max()) for i in (1, 2, 3)]
            R["references"].append(dict(step=s, rule=c[0], delay=c[1], overshoot_pct=float(o), settling_s=float(st), u_max=float(u.max()), max_diff_to_runs=gap, check_diff=chk))
            print(f"  step {s} {c[0]:8s} 지연 {c[1]}: 오버슈트 {o:6.3f} %, 정착 {st:.3f} s, u 최대 {u.max():.3f}, 실행 1~3과 y 최대 차이 {max(gap):.1e}, 별도 계산과 차이 {chk:.0e}")
    print("\n기준 계산 6가지에 같은 확인을 적용 (REQ-10은 기준 계산에 없음)"); R["reference_grade"] = {}
    for c in CASES:
        f = types.SimpleNamespace(
            simulate=lambda s=1.0, te=1.0, c=c: (lambda q, s=s: (q[0], np.full(len(q[0]), s), q[1], q[2]))(sim(s, te, *c)),
            metrics=lambda t, y, s: dict(zip(("overshoot_pct", "settling_s"), map(float, met(t, y, s)))))
        bad = [k for k, (ok, _) in grade(f).items() if not ok and k != "REQ-10"]
        R["reference_grade"][f"{c[0]}, 지연 {c[1]}"] = bad; print(f"  {c[0]:8s} 지연 {c[1]}: 실패한 항목 {bad}")
    print("\n일부러 틀리게 고친 코드 (실행 1을 고침)")
    for q, (a, b) in MUTANTS.items():
        assert src[1].count(a) == 1, q
        try: bad = [k for k, (ok, _) in grade(load(src[1].replace(a, b))).items() if not ok]
        except Exception as ex: bad = [f"오류 {type(ex).__name__}"]
        R["mutants"][q] = bad; print(f"  {q}: {a.strip()} -> {b.strip()} | 실패로 판정한 항목 {bad}")
    print("\n적지 않은 조건을 하나씩 바꾼 계산 (step 0.5, forward, 지연 0)")
    t = np.arange(1001) / 1000
    base = ("forward", 0)
    P = [("그대로", 0.5, {}), ("초기 위치 y(0) = 0.1", 0.5, {"y0": .1}),
         ("플랜트를 1 ms 간격 Forward Euler로 계산", 0.5, {"plant": "euler"}),
         ("플랜트를 10 ms 간격 Forward Euler로 계산", 0.5, {"plant": "euler", "h": 1e-2}),
         ("그대로", 1.0, {}), ("적분을 멈추지 않음", 1.0, {"on": False}),
         ("적분 정지를 다음 제어 시각에 판정(reference.py)", 1.5, {"late": True}),
         ("적분 정지를 오차를 읽은 시각에 판정", 1.5, {"late": False})]
    for name, st0, kw in P:
        y = variant(st0, base, **kw); o, st = met(np.linspace(0, 1, len(y)), y, st0)
        R["unwritten"].append(dict(name=name, step=st0, overshoot_pct=float(o), settling_s=float(st)))
        print(f"  step {st0} {name}: 오버슈트 {o:.3f} %, 정착 {st:.3f} s")
    y = variant(.5, base)[::10]; o = met(np.arange(101) / 100, y, .5)[0]
    print(f"  참고: 그대로 계산한 응답을 10 ms마다만 읽으면 오버슈트 {o:.3f} %"); R["sampled_10ms_overshoot"] = float(o)
    for i in (1, 2, 3):
        a = load(src[i]).simulate(1.5)[2]
        print(f"  step 1.5 실행 {i}과 오차를 읽은 시각 판정의 y 최대 차이 {np.abs(a - variant(1.5, base, late=False)).max():.0e}")
    json.dump(R, open("results_v61.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
