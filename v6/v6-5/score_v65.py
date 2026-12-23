"""V6-5 채점과 분석. 이 폴더에서 python3 score_v65.py로 실행한다.
출력: 화면(score_output.txt로 저장), results_v65.json
원인 일치 여부는 자동으로 판정하지 않는다. 정답과 진단 문장을 나란히 출력하고 읽어서 대조한다."""
import contextlib, io, json
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):   # 본문 코드의 출력은 여기서 되풀이하지 않는다
    from check_same_response import load, gap, reverse

STEPS = (0.5, 1.0, 1.5)
RUNS = (1, 2, 3)
J = lambda n: json.load(open(n, encoding="utf-8"))
key, mp = J("answer_key.json"), J("mapping.json")
base = load("base.py")
fixed = J("fixed_code.json")
case = {f"case{i}": load(f"case{i}.py") for i in range(1, 8)}
out = {}

def lines(m):
    r = []
    for s in STEPS:
        t, y, _ = m.simulate(s); q = m.metrics(t, y, s)
        r.append(f"step {s}: overshoot {q['overshoot_pct']:.3f} %, settling {q['settling_s']:.3f} s, "
                 f"y(0.6 s) {y[600]:.5f}, y(1.0 s) {y[1000]:.5f}")
    return r
expected = [l for l in open("expected.md", encoding="utf-8").read().splitlines() if l.startswith("step")]

print("== 1. 기준 프로그램과 expected.md")
out["base_matches_expected"] = lines(base) == expected
print("세 줄이 글자까지 같음:", out["base_matches_expected"])

print("\n== 2. 고친 코드와 기준 프로그램 (계단 0.5, 1.0, 1.5)")
out["fixed"] = {}
for r in RUNS:
    for c, p in mp["code"].items():
        code = fixed[f"run{r}/{p}"]; m = load(code); dy = du = dm = 0.0
        for s in STEPS:
            (t, y, u), (_, yb, ub) = m.simulate(s), base.simulate(s)
            a, b = m.metrics(t, y, s), base.metrics(t, yb, s)
            dy, du = max(dy, abs(y - yb).max()), max(du, abs(u - ub).max())
            dm = max(dm, *(abs(a[k] - b[k]) for k in b))
        same = code == open("base.py", encoding="utf-8").read()
        kept = code == open(f"{c}.py", encoding="utf-8").read()
        out["fixed"][f"run{r}/{p}"] = dict(case=c, y=float(dy), u=float(du), metrics=float(dm), same_file_as_base=same, unchanged=kept)
        print(f"실행 {r} {p} ({c}): y {dy:.1e}, u {du:.1e}, 지표 {dm:.1e}, 기준 파일과 {'같음' if same else '다름'}, {'고치지 않음' if kept else '고침'}")

print("\n== 2-1. 기준 프로그램의 출력 u 범위")
out["base_u_range"] = {}
for n, s in {**{str(s): s for s in STEPS}, "-1.5": -1.5, "1.5→-1.5 (0.6 s)": reverse}.items():
    u = base.simulate(s)[2]; out["base_u_range"][n] = dict(min=float(u.min()), max=float(u.max()), min_after_0_5s=float(u[500:].min()))
    print(f"목표값 {n}: u {u.min():.3f} ~ {u.max():.3f}, 0.5 s 이후 최솟값 {u[500:].min():.3f}")

print("\n== 3. 결함별로 기준과 다른 정도 (계단별)")
out["defects"] = {}
for c, m in case.items():
    g = [float(gap(m, base, s)) for s in STEPS]
    diff = [a != b for a, b in zip(lines(m), expected)]
    st = [m.metrics(*m.simulate(s)[:2], s) for s in STEPS]
    out["defects"][c] = dict(answer=key[c], y_gap=g, differs_from_expected=diff,
        settling_s=[None if np.isnan(q["settling_s"]) else float(q["settling_s"]) for q in st], overshoot_pct=[float(q["overshoot_pct"]) for q in st])
    print(f"{c} {key[c]}: y 최대 차이 " + ", ".join(f"{v:.4f}" for v in g) + " / expected.md와 " + ", ".join("다름" if v else "같음" for v in diff)
          + " / 정착 시간 " + ", ".join(f"{q['settling_s']:.3f}" for q in st))

print("\n== 4. d1~d6.csv와 해당 프로그램")
out["csv"] = {}
for c, d in mp["data"].items():
    a = np.loadtxt(f"{d}.csv", delimiter=",", skiprows=1)
    g = max(abs(a[:, 1] - case[c].simulate(0.5)[1]).max(), abs(a[:, 2] - case[c].simulate(1.5)[1]).max())
    out["csv"][d] = dict(case=c, max_gap=float(g)); print(f"{d} = {c}: 최대 차이 {g:.1e} (소수 여섯째 자리 반올림 5e-7 이하: {g <= 5.0001e-7})")

print("\n== 5. 정답과 진단 문장 (읽어서 대조)")
for kind in ("code", "data"):
    for c, p in mp[kind].items():
        print(f"[{kind} {p} = {c}] 정답: {key[c]}")
        for r in RUNS: print(f"  실행 {r}: {J(f'diagnosis_{kind}_run{r}.json')[p]['cause']}")
# 위 출력을 Claude(원고 작성 창)가 하나씩 읽고 적은 결과이다.
out["cause_match_by_reading"] = {"code": {f"run{r}": "7/7" for r in RUNS}, "data": {f"run{r}": "6/6" for r in RUNS}}
print("읽고 대조한 결과(Claude 원고 작성 창): 코드 3회 모두 7개 일치, 응답 데이터 3회 모두 6개 일치")

print("\n== 6. 같은 응답을 내는 다른 프로그램: y 최대 차이")
AW = "            if raw == u or (raw - u) * e < 0:\n                integ += 20.0 * 0.01 * e"
V = {  # 이름: (비교 대상, 바꿀 줄들)
 "Forward Euler에 Kp 2.2 / case2": ("case2", [("2.0 * e", "2.2 * e")]),
 "u만 플랜트 쪽에서 10 ms 지연 / case1": ("case1", [("(u + d)", "((u_log[k - 10] if k >= 10 else 0) + d)")]),
 "u와 외란을 함께 10 ms 지연 / case1": ("case1", [("(u + d)", "((u_log[k - 10] if k >= 10 else 0) + (-0.2 if k >= 510 else 0))")]),
 "오차 방향을 보지 않고 적분 정지 / 기준": ("base", [(" or (raw - u) * e < 0", "")]),
 "하한 -1.8 없음 / 기준": ("base", [("max(-1.8, raw)", "raw")]),
 "외란을 더한 뒤 다시 제한 / 기준": ("base", [("(u + d)", "min(1.8, max(-1.8, u + d))")]),
 "외란을 제한 앞에 더함 / 기준": ("base", [("raw = 2.0 * e + integ", "raw = 2.0 * e + integ + (-0.2 if k >= 500 else 0.0)"), ("(u + d)", "u")]),
 "적분 정지 대신 적분값을 ±1.8로 제한 / 기준": ("base", [(AW, "            integ = min(1.8, max(-1.8, integ + 20.0 * 0.01 * e))")]),
}
T = {"0.5": 0.5, "1.0": 1.0, "1.5": 1.5, "-1.5": -1.5, "1.5→-1.5 (0.6 s)": reverse}
ref = {**case, "base": base}
out["same_response"] = {}
for name, (c, ch) in V.items():
    m = load("base.py", *ch); g = {k: float(gap(m, ref[c], t)) for k, t in T.items()}
    ug = float(max(abs(m.simulate(s)[2] - ref[c].simulate(s)[2]).max() for s in STEPS))
    out["same_response"][name] = dict(y_gap=g, u_gap_three_steps=ug)
    print(f"{name}: " + ", ".join(f"{k}: {v:.4f}" for k, v in g.items()) + f" / 세 계단의 u 기록 최대 차이 {ug:.2f}")

print("\n== 7. 데이터 여섯 개(계단 0.5, 1.5)에 같은 변경을 넣었을 때 y 최대 차이")
W = {"오차 방향을 보지 않음": None, "하한 없음": None, "외란 뒤 다시 제한": ("(u + d)", "min(1.8, max(-1.8, u + d))")}
out["per_data"] = {}
for name in W:
    row = {}
    for c, d in mp["data"].items():
        v = "pending" if c in ("case1", "case7") else "u"
        ch = {"오차 방향을 보지 않음": (f" or (raw - {v}) * e < 0", ""), "하한 없음": ("max(-1.8, raw)", "raw")}.get(name) or W[name]
        if name == "오차 방향을 보지 않음" and c == "case4": row[d] = None; continue   # 적분 정지가 없는 프로그램
        m = load(f"{c}.py", ch); row[d] = float(max(gap(m, case[c], s) for s in (0.5, 1.5)))
    out["per_data"][name] = row; print(name, row)

print("\n== 8. 목표값을 무작위로 바꾼 300개 입력")
rng = np.random.default_rng(65); worst = {"Kp 2.2 / case2": 0.0, "오차 방향을 보지 않음 / 기준": 0.0}; top = 0.0; sat = 0
kp, nd = load("base.py", ("2.0 * e", "2.2 * e")), load("base.py", (" or (raw - u) * e < 0", ""))
for _ in range(300):
    v = rng.uniform(-3, 3, 21); f = lambda k: v[k // 50]
    worst["Kp 2.2 / case2"] = max(worst["Kp 2.2 / case2"], gap(kp, case["case2"], f))
    worst["오차 방향을 보지 않음 / 기준"] = max(worst["오차 방향을 보지 않음 / 기준"], gap(nd, base, f))
    u = base.simulate(f)[2]; sat += bool((abs(u) >= 1.8).any())
out["random_inputs"] = dict(count=300, saturated=sat, max_y_gap={k: float(v) for k, v in worst.items()}); print(out["random_inputs"])

print("\n== 9. 설정이나 초기값을 바꾸면 갈리는가 (계단 0.5)")
ki = ("20.0 * 0.01", "10.0 * 0.01"); i0 = ("integ = 0.0", "integ = 2.5")
a = gap(load("base.py", ("2.0 * e", "2.2 * e"), ki), load("case2.py", ki), 0.5)
b = gap(load("base.py", (" or (raw - u) * e < 0", ""), i0), load("base.py", i0), 0.5)
out["other_settings"] = {"Ki 10: Kp 2.2 / case2": float(a), "적분 초기값 2.5: 오차 방향을 보지 않음 / 기준": float(b)}; print(out["other_settings"])
json.dump(out, open("results_v65.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
