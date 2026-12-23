import json, types
import numpy as np
def load(name, *changes):                    # 프로그램을 읽고 (원래 줄, 바꿀 줄)대로 고쳐 만든다
    src = name if "\n" in name else open(name, encoding="utf-8").read()
    for old, new in changes + (("e = step -", "e = (step(k) if callable(step) else step) -"),):
        assert src.count(old) == 1, old      # 목표값을 시간의 함수로도 줄 수 있게 한다
        src = src.replace(old, new)
    m = types.ModuleType("servo"); exec(src, m.__dict__)
    return m
def gap(a, b, target):                       # 1 ms 간격 위치 기록의 최대 차이
    return np.abs(a.simulate(target)[1] - b.simulate(target)[1]).max()

base, backward, delay = load("base.py"), load("case2.py"), load("case1.py")
fixed = json.load(open("fixed_code.json", encoding="utf-8"))   # AI 에이전트가 고친 코드 21개
worst = max(abs(p - q).max() for code in fixed.values() for s in (0.5, 1.0, 1.5)
            for p, q in zip(load(code).simulate(s), base.simulate(s)))
print(f"고친 코드 21개와 기준 프로그램의 위치·출력 최대 차이: {worst:.6f}")

reverse = lambda k: 1.5 if k < 600 else -1.5  # 0.6 s에 목표값을 1.5에서 -1.5로 바꾼다
same = {"Forward Euler에 Kp = 2.2": (backward, ("2.0 * e", "2.2 * e")),
        "플랜트 쪽에서 u를 10 ms 지연": (delay, ("(u + d)", "((u_log[k - 10] if k >= 10 else 0) + d)")),
        "오차 방향을 보지 않고 적분 정지": (base, (" or (raw - u) * e < 0", "")),
        "하한 -1.8 없음": (base, ("max(-1.8, raw)", "raw")),
        "외란을 더한 뒤 다시 제한": (base, ("(u + d)", "min(1.8, max(-1.8, u + d))"))}
for name, (ref, change) in same.items():
    g = [gap(load("base.py", change), ref, t) for t in (0.5, 1.0, 1.5, -1.5, reverse)]
    print(f"{name}: " + ", ".join(f"{v:.3f}" for v in g))
