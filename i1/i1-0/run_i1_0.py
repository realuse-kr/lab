"""본문과 그림에 쓴 값을 results.json에 저장한다. i1_0_step_response.py의 함수를 그대로 쓴다."""
import json
import numpy as np
from i1_0_step_response import START, STEPS, arx, d, p, step, true, u, y

def summary(a, b):
    s = step(a, b)
    return {"a": a.tolist(), "b": b.tolist(), "max": s.max(), "t_max_s": s.argmax() * p["Ts_s"], "last": s[-1],
            "final_value": b.sum() / (1 + a.sum()), "pole_max_abs": np.abs(np.roots(np.r_[1, a])).max(),
            "diff_rms": np.sqrt(np.mean((s - true) ** 2)), "diff_max": np.abs(s - true).max(),
            "t_diff_max_s": np.abs(s - true).argmax() * p["Ts_s"],
            "always_increasing": bool(np.all(np.diff(s) > 0)), "step": s.tolist()}

v = d["y"] - d["y_noise_free"]
R = {"t_s": (np.arange(STEPS) * p["Ts_s"]).tolist(), "equations": len(y) - START,
     "noise_std_400": v.std(), "noise_free_output_std_400": d["y_noise_free"].std(),
     "true": {"max": true.max(), "t_max_s": true.argmax() * p["Ts_s"], "last": true[-1], "step": true.tolist()},
     "models": {str(n): summary(*arx(u, y, n)) for n in (1, 2, 4, 8, 25)},
     "order2_noise_free_output": summary(*arx(u, d["y_noise_free"][:200], 2))}
json.dump(R, open("results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)

print("계수를 구하는 식의 수:", R["equations"])
print(f"400개 표준편차: 색잡음 {R['noise_std_400']:.4f}, 잡음 없는 출력 {R['noise_free_output_std_400']:.4f}")
print(f"참 플랜트: {R['true']['t_max_s']:.2f}초에 최댓값 {R['true']['max']:.3f}")
for name, m in [*((f"{n}차, 측정 출력", m) for n, m in R["models"].items()), ("2차, 잡음 없는 출력", R["order2_noise_free_output"])]:
    print(f"{name}: 최댓값 {m['max']:.3f}({m['t_max_s']:.2f}초), 차이의 RMS {m['diff_rms']:.4f}, "
          f"가장 큰 차이 {m['diff_max']:.3f}({m['t_diff_max_s']:.2f}초), 오래 두었을 때의 출력 {m['final_value']:.3f}, 극점 크기의 최댓값 {m['pole_max_abs']:.3f}")
for name, m in (("측정 출력", R["models"]["2"]), ("잡음 없는 출력", R["order2_noise_free_output"])):
    print(f"2차 계수({name}): a = {np.round(m['a'], 6)}, b = {np.round(m['b'], 6)}")
