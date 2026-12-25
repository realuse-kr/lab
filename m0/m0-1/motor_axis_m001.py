"""직선 요구(힘, 속도)를 모터 축의 토크와 속도로 바꾼다. 리드·감속비·효율은 가정 값이다."""
import json
import math


def to_motor(F, v, lead, ratio, eta):
    """F [N], v [m/s] -> 모터 축 토크 T [N·m], 회전 속도 n [rpm]"""
    T = F * lead / (2 * math.pi * eta * ratio)   # 스크류 한 바퀴의 일 F·리드를 토크로
    n = v / lead * ratio * 60                    # 스크류 회전수 v/리드에 감속비를 곱한다
    return T, n


if __name__ == "__main__":
    P = json.load(open("m0_params.json", encoding="utf-8"))
    for key, name in (("L", "대형 L"), ("S", "소형 S")):
        t = P["targets"][key]
        mech = (t["lead_m"], t["ratio"], t["eta_screw"] * t["eta_gear"])
        T_stall, _ = to_motor(t["stall_N"], 0.0, *mech)
        T_work, n_work = to_motor(t["work_N"], t["work_v_mps"], *mech)
        _, n_noload = to_motor(0.0, t["noload_v_mps"], *mech)
        print(f"{name}: 정지 {T_stall:.2f} N·m, 일하는 점 {T_work:.2f} N·m @ {n_work:.0f} rpm, "
              f"무부하 {n_noload:.0f} rpm (효율 {mech[2]:.4f})")
    # 검산: 40 kN, 리드 10 mm, 감속기 없음, 효율 1일 때의 이상적 토크
    T_ideal, _ = to_motor(40000.0, 0.0, 0.010, 1.0, 1.0)
    print(f"이상적 토크 {T_ideal:.1f} N·m, 공개 최대 토크 69 N·m의 {T_ideal / 69 * 100:.0f} %")
