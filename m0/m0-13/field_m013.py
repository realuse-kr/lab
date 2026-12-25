"""120°씩 떨어진 세 권선의 기자력을 벡터로 더한다. 2극 모델, 감은 수 1, 상전류 최댓값 1(가정)."""
import numpy as np

AXES = np.radians([0.0, 120.0, 240.0])                  # a, b, c 권선 축의 방향

def three_phase(theta_deg):
    """전기각 θ에서 a, b, c 상전류. 120°씩 어긋난 사인파"""
    return np.cos(np.radians(np.asarray(theta_deg)[:, None] + np.array([0.0, -120.0, 120.0])))

def resultant(i_abc):
    """권선마다 전류 × 축 방향 단위 벡터를 만들어 더한 x, y 성분과 크기, 방향[°]"""
    mx, my = i_abc @ np.cos(AXES), i_abc @ np.sin(AXES)
    return mx, my, np.hypot(mx, my), np.degrees(np.arctan2(my, mx))

def report(theta_deg, i_abc, label):
    mx, my, mag, ang = resultant(i_abc)
    mx, my = np.round(mx, 6) + 0.0, np.round(my, 6) + 0.0   # -0.000 표시를 피한다
    print(label)
    for t, i, x, y, m, a in zip(theta_deg, i_abc, mx, my, mag, ang):
        cur = " ".join(f"{v:+.3f}" for v in np.round(i, 6) + 0.0)
        way = f"{np.round(a, 6) + 0.0:7.2f}°" if m > 1e-9 else "   없음"
        print(f"  θ = {t:4.0f}°  전류 {cur}  성분 ({x:+.3f}, {y:+.3f})  크기 {m:.4f}  방향 {way}")

if __name__ == "__main__":
    th = np.array([0.0, 30.0, 60.0, 90.0])
    report(th, three_phase(th), "세 상에 전류가 흐를 때")
    i_a = np.cos(np.radians(th))                          # c상이 끊기면 Y 결선에서 i_b = -i_a
    report(th, np.column_stack([i_a, -i_a, np.zeros_like(th)]), "c상이 끊겼을 때")
