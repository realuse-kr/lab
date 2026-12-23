import json
import numpy as np
from scipy.signal import cont2discrete, lfilter

p = json.load(open("i1_params.json", encoding="utf-8"))
d = np.genfromtxt("i1_data.csv", delimiter=",", names=True)
u, y = d["u"][:200], d["y"][:200]                # 훈련 데이터: k = 0~199
START, STEPS = 30, 100                           # 식을 세우는 첫 k, 계단 응답의 샘플 수

def arx(u, y, n):                                # n차 ARX 모델의 계수를 최소제곱으로 구한다
    rows = [[-y[k - i] for i in range(1, n + 1)] + [u[k - i] for i in range(1, n + 1)]
            for k in range(START, len(y))]
    theta = np.linalg.lstsq(np.array(rows), y[START:], rcond=None)[0]
    return theta[:n], theta[n:]                  # a1~an, b1~bn

def step(a, b):                                  # 입력 1만 넣고 출력을 끝까지 계산한다
    return lfilter(np.r_[0, b], np.r_[1, a], np.ones(STEPS))

wn, zeta = p["wn_rad_s"], p["zeta"]
num, den, _ = cont2discrete(([wn**2], [1, 2 * zeta * wn, wn**2]), p["Ts_s"], "zoh")
true = step(den[1:], num.ravel()[1:])            # 참 플랜트의 계단 응답

if __name__ == "__main__":
    print(f"참 플랜트: 최댓값 {true.max():.3f}, 4.95초의 출력 {true[-1]:.3f}")
    for n in (1, 8, 25):
        s = step(*arx(u, y, n))
        diff = s - true
        print(f"{n:2d}차 모델: 최댓값 {s.max():.3f}, 4.95초의 출력 {s[-1]:.3f}, "
              f"차이의 RMS {np.sqrt(np.mean(diff**2)):.4f}, 가장 큰 차이 {np.abs(diff).max():.3f}")
