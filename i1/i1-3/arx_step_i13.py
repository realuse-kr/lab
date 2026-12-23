import numpy as np

a1, a2, b1, b2 = -1.762378, 0.818731, 0.029117, 0.027236   # 2차 ARX 모델의 계수

def past(x, k):                                 # k < 0인 과거 값은 0으로 둔다
    return x[k] if k >= 0 else 0.0

def arx(u, e, y_meas=None):                     # y_meas를 주면 과거 출력에 측정값을 넣는다
    y = np.zeros(len(u))
    source = y if y_meas is None else y_meas    # 주지 않으면 방금 계산한 출력을 넣는다
    for k in range(len(u)):
        y[k] = (-a1 * past(source, k-1) - a2 * past(source, k-2)
                + b1 * past(u, k-1) + b2 * past(u, k-2) + e[k])
    return y

N = 200
u, zero = np.ones(N), np.zeros(N)               # k = 0부터 1인 계단 입력, 잡음 0
step = arx(u, zero)
print("계단 응답 k=0~5:", np.round(step[:6], 5))
print(f"최댓값 {step.max():.4f} (k={step.argmax()}), k=199에서 {step[-1]:.4f}")

e = 0.02 * np.random.default_rng(1).standard_normal(N)      # 표준편차 0.02의 백색잡음
y = arx(u, e)                                   # 측정 출력
one_step = arx(u, zero, y_meas=y)               # 1스텝 앞 예측
simulated = step                                # 시뮬레이션: 측정 출력을 쓰지 않는다
rms = lambda x: np.sqrt(np.mean(x**2))
print(f"예측 오차의 RMS       {rms(y - one_step):.4f}  (e의 RMS {rms(e):.4f})")
print(f"시뮬레이션 오차의 RMS {rms(y - simulated):.4f}")
