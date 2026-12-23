import numpy as np

d = np.genfromtxt("i1_data.csv", delimiter=",", names=True)   # 입력 u, 측정 출력 y
train = d["u"][:200], d["y"][:200]                 # 훈련 데이터 k = 0~199
valid = d["u"][200:], d["y"][200:]                 # 검증 데이터 k = 200~399
START = 30                                         # 앞 30개는 과거 값으로만 쓴다

def regressor(u, y, n):                            # 한 행: 과거 출력 n개와 과거 입력 n개
    rows = [np.r_[-y[k-n:k][::-1], u[k-n:k][::-1]] for k in range(START, len(y))]
    return np.array(rows), y[START:]

def rms(x):
    return np.sqrt(np.mean(x**2))

result = {}
for n in range(1, 31):
    X, target = regressor(*train, n)
    theta = np.linalg.lstsq(X, target, rcond=None)[0]         # 계수 2n개를 훈련 데이터로만 구한다
    Xv, target_v = regressor(*valid, n)
    result[n] = rms(target - X @ theta), rms(target_v - Xv @ theta)

best = min(result, key=lambda n: result[n][1])
for n in (1, 2, 4, 6, 7, 8, 9, 10, 20, 30):
    tr, va = result[n]
    print(f"차수 {n:2d}: 훈련 오차 {tr:.4f}, 검증 오차 {va:.4f}, 최소 대비 {100 * (va / result[best][1] - 1):+5.1f}%")
print("검증 오차가 가장 작은 차수:", best)
