import numpy as np

D = np.loadtxt("i1_data.csv", delimiter=",", skiprows=1)
u, y, n = D[:, 2], D[:, 3], 20                         # 입력, 출력, 차수
train, valid = np.arange(30, 200), np.arange(230, 400)  # 시간 순서로 나눈 시점 k, 170개씩

def rows(ks, u, y):                                    # 시점마다 과거 출력 n개와 과거 입력 n개
    return np.array([np.r_[-y[k-n:k][::-1], u[k-n:k][::-1]] for k in ks])

def errors(tr, va, u=u, y=y):                          # 계수는 tr로만 구하고 RMS 오차를 두 번 잰다
    c = np.linalg.lstsq(rows(tr, u, y), y[tr], rcond=None)[0]
    return [np.sqrt(np.mean((y[k] - rows(k, u, y) @ c)**2)) for k in (tr, va)]

def shuffle_times(seed):                               # 무작위 분할: 과거 값은 두고 시점 340개만 섞는다
    k = np.random.default_rng(seed).permutation(np.r_[train, valid])
    return errors(k[:170], k[170:])

def shuffle_samples(seed):                             # 측정값의 순서 자체를 섞는다(잘못된 방법)
    p = np.random.default_rng(seed).permutation(len(y))
    return errors(train, valid, u[p], y[p])

if __name__ == "__main__":
    print("시간 순서: 훈련 오차 %.4f, 검증 오차 %.4f" % tuple(errors(train, valid)))
    for name, f in (("무작위 분할", shuffle_times), ("측정값 순서 섞기", shuffle_samples)):
        s = np.array([f(seed) for seed in range(200)])
        print(f"{name}(200번): 훈련 오차 평균 {s[:, 0].mean():.4f}, 검증 오차 평균 {s[:, 1].mean():.4f}, "
              f"최소 {s[:, 1].min():.4f}, 최대 {s[:, 1].max():.4f}")
