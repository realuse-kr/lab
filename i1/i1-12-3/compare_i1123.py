"""데이터 64샘플로 FIR 모델 셋과 ARX 모델 둘을 구하고, 처음 보는 입력 508샘플에서 검증 RMS를 잰다."""
import numpy as np
from scipy.signal import lfilter, lfiltic
from i1_arx import clean_output, noise
from i1_orders import fit_order, mean_square, random_input
from i1_reg import ALPHAS, fir_matrix, regularized, ridge_penalty, tc_penalty
def fit_all(u, y):
    """모델마다 (ARX 차수, 계수). 차수 0은 FIR 계수 100개. 고른 λ, α, AIC 차수도 돌려준다"""
    Phi, n = fir_matrix(u), len(u)
    ridge, lam_r, _ = regularized(Phi, y, [("ridge", ridge_penalty())])
    tc, lam_t, alpha = regularized(Phi, y, [(al, tc_penalty(al)) for al in ALPHAS])
    aic = lambda o: (n - 10) * np.log(mean_square(fit_order(u, y, o, 10), u, y, o, 10)) + 4 * o
    o = min(range(1, 11), key=aic)                       # 비용이 같으면 낮은 차수
    models = {"FIR 최소제곱": (0, np.linalg.lstsq(Phi, y, rcond=None)[0]), "FIR 리지": (0, ridge),
              "FIR TC": (0, tc), "ARX 2차": (2, fit_order(u, y, 2, 10)), "ARX AIC": (o, fit_order(u, y, o, 10))}
    return models, {"ridge_lambda": lam_r, "tc_lambda": lam_t, "tc_alpha": alpha, "aic_order": o}

def predict(o, t, u):
    """입력 u에 대한 모델 출력. 시작 전에는 입력이 u[0]으로 유지되어 출력이 멈춰 있던 상태"""
    if o == 0: return fir_matrix(u) @ t                    # FIR 출력 = Φ θ
    den, num = np.r_[1, t[:o]], np.r_[0, t[o:]]
    y0 = u[0] * num.sum() / den.sum()
    return lfilter(num, den, u, zi=lfiltic(num, den, y=[y0] * o, x=[u[0]] * o))[0]
if __name__ == "__main__":
    u, uv = random_input(1, 64), random_input(2, 508)    # 훈련 입력, 검증 입력
    y, yv0 = clean_output(u) + noise(5000, 64), clean_output(uv)
    models, picks = fit_all(u, y)
    print(f"훈련 64샘플(seed 5000), 검증 508샘플, AIC가 고른 차수 {picks['aic_order']}")
    for name, (o, t) in models.items():
        print(f"{name}: 검증 RMS {np.sqrt(np.mean((yv0 - predict(o, t, uv)) ** 2)):.4f}")
