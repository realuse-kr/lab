"""I1-10 묶음 공통: 모델 없이 입력·출력 데이터로 주파수 응답을 재는 두 방법과 참 주파수 응답. i1_arx.py를 쓴다."""
import numpy as np
from scipy.signal import csd, freqz, welch
from i1_arx import N, Ts, a, b


def true_frf(f):
    """플랜트(ZOH 이산화)의 참 주파수 응답. f는 Hz"""
    return freqz(b, a, worN=2 * np.pi * np.asarray(f) * Ts)[1]


def etfe(u, y, skip=1):
    """주기 N샘플로 되풀이한 입력에서 앞 skip주기를 버리고 남은 주기를 평균한 뒤 출력 FFT를 입력 FFT로 나눈다.
    돌려주는 값: 주파수 [Hz](1~N/2 - 1번째 칸), 추정값"""
    P = len(u) // N
    U = np.fft.rfft(u.reshape(P, N)[skip:].mean(axis=0))[1:N // 2]
    Y = np.fft.rfft(y.reshape(P, N)[skip:].mean(axis=0))[1:N // 2]
    f = np.arange(1, N // 2) / (N * Ts)
    return f, Y / U


def spectral(u, y, nperseg):
    """한 구간 nperseg샘플, Hann 창, 절반 겹침으로 나눠 평균한 상호 스펙트럼 ÷ 입력 스펙트럼"""
    f, Puu = welch(u, fs=1 / Ts, nperseg=nperseg)
    _, Puy = csd(u, y, fs=1 / Ts, nperseg=nperseg)
    return f, Puy / Puu
