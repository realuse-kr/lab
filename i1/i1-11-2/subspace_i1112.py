"""입력·출력 데이터 한 벌로 2차 상태공간 모델 A, B, C, D를 구한다. i1_arx.py, i1_subspace.py를 쓴다."""
import numpy as np
from i1_arx import N, clean_output, noise, prbs_input
from i1_subspace import n4sid, plant_ss


def summary(A, B, C, D):
    """A의 고윳값 중 허수부가 양수인 것(극점)과 정상상태 이득 C(I − A)⁻¹B + D"""
    ev = np.linalg.eigvals(A)
    gain = (C @ np.linalg.solve(np.eye(len(A)) - A, B) + D).item()
    return ev[np.argmax(ev.imag)], gain


if __name__ == "__main__":
    u = prbs_input()                                   # PRBS 508샘플
    y = clean_output(u) + noise(5000, N)               # ARX 가정 잡음, seed 5000
    s, A, B, C, D = n4sid(u, y, n=2, i=10)             # 블록 행 10, 차수 2
    print("특잇값", np.round(s, 3).tolist())
    print("첫째로 나눈 비", np.round(s[:6] / s[0], 4).tolist())
    print("A =", np.round(A, 5).tolist(), " B =", np.round(B[:, 0], 5).tolist())
    print("C =", np.round(C[0], 5).tolist(), " D =", round(D.item(), 5))
    for name, m in (("추정", (A, B, C, D)), ("참 플랜트", plant_ss())):
        p, g = summary(*m)
        print(f"{name}: 극점 {p.real:.5f} + {p.imag:.5f}j, 정상상태 이득 {g:.4f}")
