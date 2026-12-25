"""VM-S에 전압 한계 U_max를 걸었을 때 최대 출력점과 최고 효율점(등가 DC 모델, T0 포함)."""
import math
import m0_motor as mm

prm = mm.load()
m = mm.motor(prm, "VM-S")                       # k, R, U_max는 가정 값
k, R, U = m["k"], m["R"], m["Umax"]
T0 = prm["motors"]["VM-S"]["T0_Nm"]             # 무부하 손실 토크

def point(I, T0=T0):
    """전류 I의 운전점. U = R*I + k*w, 축 토크 T = k*I - T0"""
    w = (U - R * I) / k
    T = k * I - T0
    return dict(I=I, T=T, w=w, n=mm.rads_to_rpm(w), P_out=T * w, P_in=U * I,
                cu=R * I**2, t0=T0 * w, eta=T * w / (U * I))

I_s, I_0 = U / R, T0 / k                      # 정지 전류, 무부하 전류
p_max = point((I_s + I_0) / 2)                # 출력이 가장 큰 점
e_max = point(math.sqrt(I_0 * I_s))           # 효율이 가장 높은 점

def main():
    print(f"k = {k:.4f} N·m/A, R = {R:.3f} Ω, U = {U:.2f} V, T0 = {T0} N·m")
    print(f"정지 전류 {I_s:.1f} A, 무부하 전류 {I_0:.4f} A")
    for name, p in (("최대 출력점", p_max), ("최고 효율점", e_max)):
        print(f"{name}: {p['I']:.2f} A, {p['T']:.2f} N·m, {p['n']:.0f} rpm, 출력 {p['P_out']:.0f} W, "
              f"효율 {100 * p['eta']:.1f} %, 동손 {p['cu']:.1f} W, T0 손실 {p['t0']:.1f} W")

if __name__ == "__main__":
    main()
