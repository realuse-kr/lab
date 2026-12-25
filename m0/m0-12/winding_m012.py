"""감은 수 배율 a로 VM-S의 권선을 바꾼 변형을 계산한다(권선 공간과 구리 양은 그대로라고 가정)."""
import math
import m0_motor as mm

P = mm.load()
base = mm.motor(P, "VM-S")                       # 가상 모터 VM-S 그대로(a = 1)
work = mm.target_motor_point(P, "S")             # 소형 S 일하는 점: 16.48 N·m, 750 rpm
w = mm.rpm_to_rads(work["n_work"])               # 750 rpm을 rad/s로

def rewind(a):
    """감은 수 a배: k는 a배, R과 L은 a²배. 배율을 준 변형은 이 계산에만 쓴다."""
    k, R, L = a * base["k"], a**2 * base["R"], a**2 * base["L"]
    I = work["T_work"] / k                       # 같은 토크에 드는 전류
    U = R * I + k * w                            # 일하는 점 전압 = 저항 전압 + 역기전력
    return dict(a=a, N_eff=a * P["motors"]["VM-S"]["N_eff"], k=k, R=R, L=L, I=I, U=U,
                fits=U <= base["Umax"], n0_rpm=mm.rads_to_rpm(base["Umax"] / k),
                Km=k / math.sqrt(R), loss=I**2 * R, tau_e=L / R)

def main():
    print(f"전압 한계 {base['Umax']:.2f} V, 일하는 점 {work['T_work']:.2f} N·m, {work['n_work']:.0f} rpm")
    for a in (0.5, 1, 2):
        d = rewind(a)
        print(f"a = {a}: k {d['k']:.4f} N·m/A, R {d['R'] * 1e3:.1f} mΩ, L {d['L'] * 1e6:.1f} µH, "
              f"I {d['I']:.2f} A, U {d['U']:.2f} V ({'안' if d['fits'] else '밖'}), "
              f"무부하 {d['n0_rpm']:.0f} rpm, K_m {d['Km']:.3f}, 동손 {d['loss']:.1f} W")

if __name__ == "__main__":
    main()
