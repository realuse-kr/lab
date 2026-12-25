"""모터 상수 K_m = k/√R로 VM-S와 VM-L을 견주고, 같은 동손에서 낼 수 있는 토크를 구한다. m0_motor.py를 쓴다."""
import math
import m0_motor as mm

P = mm.load()                                     # m0_params.json: 가정한 가상 모터 값

def torque_at_loss(Km, loss):
    """동손 loss [W]에서 낼 수 있는 토크 [N·m]. T = K_m·√(동손)"""
    return Km * math.sqrt(loss)

def loss_at_torque(Km, T):
    """토크 T [N·m]를 낼 때의 동손 [W]. 동손 = (T/K_m)²"""
    return (T / Km) ** 2

def main():
    T_S = mm.target_motor_point(P, "S")["T_work"]  # 소형 S 일하는 점의 모터 토크
    for name in ("VM-S", "VM-L"):
        d = mm.motor(P, name)                      # k는 자석 20 °C, R은 권선 20 °C 값
        Km = d["k"] / math.sqrt(d["R"])
        I = math.sqrt(100.0 / d["R"])              # 동손 I²R이 100 W가 되는 전류
        print(f"{name}: k = {d['k']:.4f} N·m/A, R = {d['R']:.3f} Ω, K_m = {Km:.4f} N·m/√W")
        print(f"  동손 100 W: 전류 {I:.2f} A, 토크 {torque_at_loss(Km, 100.0):.2f} N·m (k·I = {d['k'] * I:.2f})")
        print(f"  토크 {T_S:.2f} N·m를 낼 때 동손 {loss_at_torque(Km, T_S):.1f} W")

if __name__ == "__main__":
    main()
