# M0-7 전압을 걸면 전류는 얼마나 빨리 오를까

회전자를 멈춘(역기전력 0) 가상 모터 VM-S, VM-L에 계단 전압 U = 6 V를 걸 때의 전류를 계산한다. 등가 DC 모델의 전압 식 U = R·I + L·dI/dt의 해석해 I(t) = (U/R)(1 − e^(−t/τ_e)), τ_e = L/R를 쓰고, Forward Euler(고정 시간 스텝 크기 h = 10 µs), ZOH 이산화 식, SciPy solve_ivp(RK45)로 푼 수치해와 비교한다.

| 파일 | 내용 |
|---|---|
| m0_params.json, m0_motor.py | M0 공통 가상 모터 값과 계산 모듈(고치지 않은 사본) |
| current_step_m007.py | 본문 코드. 해석해와 Forward Euler, 최종 전류, τ_e, 처음 기울기 U/L, I(τ_e), 95 % 시각, 두 해의 최대 차이 |
| run_m007.py | 전체 계산. 경과 시간 τ_e·2τ_e·3τ_e·5τ_e의 전류, ZOH 이산화 식과 solve_ivp의 차이, 전압 한계 U_max를 걸 때 순시 최대 전류에 닿는 시간, 권선 155 °C의 R로 다시 계산한 τ_e, 연습문제, 그림용 곡선 |
| output.txt | run_m007.py의 실행 출력(앞 두 줄은 본문 코드의 출력) |
| results.json | 본문과 그림에 쓴 값 |

계산 조건(모두 가정)
- 가상 모터 VM-S, VM-L의 값은 가정이다. 실제 제품을 재현하지 않았고 시험하지 않았다. VM-S: R 0.060 Ω, L 30 µH. VM-L: R 0.020 Ω, L 12 µH.
- 회전자를 붙잡아 멈춘다. 회전 속도가 0이라 역기전력 E = k·ω도 0이다.
- 등가 DC 모델: U = 선간전압 실효값, I = 상전류 실효값의 √3배, R = 상저항, L = 상인덕턴스. 상 하나의 식 v = R·i + L·di/dt의 양변에 √3을 곱하면 U = R·I + L·dI/dt가 되므로 R과 L은 상 값 그대로 쓴다.
- 인버터는 지시한 전압을 바로 내는 이상적인 전압원으로 본다. R은 20 °C 값이고, L은 전류와 상관없이 일정하다. 계산 구간은 0~5 ms, 처음 전류는 0이다.
- 해석해와의 비교는 0~5 ms의 10 µs 격자 501점에서 한다. solve_ivp는 rtol = atol = 1e-10이다.

results.json의 이름: motors 아래 tau_e_s는 τ_e, I_final_A는 U/R, slope0_A_per_s는 처음 기울기 U/L, table은 경과 시간 t/τ_e = 1, 2, 3, 5의 전류와 최종값 대비 %, t_95_s는 τ_e·ln 20, euler_max_abs_A는 Forward Euler와 해석해의 최대 차이, zoh_max_abs_A·ivp_max_abs_A는 ZOH 이산화 식·solve_ivp와 해석해의 최대 차이, Umax_time_to_I_peak_s는 전압 한계 U_max를 걸 때 순시 최대 전류에 닿는 시각, hot_155C는 권선 155 °C의 R(구리 온도계수 0.00393 /K 가정)로 다시 계산한 값이다. curve는 그림의 곡선(0~4 ms, 10 µs 간격)이다.

실행: 이 폴더에서 실행한다. Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1에서 실행을 확인했다.

```
$ python3 run_m007.py > output.txt
```

본문 코드만 보려면 `python3 current_step_m007.py`를 실행한다. 본문의 MATLAB 명령은 실행하지 않았다.

연습: VM-S에서 Forward Euler의 시간 스텝 크기 h를 50 µs와 5 µs로 바꾸면 해석해와의 최대 차이는 얼마인가? current_step_m007.py의 H를 50e-6, 5e-6으로 바꾼다. T_END(5 ms)는 h의 정수배여야 한다. 해석해는 h와 상관없이 같은 식이다.

정답: h = 50 µs에서 1.920 A, h = 5 µs에서 0.185 A이다. h = 10 µs의 0.371 A와 비교하면 차이가 h에 거의 비례한다. t = τ_e(0.5 ms)의 Forward Euler 값은 차례로 65.13 A, 63.40 A이고 해석해는 63.21 A이다.
