# M0-1 요구가 정해지면 구동기는 어떤 순서로 정해질까

직선형 전기 구동기의 요구(정지 추력, 무부하 속도, 일하는 점)를 스크류·감속기 가정으로 모터 축의 토크와 속도로 바꾼다.

T = F × 리드 / (2π × η × 감속비),  n = 60 × 감속비 × v / 리드

F는 직선 힘 [N], v는 직선 속도 [m/s], 리드는 [m], η는 스크류 효율과 감속기 효율의 곱, T는 모터 축 토크 [N·m], n은 모터 회전 속도 [rpm]이다.

| 파일 | 내용 |
|---|---|
| m0_params.json, m0_motor.py | M0 묶음이 함께 쓰는 고정 자료와 계산 모듈(고치지 않은 사본) |
| motor_axis_m001.py | 본문 코드. 대형 L·소형 S의 모터 축 값과 40 kN 구동기의 이상적 토크 |
| run_m001.py | 전체 계산. SABCA 표의 출력 비율, Moog 표의 단위 환산, 회전형 두 열, m0_motor.py와의 대조, 연습문제 |
| output.txt | 두 코드의 실행 출력 |
| results.json | 본문과 그림에 쓴 값 |

계산 조건
- 대형 L: 정지 추력 100 kN, 무부하 속도 400 mm/s, 일하는 점 80 kN·0.2 m/s(가정). 리드 10 mm, 감속비 4, 효율 0.85(스크류)·0.95(감속기)는 가정이다.
- 소형 S: 정지 추력 20 kN, 무부하 속도 125 mm/s, 일하는 점 17.6 kN·0.0625 m/s(가정). 리드 5 mm, 감속기 없음, 효율 0.85는 가정이다.
- 효율은 힘과 속도에 상관없이 일정하다고 보고 정지 토크에도 같은 값을 쓴다. 가속에 드는 토크와 마찰은 넣지 않는다.
- 가상 설계의 계산이다. 실제 구동기를 재현하거나 시험한 결과가 아니다.

공개 수치의 출처(문서명, 쪽, 표)
- 정지 추력·무부하 속도·전압·출력: SABCA, An Electrical Thrust Vector Control System for the VEGA Launcher, ESMATS 2009, 2쪽 표 1. 출력은 "2 x 16"처럼 적혀 있어 1개분(16)을 쓴다. 정지 추력이 구동기 1개당인지는 표에 적혀 있지 않다.
- 40 kN 구동기: ISRO VSSC, Optimum Design of a Fault Tolerant Linear Electromechanical Actuator for the Lower Stage Thrust Vector Control of a Satellite Launch Vehicle, ESMATS 2011, 190쪽 4.3절(리드 10 mm), 191쪽 4.5절(최대 토크 69 N·m @ 100 A, 무부하 800·1500 rpm), 192쪽 표 1(정지 추력 40 kN, 무부하 135·250 mm/s).
- Moog, Electromechanical Actuators 데이터시트(Form 500-1022 0519), 2쪽 직선형 표 열 2·3·5, 회전형 표 Fin Control·Triplex Body Flap Surface. 표에는 로켓 이름이 없다.
- 단위 환산: 1 lbf = 4.4482216152605 N, 1 in = 0.0254 m, 1 hp = 745.6998715822702 W (m0_params.json).

results.json의 이름: target_L, target_S의 T_stall·T_work는 정지·일하는 점의 모터 축 토크, n_work·n_noload는 일하는 점·무부하의 모터 회전 속도, P_load_work는 직선 쪽 F·v, P_work는 모터 축 T·ω, max_abs_diff_vs_m0_motor는 m0_motor.target_motor_point와의 최대 차이이다. sabca_vega의 ratio는 출력 1개분 ÷ (정지 추력 × 무부하 속도), product_over_output은 그 역수이다. target_R(플랩), target_r(핀)은 출력축 일하는 점을 감속비 1500·효율 0.7, 감속비 100·효율 0.8(가정)로 모터 축에 옮긴 값이다. target_r의 work_Nm 226은 2,000 in·lbf(225.97 N·m)를 m0_params.json에서 반올림한 값이다.

실행: 이 폴더에서 아래 명령을 차례로 실행한다. Python 3.13.18에서 실행을 확인했다(표준 라이브러리만 쓴다).

```
$ python3 motor_axis_m001.py > output.txt
$ python3 run_m001.py >> output.txt
```

본문의 MATLAB 명령은 실행하지 않았다.

연습: 대형 L의 리드를 10 mm에서 20 mm로 바꾸면 모터 축의 정지 토크와 무부하 속도는 얼마가 되는가? motor_axis_m001.py에서 대형 L의 mech에 들어가는 리드를 0.020으로 바꾼다(감속비 4, 효율 0.8075는 그대로). 함께 바꿀 기준값은 없다.

정답: 정지 토크 98.55 N·m, 무부하 속도 4800 rpm이다. 리드를 2배로 하면 토크는 2배, 속도는 절반이 된다. run_m001.py의 exercise_lead20mm에 같은 값이 있다.
