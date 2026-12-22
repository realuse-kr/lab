# F-8B 변하지 않는 값을 칼만 필터로 추정할 때 Q와 R은 얼마로 둘까

가상 압력 센서(게인 0.040 V/kPa, 오프셋 0.500 V, 출력 잡음 20 mV)의 21점 데이터(seed 8)로 게인과 오프셋을 칼만 필터로 추정한다. F = I로 두고 Q와 R만 바꾼다.

| 파일 | 내용 |
|---|---|
| kalman_constant_f8b.py | 본문 코드. 세 설정의 추정값과 √P |
| kalman_constant_output_f8b.txt | 위 코드 실행 결과 |
| run_f8b.py | 전체 계산: 측정값 수에 따른 √P, 잡음을 5,000번 바꾼 반복 계산의 실제 표준편차 |
| run_output_f8b.txt, results_f8b.json | 전체 계산 결과 |

실행: Python 3.13, NumPy 2.5.3으로 확인했다. 본문의 MATLAB 명령(recursiveLS)은 실행하지 않았다.

연습: kalman_constant_f8b.py에서 필터에 넣는 R만 σ²/4로 줄여 √P가 어떻게 달라지는지 확인한다. 데이터를 만드는 SIGMA는 그대로 둔다. 정답: 추정값은 거의 그대로이고 √P는 절반이 된다.
