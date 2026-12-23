# F-8C 센서 오프셋이 변할 때 RLS 망각계수 λ는 얼마로 둘까

오프셋이 측정마다 0.05 mV씩 커지는 가상 압력 센서의 데이터를 RLS로 처리하고 망각계수별 오프셋 오차를 비교한다. 압력 seed 1, 잡음 seed 2, 반복 2,000번.

| 파일 | 내용 |
|---|---|
| forgetting_factor_f8c.py | 본문 코드. 망각계수 6개의 평균 오차, 표준편차, RMS 오차 |
| forgetting_factor_output_f8c.txt | 위 코드 실행 결과 |
| run_f8c.py | 전체 계산: 망각계수 10개, 근사식 비교, 그래프용 추정값 |
| run_output_f8c.txt, results_f8c.json | 전체 계산 결과 |

실행: Python 3.13, NumPy 2.5.3으로 확인했다. 본문의 MATLAB 명령(recursiveLS)은 실행하지 않았다.

연습: DRIFT를 0.10e-3으로 바꾸고 λ = 0.98과 0.95의 RMS 오차를 비교한다. 참 오프셋은 DRIFT로 함께 바뀐다. 정답: RMS 오차는 λ = 0.98에서 6.30 mV, λ = 0.95에서 6.47 mV이다.
