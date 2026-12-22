# F-8B.2 RLS와 칼만 필터의 추정 결과는 언제 같을까

가상 압력 센서의 21점 데이터(seed 8)를 RLS와 칼만 필터(F = I, Q = 0)로 처리하고 초기 공분산에 따른 차이를 비교한다.

| 파일 | 내용 |
|---|---|
| rls_vs_kalman_f8b2.py | 본문 코드. RLS P0 = I와 칼만 필터 초기 공분산 I, R·I 비교 |
| rls_vs_kalman_output_f8b2.txt | 위 코드 실행 결과 |
| run_f8b2.py | 전체 계산: 초기 공분산 1, 10², 10⁴와 압력 단위 kPa, MPa별 비교 |
| run_output_f8b2.txt, results_f8b2.json | 전체 계산 결과 |

실행: Python 3.13, NumPy 2.5.3으로 확인했다. 본문의 MATLAB 명령(recursiveLS)은 실행하지 않았다.

연습: SIGMA를 0.040으로 바꾸고 칼만 필터의 초기 공분산을 R·I로 두었을 때도 RLS와 같은지 확인한다. R은 SIGMA²로 함께 바뀌어야 한다. 정답: 두 추정값은 같고 P의 비율은 R = 0.0016이다.
