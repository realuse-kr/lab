# V6-1 요구사항 문서만 주면 AI가 제어 시뮬레이션을 맞게 짤까

요구사항 10개를 적은 문서를 AI 에이전트에게 3회 맡겨 만든 서보 제어 시뮬레이션을 확인한다. 2026-12-23, Claude Code 환경(Linux), 모델 Claude Opus 5.6. 매번 앞선 대화 내용이 없는 새 세션이고 기준 계산은 알려 주지 않았다.

| 파일 | 내용 |
|---|---|
| requirements.md | 에이전트에게 준 요구사항 문서 |
| prompt.txt | 에이전트에게 준 지시문(폴더 경로만 <작업 폴더>로 바꿈) |
| servo_run1.py, servo_run2.py, servo_run3.py | 에이전트가 만든 코드(고치지 않은 원본) |
| agent_reports.md | 에이전트 최종 보고의 요약(원문 아님) |
| reference.py | 에이전트를 실행하기 전에 만든 기준 계산. 적분 규칙 3가지 × 출력 갱신 시점 2가지. delay=1은 계산한 출력을 다음 제어 시각에 내보내는 경우 |
| check_v61.py, check_output_v61.txt | 본문 코드와 실행 결과. 플랜트 재계산, 10 ms 유지, 일치하는 기준 계산 찾기 |
| run_v61.py, run_output_v61.txt, results_v61.json | 요구사항 10개 확인, 틀리게 고친 코드 10개로 확인 코드 시험, 문서에 없는 조건을 바꾼 계산 |

실행: Python 3.13, NumPy 2.5.3, SciPy 1.18.1로 확인했다. `python3 check_v61.py`, `python3 run_v61.py`

연습: check_v61.py의 계단 크기 0.5를 모두 1.0으로 바꾸고 기준 계산 6가지의 오버슈트를 비교한다. 바꿀 곳은 sim의 첫 인자, met와 metrics의 마지막 인자, simulate의 인자이다. 정답: u가 제한에 걸려 6가지 모두 0 %이고, 에이전트가 만든 코드의 정착 시간은 3회 모두 0.240 s이다.
