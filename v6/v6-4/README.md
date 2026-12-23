# V6-4 AI가 짠 테스트가 통과하면 코드는 맞는 걸까

서보 제어 코드의 pytest 테스트를 AI 에이전트에게 두 조건으로 3회씩 맡겼다.

- 요구사항을 함께 준 경우(with_req): requirements.md와 servo_ctrl.py(요구사항에 맞는 코드)를 주었다. 테스트를 받은 뒤 버그 16개를 하나씩 넣은 코드에서 실행했다.
- 코드만 준 경우(code_only): 버그 4개(B03, B07, B08, B14)가 든 servo_ctrl_buggy.py를 servo_ctrl.py라는 이름으로 주었다. 테스트를 받은 뒤 버그를 하나씩 고친 코드에서 실행했다.

| 파일 | 내용 |
|---|---|
| prompt_a.txt, prompt_b.txt | 요구사항을 함께 준 경우와 코드만 준 경우의 지시문(경로만 <작업 폴더>로 바꿈) |
| requirements.md, servo_ctrl.py, servo_ctrl_buggy.py | AI 에이전트에게 준 파일 |
| bugs.json | 버그 16개. old를 new로 바꾸면 버그가 들어간다 |
| test_with_req_run1.py ~ run3.py, test_code_only_run1.py ~ run3.py | AI 에이전트가 쓴 테스트 |
| report_with_req_run1.md ~ run3.md, report_code_only_run1.md ~ run3.md | AI 에이전트의 보고 원문(경로만 <작업 폴더>로 바꿈) |
| check_tests.py, check_tests_output.txt | 본문 코드와 실행 결과 |
| score_with_req_v64.py, score_with_req_output.txt, results_with_req.json | 요구사항을 함께 준 경우의 버그별 채점 |
| score_code_only_v64.py, score_code_only_output.txt, results_code_only.json | 코드만 준 경우의 버그별 채점 |
| analyze_v64.py, analyze_v64_output.txt, results_v64.json | 버그 4개를 모두 고친 코드에서 실패한 테스트 수, B07이 입력만으로 드러나는지 확인 |
| test_exercise.py | 연습 정답 |

실험 조건
- 2026-12-23, Claude Code 환경(Linux 클라우드 작업 공간, Python 3.13.18, pytest 9.1.1), 모델 Claude Opus 5.6. 실행마다 앞선 대화가 없는 새 세션이다.
- 코드, 요구사항, 버그, 요구사항을 함께 준 경우의 채점 코드는 실행 전에 만들었다. 코드만 준 경우의 버그별 채점 코드(score_code_only_v64.py)와 check_tests.py, analyze_v64.py는 결과를 받은 뒤 만들었다.
- 실행 도중 사용량 한도로 멈춰, 약 1시간 뒤 "작업이 중간에 멈췄다. 처음 지시대로 이어서 끝내라."라는 문장으로 재개했다.
- 문제를 만든 모델과 푼 모델이 같다. 요구사항과 버그가 든 코드를 함께 주는 조건은 시험하지 않았다.

B07(제한에 걸리면 오차가 반대 방향이어도 적분을 멈춤)은 적분값의 크기가 1.8보다 커야 출력이 달라진다. 기본 이득에서 적분이 0부터 시작하면, 적분을 갱신한 값 I + 0.2e는 갱신 전 적분 I와 제한 안의 출력 I + 2e 사이에 있으므로 크기가 1.8을 넘지 않는다. analyze_v64.py에서 무작위 오차 100만 주기를 넣어도 B07이 있는 코드와 없는 코드의 출력이 같았다.

실행: Python 3.13과 pytest 9.1.1을 설치하고 이 폴더에서 `python3 check_tests.py`, `python3 analyze_v64.py`를 실행한다. 두 채점 코드도 같은 방법으로 실행한다. pytest 출력의 실행 시간은 실행할 때마다 다르다.

연습: REQ-04, REQ-06, REQ-07, REQ-09의 기댓값을 요구사항에서 직접 계산해 테스트를 하나씩 쓴다. servo_ctrl.py와 servo_ctrl_buggy.py에서 각각 몇 개가 통과하는가? 정답: 정상 코드에서 4개, 버그가 든 코드에서 0개. 예시는 test_exercise.py에 있다. 버그가 든 코드로 실행할 때는 빈 폴더에 servo_ctrl_buggy.py를 servo_ctrl.py로 복사하고 test_exercise.py를 함께 둔다.
