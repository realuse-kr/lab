# V6-6 ruff 위반을 모두 고쳐도 계산 결과는 그대로일까

압력 센서 계산 코드(before/, Python 파일 3개)의 ruff 위반 35건을 AI 에이전트에게 모두 고치게 했다. 새 세션에서 같은 지시를 3회 실행했다. 지시문에는 결과를 유지하라는 말이 없다. 남은 위반 수, main.py 출력, 확인 입력 10가지의 결과를 고치기 전과 비교했다.

| 파일 | 내용 |
|---|---|
| prompt.txt | AI 에이전트에게 준 지시문(경로만 <작업 폴더>로 바꿈) |
| before/ | 고치기 전 코드와 ruff.toml |
| after_run1/ ~ after_run3/ | AI 에이전트가 고친 코드 |
| report_run1.md ~ report_run3.md | AI 에이전트의 보고 원문(경로만 <작업 폴더>로 바꿈) |
| probe_v66.py | 함수를 직접 호출하는 확인 입력 10가지(P1~P10) |
| check_v66.py, check_v66_output.txt | 본문 코드와 실행 결과 |
| ruff_before.txt | 고치기 전 코드의 위반 35건 목록 |
| ruff_fix/, ruff_unsafe/ | ruff 자동 수정만 돌린 코드. run_v66.py가 before/에서 다시 만든다 |
| run_v66.py, run_output_v66.txt, results_v66.json | 전체 분석과 결과 |

확인 입력
- P1, P2는 0과 1로 된 정수 배열이다. main.py는 불리언 배열만 넣는다.
- probe_v66.py의 첫 줄에는 main.py가 부르지 않는 입력이라고 적혀 있지만, P4(1.0을 0으로 나눔)는 main.py에도 있는 호출이다. P3(길이가 다른 배열), P6(rls를 두 번 호출), P8(이름 없는 요약문), P10(난수 순서)도 값만 다르고 호출하는 방식은 main.py와 비슷하다.
- P7은 P6에서 남은 추정값을 이어받는다. 그래서 딕셔너리를 호출마다 새로 만들면 P6과 P7이 함께 달라진다.

run_v66.py가 하는 일
1. before/를 복사해 `ruff check --fix`와 `ruff check --fix --unsafe-fixes`를 각각 돌린다.
2. AI 에이전트의 결과 3개와 자동 수정 2개를 판정한다.
3. 고치기 전 코드에서 규칙 하나만 고쳤을 때 결과가 바뀌는지 비교한다(6개 규칙, 수정 13가지).
4. AI 에이전트의 결과에서 난수 생성기와 E712 수정만 되돌려, 나머지 수정이 결과를 바꾸지 않았는지 확인한다.

시험 조건
- 2026-12-23, Claude Code 환경(Linux 클라우드 작업 공간), Claude Opus 5.6, Python 3.13.18, NumPy 2.5.3, ruff 0.16.9.
- 시험 코드와 확인 입력은 실행 전에 만들었다. 자동 수정 비교, 규칙별 비교, 되돌리기 비교는 결과를 받은 뒤 만들었다.
- 시험 코드와 확인 입력을 만든 모델과 고친 모델이 같다.
- 실행 도중 사용량 한도로 모두 멈췄다. 약 1시간 뒤 "작업이 중간에 멈췄다. 처음 지시대로 이어서 끝내라."라는 한 문장으로 재개했다.

실행: 같은 폴더에서 `python3 check_v66.py`, `python3 run_v66.py`를 실행한다. ruff와 NumPy가 필요하다. ruff나 NumPy의 판이 다르면 위반 수와 수치가 달라질 수 있다.

연습: after_run2/sensor_sim.py의 `x[valid]`를 `x[np.asarray(valid, dtype=bool)]`로, `~valid`를 `~np.asarray(valid, dtype=bool)`로 바꾸고 check_v66.py를 실행한다. after_run2의 결과는 어떻게 되는가? 정답: 위반 0건, main.py 출력 같음, 확인 입력 10개 중 다름 0개.
