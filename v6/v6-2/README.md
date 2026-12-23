# V6-2 요구사항의 빠진 단위와 수치 충돌, AI 에이전트가 찾을 수 있을까

결함을 미리 넣은 요구사항 문서 두 개를 AI 에이전트에게 3회씩 검토하게 하고, 실행 전에 만든 정답표로 채점한다.

| 파일 | 내용 |
|---|---|
| prompt.txt | 두 문서에 똑같이 준 지시문(폴더 경로만 <작업 폴더>로 바꿈) |
| doc1_requirements.md, doc2_requirements.md | 검토할 문서. 에이전트의 폴더에는 requirements.md라는 이름으로 넣음 |
| doc1_answer_key.json, doc2_answer_key.json | 정답표. near_miss는 계산하면 충돌이 아닌 조합 |
| doc1_review_run1~3.json, doc2_review_run1~3.json | 에이전트가 저장한 review.json |
| agent_reports.md | 에이전트 최종 보고의 요약(원문 아님) |
| undecided_items.md | 최종 보고에만 적힌 항목의 요약 |
| score_reviews_v62.py, score_output_v62.txt | 본문 코드와 실행 결과 |
| run_v62.py, run_output_v62.txt, results_v62.json | 문서의 숫자 확인, 종류가 다른 지적, 실행 사이의 비교 |

조건: 2026-12-23, Claude Code 환경(Linux 클라우드 작업 공간), Claude Opus 5.6. 실행마다 대화 맥락이 없는 새 세션. 채점은 Python 3.13으로 실행했고 표준 라이브러리만 쓴다.

연습: 통신 속도를 두 배인 230400 bps로 바꾸면 REQ-03·10·11·12의 판정이 어떻게 달라지는지 확인한다. score_reviews_v62.py에서 첫 조합의 한계값 115200만 바꾼다. 문서와 정답표는 그대로이므로 run_v62.py는 정답표와 판정이 다르다는 오류로 멈춘다. 정답: 비율은 0.83이고 충돌이 아니다.
