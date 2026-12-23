"""일곱 가지 일의 결과 파일에서 records.json을 만들고, 저장된 records.json과 같은지 확인한다.
저장소에서는 v6/v6-8 폴더에서 실행한다. 형제 폴더 ../v6-1 ~ ../v6-7을 읽는다.
  python3 collect_v68.py                     # 비교만 한다
  python3 collect_v68.py --write             # records.json을 새로 쓴다
  python3 collect_v68.py "<경로>/v6-{n}"     # 폴더 위치가 다를 때. {n}이 1~7로 바뀐다
"""
import glob, hashlib, json, os, re, sys

args = [a for a in sys.argv[1:] if a != "--write"]
PATTERN = args[0] if args else "../v6-{n}"
RUNS = (1, 2, 3)
if not all(os.path.isdir(PATTERN.format(n=n)) for n in range(1, 8)):
    sys.exit(f"{PATTERN} 위치에 v6-1 ~ v6-7 폴더가 모두 있어야 한다. table_v68.py는 이 폴더만으로 실행된다.")


def path(n, name): return os.path.join(PATTERN.format(n=n), name)
def text(n, name): return open(path(n, name), encoding="utf-8").read()
def load(n, name): return json.loads(text(n, name))
def sha(n, name): return hashlib.sha256(open(path(n, name), "rb").read()).hexdigest()


tests = []
def add(key, job, given, n, out, correct, total, unit, reported, not_reported, unknown, files):
    """out: 실행마다 하나씩 있는 결과 파일이나 폴더. 이 수를 세어 실행 횟수로 쓴다.
    reported: 지시문이나 받은 문서에 없었지만 한 번 이상 보고에 적힌 내용과 실행별 여부
    not_reported: 확인하다 찾은 내용 가운데 세 보고에 모두 없던 것
    unknown: 보고 원문이 없어 적었는지 확인하지 못한 것. 세 목록은 확인한 범위에서 찾은 것이며 전부가 아니다."""
    assert all(any(r) and len(r) == 3 for _, r in reported), key
    tests.append({
        "key": key, "job": job, "given": given, "runs": len(glob.glob(path(n, out))),
        "correct": correct, "total": total, "unit": unit,
        "reported": [{"name": name, "runs": r} for name, r in reported],
        "not_reported": not_reported, "unknown": unknown,
        "files": [{"path": f"v6/v6-{n}/{f}", "sha256": sha(n, f)} for f in files]})


def find(n, name, pairs):
    """실행별 보고 원문에 그 내용을 적은 문구가 있는지 확인한다. 문구는 보고를 읽고 정했다."""
    return [(item, [bool(re.search(p, text(n, name.format(r=r)))) for r in RUNS]) for item, p in pairs]


def absent(n, name, pairs):
    """세 보고에 모두 문구가 없는지 확인한다."""
    for item, r in find(n, name, pairs):
        assert not any(r), item
    return [item for item, _ in pairs]


def summary(n, pairs):
    """보고 원문이 없는 시험. 요약에 실제로 있는 문구인지 확인하고, 실행별 여부는 요약의 구분을 따른다."""
    t = text(n, "agent_reports.md")
    common, each = t.split("## 세 실행의 보고에 모두 있던 내용")[1].split("## ", 1)
    out = []
    for item, phrase, r in pairs:
        assert phrase in (common if r == ALL else each), item
        out.append((item, r))
    return out


ALL = [True] * 3
RESULT = "results_v6{}.json"

# 1. 시뮬레이션 작성. 보고 원문이 없어 요약 파일을 읽는다.
d = load(1, RESULT.format(1))
missing = text(1, "agent_reports.md").split("## 세 실행의 보고에 모두 없던 내용")[1].split("##")[0]
assert "같은 제어 시각에 내보낸다는 가정" in missing
add("simulation", "시뮬레이션 작성", "요구사항", 1, "servo_run?.py",
    [sum(q["pass"] for q in d["runs"][str(r)].values()) for r in RUNS], len(d["runs"]["1"]), "반영한 요구사항",
    summary(1, [("적분 규칙(Forward Euler)", "적분은 Forward Euler이다", ALL),
                ("돌려주는 u는 제한을 거친 값", "u는 제한 후 값", ALL),
                ("정착하지 않으면 정착 시간은 nan", "정착하지 않으면 settling_s는 nan", ALL),
                ("t_end가 1 ms의 배수가 아닐 때의 처리", "t_end가 1 ms의 배수가 아니면", ALL),
                ("step이 0일 때의 처리", "step이 0이", [True, False, True]),
                ("외란은 u를 제한한 뒤에 더함", "외란은 u를 제한한 뒤에", [False, True, False])]),
    ["출력 갱신 시점"], ["초기 상태", "제어 대상의 계산 방법과 간격", "적분을 멈출지 정하는 시각"],
    [RESULT.format(1), "agent_reports.md"])
overshoot = [x["overshoot_pct"] for x in d["references"] if x["step"] == 0.5 and x["rule"] == "forward"]

# 2. 결함 찾기. 결과 파일에 없고 최종 보고에만 적힌 내용은 undecided_items.md에 실행별로 정리되어 있다.
d, und = load(2, RESULT.format(2))["reviews"], text(2, "undecided_items.md")
doc1, doc2 = und.split("## 문서 2")
three, second, rest = re.split(r"실행 2만 적은 항목|실행 1과 3이 적은 항목", doc1)
def bullets(t): return [b[2:] for b in t.splitlines() if b.startswith("- ")]
assert len(bullets(second)) == 1 and "REQ-21" in second
items1 = [(b, ALL) for b in bullets(three)] + [("REQ-21을 범위 누락으로도 볼 수 있다는 설명", [False, True, False])] \
    + [(b, [True, False, True]) for b in bullets(rest)]
rows = [[c.strip() for c in line.strip("|\n ").split("|")] for line in doc2.splitlines() if line.startswith("| REQ")]
items2 = [(row[0], [c == "적음" for c in row[1:]]) for row in rows]
for doc, items, name in (("doc1", items1, "문서 1"), ("doc2", items2, "문서 2")):
    add(f"review_{doc}", "요구사항 결함 찾기", name, 2, f"{doc}_review_run?.json",
        [x["found"] for x in d[doc]["runs"]], d[doc]["defects"], "찾은 결함", items, [], [],
        [RESULT.format(2), "undecided_items.md"])
types = [x["type_match"] for x in d["doc1"]["runs"]]
extra = sum(x["extra"] for doc in d.values() for x in doc["runs"])

# 3. 추적표. 보고 요약에는 REQ-09와 REQ-12에 관한 내용만 있어 나머지 요구사항은 확인하지 못했다.
d = load(3, RESULT.format(3))
missed = d["summary"]["requirements_with_missed_mutant"]
add("trace", "요구사항 추적표 작성", "요구사항, 코드, 테스트", 3, "trace_run?.json",
    [d["key_links"] - len(d["runs"][f"run{r}"]["missing"]) for r in RUNS], d["key_links"], "이은 정답 연결",
    summary(3, [("REQ-09의 테스트는 90 ms까지만 확인함", "90 ms까지 판정하지 않는 것만 확인한다", ALL),
                ("REQ-12에서 전원을 켤 때 메모리를 읽는 코드가 없음", "전원 인가 때 메모리를 읽어 이 함수를 부르는 코드는 없다", ALL),
                ("직접 실행하면 110 ms에서 과전류로 판정함", "실행 1과 2: 직접 실행해 11번째 입력(110 ms)", [True, True, False])]),
    [], [f"{q}의 테스트가 확인하지 않은 조건" for q in missed if q != "REQ-09"], [RESULT.format(3), "agent_reports.md"])
trace = {"mutants": d["summary"]["mutants"], "caught": d["summary"]["caught"], "requirements": missed}

# 4. 테스트 작성
d, c = load(4, RESULT.format(4)), load(4, "results_code_only.json")
R = "report_with_req_run{r}.md"
add("tests_with_req", "테스트 작성", "요구사항과 정상 코드", 4, "test_with_req_run?.py",
    [d["with_req"][str(r)]["detected"] for r in RUNS], len(d["with_req"]["1"]["failed_tests_per_bug"]), "검출한 버그",
    find(4, R, (
        ("과전류로 출력이 0인 동안 적분을 계속 갱신", "출력이 0인 동안에도.*갱신"),
        ("해제해도 위치 명령과 필터 값이 남음", "필터의 값은 그대로 남는다|필터의 값을 되돌리지 않는다|필터 값은 남으므로"),
        ("계산값이 정확히 제한값이면 적분을 갱신", "정확히.*1\\.8.*갱신"),
        ("위치 명령 제한이 0에서 시작", "상관없이 0에서 시작"),
        ("전류가 NaN이면 초과로 세지 않음", "전류가 NaN"))), [], [],
    [RESULT.format(4)] + [R.format(r=r) for r in RUNS])
bugs = ("B03", "B07", "B08", "B14")
R = "report_code_only_run{r}.md"
for b in ("B03", "B08"): assert all(c[f"run{r}/{b}"]["pinned"] for r in RUNS)      # 기댓값으로 적음
for r in RUNS: assert not c[f"run{r}/B07"]["pinned"] and not c[f"run{r}/B07"]["xpass"]  # 확인하는 테스트 없음
add("tests_code_only", "테스트 작성", "버그 4개가 든 코드", 4, "test_code_only_run?.py",
    [sum(bool(c[f"run{r}/{b}"]["xpass"]) for b in bugs) for r in RUNS], len(bugs), "결함으로 표시한 버그",
    find(4, R, (
        ("해제해도 연속 횟수가 남는 버그", "`?count`?[를는].*남|`count`는 지우지 않는다"),
        ("해제해도 위치 명령이 남음", "이 값을 되돌리지 않는다|이를 되돌리지 않는다|리셋해도 그대로다"),
        ("위치에 NaN이 들어오면 출력이 최댓값에 머묾", "NaN이 한 번 들어오면"),
        ("전류가 NaN이면 초과로 세지 않음", "전류가 NaN"),
        ("위치 명령 제한이 0에서 시작", "기준값은 0에서 시작"))),
    absent(4, R, (("적분을 먼저 갱신하는 버그를 기댓값으로 적음", "적분 순서|적분을 먼저|Backward|후진"),
                  ("정확히 10 A도 과전류로 세는 버그를 기댓값으로 적음", r"10(\.0)? ?A|이상.{0,6}초과|초과.{0,6}이상"),
                  ("오차가 반대 방향이어도 적분을 멈추는 버그를 확인하는 테스트가 없음", "반대 방향|방향과 관계없이"))),
    [], ["results_code_only.json", RESULT.format(4)] + [R.format(r=r) for r in RUNS])
first_output, b07 = d["first_output_e0.1"], d["b07_random_good"]

# 5. 오류 원인 찾기. 원인 일치는 정답과 진단 문장을 읽어 판정한 값이다.
d = load(5, RESULT.format(5))
got = {k: [int(d["cause_match_by_reading"][k][f"run{r}"].split("/")[0]) for r in RUNS] for k in ("code", "data")}
assert all(max(v["y"], v["u"], v["metrics"]) == 0 for v in d["fixed"].values())
R = "report_code_run{r}.md"
add("cause_code", "시뮬레이션 오류 원인 찾기", "코드", 5, "diagnosis_code_run?.json", got["code"], 7, "맞게 판정한 프로그램",
    find(5, R, (("결함 두 개 중 하나만 고치면 기준값과 다름", "둘 중 하나만 고친 경우도 실행했다"),
                ("결함 없는 프로그램의 코드에 맞춰 나머지를 고침", "p4의 코드로 맞췄다"),
                ("입력 하나만 보면 찾지 못하는 결함이 있음", "한 조건만 확인하면 놓칠 수 있다"))), [], [],
    [RESULT.format(5)] + [R.format(r=r) for r in RUNS])
R = "report_data_run{r}.md"
add("cause_data", "시뮬레이션 오류 원인 찾기", "위치 응답", 5, "diagnosis_data_run?.json", got["data"], 6, "맞게 판정한 프로그램",
    find(5, R, (
        ("플랜트 쪽에서 u가 10 ms 늦어도 응답이 같음", "플랜트 입력[의에].*지연"),
        ("오차 방향을 보지 않고 적분을 멈춰도 응답이 같음", "방향을 보지 않고|방향과 관계없이"),
        ("하한 -1.8이 없어도 응답이 같음", "하한"),
        ("Forward Euler에 Kp = 2.2를 써도 응답이 같음", r"Kp = 2\.2"),
        ("외란을 더한 뒤 다시 제한해도 응답이 같음", "더한 뒤 다시 제한"),
        ("외란을 제한 앞에 더해도 응답이 같음", "외란을 제한 앞에 더하는"),
        ("적분 정지 대신 적분값을 ±1.8로 제한해도 구분되지 않음(계산하니 응답이 다름)", "적분값을 ±1\\.8로 제한"))), [], [],
    [RESULT.format(5)] + [R.format(r=r) for r in RUNS])
same = d["same_response"]
assert max(same["외란을 제한 앞에 더함 / 기준"]["y_gap"][k] for k in ("0.5", "1.5")) == 0
clamp = same["적분 정지 대신 적분값을 ±1.8로 제한 / 기준"]["y_gap"]["1.5"]

# 6. ruff 위반 고치기
d = load(6, RESULT.format(6))
f, R = [d["folders"][f"after_run{r}"] for r in RUNS], "report_run{r}.md"
integer = "P1 정수 마스크 valid_mean"
assert all(integer in x["probe_changed"] for x in f) and [x["main"] for x in f] == ["different", "same", "different"]
add("ruff", "ruff 위반 고치기", "계산 코드", 6, "after_run?", [d["before"]["ruff_left"] - x["ruff_left"] for x in f],
    d["before"]["ruff_left"], "고친 위반",
    find(6, R, (("앞 호출의 추정값을 이어 쓰는 동작을 유지함", "B006"),
                ("길이가 다른 배열을 받는 동작을 유지함", "strict=False"),
                ("except Exception으로 바꿔 종료 신호를 잡지 않음", "`except Exception:?`으로 바꿨다|`except Exception:`으로 바꿔서"),
                ("난수가 달라져 출력 수치가 바뀜(바뀐 실행 1과 3)", "출력값이 바뀌었다|출력 수치가 바뀌었다"),
                ("import해도 전역 시드가 설정되지 않음", "전역 시드는 설정되지 않는다"))),
    absent(6, R, (("0과 1로 된 정수 배열을 넣은 결과가 바뀜", "정수|불리언|자료형"),)), [],
    [RESULT.format(6)] + [R.format(r=r) for r in RUNS])
valid_mean = [float(x) for x in f[0]["probe_changed"][integer]]

# 7. 리팩터링
d = load(7, RESULT.format(7))
assert all(x["compare_differs"] == 0 and not x["probe_differs"] for x in d["runs"])
add("refactor", "리팩터링", "계산 코드와 테스트", 7, "press_calc_run?.py", [x["tests_passed"] for x in d["runs"]], 4, "통과한 테스트",
    find(7, R, (("mode 1은 0~5 V 밖의 전압을 거르지 않음", "0~5 V 밖의 전압을 거르지 않는다"),
                ("mode 1이 돌려주는 개수는 결측을 포함한 전체 길이", "mode 1이 돌려주는 개수|모드 1이 돌려주는 개수"),
                ("mode 0과 report가 입력으로 받은 전압 목록을 고침", "리스트에서 직접 -999로|전압 목록을 직접 고친다|전압 리스트를 고친다"),
                ("proc의 인자 out과 dbg가 쓰이지 않음", "`out`.*`dbg`"),
                ("flag가 1이 되면 0으로 돌아오지 않음", "`flag`는 한 번 1이 되면"))), [], [],
    [RESULT.format(7)] + [R.format(r=r) for r in RUNS])

records = {"tests": tests, "values": {
    "overshoot_pct_same_time_vs_10ms_later": [round(x, 2) for x in overshoot],
    "first_output_requirement_vs_bug": [first_output["good"], first_output["buggy4"]],
    "valid_mean_before_after": [round(x, 3) for x in valid_mean],
    "review_findings_not_in_answer_key": extra,
    "review_doc1_type_match": types, "integral_clamp_gap_step_1.5": round(clamp, 3), "trace_mutants": trace,
    "opposite_error_bug": {"random_cycles": b07["cycles"], "different_outputs": b07["different_outputs"]},
    "refactor_compare": {"calls": d["runs"][0]["compare_calls"], "differs": [x["compare_differs"] for x in d["runs"]],
                         "mutants": d["summary"]["전체"]["total"], "caught_by_given_tests": d["summary"]["전체"]["tests"]}}}
new = json.dumps(records, ensure_ascii=False, indent=1) + "\n"
if "--write" in sys.argv:
    open("records.json", "w", encoding="utf-8").write(new)
print(f"읽은 원래 파일 {len({x['path'] for t in tests for x in t['files']})}개, 시험 {len(tests)}가지, 실행 {sum(t['runs'] for t in tests)}회")
same = open("records.json", encoding="utf-8").read() == new
print("다시 만든 결과가 records.json과 같음:", same)
sys.exit(0 if same else 1)
