import json, re, subprocess, sys, tempfile
from pathlib import Path

read = lambda name: Path(name).read_text(encoding="utf-8")
good, buggy = read("servo_ctrl.py"), read("servo_ctrl_buggy.py")
bugs = {b["id"]: b for b in json.loads(read("bugs.json"))}

def run(test, code):                       # 코드를 바꿔 넣고 pytest를 실행한다
    with tempfile.TemporaryDirectory() as d:
        Path(d, "servo_ctrl.py").write_text(code, encoding="utf-8")
        Path(d, "test_servo_ctrl.py").write_text(read(test), encoding="utf-8")
        out = subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=no", "-rfx"],
                             cwd=d, capture_output=True, text=True).stdout
    names = lambda word: set(re.findall(rf"^{word} \S*?::(\S+)", out, re.M))
    return names("FAILED"), names("XFAIL"), out.strip().splitlines()[-1].split(" in ")[0]

for i in (1, 2, 3):                        # 요구사항을 함께 준 경우: 버그를 하나씩 넣는다
    test = f"test_with_req_run{i}.py"
    missed = [k for k, b in bugs.items() if not run(test, good.replace(b["old"], b["new"]))[0]]
    print(f"요구사항+코드 {i}: {run(test, good)[2]}, 검출 {len(bugs) - len(missed)}/{len(bugs)}")

for i in (1, 2, 3):                        # 코드만 준 경우: 버그를 하나씩 고친다
    test = f"test_code_only_run{i}.py"
    _, marked, summary = run(test, buggy)
    print(f"코드만 {i}: {summary}")
    for k in ("B03", "B07", "B08", "B14"):
        failed = run(test, buggy.replace(bugs[k]["new"], bugs[k]["old"]))[0]
        print(f"  {k} 수정 뒤 실패: 버그가 기댓값 {len(failed - marked)}개, xfail {len(failed & marked)}개")
