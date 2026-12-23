"""V6-7 판정: 테스트 4개, 확인 22가지, 전후 비교로 리팩터링 결과 3개와 변이 12개를 본다. 결과는 results_v67.json."""
import ast, contextlib, inspect, io, json, os, re, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
read = lambda n: open(n, encoding="utf-8").read()
before, test, probe = read("press_calc_before.py"), read("test_press_calc.py"), read("probe_v67.py")
mutants = json.loads(read("mutants.json"))

def run(code):
    """code를 press_calc.py로 두고 테스트와 확인 22가지를 실행한다."""
    with tempfile.TemporaryDirectory(dir=HERE) as d:
        for n, s in (("press_calc.py", code), ("test_press_calc.py", test), ("probe_v67.py", probe)):
            open(os.path.join(d, n), "w", encoding="utf-8").write(s)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        t = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rf", "-p", "no:cacheprovider", "test_press_calc.py"], cwd=d, env=env, capture_output=True, text=True)
        p = subprocess.run([sys.executable, "probe_v67.py"], cwd=d, env=env, capture_output=True, text=True)
        assert t.returncode in (0, 1) and p.returncode == 0, t.stdout + p.stderr
        m = re.search(r"(\d+) passed", t.stdout)
        return {"tests_passed": int(m.group(1)) if m else 0, "failed": re.findall(r"FAILED \S+::(\w+)", t.stdout), "probe": json.loads(p.stdout)}

def size(code):
    fs = [(f.end_lineno - f.lineno + 1, f.name) for f in ast.walk(ast.parse(code)) if isinstance(f, ast.FunctionDef)]
    return {"lines": len(code.splitlines()), "functions": len(fs), "longest": max(fs)[1], "longest_lines": max(fs)[0], "proc_lines": dict((n, l) for l, n in fs)["proc"]}

base = run(before)
print(f"리팩터링 전: 테스트 {base['tests_passed']}/4 통과, 확인 {len(base['probe'])}가지 기록, {size(before)}")
out = {"before": {"tests_passed": base["tests_passed"], "probe": base["probe"], "size": size(before)}, "runs": [], "mutants": []}
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    ns = {}; exec(read("compare_v67.py"), ns)
diff = lambda p: [q for q in base["probe"] if p[q] != base["probe"][q]]
for i in (1, 2, 3):
    c = read(f"press_calc_run{i}.py"); r = run(c)
    x = {"run": i, "tests_passed": r["tests_passed"], "probe_differs": diff(r["probe"]), "compare_calls": len(ns["calls"]), "compare_differs": ns["differ"](c), "size": size(c)}
    out["runs"].append(x)
    print(f"리팩터링 결과 {i}: 테스트 {x['tests_passed']}/4 통과, 확인 22가지 중 다름 {len(x['probe_differs'])}, 전후 비교 {x['compare_calls']}번 중 다름 {x['compare_differs']}, {x['size']}")
for m in mutants:
    assert before.count(m["old"]) == 1, m["id"]
    c = before.replace(m["old"], m["new"]); r = run(c); n = ns["differ"](c)
    out["mutants"].append({"id": m["id"], "kind": m["kind"], "where": m["where"], "what": m["what"], "tests": r["failed"], "probe": diff(r["probe"]), "compare_differs": n})
    print(f"{m['id']} [{m['kind']}] {m['where']}: {m['what']} | 테스트 {'검출 ' + ', '.join(r['failed']) if r['failed'] else '통과'} | 확인 {[q[:3] for q in diff(r['probe'])]} | 전후 비교 {'검출' if n else '같음'}")
M = out["mutants"]
out["summary"] = {k: {"total": len(g), "tests": sum(bool(m["tests"]) for m in g), "probe": sum(bool(m["probe"]) for m in g), "compare": sum(m["compare_differs"] > 0 for m in g)}
                  for k, g in (("전체", M), ("계산식", [m for m in M if m["kind"] == "계산식"]), ("특별한 처리", [m for m in M if m["kind"] != "계산식"]))}
print("검출 수", json.dumps(out["summary"], ensure_ascii=False))
kinds = [ns["observe"](ns["load"](before), *c) for c in ns["calls"]]
out["calls_with_exception"] = sum(k.startswith("('IndexError'") or k.startswith("('ZeroDivisionError'") for k in kinds)
print("전후 비교 호출 중 리팩터링 전 코드에서 예외가 난 호출", out["calls_with_exception"])
old = ns["load"](before); v = [0.5, 2.5, 9.0]
out["mode1_example"] = [old.proc([0, 50, 100], list(v), 0)[0], old.proc([0, 50, 100], list(v), 1)[0]]
print("압력 [0, 50, 100], 전압 [0.5, 2.5, 9.0]의 게인: mode 0, mode 1 =", out["mode1_example"])
sig = lambda c: [f"{n}{inspect.signature(getattr(ns['load'](c), n))}" for n in ("proc", "addrec", "stat", "report", "simdata")]
out["signatures_same"] = [sig(read(f"press_calc_run{i}.py")) == sig(before) for i in (1, 2, 3)]
print("함수 5개의 이름, 인자, 기본값이 리팩터링 전과 같음", out["signatures_same"])
s = 0.0
for _ in range(10): s = s + 0.1
out["sum_example"] = [repr(s), repr(sum([0.1] * 10))]
print("0.1을 10번 더한 값: for문, sum() =", out["sum_example"])
json.dump(out, open("results_v67.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
