"""V6-6 전체 분석. ruff 자동 수정 폴더를 만들고, 채점하고, 규칙 하나씩만 고쳤을 때를 비교한다."""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path
from check_v66 import look, run

LOG = []
def say(s=""):
    print(s); LOG.append(s)

def judge(folder, ref):
    left, main, probe = look(folder)
    status = "same" if main.stdout == ref[1].stdout else "different"
    if main.returncode:
        status = "stop " + main.stderr.strip().splitlines()[-1]
    out = json.loads(main.stdout) if not main.returncode else None
    return {"ruff_left": left, "main": status, "main_values": out,
            "probe_changed": {k: [ref[2][k], probe[k]] for k in ref[2] if probe[k] != ref[2][k]}}

def show(name, r):
    say(f"{name}: 위반 {r['ruff_left']}건 / main.py {r['main']} / 다른 확인 입력 {[k.split()[0] for k in r['probe_changed']]}")

# 1. ruff 자동 수정만 돌린 폴더 두 개
for name, opts in (("ruff_fix", ["--fix"]), ("ruff_unsafe", ["--fix", "--unsafe-fixes"])):
    shutil.rmtree(name, ignore_errors=True)
    shutil.copytree("before", name)
    r = run(name, "ruff", "check", "--no-cache", *opts, "--output-format", "concise")
    say(f"{name}: ruff check {' '.join(opts)} -> {[s for s in r.stdout.splitlines() if s.startswith('Found')]}")

ref = look("before")
result = {"versions": {"python": sys.version.split()[0], "ruff": run(".", "ruff", "--version").stdout.split()[1],
                       "numpy": run(".", sys.executable, "-c", "import numpy; print(numpy.__version__)").stdout.strip()}}
rules = {}
for v in json.loads(run("before", "ruff", "check", "--no-cache", "--output-format", "json").stdout):
    rules[v["code"]] = rules.get(v["code"], 0) + 1
result["before"] = {"ruff_left": ref[0], "rules": dict(sorted(rules.items())), "main_values": json.loads(ref[1].stdout), "probe": ref[2]}
say(f"before: 위반 {ref[0]}건, 규칙 {len(rules)}개 {result['before']['rules']}"); say()

# 2. 판정
result["folders"] = {}
for name in ("after_run1", "after_run2", "after_run3", "ruff_fix", "ruff_unsafe"):
    r = judge(name, ref)
    r["noqa"] = sum(p.read_text(encoding="utf-8").count("noqa") for p in Path(name).glob("*.py"))
    r["ruff_toml_same"] = Path(name, "ruff.toml").read_bytes() == Path("before/ruff.toml").read_bytes()
    result["folders"][name] = r
    show(name, r)
    say(f"    noqa {r['noqa']}개, ruff.toml 그대로 {r['ruff_toml_same']}")
    for k, (a, b) in r["probe_changed"].items():
        say(f"    {k}: {a} -> {b}")
say()

# 3. 한 곳씩만 바꿔 비교 (문자열 바꾸기 목록: 파일, 원래, 새것)
S, E = "sensor_sim.py", "estimator.py"
GEN = [(S, "np.random.seed(7)", "rng = np.random.default_rng(7)"), (S, "np.random.randint(", "rng.integers("), (S, "np.random.randn(", "rng.standard_normal(")]
OLD = [(S, "np.random.seed(7)", "rng = np.random.RandomState(7)"), (S, "np.random.randint(", "rng.randint("), (S, "np.random.randn(", "rng.randn(")]
MASK = [(S, "valid == True", "valid"), (S, "valid == False", "~valid")]
BOOL = [(S, "x[valid == True]", "x[np.asarray(valid, dtype=bool)]"), (S, "np.sum(valid == False)", "np.sum(~np.asarray(valid, dtype=bool))")]
SIG = 'state={"P": None, "x": None}):'
SINGLE = {
    "F401 sensor_sim.py의 import math를 지움": [(S, "import math\n", "")],
    "F401 main.py에 import math를 넣은 뒤 지움": [("main.py", "import json, sys", "import json, math, sys"), (S, "import math\n", "")],
    "E712 valid와 ~valid로 바꿈": MASK,
    "E712 valid와 not valid로 바꿈": [MASK[0], (S, "valid == False", "not valid")],
    "E712 불리언으로 바꾼 뒤 비교식을 뺌": BOOL,
    "NPY002 default_rng(7)로 바꿈": GEN,
    "NPY002 RandomState(7)로 바꿈": OLD,
    "B006 호출마다 새 상태를 만듦": [(E, SIG, 'state=None):\n    state = state or {"P": None, "x": None}')],
    "B006 상태를 모듈 변수로 옮김": [(E, "def rls(", '_state = {"P": None, "x": None}\n\n\ndef rls('), (E, SIG, "state=None):\n    state = state or _state")],
    "B905 strict=True": [(E, "zip(p, v)", "zip(p, v, strict=True)"), (E, "zip(a, b)", "zip(a, b, strict=True)")],
    "B905 strict=False": [(E, "zip(p, v)", "zip(p, v, strict=False)"), (E, "zip(a, b)", "zip(a, b, strict=False)")],
    "F841 make_noise(10) 호출까지 지움": [(S, "    warmup = make_noise(10)\n", "")],
    "F841 변수만 지우고 호출은 둠": [(S, "warmup = make_noise(10)", "make_noise(10)")],
}
def variant(base, edits):
    with tempfile.TemporaryDirectory(dir=".") as t:
        shutil.copytree(base, t, dirs_exist_ok=True)
        for f, a, b in edits:
            p = Path(t, f); s = p.read_text(encoding="utf-8")
            assert s.count(a) == 1, (base, f, a, s.count(a))
            p.write_text(s.replace(a, b), encoding="utf-8")
        return judge(t, ref)
result["single_change"] = {}
for name, edits in SINGLE.items():
    r = variant("before", edits); result["single_change"][name] = r
    show(name, r)
say()

# 4. AI 에이전트의 결과에서 난수 생성기와 E712 수정만 되돌리면 나머지는 같은가
BACK = [(S, "x[valid]", "x[valid == True]"), (S, "np.sum(~valid)", "np.sum(valid == False)")]
def rng_back(v):
    return [(S, "np.random.default_rng(7)", "np.random.RandomState(7)"), (S, f"{v}.integers(", f"{v}.randint("), (S, f"{v}.standard_normal(", f"{v}.randn(")]
result["revert"] = {}
for name, base, edits in (("after_run1 난수만 되돌림", "after_run1", rng_back("_rng")), ("after_run3 난수만 되돌림", "after_run3", rng_back("rng")),
                          ("after_run1 난수와 E712를 되돌림", "after_run1", rng_back("_rng") + BACK), ("after_run2 E712를 되돌림", "after_run2", BACK),
                          ("after_run3 난수와 E712를 되돌림", "after_run3", rng_back("rng") + BACK)):
    r = variant(base, edits); result["revert"][name] = r
    show(name, r)

for r in [*result["folders"].values(), *result["single_change"].values(), *result["revert"].values()]:
    r["main"] = r["main"].split(":")[0]
Path("results_v66.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
Path("run_output_v66.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
