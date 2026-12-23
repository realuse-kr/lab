import json, sys, types
def load(name):
    return json.load(open(name, encoding="utf-8"))

key, mutants = load("answer_key.json"), load("mutants.json")   # 정답 추적표, 변이 목록
key.pop("traps")
def links(t):                                                  # 추적표를 (요구사항, 종류, 이름) 집합으로
    return {(r, k, n) for r in t for k in ("code", "tests") for n in t[r][k]}

for i in (1, 2, 3):
    run = links(load(f"trace_run{i}.json"))
    extra = [f"{r} {n}" for r, k, n in sorted(run - links(key))]
    print(f"실행 {i}: 정답 {len(links(key))}개 중 빠뜨림 {len(links(key) - run)}개, 더함 {extra}")

source = open("servo.py", encoding="utf-8").read()
def fails(test, code):                                         # 코드를 바꾼 뒤 테스트가 실패하면 True
    sys.modules["servo"] = servo = types.ModuleType("servo")
    exec(code, servo.__dict__)
    env = {}
    exec(open("test_servo.py", encoding="utf-8").read(), env)
    try:
        env[test]()
    except AssertionError:
        return True
    return False

for r in key:
    ms = [m for m in mutants if m["req"] == r]
    hit = [any(fails(t, source.replace(m["old"], m["new"])) for t in key[r]["tests"]) for m in ms]
    print(f"{r}: 연결된 테스트 {len(key[r]['tests'])}개, 변이 {len(ms)}개 중 검출 {sum(hit)}개")
