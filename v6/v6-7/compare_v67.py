import copy, json, random, types
def load(code):                                  # 코드 문자열을 모듈로 만든다
    m = types.ModuleType("press_calc")
    exec(code, m.__dict__)
    return m
def read(name): return open(name, encoding="utf-8").read()
def observe(m, name, args):                      # 한 번 호출하고 비교할 항목을 모두 적는다
    args = copy.deepcopy(args)
    try:
        out = getattr(m, name)(*args)
    except Exception as e:
        out = type(e).__name__
    return repr((out, args, m.DATA, m.flag, m.lastgain))    # 반환값이나 예외, 입력, 모듈 변수
rng, calls = random.Random(67), []
for _ in range(1000):                            # 빈 입력, 결측, 범위 밖 값, 짧은 전압 목록도 넣는다
    k = rng.randint(0, 12)
    a = [5.0 * rng.randint(0, 20) for _ in range(k)]
    b = [rng.choice([0.04 * p + 0.5 + rng.gauss(0, 0.02)] * 7 + [-999, 6.2, -0.3]) for p in a]
    b = b[:-1] if rng.random() < 0.1 else b
    calls += [("proc", (a, b, 0)), ("proc", (a, b, 1, rng.randint(0, 3), rng.choice([1.0, 0.98]))),
              ("proc", ([0.04, 0.5], b, 2)), ("proc", (a, b, 3, rng.randint(0, 6))), ("proc", (a, b, 9)),
              ("stat", (b,)), ("report", (a, b)), ("addrec", ("x", k)), ("simdata", (k, k, 0.1))]
before = read("press_calc_before.py")
def differ(code):                                # 리팩터링 전 코드와 결과가 다른 호출 수
    old, new = load(before), load(code)
    return sum(observe(old, *c) != observe(new, *c) for c in calls)
for i in (1, 2, 3):
    print(f"리팩터링 결과 {i}: {len(calls)}번 호출 중 결과가 다른 호출 {differ(read(f'press_calc_run{i}.py'))}번")
found = [differ(before.replace(m["old"], m["new"])) > 0 for m in json.loads(read("mutants.json"))]
print(f"변이 {len(found)}개 중 결과가 달라진 변이 {sum(found)}개")
