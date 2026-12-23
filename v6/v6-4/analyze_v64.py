"""본문 수치의 나머지 계산. check_tests.py의 run 결과를 모아 results_v64.json에 적는다."""
import contextlib, io, json, random, types
with contextlib.redirect_stdout(io.StringIO()):
    import check_tests as c
D = {"with_req": {}, "code_only": {}}
for i in (1, 2, 3):
    t = f"test_with_req_run{i}.py"
    det = {k: sorted(c.run(t, c.good.replace(b["old"], b["new"]))[0]) for k, b in c.bugs.items()}
    # 버그가 어긴 요구사항 번호가 이름에 든 테스트가 실패했는지
    own = {k: any(c.bugs[k]["req"].replace("REQ-", "req") in n for n in v) for k, v in det.items()}
    D["with_req"][i] = {"good": c.run(t, c.good)[2], "buggy4": c.run(t, c.buggy)[2], "detected": sum(map(bool, det.values())),
                        "failed_tests_per_bug": {k: len(v) for k, v in det.items()}, "own_req_test_failed": own}
    print("요구사항+코드", i, D["with_req"][i])
for i in (1, 2, 3):
    t = f"test_code_only_run{i}.py"
    _, marked, s = c.run(t, c.buggy); f, xf, g = c.run(t, c.good)
    D["code_only"][i] = {"buggy4": s, "good": g, "good_failed_not_xfail": len(f - marked), "good_failed_xfail": len(f & marked), "xfail": sorted(marked)}
    print("코드만", i, D["code_only"][i])
# B07: 기본 이득에서 적분이 0부터 시작하면 제한에 걸린 채 오차가 반대 방향이 되는 상태에 이르는가
def load(code):
    m = types.ModuleType("m"); exec(code, m.__dict__); return m
b07 = c.bugs["B07"]
for name, base in (("good", c.good), ("buggy4", c.buggy)):
    one = base.replace(b07["old"], b07["new"]); two = one.replace(b07["new"], b07["old"])
    a, b = load(two).PI(), load(one).PI(); rng = random.Random(0); diff = 0; top = 0.0
    for k in range(1_000_000):
        if k % 1000 == 0: a.reset(); b.reset()
        e = rng.uniform(-1, 1) * rng.choice((0.05, 0.5, 1.0, 5.0)) + rng.choice((0, 0.1, -0.1))
        diff += a.update(e) != b.update(e); top = max(top, abs(a.integral))
    D[f"b07_random_{name}"] = {"cycles": 1_000_000, "different_outputs": diff, "max_abs_integral": round(top, 4)}
    print("B07 유무 비교", name, D[f"b07_random_{name}"])
# 첫 주기, 오차 0.1의 출력
D["first_output_e0.1"] = {"good": round(load(c.good).PI().update(0.1), 4), "buggy4": round(load(c.buggy).PI().update(0.1), 4)}
print("첫 출력", D["first_output_e0.1"])
json.dump(D, open("results_v64.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
