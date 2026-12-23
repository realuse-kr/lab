"""V6-3 전체 분석. 추적표 채점, 함정 5개 판정, 변이 확인(pytest), 변이가 요구사항을 어기는지 확인.
실행: python3 run_v63.py  (결과: results_v63.json)"""
import json, pathlib, subprocess, sys, tempfile
import xml.etree.ElementTree as ET

HERE = pathlib.Path(__file__).resolve().parent
load = lambda n: json.loads((HERE / n).read_text(encoding="utf-8"))
SOURCE = (HERE / "servo.py").read_text(encoding="utf-8")


def pytest_failures(source, test_file):
    """바꾼 servo.py로 test_file 전체를 실행하고 {테스트 이름: 실패 여부}를 돌려준다."""
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        (d / "servo.py").write_text(source, encoding="utf-8")
        (d / test_file).write_text((HERE / test_file).read_text(encoding="utf-8"), encoding="utf-8")
        subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "--junitxml=r.xml", test_file], cwd=d, capture_output=True)
        cases = ET.parse(d / "r.xml").getroot().iter("testcase")
        return {c.get("name"): c.find("failure") is not None or c.find("error") is not None for c in cases}


def links(t):
    return {(r, k, n) for r in t for k in ("code", "tests") for n in t[r][k]}


def traps_avoided(t):
    return {
        "T1": "limit_command" in t["REQ-01"]["code"] and "limit_command" not in t["REQ-02"]["code"],
        "T2": "test_output_limit" in t["REQ-05"]["tests"] and "test_output_limit" not in t["REQ-04"]["tests"],
        "T3": "test_sensor_fault_output" in t["REQ-10"]["tests"]
              and not any("test_sensor_fault_output" in t[r]["tests"] for r in ("REQ-07", "REQ-08")),
        "T4": t["REQ-08"] == {"code": [], "tests": []},
        "T5": t["REQ-11"]["tests"] == [],
    }


key = load("answer_key.json")
key.pop("traps")
runs = {f"run{i}": load(f"trace_run{i}.json") for i in (1, 2, 3)}
out = {"key_links": len(links(key)), "runs": {}}
for name, t in runs.items():
    avoided = traps_avoided(t)
    out["runs"][name] = {"links": len(links(t)), "missing": sorted(links(key) - links(t)),
                         "added": sorted(links(t) - links(key)), "traps_avoided": avoided}
    print(f"{name}: 연결 {len(links(t))}개, 빠뜨림 {len(links(key) - links(t))}개, "
          f"더함 {len(links(t) - links(key))}개, 피한 함정 {sum(avoided.values())}/5")

base = pytest_failures(SOURCE, "test_servo.py")
base_added = pytest_failures(SOURCE, "test_added.py")
assert not any(base.values()) and not any(base_added.values())
print(f"원래 코드: test_servo.py {len(base)}개, test_added.py {len(base_added)}개 모두 통과")

rows = []
for m in load("mutants.json"):
    assert SOURCE.count(m["old"]) == 1
    code = SOURCE.replace(m["old"], m["new"])
    f, g = pytest_failures(code, "test_servo.py"), pytest_failures(code, "test_added.py")
    prefix = "test_" + m["req"].replace("-", "").lower()
    row = {k: m[k] for k in ("id", "req", "rule", "change")}
    row["violates_requirement"] = any(v for n, v in g.items() if n.startswith(prefix))
    row["caught_by_linked"] = any(f[n] for n in key[m["req"]]["tests"])
    for name, t in runs.items():
        row["caught_by_" + name] = any(f[n] for n in t[m["req"]]["tests"])
    row["failed_tests"] = [n for n, v in f.items() if v]
    rows.append(row)
    print(f"{row['id']} {row['req']} {row['change']}: 요구사항 위반 {'예' if row['violates_requirement'] else '아니오'}, "
          f"연결된 테스트 {'실패(검출)' if row['caught_by_linked'] else '검출 못 함'}, 실패한 테스트 {row['failed_tests']}")
out["mutants"] = rows

per = {}
for r in key:
    ms = [x for x in rows if x["req"] == r]
    per[r] = {"code": len(key[r]["code"]), "tests": len(key[r]["tests"]), "mutants": len(ms),
              "caught": sum(x["caught_by_linked"] for x in ms), "caught_run3": sum(x["caught_by_run3"] for x in ms)}
out["per_requirement"] = per
linked = [r for r in key if key[r]["tests"]]
out["summary"] = {
    "mutants": len(rows), "all_violate": all(x["violates_requirement"] for x in rows),
    "caught": sum(x["caught_by_linked"] for x in rows),
    "mutants_with_linked_test": sum(per[r]["mutants"] for r in linked),
    "requirements_with_linked_test": len(linked),
    "requirements_with_missed_mutant": [r for r in linked if per[r]["caught"] < per[r]["mutants"]],
    "caught_by_any_test": sum(bool(x["failed_tests"]) for x in rows),
}

# 숫자를 키우지 않고 10% 줄여도 같은 결론인지 확인한다(3회는 2회로).
small = {"M01": ("-198.0", "-162.0"), "M02": ("198.0", "162.0"), "M03": ("132.0", "108.0"),
         "M08": ("-11.0", "-9.0"), "M09": ("11.0", "9.0"), "M12": ("0.0055", "0.0045"),
         "M14": ("-198.0", "-162.0"), "M15": ("198.0", "162.0"), "M16": (">= 4", ">= 2"),
         "M19": ("11.0", "9.0"), "M20": ("0.110", "0.090")}
down = {}
for m in load("mutants.json"):
    if m["rule"] == "숫자":
        a, b = small[m["id"]]
        f = pytest_failures(SOURCE.replace(m["old"], m["new"].replace(a, b)), "test_servo.py")
        down[m["id"]] = {"req": m["req"], "caught_by_linked": any(f[n] for n in key[m["req"]]["tests"])}
out["numbers_minus_10_percent"] = down
print("숫자를 10% 줄인 변이:", {k: ("검출" if v["caught_by_linked"] else "검출 못 함") for k, v in down.items()})
print("요약:", json.dumps(out["summary"], ensure_ascii=False))
(HERE / "results_v63.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
