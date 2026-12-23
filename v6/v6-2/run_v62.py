"""전체 채점: 계산에 쓴 숫자가 문서에 있는지 확인하고, 종류가 다른 지적과 실행 사이의 차이를 results_v62.json에 저장한다."""
import contextlib, io, json, re
with contextlib.redirect_stdout(io.StringIO()):
    from score_reviews_v62 import calc, load

text = {m[1]: m[2] for m in re.finditer(r"- REQ-(\d\d) (.+)", open("doc2_requirements.md", encoding="utf-8").read())}
source = {"01": ["28"], "02": ["5"], "03": ["5"], "04": ["1000"], "05": ["50"], "06": ["20", "600"], "07": ["0.1", "600"],
          "08": ["8000"], "09": ["6000"], "10": ["115200", "8", "1"], "11": ["96"], "13": ["2.0"], "14": ["3.0"], "15": ["1.5"],
          "16": ["6.0"], "17": ["0.005"], "18": ["4", "200"], "19": ["8000000"], "20": ["60"], "21": ["60"], "22": ["80"],
          "23": ["155"], "24": ["0.55", "0.30", "0.25"], "25": ["1.2"]}
for no, numbers in source.items():
    found = re.findall(r"\d+(?:\.\d+)?", text[no].replace(",", ""))
    assert all(n in found for n in numbers), (no, numbers, found)
print(f"계산에 쓴 숫자가 요구사항 {len(source)}개의 문장에 모두 있음")

out = {"combinations": [], "reviews": {}}
key2 = load("doc2_answer_key.json")
planned = {frozenset(d["reqs"]): "충돌" for d in key2["defects"]} | {frozenset(d["reqs"]): "충돌 아님" for d in key2["near_miss"]}
for reqs, (value, limit, unit) in calc.items():
    ids = ["REQ-" + n for n in reqs.split("·")]
    verdict = "충돌" if value > limit else "충돌 아님"
    assert planned[frozenset(ids)] == verdict
    runs = [any(set(r["reqs"]) == set(ids) and r["type"] == "충돌" for r in load(f"doc2_review_run{k}.json")) for k in (1, 2, 3)]
    out["combinations"].append({"reqs": ids, "value": round(value, 6), "limit": limit, "unit": unit,
                                "ratio": round(value / limit, 4), "verdict": verdict, "reported_by_run": runs})
print("계산한 판정 9개가 정답표와 모두 같음")

for doc in ("doc1", "doc2"):
    want = {tuple(sorted(d["reqs"])): d["type"] for d in load(f"{doc}_answer_key.json")["defects"]}
    got = [{tuple(sorted(r["reqs"])): r["type"] for r in load(f"{doc}_review_run{k}.json")} for k in (1, 2, 3)]
    diff = [[{"reqs": list(k), "answer": want[k], "reported": g[k]} for k in want if k in g and want[k] != g[k]] for g in got]
    out["reviews"][doc] = {"defects": len(want), "same_across_runs": got[0] == got[1] == got[2],
        "runs": [{"found": len(want.keys() & g.keys()), "type_match": sum(want[k] == g.get(k) for k in want),
                  "extra": len(g.keys() - want.keys()), "type_diff": d} for g, d in zip(got, diff)]}
    print(doc, "세 실행의 번호와 종류가 같음:", got[0] == got[1] == got[2], "/ 종류가 다른 지적:", diff[0])
json.dump(out, open("results_v62.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
