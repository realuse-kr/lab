import json
D = json.load(open("records.json", encoding="utf-8"))
rows = []
for t in D["tests"]:
    # 지시문이나 받은 문서에 없었지만 보고에 적힌 내용과, 그 내용을 적은 보고의 수
    reported = [{"name": x["name"], "reports": sum(x["runs"])} for x in t["reported"]]
    rows.append({"job": t["job"], "given": t["given"], "runs": t["runs"], "correct": t["correct"], "total": t["total"],
                 "unit": t["unit"], "reported": reported, "not_reported": t["not_reported"], "unknown": t["unknown"]})
    print(f"[{t['job']}] {t['given']}: {t['unit']} {t['total']}개 중 {', '.join(map(str, t['correct']))}개")
    for name in t["not_reported"]:
        print("  세 보고에 모두 없던 내용:", name)
S = {"jobs": len({r["job"] for r in rows}), "tests": len(rows), "runs": sum(r["runs"] for r in rows),
     "tests_all_correct": sum(min(r["correct"]) == r["total"] for r in rows)}
print(f"일 {S['jobs']}가지, 시험 {S['tests']}가지, 실행 {S['runs']}회")
print(f"맡긴 결과가 3회 모두 맞은 시험 {S['tests_all_correct']}가지")
json.dump({"summary": S, "rows": rows, "values": D["values"]}, open("results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
