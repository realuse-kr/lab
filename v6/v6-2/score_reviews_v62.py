import json
from math import radians

def load(name):
    return json.load(open(name, encoding="utf-8"))

calc = {                                      # 문서 2: 번호 = (계산값, 한계값, 단위)
    "03·10·11·12": (96 * 10 / 0.005, 115200, "bps"),       # 1바이트 = 시작 1 + 데이터 8 + 정지 1비트
    "04·05·17": (360 / (1000 * 50), 0.005, "°"),
    "01·02·06": (20 * radians(600), 28 * 5, "W"),          # 토크 × 각속도 [rad/s]
    "13·14·15·16": (2.0 + 3.0 + 1.5, 6.0, "ms"),
    "03·18·19·20": (4 * 200 / 0.005 * 60, 8e6, "바이트"),
    "05·06·09": (600 / 360 * 60 * 50, 6000, "rpm"),        # 여기부터 충돌이 아닌 조합
    "07·08": (600 / 0.1, 8000, "°/s²"),
    "21·22·23": (60 + 80, 155, "°C"),
    "24·25": (0.55 + 0.30 + 0.25, 1.2, "kg")}
for reqs, (value, limit, unit) in calc.items():
    print(f"REQ-{reqs}: {value:,.7g} / {limit:,.7g} {unit} = {value / limit:.2f}",
          "충돌" if value > limit else "충돌 아님")

for doc in ("doc1", "doc2"):
    key = load(f"{doc}_answer_key.json")
    want = {frozenset(d["reqs"]): d["type"] for d in key["defects"]}
    near = [set(n["reqs"]) for n in key.get("near_miss", [])]
    for run in (1, 2, 3):
        got = {frozenset(r["reqs"]): r["type"] for r in load(f"{doc}_review_run{run}.json")}
        hit = want.keys() & got.keys()         # 요구사항 번호가 정답표와 모두 같은 지적
        print(f"{doc} 실행 {run}: 번호 일치 {len(hit)}/{len(want)}, 종류 일치 {sum(want[k] == got[k] for k in hit)}/{len(want)},",
              f"정답표에 없는 지적 {len(got) - len(hit)}, 충돌이 아닌 조합을 적은 수 {sum(set(k) in near for k in got) if near else '해당 없음'}")
