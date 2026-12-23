"""입력별 계수, 정상 상태 이득, 주파수 응답의 퍼짐. 결과를 results.json에 쓴다."""
import json
from i1_inputs import *

true = np.array([a[1], a[2], b[1], b[2]])
w8 = np.array([0.5, 1, 2, 5, 10, 15, 20, 30])
wf = np.geomspace(0.25, 60, 200)


def response(t, w):                                # 모델의 주파수 응답
    z = np.exp(-1j * np.asarray(w) * Ts)
    return (t[..., 2, None] * z + t[..., 3, None] * z**2) / (1 + t[..., 0, None] * z + t[..., 1, None] * z**2)


def response_error(T, w):                          # 참 응답에 대한 상대 오차의 RMS [%]
    G = response(true, w)
    return 100 * np.sqrt(np.mean(abs(response(T, w) - G)**2, axis=0)) / abs(G)


def analyse(u):
    T, y0 = estimate(u), clean_output(u)
    one = []                                       # 측정 한 벌에서 계산한 표준편차(e의 크기도 예측 오차에서 추정)
    for r in range(p["repeats"]):
        P, Y = regressors(u, y0 + noise(p["noise_first_seed"] + r))
        d = np.sqrt(np.diag(np.linalg.inv(P.T @ P)))
        if r == 0:
            theory = p["noise_e_std"] * d
        res = Y - P @ T[r]
        one.append(d * np.sqrt(res @ res / (len(Y) - 4)))
    one = np.array(one)
    std, num, den = T.std(0, ddof=1), T[:, 2:].sum(1), 1 + T[:, :2].sum(1)
    F = 2 * abs(np.fft.rfft(u) / N)**2
    F[0] /= 2
    return dict(max=abs(u).max(), rms=np.sqrt(np.mean(u**2)), mean=T.mean(0), std=std, theory=theory,
                bias_over_std=(T.mean(0) - true) / std, one_record_first=one[0], one_record_ratio_min=(one / std).min(0),
                one_record_ratio_max=(one / std).max(0), gain_mean=(num / den).mean(), gain_std=(num / den).std(ddof=1),
                num_std=num.std(ddof=1), den_std=den.std(ddof=1), num_den_corr=np.corrcoef(num, den)[0, 1],
                diff_b_std=(T[:, 2] - T[:, 3]).std(ddof=1), du_ms=np.mean(np.diff(u)[:-1]**2),
                low_power=F[:5].sum(), high_power=F[61:].sum(), fr_error=response_error(T, w8), fr_curve=response_error(T, wf))


def rms1(u):
    return u / np.sqrt(np.mean(u**2))


m = multisine_input()
U = {"step": step_input(), "prbs": prbs_input(), "multisine": m, "multisine_rms1": rms1(m), "random": random_input(),
     "multisine_10": multisine_input(10), "multisine_127": multisine_input(127), "multisine_127_rms1": rms1(multisine_input(127))}
R = {k: analyse(u) for k, u in U.items()}
R["common"] = dict(true=true, true_gain=true[2:].sum() / (1 + true[:2].sum()), w8=w8, w_curve=wf,
                   noise_v_std=np.mean([noise(p["noise_first_seed"] + r).std() for r in range(p["repeats"])]))
np.set_printoptions(precision=4, suppress=True)
print("참 계수", true, f"참 이득 {R['common']['true_gain']:.4f}, 잡음 v의 표준편차 {R['common']['noise_v_std']:.3f}")
for k in U:
    r = R[k]
    print(f"\n[{k}] 최댓값 {r['max']:.2f}, RMS {r['rms']:.3f}")
    print("  계수 표준편차          ", r["std"], " 이론값", r["theory"])
    print("  (평균 - 참값)/표준편차 ", r["bias_over_std"])
    print("  한 벌로 계산한 표준편차", r["one_record_first"], " 500회 비율", r["one_record_ratio_min"], "~", r["one_record_ratio_max"])
    print(f"  이득 표준편차 {r['gain_std']:.4f}, 분자 {r['num_std']:.4f}, 분모 {r['den_std']:.4f}, 상관 {r['num_den_corr']:.2f}")
    print(f"  b1-b2 표준편차 {r['diff_b_std']:.4f}, 입력 변화의 제곱 평균 {r['du_ms']:.4f}, "
          f"1 rad/s 이하 {r['low_power']:.3f}, 2.36 Hz 초과 {r['high_power']:.3f}")
    print("  주파수 응답 오차[%]    ", np.round(r["fr_error"], 1))
for x, y in (("step", "prbs"), ("step", "multisine")):
    i = int(np.argmax(R[x]["fr_curve"] > R[y]["fr_curve"]))
    R["common"][f"cross_{x}_{y}"] = wf[i]
    print(f"{x}의 응답 오차가 {y}보다 커지는 첫 주파수: {wf[i]:.2f} rad/s")
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
