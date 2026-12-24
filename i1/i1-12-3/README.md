# I1-12.3 짧은 데이터에서 정규화 모델이 더 나을까

가상 2차 플랜트의 훈련 데이터 64, 128, 256샘플로 다섯 모델을 구하고, 훈련에 쓰지 않은 입력 508샘플에서 검증 RMS를 비교한다. 잡음만 바꾼 데이터 500벌(seed 5000~5499)마다 계산한다.

- FIR 최소제곱: y[k] = θ1 u[k−1] + … + θ100 u[k−100]의 계수 100개를 최소제곱으로 구한다. 식이 계수보다 적거나 서로 같은 식이 있어 답이 하나로 정해지지 않으면 numpy.linalg.lstsq가 돌려주는 답(의사역행렬로 구한 답과 같음)을 쓴다.
- FIR 리지: 잔차 제곱합 + λ θᵀθ를 가장 작게 하는 계수. θ = (ΦᵀΦ + λI)⁻¹Φᵀy.
- FIR TC: 잔차 제곱합 + λ θᵀKθ, K = P⁻¹, P[k, l] = α^max(k, l). θᵀKθ = Σ(θk − θk+1)²/(α^k − α^(k+1)) + θ100²/α¹⁰⁰과 같다(run_i1123.py의 tc_penalty_check).
- λ는 10⁻³~10³의 31개 후보(로그 간격), TC의 α는 0.8, 0.85, 0.9, 0.95. GCV = n × 잔차 제곱합 ÷ (n − tr(H))², H = Φ(ΦᵀΦ + λK)⁻¹Φᵀ, n은 FIR 식의 수(데이터 길이)이다. GCV가 가장 작은 조합을 고른다.
- ARX 2차: y[k] = −a1 y[k−1] − a2 y[k−2] + b1 u[k−1] + b2 u[k−2] + e[k]를 k = 10부터의 식 n − 10개로 최소제곱 추정.
- ARX AIC: 차수 o = 1~10(과거 출력과 입력을 o개씩)을 k = 10부터의 같은 식으로 추정하고, (n − 10) × ln(1스텝 앞 예측 오차의 제곱 평균) + 4o가 가장 작은 차수를 고른다. 값이 같으면 낮은 차수.

| 파일 | 내용 |
|---|---|
| i1_arx_params.json, i1_arx.py | 플랜트와 잡음의 조건, 잡음 없는 출력, 출력 잡음 |
| i1_orders.py | 무작위 입력 random_input, n차 ARX 최소제곱 fit_order, 1스텝 앞 예측 오차 mean_square |
| i1_reg.py | FIR 행렬, 참 임펄스 응답, 리지·TC 벌점 행렬, GCV로 고르는 정규화 최소제곱 |
| compare_i1123.py | 본문 코드. 다섯 모델을 구하는 fit_all, 검증 입력에 대한 모델 출력 predict, seed 5000·64샘플 비교 |
| run_i1123.py | 전체 계산. 두 잡음 × 세 길이 × 500벌 |
| output.txt | 두 코드의 실행 출력 |
| results.json | 본문과 그림에 쓴 값 |

계산 조건
- 플랜트: 고유 진동수 5 rad/s, 감쇠비 0.4, 샘플링 주기 0.05초, ZOH 이산화.
- 훈련 입력: random_input(1, n), 4샘플(0.2초)마다 −1과 1 중에서 무작위로 정한 값. 시작 전에는 입력이 첫 값 u[0]으로 유지되어 잡음 없는 출력이 멈춰 있었다. FIR 행렬에서 k − i < 0인 자리에도 u[0]을 넣는다.
- 출력 잡음(주 조건, "arx"): 표준편차 0.14, v[k] = −a1 v[k−1] − a2 v[k−2] + e[k]. a1, a2는 플랜트의 분모 계수(−1.76238, 0.81873)이고 e는 백색잡음이다. 참 계수를 2차 ARX 식에 넣으면 e만 남는다.
- 출력 잡음(추가 조건, "white"): 표준편차 0.14인 백색 측정 잡음 v = e. i1_arx.noise(seed, n, a)로 만든다.
- 검증: 입력 random_input(2, 508). 검증 RMS는 잡음 없는 검증 출력과 모델 출력의 차이의 RMS이다. ARX의 모델 출력은 시작 전 입력 u[0]에 대한 정상상태에서 출발해 자기 출력을 다시 넣어 계산한 시뮬레이션이다. 측정 잡음을 넣은 검증 출력(잡음 seed = 훈련 seed + 1000, 같은 종류의 잡음)과의 RMS도 val_rms_measured에 둔다.
- ARX AIC 모델의 시뮬레이션이 발산하면(값이 무한대이거나 크기가 1000 이상) 검증 RMS를 inf로 두고 inf_count로 센다. 이번 계산에서는 0벌이었다.

results.json의 이름: 모델 키 ls, ridge, tc, arx2, arx_aic는 차례로 FIR 최소제곱, FIR 리지, FIR TC, ARX 2차, ARX AIC이다. arx, white 아래에 데이터 길이별 결과가 있다. val_rms_noisefree와 val_rms_measured는 500벌의 중앙값(median), 유한한 값의 평균(mean_finite), 사분위수(q25, q75), 최솟값, 최댓값이다. impulse_err_mean은 임펄스 응답 1~100샘플의 RMS 오차의 500벌 평균(ARX는 k = 0에서만 1인 입력에 대한 출력으로 계산), best_count는 다섯 모델 가운데 검증 RMS가 가장 작았던 벌 수, better_than_arx2와 better_than_arx_aic는 그 모델보다 검증 RMS가 작았던 벌 수이다. ridge_lambda와 tc_lambda는 GCV가 고른 λ의 중앙값·최솟값·최댓값, 가장 작은 후보 0.001을 고른 벌 수(at_smallest)와 그 벌의 검증 RMS 중앙값(val_median_at_smallest)이다. where_tc_better는 FIR TC가 ARX 2차보다 작았던 벌과 나머지 벌의 검증 RMS 중앙값, arx2_theta_mean은 ARX 2차 계수(a1, a2, b1, b2)의 500벌 평균이다. seed5000_n64는 주 조건 seed 5000, 64샘플의 검증 출력과 모델 출력이다.

실행: 이 폴더에서 아래 명령을 실행하면 output.txt와 results.json이 만들어진다. output.txt에는 명령마다 `$ python3 …` 구분 줄이 들어간다. Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1에서 실행을 확인했다. 전체 계산은 이 환경에서 약 5분 걸렸다.

```
(echo '$ python3 compare_i1123.py'; python3 compare_i1123.py; echo '$ python3 run_i1123.py'; python3 run_i1123.py) > output.txt
```

본문의 MATLAB 명령은 실행하지 않았다.

연습: seed 5000, 64샘플에서 출력 잡음을 백색 측정 잡음으로 바꾸면 다섯 모델의 검증 RMS는 어떻게 되는가? compare_i1123.py에서 `from i1_arx import clean_output, noise`를 `from i1_arx import a, clean_output, noise`로, `noise(5000, 64)`를 `noise(5000, 64, tuple(a))`로 함께 바꾼다.

정답: AIC가 고른 차수 9, 검증 RMS는 FIR 최소제곱 1.1257, FIR 리지 0.0967, FIR TC 0.0407, ARX 2차 0.6266, ARX AIC 0.0668이다. 주 조건에서 0.0977이던 ARX 2차가 FIR 최소제곱 다음으로 커지고 FIR TC가 가장 작아진다. 500벌의 중앙값(results.json의 white, 64)도 FIR TC 0.0624, ARX 2차 0.568로 순서가 같다.
