# ruff 위반 수정 보고

`ruff check`가 보고한 위반 35건을 모두 고쳤다. 지금은 "All checks passed!"가 나온다. `ruff.toml`은 그대로이고 `noqa`는 쓰지 않았다. `main.py`의 출력은 수정 전후가 바이트 단위로 같다. 별도 테스트 코드는 폴더에 없어서 확인은 이 비교로만 했다.

## 결과가 바뀔 수 있어 자동 수정안과 다르게 고친 곳

- `estimator.py`의 `rls` (B006): 두 번째 호출은 첫 호출의 상태를 이어받아 계산한다. 호출마다 상태를 새로 만들면 `rls_second`가 달라지므로, 공유 상태를 모듈 변수 `_default_state`로 옮겨 동작을 유지했다.
- `zip` 두 곳 (B905): `strict=False`로 두었다. `main.py`가 `same_length_pairs`에 길이 5와 400인 배열을 넘기므로 `strict=True`면 오류가 난다.
- `sensor_sim.py`의 `warmup` (F841): 변수만 없애고 `make_noise(10)` 호출은 남겼다. 호출까지 지우면 뒤의 난수가 모두 밀린다.
- `sensor_sim.py`의 난수 (NPY002): `np.random.RandomState(7)` 객체로 바꿔 같은 난수열을 유지했다.

나머지는 import 정리, 별표 import를 이름 지정으로 변경, 비교식·타입 표기·f-string·긴 줄 정리, `to_kpa`를 `def`로 변경한 것이다. 맨 `except:`는 `except Exception:`으로 바꿔서 이제 Ctrl+C 같은 종료 신호는 잡지 않는다.

## 확인이 필요한 점

- `RandomState`는 ruff를 통과하지만 NumPy의 구형 방식이다. 규칙이 권하는 `np.random.default_rng(7)`로 바꾸면 출력 수치가 전부 달라진다. 기존 수치를 지킬 필요가 없다면 바꾸면 된다.
- `sensor_sim`을 import해도 이제 NumPy 전역 시드는 설정되지 않는다. 그 시드에 기대는 폴더 밖 코드가 있다면 영향을 받는다.
- `same_length_pairs`는 이름과 달리 길이가 다른 입력을 받고 있다. 의도한 것인지 확인하지 못해 그대로 두었다.
