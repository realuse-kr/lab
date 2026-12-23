"""requirements.md의 REQ-01~REQ-09를 확인하는 테스트.

기대값은 servo_ctrl.py의 상수를 가져오지 않고 요구사항의 숫자로 계산한다.
"""
import pytest

from servo_ctrl import PI, LowPass, OverCurrent, RateLimiter, ServoController

TS = 0.010
TAU = 0.030
KP = 2.0
KI = 20.0
U_MAX = 1.8


def approx(x):
    return pytest.approx(x, abs=1e-12)


# REQ-01 위치 명령 변화율 제한

@pytest.mark.parametrize("sign", [1, -1])
def test_req01_large_step_is_limited_each_cycle(sign):
    r = RateLimiter()
    assert [r.update(sign * 0.12) for _ in range(4)] == approx(
        [sign * 0.05, sign * 0.10, sign * 0.12, sign * 0.12])


def test_req01_reversal_is_limited():
    r = RateLimiter()
    for _ in range(4):
        r.update(0.2)
    assert [r.update(-0.2) for _ in range(3)] == approx([0.15, 0.10, 0.05])


@pytest.mark.parametrize("cmd", [0.05, 0.03, 0.0, -0.03, -0.05])
def test_req01_step_within_limit_passes(cmd):
    assert RateLimiter().update(cmd) == approx(cmd)


# REQ-02 저역 통과 필터

@pytest.mark.parametrize("x0", [3.0, 0.0, -2.0])
def test_req02_first_sample_passes_through(x0):
    assert LowPass().update(x0) == x0


def test_req02_follows_difference_equation():
    xs = [1.0, 2.0, 2.0, -1.0, 0.5]
    a = TS / (TAU + TS)
    y = xs[0]
    expected = [y]
    for x in xs[1:]:
        y = y + a * (x - y)
        expected.append(y)
    f = LowPass()
    assert [f.update(x) for x in xs] == approx(expected)


def test_req02_first_sample_zero_is_not_treated_as_uninitialized():
    f = LowPass()
    f.update(0.0)
    assert f.update(1.0) == approx(0.25)


# REQ-03, REQ-04 PI 제어와 적분 갱신 순서

@pytest.mark.parametrize("e", [0.5, -0.5])
def test_req03_first_output_is_proportional_only(e):
    assert PI().update(e) == approx(KP * e)


def test_req04_integral_is_updated_after_output():
    pi = PI()
    errors = [0.1, 0.2, -0.3, 0.0, 0.0]
    integral = 0.0
    for e in errors:
        assert pi.update(e) == approx(KP * e + integral)
        integral += KI * TS * e


# REQ-05 출력 제한

@pytest.mark.parametrize("e, u", [
    (0.89, 1.78), (0.9, U_MAX), (0.91, U_MAX), (100.0, U_MAX),
    (-0.89, -1.78), (-0.9, -U_MAX), (-0.91, -U_MAX), (-100.0, -U_MAX),
])
def test_req05_output_is_limited_in_same_cycle(e, u):
    assert PI().update(e) == approx(u)


# REQ-06 적분 누적 방지

@pytest.mark.parametrize("sign", [1, -1])
def test_req06_integral_held_when_error_pushes_into_limit(sign):
    pi = PI()
    pi.update(sign * 0.5)                          # I = 0.1
    for _ in range(50):
        assert pi.update(sign * 1.0) == approx(sign * U_MAX)
    assert pi.update(0.0) == approx(sign * 0.1)


@pytest.mark.parametrize("sign", [1, -1])
def test_req06_integral_updated_when_error_opposes_limit(sign):
    pi = PI()
    # 비포화 상태로 적분을 1.8 너머까지 쌓는다: e = 0.05, 주기마다 0.01
    integral = 0.0
    while KP * 0.05 + integral < U_MAX - 0.005:
        pi.update(sign * 0.05)
        integral += KI * TS * 0.05
    # e = 0.4로 한 번 더 밀면 포화이므로 적분은 그대로다
    assert pi.update(sign * 0.4) == approx(sign * U_MAX)
    assert pi.update(0.0) == approx(sign * integral)
    # 적분만으로 제한을 넘는 상태는 정상 입력으로 도달하기 어려워 직접 설정한다
    pi.integral = sign * 2.5
    assert pi.update(-sign * 0.1) == approx(sign * U_MAX)   # 2.3 -> 포화
    pi_after = 2.5 - KI * TS * 0.1                         # 2.48
    # 비포화 출력으로 적분값을 읽는다
    assert pi.update(-sign * 1.0) == approx(sign * (pi_after - KP))


# REQ-07 과전류 판정

@pytest.mark.parametrize("current", [10.001, -10.001, 50.0, -50.0])
def test_req07_fault_on_fifth_consecutive_cycle(current):
    oc = OverCurrent()
    assert [oc.update(current) for _ in range(5)] == [False] * 4 + [True]


@pytest.mark.parametrize("current", [10.0, -10.0])
def test_req07_exactly_10a_is_not_over(current):
    oc = OverCurrent()
    assert not any(oc.update(current) for _ in range(20))


@pytest.mark.parametrize("gap", [0.0, 10.0, -10.0])
def test_req07_interruption_restarts_count(gap):
    oc = OverCurrent()
    seq = [11.0] * 4 + [gap] + [11.0] * 5
    assert [oc.update(i) for i in seq] == [False] * 9 + [True]


def test_req07_alternating_sign_counts_as_consecutive():
    oc = OverCurrent()
    seq = [11.0, -11.0, 11.0, -11.0, 11.0]
    assert [oc.update(i) for i in seq] == [False] * 4 + [True]


# REQ-08 과전류 때 출력 차단

def test_req08_output_zero_from_fault_cycle_and_latched():
    s = ServoController()
    # position = -10이면 오차가 커서 정상 출력은 항상 1.8이다
    before = [s.update(0.0, -10.0, 11.0) for _ in range(4)]
    assert before == approx([U_MAX] * 4)
    assert s.update(0.0, -10.0, 11.0) == 0.0
    assert [s.update(0.0, -10.0, 0.0) for _ in range(20)] == [0.0] * 20


# REQ-09 해제 명령

def test_req09_reset_clears_fault_and_requires_five_new_cycles():
    s = ServoController()
    for _ in range(8):
        s.update(0.0, -10.0, 11.0)
    s.reset()
    out = [s.update(0.0, -10.0, 11.0) for _ in range(5)]
    assert out == approx([U_MAX] * 4 + [0.0])


def test_req09_reset_clears_partial_count():
    s = ServoController()
    for _ in range(4):
        s.update(0.0, -10.0, 11.0)
    s.reset()
    out = [s.update(0.0, -10.0, 11.0) for _ in range(4)]
    assert out == approx([U_MAX] * 4)


def test_req09_reset_clears_integral():
    s = ServoController()
    for _ in range(10):
        s.update(0.0, -0.1, 0.0)
    assert s.update(0.0, -0.1, 0.0) == approx(KP * 0.1 + 10 * KI * TS * 0.1)
    s.reset()
    assert s.update(0.0, -0.1, 0.0) == approx(KP * 0.1)


# 전체 연결: REQ-01~REQ-05를 함께 계산한 값과 비교

def test_controller_combines_limiter_filter_and_pi():
    s = ServoController()
    a = TS / (TAU + TS)
    ref, meas, integral = 0.0, None, 0.0
    for command, position in [(0.3, 0.02), (0.3, 0.04), (0.3, 0.08),
                              (-0.3, 0.10), (-0.3, 0.05), (0.0, 0.0)]:
        ref += max(-0.05, min(0.05, command - ref))
        meas = position if meas is None else meas + a * (position - meas)
        e = ref - meas
        u = KP * e + integral
        assert abs(u) < U_MAX
        assert s.update(command, position, 0.0) == approx(u)
        integral += KI * TS * e
