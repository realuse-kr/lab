"""servo_ctrl.py가 requirements.md의 REQ-01~REQ-09를 지키는지 확인한다.

기댓값은 구현의 속성이 아니라 요구사항의 수치로 계산한다.
"""
import pytest

from servo_ctrl import LowPass, OverCurrent, PI, RateLimiter, ServoController

TS = 0.010
KP = 2.0
KI = 20.0
LIMIT = 1.8
A = 0.25  # Ts / (tau + Ts) = 0.010 / 0.040


def approx(x):
    return pytest.approx(x, abs=1e-9)


def trip(ctrl, current=10.1):
    """과전류를 5주기 넣고 각 주기의 출력을 돌려준다."""
    return [ctrl.update(0.05, 0.0, current) for _ in range(5)]


# REQ-01 -------------------------------------------------------------------

@pytest.mark.parametrize("sign", [1, -1])
def test_req01_step_is_limited_each_cycle(sign):
    r = RateLimiter()
    got = [r.update(sign * 0.12) for _ in range(4)]
    assert got == approx([sign * v for v in (0.05, 0.10, 0.12, 0.12)])


@pytest.mark.parametrize("sign", [1, -1])
def test_req01_direction_reversal_is_limited(sign):
    r = RateLimiter()
    for _ in range(4):
        r.update(sign * 0.2)
    got = [r.update(-sign * 1.0) for _ in range(6)]
    assert got == approx([sign * v for v in (0.15, 0.10, 0.05, 0.0, -0.05, -0.10)])


@pytest.mark.parametrize("command", [0.03, -0.03, 0.05, -0.05])
def test_req01_change_within_limit_passes_through(command):
    assert RateLimiter().update(command) == approx(command)


# REQ-02 -------------------------------------------------------------------

@pytest.mark.parametrize("first", [3.0, -3.0, 0.0])
def test_req02_first_sample_passes_through(first):
    assert LowPass().update(first) == approx(first)


def test_req02_filter_sequence():
    f = LowPass()
    got = [f.update(x) for x in (0.0, 1.0, 1.0, -1.0)]
    assert got == approx([0.0, 0.25, 0.4375, 0.078125])


# REQ-03, REQ-04 -----------------------------------------------------------

@pytest.mark.parametrize("error", [0.5, -0.5])
def test_req03_first_output_has_no_integral(error):
    assert PI().update(error) == approx(KP * error)


def test_req03_req04_integral_applies_from_next_cycle():
    pi = PI()
    got = [pi.update(e) for e in (0.1, 0.1, -0.2, 0.0)]
    # I[k] = 0, 0.02, 0.04, 0.0
    assert got == approx([0.2, 0.22, -0.36, 0.0])


# REQ-05 -------------------------------------------------------------------

@pytest.mark.parametrize("error, expected", [
    (0.89, 1.78), (0.9, LIMIT), (0.91, LIMIT), (100.0, LIMIT),
    (-0.89, -1.78), (-0.9, -LIMIT), (-0.91, -LIMIT), (-100.0, -LIMIT),
])
def test_req05_output_limited_in_same_cycle(error, expected):
    assert PI().update(error) == approx(expected)


# REQ-06 -------------------------------------------------------------------

@pytest.mark.parametrize("sign", [1, -1])
def test_req06_integral_held_when_error_pushes_further(sign):
    pi = PI()
    pi.update(sign * 0.5)  # I = 0.1
    for _ in range(10):
        assert pi.update(sign * 1.0) == approx(sign * LIMIT)
    assert pi.update(0.0) == approx(sign * 0.1)


@pytest.mark.parametrize("sign", [1, -1])
def test_req06_integral_updated_when_error_is_opposite(sign):
    pi = PI()
    # 제한을 넘긴 적분 상태에서 시작하도록 적분값을 직접 둔다.
    pi.integral = sign * 2.5
    assert pi.update(-sign * 0.1) == approx(sign * LIMIT)  # raw = 2.3, I -> 2.48
    assert pi.update(-sign * 0.4) == approx(sign * 1.68)   # 2.48 - 0.8


# REQ-07 -------------------------------------------------------------------

@pytest.mark.parametrize("current", [10.001, -10.001, 50.0])
def test_req07_fault_on_fifth_consecutive_cycle(current):
    oc = OverCurrent()
    assert [oc.update(current) for _ in range(5)] == [False] * 4 + [True]


@pytest.mark.parametrize("current", [10.0, -10.0])
def test_req07_exactly_10a_is_not_over(current):
    oc = OverCurrent()
    assert not any(oc.update(current) for _ in range(20))


@pytest.mark.parametrize("gap", [10.0, -10.0, 0.0])
def test_req07_interruption_restarts_count(gap):
    oc = OverCurrent()
    seq = [11.0] * 4 + [gap] + [11.0] * 5
    assert [oc.update(i) for i in seq] == [False] * 9 + [True]


def test_req07_alternating_sign_counts_as_consecutive():
    oc = OverCurrent()
    got = [oc.update(i) for i in (11.0, -11.0, 11.0, -11.0, 11.0)]
    assert got == [False] * 4 + [True]


# REQ-08 -------------------------------------------------------------------

def test_req08_output_zero_from_fault_cycle():
    out = trip(ServoController())
    assert out[:4] == approx([0.10, 0.11, 0.12, 0.13])
    assert out[4] == 0.0


def test_req08_output_stays_zero_after_current_recovers():
    c = ServoController()
    trip(c)
    assert [c.update(1.0, 0.0, 0.0) for _ in range(50)] == [0.0] * 50


# REQ-09 -------------------------------------------------------------------

def test_req09_reset_clears_fault_and_integral():
    c = ServoController()
    trip(c)
    c.reset()
    # 명령 0.05, 측정 0.0이 유지되므로 적분이 0이면 출력은 Kp * 0.05다.
    assert c.update(0.05, 0.0, 0.0) == approx(0.10)
    assert c.update(0.05, 0.0, 0.0) == approx(0.11)


def test_req09_reset_after_fault_clears_count():
    c = ServoController()
    trip(c)
    c.reset()
    out = trip(c)
    assert all(u != 0.0 for u in out[:4])
    assert out[4] == 0.0


def test_req09_reset_before_fault_clears_count_and_integral():
    c = ServoController()
    for _ in range(4):
        c.update(0.05, 0.0, 11.0)
    c.reset()
    assert trip(c) == approx([0.10, 0.11, 0.12, 0.13, 0.0])


# 전체 연결 ----------------------------------------------------------------

def test_controller_matches_reference_calculation():
    """속도 제한, 필터, PI가 요구사항의 식대로 이어지는지 확인한다."""
    c = ServoController()
    ref, meas, integral = 0.0, None, 0.0
    saturated = set()
    for k in range(400):
        command = 2.0 if (k // 100) % 2 == 0 else -2.0
        position = 0.3 if k % 7 < 3 else -0.2

        ref += max(-0.05, min(0.05, command - ref))
        meas = position if meas is None else meas + A * (position - meas)
        e = ref - meas
        raw = KP * e + integral
        expected = max(-LIMIT, min(LIMIT, raw))
        pushing = (raw > LIMIT and e > 0) or (raw < -LIMIT and e < 0)
        if not pushing:
            integral += KI * TS * e
        if raw != expected:
            saturated.add(expected)

        assert c.update(command, position, 0.0) == approx(expected), k
    assert saturated == {LIMIT, -LIMIT}  # 양쪽 제한을 모두 지났는지 확인
