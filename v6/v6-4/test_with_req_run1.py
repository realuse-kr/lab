"""requirements.md의 REQ-01~09에 대한 servo_ctrl.py 테스트.

기대값은 구현 상수를 가져오지 않고 요구사항의 수치로 직접 계산한다.
"""
import pytest

from servo_ctrl import PI, LowPass, OverCurrent, RateLimiter, ServoController

approx = pytest.approx


def constant_error_controller(error):
    """명령 0, 위치 -error를 계속 주면 오차가 error로 일정하다."""
    ctrl = ServoController()
    return lambda current=0.0: ctrl.update(0.0, -error, current), ctrl


# REQ-01 ---------------------------------------------------------------

@pytest.mark.parametrize("sign", [1, -1])
def test_req01_large_step_moves_005_per_cycle(sign):
    r = RateLimiter()
    assert [r.update(sign * 1.0) for _ in range(4)] == approx(
        [sign * v for v in (0.05, 0.10, 0.15, 0.20)])


@pytest.mark.parametrize("sign", [1, -1])
def test_req01_return_and_reversal_are_limited(sign):
    r = RateLimiter()
    for _ in range(3):
        r.update(sign * 1.0)
    assert [r.update(sign * -1.0) for _ in range(4)] == approx(
        [sign * v for v in (0.10, 0.05, 0.0, -0.05)], abs=1e-12)


@pytest.mark.parametrize("command", [0.03, -0.03, 0.05, -0.05, 0.0])
def test_req01_step_within_limit_passes_through(command):
    assert RateLimiter().update(command) == approx(command)


def test_req01_reaches_target_without_overshoot():
    r = RateLimiter()
    assert [r.update(0.12) for _ in range(4)] == approx([0.05, 0.10, 0.12, 0.12])


# REQ-02 ---------------------------------------------------------------

@pytest.mark.parametrize("first", [0.0, 0.7, -3.0])
def test_req02_first_sample_is_output_unchanged(first):
    assert LowPass().update(first) == first


def test_req02_step_response():
    # a = 0.010 / (0.030 + 0.010) = 0.25
    f = LowPass()
    assert [f.update(x) for x in (0.0, 1.0, 1.0, 1.0)] == approx(
        [0.0, 0.25, 0.4375, 0.578125])


def test_req02_varying_input():
    f = LowPass()
    assert [f.update(x) for x in (2.0, -2.0, 0.0)] == approx([2.0, 1.0, 0.75])


# REQ-03, REQ-04 -------------------------------------------------------

@pytest.mark.parametrize("error", [0.3, -0.3, 0.0])
def test_req03_first_output_is_proportional_only(error):
    assert PI().update(error) == approx(2.0 * error)


def test_req04_integral_is_used_from_next_cycle():
    # Ki*Ts = 0.2: I = 0, 0.02, 0.06, 0.0
    pi = PI()
    assert [pi.update(e) for e in (0.1, 0.2, -0.3, 0.0)] == approx(
        [0.2, 0.42, -0.54, 0.0], abs=1e-12)


# REQ-05 ---------------------------------------------------------------

@pytest.mark.parametrize("error, expected", [
    (5.0, 1.8), (-5.0, -1.8), (0.91, 1.8), (-0.91, -1.8),
    (0.89, 1.78), (-0.89, -1.78),
])
def test_req05_output_limited_in_same_cycle(error, expected):
    assert PI().update(error) == approx(expected)


@pytest.mark.parametrize("sign", [1, -1])
def test_req05_controller_returns_current_cycle_output(sign):
    c = ServoController()
    assert c.update(0.0, 0.0, 0.0) == 0.0
    # 기준은 0.05로 제한되고 측정값은 0이므로 u = 2.0 * 0.05
    assert c.update(sign * 1.0, 0.0, 0.0) == approx(sign * 0.1)


# REQ-06 ---------------------------------------------------------------

@pytest.mark.parametrize("sign", [1, -1])
def test_req06_no_windup_when_error_pushes_further(sign):
    pi = PI()
    pi.update(sign * 0.5)                      # I = 0.1
    for _ in range(50):
        assert pi.update(sign * 2.0) == approx(sign * 1.8)
    assert pi.update(0.0) == approx(sign * 0.1)


@pytest.mark.parametrize("sign", [1, -1])
def test_req06_integral_updates_when_error_is_opposite(sign):
    # 기본 이득에서 I[0]=0으로 시작하면 |I| <= 1.8이라 이 상태에
    # 입력만으로 도달할 수 없다. 그래서 적분값을 직접 놓는다.
    pi = PI()
    pi.integral = sign * 4.0
    assert pi.update(sign * -0.5) == approx(sign * 1.8)   # raw = 3.0
    assert pi.integral == approx(sign * 3.9)


# REQ-07 ---------------------------------------------------------------

@pytest.mark.parametrize("current", [10.001, -10.001])
def test_req07_trips_on_fifth_consecutive_cycle(current):
    oc = OverCurrent()
    assert [oc.update(current) for _ in range(5)] == [False] * 4 + [True]


def test_req07_alternating_sign_counts_as_consecutive():
    oc = OverCurrent()
    assert [oc.update(i) for i in (11, -11, 11, -11, 11)] == [False] * 4 + [True]


@pytest.mark.parametrize("current", [10.0, -10.0])
def test_req07_exactly_10A_is_not_overcurrent(current):
    oc = OverCurrent()
    assert not any(oc.update(current) for _ in range(20))


@pytest.mark.parametrize("gap", [10.0, -10.0, 0.0])
def test_req07_one_normal_cycle_restarts_count(gap):
    oc = OverCurrent()
    seq = [11.0] * 4 + [gap] + [11.0] * 5
    assert [oc.update(i) for i in seq] == [False] * 9 + [True]


# REQ-08 ---------------------------------------------------------------

def test_req08_output_zero_from_trip_cycle_and_latched():
    step, _ = constant_error_controller(0.1)
    # 네 번째 주기까지는 정상 PI 출력(I가 주기마다 0.02 증가)
    assert [step(11.0) for _ in range(4)] == approx([0.20, 0.22, 0.24, 0.26])
    assert step(11.0) == 0.0
    # 전류가 정상으로 돌아와도 해제 전에는 0
    assert [step(0.0) for _ in range(20)] == [0.0] * 20


# REQ-09 ---------------------------------------------------------------

def test_req09_reset_clears_fault_and_integral():
    step, ctrl = constant_error_controller(0.1)
    for _ in range(5):
        step(11.0)
    for _ in range(3):
        step(0.0)
    ctrl.reset()
    assert [step(0.0) for _ in range(2)] == approx([0.20, 0.22])


def test_req09_reset_clears_partial_count():
    step, ctrl = constant_error_controller(0.1)
    for _ in range(4):
        step(11.0)
    ctrl.reset()
    assert [step(11.0) for _ in range(5)] == approx([0.20, 0.22, 0.24, 0.26, 0.0])


def test_req09_after_trip_five_new_cycles_are_needed():
    step, ctrl = constant_error_controller(0.1)
    for _ in range(7):
        step(11.0)
    ctrl.reset()
    assert [step(11.0) for _ in range(5)] == approx([0.20, 0.22, 0.24, 0.26, 0.0])


# 전체 연결 --------------------------------------------------------------

def test_controller_uses_limited_command_and_filtered_position():
    c = ServoController()
    # ref  = 0.05, 0.10, 0.15 / meas = 0, 0.01, 0.0175 (입력 0, 0.04, 0.04)
    # e    = 0.05, 0.09, 0.1325 / I = 0, 0.01, 0.028
    assert [c.update(1.0, p, 0.0) for p in (0.0, 0.04, 0.04)] == approx(
        [0.10, 0.19, 0.293])
