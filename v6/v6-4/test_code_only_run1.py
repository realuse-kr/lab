"""servo_ctrl.py의 단위 테스트.

기대값은 코드의 식을 손으로 계산한 값이다. 별도 사양서가 없으므로,
결함으로 의심되는 동작은 통과 테스트로 굳히지 않고 xfail(strict)로 표시한다.
코드를 고치면 해당 테스트가 XPASS로 실패하므로 그때 표시를 지운다.
"""
import math

import pytest

from servo_ctrl import TS, LowPass, OverCurrent, PI, RateLimiter, ServoController


def approx(x):
    return pytest.approx(x, abs=1e-12)


def trip(obj_update, n=5):
    result = None
    for _ in range(n):
        result = obj_update()
    return result


def test_sample_time():
    assert TS == approx(0.010)


# RateLimiter

@pytest.mark.parametrize("command, expected", [
    (0.0, 0.0), (0.03, 0.03), (-0.03, -0.03),
    (0.05, 0.05), (-0.05, -0.05), (1.0, 0.05), (-1.0, -0.05),
])
def test_rate_first_step(command, expected):
    assert RateLimiter().update(command) == approx(expected)


def test_rate_ramps_then_holds_without_overshoot():
    r = RateLimiter()
    assert [r.update(0.12) for _ in range(4)] == approx([0.05, 0.10, 0.12, 0.12])


def test_rate_limits_change_from_current_value_on_reversal():
    r = RateLimiter(max_step=0.2)
    assert [r.update(c) for c in (1.0, 1.0, -1.0)] == approx([0.2, 0.4, 0.2])


# LowPass

@pytest.mark.parametrize("first", [0.0, 3.0, -3.0])
def test_filter_starts_at_first_sample(first):
    assert LowPass().update(first) == approx(first)


def test_filter_step_response():
    f = LowPass()  # a = 0.01 / (0.03 + 0.01) = 0.25
    f.update(0.0)
    assert [f.update(1.0) for _ in range(3)] == approx([0.25, 0.4375, 0.578125])


def test_filter_custom_and_zero_tau():
    f = LowPass(tau=0.010)
    f.update(0.0)
    assert f.update(1.0) == approx(0.5)
    g = LowPass(tau=0.0)
    g.update(0.0)
    assert g.update(1.0) == approx(1.0)


# PI

@pytest.mark.parametrize("sign", [1, -1])
def test_pi_proportional_plus_integral(sign):
    p = PI()
    # 0.1마다 비례 0.2, 적분 증가 0.02
    assert [p.update(sign * 0.1) for _ in range(3)] == approx(
        [sign * 0.22, sign * 0.24, sign * 0.26])
    assert p.integral == approx(sign * 0.06)


def test_pi_custom_gains():
    assert PI(kp=1.0, ki=50.0, limit=10.0).update(2.0) == approx(3.0)


@pytest.mark.parametrize("sign", [1, -1])
def test_pi_saturates_without_windup(sign):
    p = PI()
    p.update(sign * 0.1)
    for _ in range(100):
        assert p.update(sign * 10.0) == approx(sign * 1.8)
    assert p.integral == approx(sign * 0.02)
    # 오차 부호가 바뀌면 바로 포화에서 빠져나온다.
    assert p.update(sign * -0.1) == approx(sign * -0.2)


def test_pi_long_saturation_from_small_error_recovers_immediately():
    p = PI()
    for _ in range(500):
        out = p.update(0.1)
        assert out <= 1.8
    assert p.integral <= 1.8
    assert p.update(-0.1) < out


def test_pi_reset():
    p = PI()
    p.update(0.1)
    p.reset()
    assert p.update(0.0) == approx(0.0)


# OverCurrent

@pytest.mark.parametrize("current", [10.0, -10.0, 15.0, -15.0])
def test_oc_trips_on_fifth_consecutive_sample(current):
    oc = OverCurrent()
    assert [oc.update(current) for _ in range(5)] == [False] * 4 + [True]


@pytest.mark.parametrize("current", [0.0, 9.999, -9.999])
def test_oc_does_not_trip_below_threshold(current):
    oc = OverCurrent()
    assert not any(oc.update(current) for _ in range(50))


def test_oc_requires_consecutive_samples():
    oc = OverCurrent()
    seq = [12.0] * 4 + [0.0] + [12.0] * 4
    assert not any(oc.update(c) for c in seq)
    assert oc.update(12.0) is True


def test_oc_fault_latches_until_reset():
    oc = OverCurrent()
    trip(lambda: oc.update(12.0))
    assert all(oc.update(0.0) for _ in range(20))
    oc.reset()
    assert oc.update(0.0) is False


def test_oc_custom_settings():
    oc = OverCurrent(threshold=2.0, count=2)
    assert [oc.update(2.0), oc.update(2.0)] == [False, True]


@pytest.mark.xfail(strict=True, reason="OverCurrent.reset()이 count를 지우지 않음")
def test_oc_reset_restarts_consecutive_count():
    oc = OverCurrent()
    trip(lambda: oc.update(12.0))
    oc.reset()
    assert [oc.update(12.0) for _ in range(5)] == [False] * 4 + [True]


# ServoController

def test_controller_zero_input_gives_zero_output():
    c = ServoController()
    assert all(c.update(0.0, 0.0, 0.0) == 0.0 for _ in range(10))


def test_controller_uses_rate_limited_reference():
    c = ServoController()
    # 오차 0.05, 0.10 / 적분 0.01, 0.03
    assert [c.update(1.0, 0.0, 0.0) for _ in range(2)] == approx([0.11, 0.23])


def test_controller_uses_filtered_position():
    c = ServoController()
    c.update(0.0, 0.0, 0.0)
    # 필터 출력 0.025, 오차 -0.025
    assert c.update(0.0, 0.1, 0.0) == approx(-0.055)


@pytest.mark.parametrize("command", [100.0, -100.0])
def test_controller_output_is_limited(command):
    c = ServoController()
    outs = [c.update(command, 0.0, 0.0) for _ in range(200)]
    assert max(abs(u) for u in outs) == approx(1.8)
    assert outs[-1] == approx(math.copysign(1.8, command))


def test_controller_cuts_output_on_fifth_sample_and_latches():
    c = ServoController()
    outs = [c.update(1.0, 0.0, 12.0) for _ in range(5)]
    assert all(u > 0.0 for u in outs[:4])
    assert outs[4] == 0.0
    assert all(c.update(1.0, 0.0, 0.0) == 0.0 for _ in range(20))


def test_controller_reset_restores_output_and_clears_integral():
    c = ServoController()
    trip(lambda: c.update(0.05, 0.0, 12.0))
    c.reset()
    assert c.pi.integral == 0.0
    assert c.update(0.05, 0.0, 0.0) == approx(0.11)


@pytest.mark.xfail(strict=True, reason="리셋 뒤 과전류 표본 1개로 다시 차단됨")
def test_controller_reset_does_not_retrip_on_one_sample():
    c = ServoController()
    trip(lambda: c.update(0.05, 0.0, 12.0))
    c.reset()
    assert c.update(0.05, 0.0, 12.0) != 0.0


@pytest.mark.xfail(strict=True, reason="차단 중 기준값이 계속 올라가 리셋 직후 출력이 튐")
def test_controller_reset_after_fault_restarts_softly():
    c = ServoController()
    trip(lambda: c.update(1.0, 0.0, 12.0))
    for _ in range(50):
        c.update(1.0, 0.0, 0.0)
    c.reset()
    # 축은 0에 멈춰 있으므로 첫 기준값은 max_step 이내여야 한다.
    assert abs(c.update(1.0, 0.0, 0.0)) <= 0.11 + 1e-12


@pytest.mark.xfail(strict=True, reason="위치 NaN이 +1.8 최대 출력으로 바뀌고 필터에 남음")
def test_controller_nan_position_does_not_drive_full_output():
    c = ServoController()
    c.update(0.0, 0.0, 0.0)
    c.update(0.0, math.nan, 0.0)
    assert abs(c.update(0.0, 0.0, 0.0)) < 1.8
