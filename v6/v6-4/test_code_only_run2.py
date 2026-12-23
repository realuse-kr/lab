"""servo_ctrl.py 테스트.

명세서가 없으므로 기대값은 제어 이론식과 코드의 이름·기본값에서 손으로 계산했다.
결함으로 의심되는 동작은 xfail(strict=True)로 표시했다. 코드를 고치면
XPASS가 실패로 보고되므로, 그때 표시를 지우면 된다.
"""
import pytest

from servo_ctrl import TS, LowPass, OverCurrent, PI, RateLimiter, ServoController


def test_sample_time():
    assert TS == pytest.approx(0.010)


class TestRateLimiter:
    @pytest.mark.parametrize(
        "command, expected",
        [(1.0, 0.05), (-1.0, -0.05), (0.05, 0.05), (-0.05, -0.05),
         (0.03, 0.03), (-0.03, -0.03), (0.0, 0.0)],
    )
    def test_first_step(self, command, expected):
        assert RateLimiter().update(command) == pytest.approx(expected)

    def test_ramps_to_command_and_holds(self):
        r = RateLimiter()
        got = [r.update(0.12) for _ in range(5)]
        assert got == pytest.approx([0.05, 0.10, 0.12, 0.12, 0.12])

    def test_reversal_is_limited_from_current_value(self):
        r = RateLimiter(max_step=0.5)
        r.update(1.0)
        r.update(1.0)
        got = [r.update(-1.0) for _ in range(5)]
        assert got == pytest.approx([0.5, 0.0, -0.5, -1.0, -1.0])


class TestLowPass:
    def test_first_sample_passes_through(self):
        assert LowPass().update(3.0) == 3.0

    def test_zero_first_sample_counts_as_initialised(self):
        f = LowPass()
        f.update(0.0)
        assert f.update(1.0) == pytest.approx(0.25)

    def test_step_response(self):
        # a = 0.01 / (0.03 + 0.01) = 0.25 이므로 y[n] = 1 - 0.75**n
        f = LowPass()
        f.update(0.0)
        got = [f.update(1.0) for _ in range(4)]
        assert got == pytest.approx([0.25, 0.4375, 0.578125, 0.68359375])

    def test_custom_tau(self):
        f = LowPass(tau=0.010)
        f.update(2.0)
        assert f.update(0.0) == pytest.approx(1.0)

    def test_constant_input_stays_constant(self):
        f = LowPass()
        assert [f.update(-2.0) for _ in range(5)] == [-2.0] * 5


class TestPI:
    def test_unsaturated_sequence(self):
        # 스텝당 적분 증가량 = 20 * 0.01 * 0.1 = 0.02, 비례항 = 0.2
        pi = PI()
        got = [pi.update(0.1) for _ in range(3)]
        assert got == pytest.approx([0.22, 0.24, 0.26])

    def test_integral_holds_output_at_zero_error(self):
        pi = PI()
        pi.update(0.1)
        assert pi.update(0.0) == pytest.approx(0.02)

    @pytest.mark.parametrize("error, expected", [(5.0, 1.8), (-5.0, -1.8)])
    def test_output_limit(self, error, expected):
        assert PI().update(error) == pytest.approx(expected)

    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_no_windup_while_saturated(self, sign):
        pi = PI()
        pi.update(sign * 0.1)
        for _ in range(100):
            pi.update(sign * 5.0)
        assert pi.integral == pytest.approx(sign * 0.02)
        # 오차 부호가 바뀌면 바로 포화에서 벗어난다: 0.02 - 0.2 - 0.02
        assert pi.update(-sign * 0.1) == pytest.approx(-sign * 0.2)

    def test_small_error_cannot_push_integral_past_limit(self):
        pi = PI()
        outs = [pi.update(0.1) for _ in range(500)]
        assert max(outs) <= 1.8
        assert pi.integral <= 1.8

    def test_reset_clears_integral(self):
        pi = PI()
        for _ in range(10):
            pi.update(0.1)
        pi.reset()
        assert pi.update(0.1) == pytest.approx(0.22)

    def test_custom_gains(self):
        pi = PI(kp=1.0, ki=100.0, limit=10.0)
        assert [pi.update(1.0), pi.update(1.0)] == pytest.approx([2.0, 3.0])


class TestOverCurrent:
    @pytest.mark.parametrize("current", [10.0, -10.0, 25.0, -25.0])
    def test_trips_on_fifth_consecutive_sample(self, current):
        oc = OverCurrent()
        assert [oc.update(current) for _ in range(5)] == [False] * 4 + [True]

    @pytest.mark.parametrize("current", [9.999, -9.999, 0.0])
    def test_below_threshold_never_trips(self, current):
        oc = OverCurrent()
        assert not any(oc.update(current) for _ in range(50))

    def test_normal_sample_restarts_count(self):
        oc = OverCurrent()
        seq = [12.0] * 4 + [0.0] + [12.0] * 5
        assert [oc.update(i) for i in seq] == [False] * 9 + [True]

    def test_fault_is_latched(self):
        oc = OverCurrent()
        for _ in range(5):
            oc.update(12.0)
        assert all(oc.update(0.0) for _ in range(20))

    def test_reset_clears_fault(self):
        oc = OverCurrent()
        for _ in range(5):
            oc.update(12.0)
        oc.reset()
        assert oc.update(0.0) is False

    def test_custom_settings(self):
        oc = OverCurrent(threshold=2.0, count=2)
        assert [oc.update(2.0), oc.update(2.0)] == [False, True]

    @pytest.mark.xfail(strict=True, reason="reset()이 count를 지우지 않아 1샘플 만에 다시 고장")
    def test_reset_restarts_consecutive_count(self):
        oc = OverCurrent()
        for _ in range(5):
            oc.update(12.0)
        oc.reset()
        assert [oc.update(12.0) for _ in range(5)] == [False] * 4 + [True]


class TestServoController:
    def test_first_two_steps(self):
        # 1: 오차 0.05 -> 0.10 + 0.01.  2: 오차 0.10 -> 0.20 + 0.01 + 0.02
        c = ServoController()
        got = [c.update(1.0, 0.0, 0.0) for _ in range(2)]
        assert got == pytest.approx([0.11, 0.23])

    def test_uses_filtered_position(self):
        # 측정값 0 -> 1 이 필터에서 0.25가 된다: -0.25 * 2.2
        c = ServoController()
        c.update(0.0, 0.0, 0.0)
        assert c.update(0.0, 1.0, 0.0) == pytest.approx(-0.55)

    def test_zero_output_at_rest(self):
        c = ServoController()
        assert [c.update(0.0, 0.0, 0.0) for _ in range(10)] == [0.0] * 10

    def test_overcurrent_cuts_output_and_latches(self):
        c = ServoController()
        outs = [c.update(1.0, 0.0, 12.0) for _ in range(5)]
        assert all(o > 0.0 for o in outs[:4])
        assert outs[4] == 0.0
        assert [c.update(1.0, 0.0, 0.0) for _ in range(10)] == [0.0] * 10

    def test_reset_restores_output_and_clears_integral(self):
        c = ServoController()
        for _ in range(5):
            c.update(0.02, 0.0, 12.0)
        c.reset()
        # 지령 0.02는 이미 도달했으므로 속도 제한과 무관: 0.02 * 2.2
        assert c.update(0.02, 0.0, 0.0) == pytest.approx(0.044)

    def test_closed_loop_settles_on_command(self):
        # 단순 플랜트: 출력에 비례하는 속도로 움직이는 축(적분기)
        c = ServoController()
        pos = 0.0
        history = []
        for _ in range(3000):
            pos += 5.0 * TS * c.update(1.0, pos, 0.0)
            history.append(pos)
        assert history[-200:] == pytest.approx([1.0] * 200, abs=1e-3)

    @pytest.mark.xfail(strict=True, reason="고장 중에도 지령 램프가 진행하고 reset()이 되돌리지 않아 출력이 튄다")
    def test_restart_after_fault_is_rate_limited(self):
        c = ServoController()
        for _ in range(100):
            c.update(1.0, 0.0, 12.0)
        c.update(1.0, 0.0, 0.0)
        c.reset()
        # 축이 0에 멈춰 있으므로 처음 기동과 같은 0.11이어야 한다
        assert c.update(1.0, 0.0, 0.0) == pytest.approx(0.11)
