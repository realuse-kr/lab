import pytest

from servo_ctrl import TS, LowPass, OverCurrent, PI, RateLimiter, ServoController

approx = pytest.approx


def test_sample_time():
    assert TS == approx(0.010)


# --- RateLimiter ---

@pytest.mark.parametrize("command, expected", [
    (0.03, 0.03), (-0.03, -0.03),
    (0.05, 0.05), (-0.05, -0.05),
    (0.07, 0.05), (-0.07, -0.05),
    (1.0, 0.05), (-1.0, -0.05),
])
def test_rate_first_step(command, expected):
    assert RateLimiter().update(command) == approx(expected)


def test_rate_ramps_then_holds_target():
    r = RateLimiter()
    assert [r.update(0.12) for _ in range(4)] == approx([0.05, 0.10, 0.12, 0.12])


def test_rate_limits_change_from_current_value():
    r = RateLimiter(max_step=0.2)
    r.update(0.2)
    assert r.update(-1.0) == approx(0.0)
    assert r.update(-1.0) == approx(-0.2)


# --- LowPass ---

@pytest.mark.parametrize("x0", [0.0, 3.0, -2.0])
def test_lowpass_first_sample_passes_through(x0):
    assert LowPass().update(x0) == x0


def test_lowpass_step_response():
    # a = 0.01 / (0.03 + 0.01) = 0.25, so y[n] = 1 - 0.75**n
    f = LowPass()
    f.update(0.0)
    assert [f.update(1.0) for _ in range(3)] == approx([0.25, 0.4375, 0.578125])


def test_lowpass_custom_tau():
    f = LowPass(tau=0.010)
    f.update(2.0)
    assert f.update(4.0) == approx(3.0)


# --- PI ---

def test_pi_output_and_integral_accumulate():
    # P = 0.2, integral grows by 20 * 0.01 * 0.1 = 0.02 per sample
    pi = PI()
    assert [pi.update(0.1) for _ in range(3)] == approx([0.22, 0.24, 0.26])
    assert pi.update(0.0) == approx(0.06)


def test_pi_negative_error():
    pi = PI()
    assert [pi.update(-0.1) for _ in range(2)] == approx([-0.22, -0.24])


def test_pi_custom_gains():
    pi = PI(kp=1.0, ki=50.0, limit=10.0)
    assert [pi.update(2.0) for _ in range(2)] == approx([3.0, 4.0])


@pytest.mark.parametrize("sign", [1, -1])
def test_pi_saturates_without_windup(sign):
    pi = PI()
    pi.update(sign * 0.1)
    for _ in range(100):
        assert pi.update(sign * 5.0) == sign * 1.8
    assert pi.integral == approx(sign * 0.02)
    assert pi.update(0.0) == approx(sign * 0.02)


def test_pi_integrates_when_output_is_exactly_at_limit():
    pi = PI(kp=0.0, ki=100.0, limit=1.0)
    assert pi.update(1.0) == 1.0
    assert pi.integral == 1.0


def test_pi_reset_clears_integral():
    pi = PI()
    pi.update(0.1)
    pi.reset()
    assert pi.update(0.1) == approx(0.22)


# --- OverCurrent ---

@pytest.mark.parametrize("current", [10.0, -10.0, 25.0])
def test_oc_trips_on_fifth_consecutive_sample(current):
    oc = OverCurrent()
    assert [oc.update(current) for _ in range(5)] == [False] * 4 + [True]


@pytest.mark.parametrize("current", [9.999, -9.999])
def test_oc_ignores_current_below_threshold(current):
    oc = OverCurrent()
    assert not any(oc.update(current) for _ in range(50))


def test_oc_normal_sample_restarts_count():
    oc = OverCurrent()
    samples = [12.0] * 4 + [0.0] + [12.0] * 5
    assert [oc.update(i) for i in samples] == [False] * 9 + [True]


def test_oc_custom_settings():
    oc = OverCurrent(threshold=2.0, count=2)
    assert [oc.update(2.0) for _ in range(2)] == [False, True]


def test_oc_fault_latches_until_reset():
    oc = OverCurrent()
    for _ in range(5):
        oc.update(12.0)
    assert all(oc.update(0.0) for _ in range(20))
    oc.reset()
    assert oc.update(0.0) is False


OC_RESET_BUG = pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason="OverCurrent.reset() clears fault but not count, "
           "so one over-threshold sample after reset trips again")


@OC_RESET_BUG
def test_oc_needs_full_count_again_after_reset():
    oc = OverCurrent()
    for _ in range(5):
        oc.update(12.0)
    oc.reset()
    assert [oc.update(12.0) for _ in range(5)] == [False] * 4 + [True]


# --- ServoController ---

def test_controller_combines_blocks():
    # n=1: ref .05, meas 0   -> e .05  -> .10 + .01
    # n=2: ref .10, meas .01 -> e .09  -> .18 + .01 + .018
    c = ServoController()
    assert c.update(1.0, 0.0, 0.0) == approx(0.11)
    assert c.update(1.0, 0.04, 0.0) == approx(0.208)


def test_controller_zero_error_gives_zero_output():
    c = ServoController()
    assert [c.update(0.0, 0.0, 0.0) for _ in range(5)] == [0.0] * 5


def test_controller_output_saturates():
    c = ServoController()
    assert c.update(0.0, 10.0, 0.0) == -1.8
    assert c.update(0.0, 10.0, 0.0) == -1.8


def test_controller_cuts_output_on_trip_sample_and_latches():
    c = ServoController()
    outs = [c.update(1.0, 0.0, 12.0) for _ in range(5)]
    assert all(o > 0 for o in outs[:4])
    assert outs[4] == 0.0
    assert [c.update(1.0, 0.0, 0.0) for _ in range(10)] == [0.0] * 10


def test_controller_reset_clears_fault_and_integral():
    c = ServoController()
    for _ in range(5):
        c.update(0.05, 0.0, 12.0)
    c.reset()
    # ref is still 0.05 and the integral is empty: 0.10 + 0.01
    assert c.update(0.05, 0.0, 0.0) == approx(0.11)


@OC_RESET_BUG
def test_controller_survives_single_current_spike_after_reset():
    c = ServoController()
    for _ in range(5):
        c.update(0.05, 0.0, 12.0)
    c.reset()
    assert c.update(0.05, 0.0, 12.0) == approx(0.11)


def test_controller_tracks_integrating_plant():
    c = ServoController()
    position = 0.0
    for _ in range(1000):
        position += 2.0 * c.update(1.0, position, 0.0) * TS
    assert position == approx(1.0, abs=0.01)


def test_controller_instances_are_independent():
    a, b = ServoController(), ServoController()
    for _ in range(5):
        a.update(1.0, 0.0, 12.0)
    assert b.update(1.0, 0.0, 0.0) == approx(0.11)
