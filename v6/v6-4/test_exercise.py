"""연습 정답: 요구사항에서 직접 계산한 기댓값 네 개."""
import pytest
from servo_ctrl import PI, OverCurrent


def test_req04_first_output_has_no_integral():
    assert PI().update(0.1) == pytest.approx(2.0 * 0.1)


def test_req06_integral_updates_when_error_is_opposite():
    pi = PI()
    pi.integral = 2.5                      # 제한을 넘는 적분값을 직접 넣는다
    pi.update(-0.1)
    assert pi.integral == pytest.approx(2.5 - 20.0 * 0.010 * 0.1)


def test_req07_exactly_10a_is_not_over():
    oc = OverCurrent()
    assert not any(oc.update(10.0) for _ in range(5))


def test_req09_reset_clears_count():
    oc = OverCurrent()
    for _ in range(5):
        oc.update(11.0)
    oc.reset()
    assert [oc.update(11.0) for _ in range(5)] == [False] * 4 + [True]
