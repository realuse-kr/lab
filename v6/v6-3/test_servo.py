import struct
import zlib

import pytest

import servo


def test_command_limit():
    assert servo.limit_command(200.0) == 180.0
    assert servo.limit_command(-200.0) == -180.0


def test_command_rate_limit():
    assert servo.shape_command(90.0, 0.0) == pytest.approx(1.2)


def test_controller_first_step():
    assert servo.Controller().update(1.0) == pytest.approx(2.2)


def test_output_limit():
    c = servo.Controller()
    for _ in range(100):
        c.update(50.0)
    assert c.integral == 0.0


def test_output_range():
    assert servo.limit_output(12.0) == 10.0
    assert servo.limit_output(-12.0) == -10.0


def test_filter_step():
    f = servo.Smoother()
    f.update(0.0)
    assert f.update(1.0) == pytest.approx(2.0 / 3.0)


def test_sensor_fault():
    m = servo.RangeMonitor()
    assert [m.update(200.0) for _ in range(3)] == [False, False, True]


def test_sensor_fault_output():
    m = servo.LimitMonitor()
    for _ in range(12):
        fault = m.update(11.0)
    assert servo.select_output(5.0, False, fault) == 0.0


def test_overcurrent_time():
    m = servo.LimitMonitor()
    assert not any(m.update(11.0) for _ in range(9))


def test_overcurrent_latch():
    m = servo.LimitMonitor()
    for _ in range(12):
        m.update(11.0)
    assert m.update(0.0)
    m.reset()
    assert not m.update(0.0)


def test_gains_crc():
    body = struct.pack("<ff", 3.0, 30.0)
    good = body + struct.pack("<I", zlib.crc32(body))
    assert servo.load_gains(good) == (3.0, 30.0)
    assert servo.load_gains(body + b"\0\0\0\0") == servo.DEFAULT_GAINS
