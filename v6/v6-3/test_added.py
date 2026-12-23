"""요구사항 문장에서 바로 만든 확인. test_servo.py가 확인하지 않은 경계와 조건을 포함한다.
함수 이름의 reqNN이 요구사항 번호이다. 원래 servo.py는 모두 통과한다."""
import struct
import zlib

import pytest

import servo


def feed(monitor, values):
    out = False
    for v in values:
        out = monitor.update(v)
    return out


def test_req01_lower():
    assert servo.limit_command(-181.0) == -180.0


def test_req01_upper():
    assert servo.limit_command(181.0) == 180.0


def test_req02_rising():
    assert servo.shape_command(90.0, 0.0) <= 1.2 + 1e-9


def test_req02_falling():
    assert servo.shape_command(-90.0, 0.0) >= -1.2 - 1e-9


def test_req03_p_and_i():
    c = servo.Controller((2.0, 20.0))
    assert c.update(1.0) == pytest.approx(2.0 + 0.2)
    assert c.update(1.0) == pytest.approx(2.0 + 0.4)


def test_req04_function():
    assert servo.limit_output(10.5) == 10.0
    assert servo.limit_output(-10.5) == -10.0


def test_req04_controller():
    assert abs(servo.Controller().update(50.0)) <= 10.0
    assert abs(servo.Controller().update(-50.0)) <= 10.0


def test_req05_integral_stops():
    c = servo.Controller()
    c.update(50.0)
    before = c.integral
    c.update(50.0)
    assert c.integral <= before


def test_req06_time_constant():
    f = servo.Smoother()
    f.update(0.0)
    assert f.update(1.0) == pytest.approx(0.010 / (0.005 + 0.010))


def test_req07_lower():
    assert feed(servo.RangeMonitor(), [-181.0] * 3)


def test_req07_upper():
    assert feed(servo.RangeMonitor(), [181.0] * 3)


def test_req07_count():
    assert not feed(servo.RangeMonitor(), [200.0] * 2)
    assert feed(servo.RangeMonitor(), [200.0] * 3)


def test_req07_same_value():
    assert not feed(servo.RangeMonitor(), [200.0, 201.0, 202.0])


def test_req07_consecutive():
    assert not feed(servo.RangeMonitor(), [200.0, 200.0, 0.0, 200.0])


def test_req09_current():
    assert feed(servo.LimitMonitor(), [10.5] * 12)


def test_req09_time():
    assert not feed(servo.LimitMonitor(), [11.0] * 10)  # 100 ms
    assert feed(servo.LimitMonitor(), [11.0] * 11)      # 110 ms


def test_req10_zero():
    assert servo.select_output(5.0, False, True) == 0.0


def test_req10_latch_and_reset():
    m = servo.LimitMonitor()
    feed(m, [11.0] * 12)
    assert m.update(0.0)
    m.reset()
    assert not m.update(0.0)


def test_req11_fields():
    assert struct.unpack("<ffB", servo.pack_status(1.5, 2.5, 3)) == (1.5, 2.5, 3)


def test_req12_crc():
    body = struct.pack("<ff", 3.0, 30.0)
    assert servo.load_gains(body + struct.pack("<I", zlib.crc32(body))) == (3.0, 30.0)
    assert servo.load_gains(body + struct.pack("<I", zlib.crc32(body) ^ 1)) == servo.DEFAULT_GAINS
