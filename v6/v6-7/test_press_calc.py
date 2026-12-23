import press_calc as pc
import pytest


def test_batch_fit():
    a, b = pc.simdata(200)
    g, o, c = pc.proc(a, b, 0)
    assert g == pytest.approx(0.04, abs=2e-3)
    assert o == pytest.approx(0.5, abs=2e-2)
    assert c == 200


def test_rls_matches_batch():
    a, b = pc.simdata(200)
    g, o, _ = pc.proc(a, b, 0)
    x0, x1, _ = pc.proc(a, b, 1)
    assert x0 == pytest.approx(g, abs=1e-4)
    assert x1 == pytest.approx(o, abs=1e-3)


def test_convert():
    assert pc.proc([0.04, 0.5], [0.5, 2.5, 4.5], 2) == [0.0, 50.0, 100.0]


def test_report_text():
    a, b = pc.simdata(100)
    assert pc.report(a, b).startswith("GAIN 0.0")
