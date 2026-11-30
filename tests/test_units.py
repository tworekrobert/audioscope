import math

import numpy as np

from audioscope.units import amplitude_to_dbfs


def test_full_scale_is_zero_db():
    assert amplitude_to_dbfs(1.0) == 0.0


def test_half_amplitude_is_minus_6_02_db():
    assert math.isclose(amplitude_to_dbfs(0.5), -6.0206, abs_tol=1e-4)


def test_silence_is_minus_infinity():
    assert amplitude_to_dbfs(0.0) == -math.inf


def test_works_per_channel():
    db = amplitude_to_dbfs(np.array([1.0, 0.25, 0.0]))
    assert db[0] == 0.0
    assert math.isclose(db[1], -12.0412, abs_tol=1e-4)
    assert db[2] == -math.inf
