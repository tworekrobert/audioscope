"""Testy silnika blokowego, w tym niezależność wyniku od rozmiaru bloku (eksperyment E3).

Sprawdzane na szumie stereo o długości, która nie dzieli się równo przez żaden
z rozmiarów bloków, więc ostatni blok jest zawsze niepełny.
"""

import numpy as np
import pytest

from audioscope import signals
from audioscope.analyzers import LevelAnalyzer
from audioscope.engine import SeriesBuffer, analyze_array, blocks_from_array, run

FS = 48000
BLOCK_SIZES = [64, 1000, 4096, 65536]


@pytest.fixture(scope="module")
def noise_stereo():
    left = signals.white_noise(0.2, 3.3, FS, seed=1)
    right = signals.pink_noise(0.1, 3.3, FS, seed=2)
    return signals.stereo(left, right)


@pytest.fixture(scope="module")
def reference(noise_stereo):
    # Odniesienie: cały sygnał jako jeden blok
    (r,) = analyze_array(noise_stereo, FS, [LevelAnalyzer()], block_size=len(noise_stereo))
    return r


@pytest.mark.parametrize("block_size", BLOCK_SIZES)
def test_result_does_not_depend_on_block_size(noise_stereo, reference, block_size):
    (r,) = analyze_array(noise_stereo, FS, [LevelAnalyzer()], block_size=block_size)
    assert np.array_equal(r.peak, reference.peak)
    assert np.allclose(r.rms, reference.rms, rtol=1e-12, atol=0)
    assert np.array_equal(r.peak_series, reference.peak_series)
    assert np.allclose(r.rms_series, reference.rms_series, rtol=1e-12, atol=0)


def test_several_analyzers_in_one_pass(noise_stereo):
    short, long = analyze_array(
        noise_stereo, FS, [LevelAnalyzer(window_s=0.1), LevelAnalyzer(window_s=1.0)]
    )
    assert len(short.times_s) == 33
    assert len(long.times_s) == 4
    assert np.array_equal(short.peak, long.peak)


def test_progress_reaches_one(noise_stereo):
    seen = []
    run(
        blocks_from_array(noise_stereo, 4096),
        [LevelAnalyzer()],
        FS,
        channels=2,
        total_frames=len(noise_stereo),
        on_progress=seen.append,
    )
    assert seen[-1] == 1.0
    assert seen == sorted(seen)


def test_block_with_wrong_channel_count_is_rejected():
    mono_blocks = blocks_from_array(np.zeros(100), 50)
    with pytest.raises(ValueError):
        run(mono_blocks, [LevelAnalyzer()], FS, channels=2)


def test_window_splitter_keeps_grid_across_blocks():
    from audioscope.engine import WindowSplitter

    splitter = WindowSplitter(4)
    pieces = []
    for block in [np.arange(3), np.arange(3, 10)]:  # blok 3 próbek, potem 7
        pieces += [(list(p), closes) for p, closes in splitter.split(block)]
    # okna zawsze po 4 próbki: [0,1,2]+[3] | [4..7] | [8,9] niedomknięte
    assert pieces == [([0, 1, 2], False), ([3], True), ([4, 5, 6, 7], True), ([8, 9], False)]


def test_invalid_block_size_is_rejected():
    with pytest.raises(ValueError):
        list(blocks_from_array(np.zeros(100), 0))


def test_series_buffer_extend_matches_append():
    rows = np.arange(5000 * 2, dtype=float).reshape(5000, 2)
    a, b = SeriesBuffer(2), SeriesBuffer(2)
    for row in rows:
        a.append(row)
    b.extend(rows[:3])
    b.extend(rows[3:3000])  # wymusza kilkukrotne powiększenie
    b.extend(rows[3000:])
    assert len(b) == 5000
    assert np.array_equal(a.array(), b.array())
