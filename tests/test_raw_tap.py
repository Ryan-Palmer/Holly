"""The raw mic and loopback, kept for working out the echo offline (app/raw_tap.py)."""

import numpy as np

from app import raw_tap


def test_blocks_come_back_with_their_stamps(tmp_path, monkeypatch):
    monkeypatch.setattr(raw_tap, "CHUNK_S", 0.05)  # 800 samples a chunk: three blocks of 512 span two
    tap = raw_tap.RawTap(tmp_path)
    blocks = [np.full(512, i, np.float32) * 0.5 for i in range(3)]
    for i, b in enumerate(blocks):
        tap.add("mic", b, 10.0 + i * 0.032)
    tap.add("ref", np.ones(160, np.float32) * 2.5, 10.01)  # over full scale: kept as it came
    tap.close()
    samples, ends, stamps = raw_tap.load(tmp_path, "mic")
    assert np.array_equal(samples, np.concatenate(blocks))
    assert list(ends) == [512, 1024, 1536] and list(stamps) == [10.0, 10.032, 10.064]
    assert len(list(tmp_path.glob("mic_*.npz"))) == 2
    ref, _, _ = raw_tap.load(tmp_path, "ref")
    assert ref.max() == 2.5
    assert len(raw_tap.load(tmp_path, "nothing")[0]) == 0
