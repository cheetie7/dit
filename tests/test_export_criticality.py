import json
from collections import Counter

import pytest

from awbc_data.criticality import expand_frames
from awbc_training.export_criticality import main, summarize
from test_awbc_data import root


def test_expand():
    assert expand_frames([52], 100, 5, 5) == set(range(47, 58))
    assert expand_frames([0, 2, 9], 10, 1, 2) == {0, 1, 2, 3, 4, 8, 9}


@pytest.mark.parametrize("frames", [[], [13], [0, 4, 13]])
def test_export(root, frames):
    labels = root / "critical_frames.jsonl"
    labels.write_text(json.dumps(dict(trajectory_id=1, critical_frames=[dict(frame_index=i) for i in frames])))
    main(["--set", f"dataset.root={root}", "--set", f"output_dir={root}", "--set", "dataset.stratify_key=null",
          "--set", "action_horizon=40", "--set", "criticality.window_before=2", "--set", "criticality.window_after=1"])
    rows = list(map(json.loads, (root / "critical_chunks.jsonl").read_text().splitlines()))
    assert len(rows) == 13
    for start, row in enumerate(rows):
        assert row["start_timestep"] == start
        assert row["end_timestep"] == 13
        assert row["valid_length"] == 13-start
        assert row["is_critical"] == any(f-2 <= start <= f+1 for f in frames)
        nearest = min(frames, key=lambda f: abs(start-f), default=None)
        assert row["nearest_critical_frame"] == nearest
        assert row["distance"] == (abs(start-nearest) if frames else None)


@pytest.mark.parametrize("hits", [0, 11, 100])
def test_formula(hits):
    report = summarize({1: []}, Counter({1: 100}), Counter({1: hits}))
    p = hits/100
    for m in (2, 3, 4, 5, 10):
        assert report["theoretical_critical_fraction"][str(m)] == pytest.approx(m*p/(m*p+1-p))


@pytest.mark.parametrize("ids, message", [([], "Missing"), ([1, 1], "duplicate"), ([0, 1], "Validation"),
                                          ([1], "invalid frame_index")])
def test_invalid(root, ids, message):
    (root / "critical_frames.jsonl").write_text("".join(json.dumps(dict(
        trajectory_id=i, critical_frames=[dict(frame_index=14)])) + "\n" for i in ids))
    with pytest.raises(ValueError, match=message):
        main(["--set", f"dataset.root={root}", "--set", f"output_dir={root}", "--set", "dataset.stratify_key=null"])
