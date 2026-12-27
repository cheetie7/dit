from contextlib import nullcontext
import json

import pytest

from awbc_training import annotate_critical_frames as annotation
from awbc_training.criticality_pipeline import main
from test_awbc_data import root


def test_pipeline(root, monkeypatch):
    output = root / "criticality"
    args = ["--set", f"dataset.root={root}", "--set", f"output_dir={output}", "--set", "dataset.stratify_key=null"]
    main(args + ["--dry-run"])
    calls = []
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake")
    monkeypatch.setattr(annotation.api, "connect", lambda config: nullcontext())

    def complete(client, body):
        calls.append(1)
        return dict(critical_frames=[dict(frame_index=6, event="align", reason="precision")])

    monkeypatch.setattr(annotation.api, "complete", complete)
    main(args + ["--resume"])
    main(args + ["--resume"])
    assert calls == [1]
    rows = list(map(json.loads, (output / "critical_chunks.jsonl").read_text().splitlines()))
    assert len(rows) == 13 and all(row["action_horizon"] == 40 for row in rows)
    assert [row["start_timestep"] for row in rows if row["is_critical"]] == list(range(1, 12))
    report = json.loads((output / "criticality_report.json").read_text())
    p = 11/13
    for m in (2, 3, 4, 5, 10):
        assert report["theoretical_critical_fraction"][str(m)] == pytest.approx(m*p/(m*p+1-p))
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    main(args + ["--export-only", "--set", "criticality.window_before=0"])
    assert json.loads((output / "criticality_report.json").read_text())["critical_chunks"] == 6
    with pytest.raises(ValueError, match="Extraction"):
        main(args + ["--resume", "--set", "frames.frame_stride=3"])
