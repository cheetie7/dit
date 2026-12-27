import json
from pathlib import Path

import pytest

from awbc_training import annotate_critical_frames as stage
from awbc_training import deepseek_client as api


@pytest.fixture
def config(tmp_path):
    cfg = json.loads(Path("configs/criticality_pipeline.json").read_text())
    cfg["output_dir"] = str(tmp_path)
    row = dict(trajectory_id=12, frame_indices=[6, 0], image_paths=["b.jpg", "a.jpg"],
               camera_names=["eye", "left", "right"], frame_stride=2)
    (tmp_path / "frames_manifest.jsonl").write_text(json.dumps(row))
    (tmp_path / "a.jpg").write_bytes(b"a")
    (tmp_path / "b.jpg").write_bytes(b"b")
    return cfg


def test_dry_run(config, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    stage.run(config, dry_run=True)
    assert "2 images" in capsys.readouterr().out
    assert not (tmp_path / "annotations").exists()


@pytest.mark.parametrize("bad", [True, 0.0, 1, "0", None])
def test_bad_id(bad):
    with pytest.raises(ValueError):
        stage.validate({"critical_frames": [dict(frame_index=bad, event="e", reason="r")]}, {0})


def test_limits(monkeypatch, config, tmp_path):
    with pytest.raises(api.TooLarge):
        api.build_request(config["vlm"], "", [(0, None)] * 601)
    monkeypatch.setattr(api, "MAX_BYTES", 150)
    with pytest.raises(api.TooLarge):
        api.build_request(config["vlm"], "", [(0, tmp_path / "a.jpg")])


def test_sdk_retry_resume(config, tmp_path, monkeypatch):
    httpx = pytest.importorskip("httpx")
    openai = pytest.importorskip("openai")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")
    monkeypatch.setattr(stage, "sleep", lambda _: None)
    calls = []
    data = [dict(frame_index=i, event="e", reason="r") for i in (6, 0, 6)]
    replies = iter(["bad", json.dumps(dict(critical_frames=data)), '{"critical_frames":[]}'])

    def handle(request):
        calls.append(request.content)
        return httpx.Response(200, json={"choices": [{"index": 0, "finish_reason": "stop",
                              "message": {"role": "assistant", "content": next(replies)}}]})

    monkeypatch.setattr(openai, "DefaultHttpxClient", lambda **kw: httpx.Client(transport=httpx.MockTransport(handle), **kw))
    assert stage.run(config)["completed"] == [12]
    assert len(calls) == 2
    body = json.loads(calls[0])
    assert calls[0] == api.serialize(body)
    content = body["messages"][0]["content"]
    assert '{"critical_frames": []}' in content[0]["text"]
    assert [content[i]["text"] for i in (1, 3)] == ["Frame 000000", "Frame 000006"]
    assert content[2]["image_url"]["url"].endswith("YQ==")
    result = tmp_path / "critical_frames.jsonl"
    assert json.loads(result.read_text()) == dict(trajectory_id=12, critical_frames=data[1::-1])
    assert stage.run(config, resume=True)["reused"] == [12]
    (tmp_path / "a.jpg").write_bytes(b"changed")
    assert stage.run(config, resume=True)["reused"] == []
    assert json.loads(result.read_text())["critical_frames"] == []
    config["vlm"].update(model="other", max_retries=0)
    assert stage.run(config, resume=True)["failed"]
    assert not result.read_text()
