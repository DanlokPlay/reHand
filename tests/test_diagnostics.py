from rehand.diagnostics import TrackingDiagnostics


def test_diagnostics_never_keeps_images_or_video(tmp_path):
    diagnostics = TrackingDiagnostics(output_path=tmp_path / "tracking.jsonl")
    diagnostics.record(timestamp=1.0, state="TRACKED", frame=b"secret", image="pixels")
    diagnostics.flush()

    event = diagnostics.snapshot()[0]
    assert event == {"timestamp": 1.0, "state": "TRACKED"}
    text = (tmp_path / "tracking.jsonl").read_text(encoding="utf-8")
    assert "secret" not in text
    assert "pixels" not in text
