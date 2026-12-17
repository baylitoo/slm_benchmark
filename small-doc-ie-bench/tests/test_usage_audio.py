"""Audio seconds and real-time factor in the usage summary (#780)."""

from __future__ import annotations

from docie_bench.studio.usage_store import aggregate_usage


def test_audio_rows_report_minutes_and_realtime_factor() -> None:
    rows = [
        ("nano-a1", "ok", 50, 6, 3000, None, None, 30.0),
        ("nano-a1", "ok", 50, 6, 9000, None, None, 30.0),
        ("nano-a1", "error", None, None, 100, None, None, None),
        ("lfm2.5-350m-b2", "ok", 10, 20, 400, None, None),
    ]

    by_name = {entry["deployment"]: entry for entry in aggregate_usage(rows)}

    assert by_name["nano-a1"]["audio_seconds"] == 60.0
    assert by_name["nano-a1"]["realtime_factor"] == 0.2
    assert by_name["lfm2.5-350m-b2"]["audio_seconds"] is None
    assert by_name["lfm2.5-350m-b2"]["realtime_factor"] is None
