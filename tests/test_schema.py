"""Sanity tests for the parquet row schema."""

from canvas_bc_distill.data.schema import arrow_schema, make_row, sample_key


def test_arrow_schema_has_expected_columns():
    schema = arrow_schema()
    names = set(schema.names)
    expected = {
        "frame_uid",
        "frame_path",
        "action_label",
        "label_reasoning",
        "label_wallclock_s",
        "label_method",
        "source_dataset",
        "source_episode",
        "source_frame_idx",
        "motor_state",
        "predicted_paths_json",
    }
    assert names == expected


def test_sample_key_is_stable():
    a = sample_key("autonomous-explore-X", 5, 2)
    b = sample_key("autonomous-explore-X", 5, 2)
    c = sample_key("autonomous-explore-Y", 5, 2)
    assert a == b
    assert a != c
    assert "ep00005" in a
    assert "f00002" in a


def test_make_row_round_trip():
    row = make_row(
        frame_uid="x",
        frame_path="images/x.png",
        action_label=1,
        label_reasoning="moves toward center",
        label_wallclock_s=8.5,
        label_method="claude_cli_opus_max",
        source_dataset="ds1",
        source_episode=0,
        source_frame_idx=2,
        motor_state=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    )
    assert row["action_label"] == 1
    assert row["motor_state"] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert row["predicted_paths_json"] == ""
