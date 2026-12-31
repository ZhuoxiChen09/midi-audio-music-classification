import ast
import json

import miditoolkit
import numpy as np
import pytest


def test_imports():
    import baseline
    import pipeline

    assert callable(baseline.write_submission_predictions)
    assert callable(pipeline.run_all_v2)


def test_task1_features_have_a_fixed_size(tmp_path, monkeypatch):
    import baseline

    monkeypatch.setattr(baseline, "DATAROOT1", tmp_path)
    features = []
    for name, pitches in [("single", [60]), ("phrase", [64, 67, 72])]:
        midi = miditoolkit.MidiFile()
        instrument = miditoolkit.Instrument(program=0)
        for index, pitch in enumerate(pitches):
            instrument.notes.append(
                miditoolkit.Note(velocity=80, pitch=pitch, start=index * 240, end=index * 240 + 180)
            )
        midi.instruments.append(instrument)
        path = tmp_path / f"{name}.mid"
        midi.dump(str(path))
        features.append(baseline._midi_features_task1(path.name))
    for vector in features:
        assert vector.shape == (baseline.TASK1_FEAT_DIM,)
        assert np.isfinite(vector).all()


def test_prediction_formats(tmp_path):
    from baseline import write_submission_predictions

    path = tmp_path / "prediction.json"
    predictions = {"./piece.wav": ["piano"], "./other.wav": []}
    assert write_submission_predictions(predictions, path) == predictions
    assert ast.literal_eval(path.read_text(encoding="utf-8")) == predictions

    normalized = {"piece.wav": ["piano"], "other.wav": []}
    assert write_submission_predictions(predictions, path, True, fmt="json") == normalized
    assert json.loads(path.read_text(encoding="utf-8")) == normalized

    with pytest.raises(ValueError, match="fmt"):
        write_submission_predictions(predictions, path, fmt="other")
    assert json.loads(path.read_text(encoding="utf-8")) == normalized


@pytest.mark.parametrize("fmt", ["repr", "json"])
@pytest.mark.parametrize("paths", [("./clip.wav", "clip.wav"), ("clip.wav", "./clip.wav")])
def test_audio_path_collision_preserves_output(tmp_path, fmt, paths):
    from baseline import write_submission_predictions

    predictions = {paths[0]: {"piano": 0.2}, paths[1]: {"piano": 0.9}}
    output = tmp_path / "predictions.json"
    # Both keys are valid when the caller requests the original paths.
    write_submission_predictions(predictions, output, fmt=fmt)
    original = output.read_bytes()
    parse = json.loads if fmt == "json" else ast.literal_eval
    assert parse(original.decode("utf-8")) == predictions

    with pytest.raises(ValueError, match="duplicate audio path"):
        write_submission_predictions(predictions, output, normalize_audio_paths=True, fmt=fmt)
    assert output.read_bytes() == original


@pytest.mark.parametrize(
    "paths",
    [
        ("set/theme.mid", "set__theme.mid"),
        ("piece.MID", "piece.midi"),
    ],
)
def test_task1_wave_cache_keeps_distinct_paths_and_reuses_renders(tmp_path, monkeypatch, paths):
    import pipeline

    monkeypatch.setattr(pipeline, "T1_AUDIO_CACHE_DIR", tmp_path)
    waves = {path: np.array([i], dtype=np.float32) for i, path in enumerate(paths)}
    rendered = []

    def render(path):
        rendered.append(path)
        return waves[path]

    monkeypatch.setattr(pipeline, "_render_midi_to_wave", render)
    for path in (*paths, *reversed(paths)):
        np.testing.assert_array_equal(pipeline._t1_get_wave(path), waves[path])
    assert rendered == list(paths)
