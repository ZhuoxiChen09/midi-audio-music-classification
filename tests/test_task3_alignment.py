import ast

import numpy as np
import pytest

import pipeline


@pytest.fixture
def task3_output(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "_read_task3_test", lambda: ["a.wav", "b.wav"])
    monkeypatch.setattr(pipeline, "train_task3_ast", lambda **kwargs: {})
    output = tmp_path / "predictions.json"
    output.write_bytes(b"previous results")
    return output


@pytest.mark.parametrize(
    "paths, rows",
    [
        (["a.wav", "unexpected.wav"], 2),
        (["a.wav", "a.wav"], 2),
        (["a.wav"], 1),
        (["a.wav", "b.wav"], 1),
        (["a.wav", "b.wav", "extra.wav"], 3),
    ],
)
def test_incomplete_or_ambiguous_ast_results_preserve_output(task3_output, monkeypatch, paths, rows):
    scores = np.ones((rows, len(pipeline.TAGS)))
    monkeypatch.setattr(pipeline, "_predict_task3_ast_probs", lambda *_: (scores, paths))
    with pytest.raises(ValueError, match="AST"):
        pipeline.run3_v2(skip_resnet=True, out_path=str(task3_output))
    assert task3_output.read_bytes() == b"previous results"


def test_duplicate_test_paths_stop_before_training(task3_output, monkeypatch):
    monkeypatch.setattr(pipeline, "_read_task3_test", lambda: ["a.wav", "a.wav"])
    monkeypatch.setattr(pipeline, "train_task3_ast", lambda **kwargs: pytest.fail("started training"))
    with pytest.raises(ValueError, match="duplicate"):
        pipeline.run3_v2(skip_resnet=True, out_path=str(task3_output))
    assert task3_output.read_bytes() == b"previous results"


def test_reordered_ast_results_follow_test_paths(task3_output, monkeypatch):
    scores = np.repeat([[0.75], [0.25]], len(pipeline.TAGS), axis=1)
    monkeypatch.setattr(pipeline, "_predict_task3_ast_probs", lambda *_: (scores, ["b.wav", "a.wav"]))
    pipeline.run3_v2(skip_resnet=True, out_path=str(task3_output))
    result = ast.literal_eval(task3_output.read_text(encoding="utf-8"))
    assert list(result) == ["a.wav", "b.wav"]
    assert result["a.wav"] == dict.fromkeys(pipeline.TAGS, 0.25)
    assert result["b.wav"] == dict.fromkeys(pipeline.TAGS, 0.75)


@pytest.mark.parametrize(
    "weights",
    [(0, 0), (-1, 2), (2, -1), (float("nan"), 1), (1, float("inf")), (1e308, 1e308)],
)
def test_invalid_blend_weights_stop_before_training(task3_output, monkeypatch, weights):
    monkeypatch.setattr(pipeline, "train_task3_ast", lambda **kwargs: pytest.fail("started training"))
    with pytest.raises(ValueError, match="weights"):
        pipeline.run3_v2(ast_weight=weights[0], resnet_weight=weights[1], out_path=str(task3_output))
    assert task3_output.read_bytes() == b"previous results"


@pytest.mark.parametrize(
    "ast_weight, resnet_weight, expected",
    [(3, 1, 0.625), (0, 1, 0.25), (1, 0, 0.75)],
)
def test_blend_normalizes_relative_weights(task3_output, monkeypatch, ast_weight, resnet_weight, expected):
    shape = (2, len(pipeline.TAGS))
    monkeypatch.setattr(pipeline, "_predict_task3_ast_probs", lambda _, paths: (np.full(shape, 0.75), paths))
    monkeypatch.setattr(pipeline, "_predict_task3_resnet_probs", lambda paths, **kw: (np.full(shape, 0.25), paths))
    pipeline.run3_v2(ast_weight=ast_weight, resnet_weight=resnet_weight, out_path=str(task3_output))
    result = ast.literal_eval(task3_output.read_text(encoding="utf-8"))
    assert result == {path: dict.fromkeys(pipeline.TAGS, expected) for path in ("a.wav", "b.wav")}
