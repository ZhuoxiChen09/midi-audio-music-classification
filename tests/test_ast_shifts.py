from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("task", [1, 3])
def test_ast_inference_uses_center_and_both_time_directions(monkeypatch, task):
    import pipeline

    inputs = torch.arange(80).reshape(1, 40, 2)
    paths = ["sample"]
    seen = []

    class Recorder(torch.nn.Module):
        def forward(self, input_values):
            seen.append(input_values.clone())
            return SimpleNamespace(logits=torch.zeros(1, 2))

    monkeypatch.setattr(pipeline, "_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(pipeline, "_amp_enabled", lambda: False)
    monkeypatch.setattr(pipeline, "DataLoader", lambda *a, **kw: [{"input_values": inputs, "paths": paths}])
    if task == 1:
        monkeypatch.setattr(pipeline, "_t1_ast_load_resources", lambda n: (None, Recorder()))
        monkeypatch.setattr(pipeline, "_Task1ASTDataset", lambda *a, **kw: None)
        pipeline._predict_task1_ast_probs({"state": {}, "classes": ["a", "b"]}, paths)
    else:
        monkeypatch.setattr(pipeline, "_ast_load_resources", lambda: (None, Recorder()))
        monkeypatch.setattr(pipeline, "_ASTDataset", lambda *a, **kw: None)
        pipeline._predict_task3_ast_probs({"state": {}}, paths)

    assert len(seen) == 3
    for shift in (0, -2, 2):
        assert any(torch.equal(view, inputs.roll(shift, dims=1)) for view in seen)


def test_ast_shift_counts_and_fallbacks():
    from pipeline import _ast_time_shifts

    inputs = torch.empty(1, 100, 2)
    assert _ast_time_shifts(inputs, 0) == [0]
    assert _ast_time_shifts(inputs, 1) == [0]
    assert _ast_time_shifts(inputs, 2) == [-5, 0]
    assert _ast_time_shifts(inputs, 5) == [-10, -5, 0, 5, 10]
    assert _ast_time_shifts(inputs[0], 3) == [0]
