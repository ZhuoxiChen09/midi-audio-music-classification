import json
import subprocess
import sys
from pathlib import Path

import pytest

CONVERTER = Path(__file__).resolve().parents[1] / "scripts" / "to_json.py"


def convert(source, destination):
    return subprocess.run(
        [sys.executable, CONVERTER, source, destination],
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    ("literal", "message"),
    [
        ("{'a.mid': 1, 'a.mid': 2}", "duplicate"),
        ("{'clip.mp3': {'pop': 0.2, 'pop': 0.9}}", "duplicate"),
        ("{1: 0, '1': 1}", "string"),
        ("{('a.mid', 'b.mid'): True}", "string"),
        (r"{'a.mid': 1, '\x61.mid': 2}", "duplicate"),
        ("['a.mid']", "mapping"),
        ("{'broken':", "invalid"),
        ("{'clip.mp3': 1e999}", "invalid"),
    ],
)
def test_rejects_lossy_or_invalid_input_before_writing(tmp_path, literal, message):
    source = tmp_path / "input.txt"
    source.write_text(literal, encoding="utf-8")
    destination = tmp_path / "out.json"
    result = convert(source, destination)
    assert result.returncode == 2
    assert message in result.stderr
    assert "Traceback" not in result.stderr
    assert not destination.exists()
    assert source.read_text(encoding="utf-8") == literal


def test_converts_to_a_new_file_only(tmp_path):
    source = tmp_path / "input.txt"
    predictions = {"a.mp3": {"pop": 0.5}, "b.mp3": {"pop": 0.3}}
    source.write_text(repr(predictions), encoding="utf-8")
    destination = tmp_path / "out.json"
    result = convert(source, destination)
    assert result.returncode == 0, result.stderr
    assert json.loads(destination.read_text(encoding="utf-8")) == predictions

    source.write_text("{}", encoding="utf-8")
    assert convert(source, destination).returncode == 2
    assert json.loads(destination.read_text(encoding="utf-8")) == predictions
    assert convert(source, source).returncode == 2
    assert source.read_text(encoding="utf-8") == "{}"
