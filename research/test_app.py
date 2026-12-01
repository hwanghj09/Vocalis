from io import BytesIO

import numpy as np
import pytest
import soundfile
from fastapi.testclient import TestClient

from .app import app

client = TestClient(app)


@pytest.mark.parametrize("format", ["WAV", "FLAC", "OGG"])
def test_local_analysis(format):
    data = BytesIO()
    soundfile.write(data, 0.2 * np.sin(2 * np.pi * 193 * np.arange(16000) / 16000), 16000, format=format)
    response = client.post("/analyze?seconds=5", content=data.getvalue())
    assert response.status_code == 200
    result = response.json()
    assert result["duration"] == 1
    assert abs(result["f0"]["value"] - 193) < 1
    assert result["voiced"] > 0.95
    assert len(result["welch"]["frequencyHz"]) == 513


def test_invalid_audio():
    assert client.post("/analyze", content=b"bad input").status_code == 422


def test_save_recover_and_delete(tmp_path, monkeypatch):
    path = tmp_path / "vocalis.sqlite3"
    monkeypatch.setenv("VOCALIS_DB", str(path))
    assert client.get("/health").json()["audioRetention"] == "none"
    run = {"title": "FDTD reference", "conditions": {"length_cm": 17}, "rows": [{"mode": 1, "Hz": 504.41}], "consent": False}
    created = client.post("/runs", json=run)
    assert created.status_code == 201
    url = "/runs/" + created.json()["id"]
    assert client.get(url).json()["rows"] == run["rows"]
    assert client.delete(url).status_code == 200
    assert client.get(url).status_code == 404
