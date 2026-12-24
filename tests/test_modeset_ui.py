"""Interactive interface for reduce, couple, solve, recover, modal, and contribution."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from modeset.cli import main
from modeset.ui import serve_ui

ROOT = Path(__file__).resolve().parents[1]
OUTBOARD = ROOT / "data" / "craig_bampton_deliveries" / "pyyeti_outboard"
PLATE1 = ROOT / "data" / "craig_bampton_deliveries" / "plate1_cb"
PLATE2 = ROOT / "data" / "craig_bampton_deliveries" / "plate2_cb"


def _get(url: str):
    with urlopen(url) as response:
        body = response.read()
        content_type = response.headers.get("Content-Type", "")
        if "json" in content_type:
            return json.loads(body.decode("utf-8"))
        return body.decode("utf-8")


def _post(url: str, payload: dict):
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        return json.loads(exc.read().decode("utf-8"))


def test_cli_help_lists_ui_modal_and_contribution(capsys):
    try:
        main(["--help"])
    except SystemExit as exc:
        assert exc.code == 0
    text = capsys.readouterr().out
    assert "modal" in text
    assert "contribution" in text
    assert "ui" in text
    assert "inspect" not in text
    assert "probe" not in text


def test_ui_serves_page_and_runs_reduced_and_coupled_workflow(tmp_path):
    server = serve_ui(host="127.0.0.1", port=0, workdir=tmp_path / "ui", start=ROOT)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    base = f"http://{host}:{port}"
    try:
        page = _get(base + "/")
        assert "modeset" in page
        for label in ("Modes", "Response", "Interface modes", "Damping", "Component A", "Component C"):
            assert label in page
        assert "inspect" not in page
        assert "probe" not in page
        assert ">reduce<" not in page
        assert "Left" not in page
        assert "Loss" not in page

        deliveries = _get(base + "/api/deliveries")
        names = {item["name"] for item in deliveries["deliveries"]}
        assert "pyyeti_outboard" in names
        assert "plate1_cb" in names

        reduced = _post(
            base + "/api/reduce",
            {"delivery": str(OUTBOARD), "modes": 6, "check": False},
        )
        assert reduced["ok"] is True
        assert reduced["result"]["physical_bset"] == 24
        assert reduced["result"]["check"] is None

        solved = _post(base + "/api/solve", {"freq": 20, "load_point": "boundary", "loss": 0.02})
        assert solved["ok"] is True
        expanded = _post(base + "/api/expand", {})
        assert expanded["result"]["physical_bset"] == 24
        recovered = _post(base + "/api/recover", {})
        assert recovered["result"]["physical_bset"] == 24
        assert recovered["result"]["force_norm"] > 0.0
        assert recovered["result"]["force"]

        modal = _post(base + "/api/modal", {"mode": 1, "loss": 0.02})
        assert modal["result"]["physical_bset"] == 24
        assert modal["result"]["damping_ratio"] == 0.01
        assert modal["result"]["mass_fraction_sum"]
        assert modal["result"]["shape"]["force_norm"] > 0.0
        assert modal["result"]["shape"]["bset"]
        assert modal["result"]["check"] is None

        contribution = _post(
            base + "/api/contribution",
            {"freq": 20, "load_point": "boundary", "loss": 0.02},
        )
        assert contribution["result"]["reconstruction_error"] < 1.0e-10
        assert contribution["result"]["force_norm"] > 0.0
        assert contribution["result"]["physical_bset"] == 24
        assert abs(sum(row["force_fraction"] for row in contribution["result"]["modes"]) - 1.0) < 1.0e-8

        coupled = _post(
            base + "/api/couple",
            {"left": str(PLATE1), "right": str(PLATE2), "modes": 13, "check": False},
        )
        assert coupled["result"]["physical_bset"] == 34
        assert coupled["result"]["reduced_below_full_bset"] is True
        coupled_modal = _post(base + "/api/modal", {"mode": 1})
        assert coupled_modal["result"]["shape"]["left_force_norm"] > 0.0
        assert coupled_modal["result"]["shape"]["right_force_norm"] > 0.0
        coupled_contribution = _post(
            base + "/api/contribution",
            {"freq": 400, "load_point": "tip", "side": "right"},
        )
        assert coupled_contribution["result"]["left_force_norm"] > 0.0
        assert coupled_contribution["result"]["right_force_norm"] > 0.0
        _post(base + "/api/solve", {"freq": 400, "load_point": "tip", "side": "right"})
        _post(base + "/api/expand", {})
        coupled_recover = _post(base + "/api/recover", {})
        assert coupled_recover["result"]["physical_bset"] == 34
        assert coupled_recover["result"]["left_force_norm"] > 0.0
        assert coupled_recover["result"]["right_force_norm"] > 0.0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
