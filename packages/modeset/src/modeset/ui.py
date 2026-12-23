"""Local browser interface for the modeset command line."""

from __future__ import annotations

import json
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from modeset.check import check_delivery
from modeset.couple import (
    bset_pairs_from_index_map,
    check_coupled_deliveries,
    couple_deliveries,
    load_bset_map,
    write_coupled_delivery,
)
from modeset.delivery import Delivery, read_delivery
from modeset.inspect import (
    inspect_coupled_model,
    inspect_reduced_model,
    inspect_summary,
    load_inspection_model,
    probe_coupled_model,
    probe_reduced_model,
    probe_summary,
    write_inspection,
    write_probe,
)
from modeset.reduce import load_residual_interface_basis, nearest_bset_patch, reduce_bset, write_reduced_delivery
from modeset.solve import (
    expand_solution,
    find_load_point,
    model_kind,
    read_coupled_model,
    read_reduced_model,
    recover_expanded,
    recover_summary,
    resolve_coupled_load,
    solve_coupled_model,
    solve_reduced_model,
    write_expanded,
    write_recovered,
    write_solve_result,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
COMMANDS = ("reduce", "couple", "solve", "expand", "recover", "modal", "contribution")


def jsonable(value):
    """Convert NumPy values into JSON-safe Python objects."""
    if isinstance(value, np.ndarray):
        if np.iscomplexobj(value):
            flat = np.asarray(value).reshape(-1)
            return [
                {"real": float(np.real(item)), "imag": float(np.imag(item)), "mag": float(np.abs(item))}
                for item in flat
            ]
        return [float(item) for item in np.asarray(value, dtype=float).reshape(-1)]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _as_path(raw) -> Path | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    return Path(text).expanduser()


def _as_int(raw, default=None):
    if raw is None or raw == "":
        return default
    return int(raw)


def _as_float(raw, default=None):
    if raw is None or raw == "":
        return default
    return float(raw)


def _as_bool(raw) -> bool:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return False
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _parse_keep_grid(values, delivery: Delivery) -> list[tuple[int, int]]:
    kept: list[tuple[int, int]] = []
    components = sorted({int(item["component"]) for item in delivery.bset})
    for raw in values or []:
        text = str(raw).strip()
        if not text:
            continue
        if "." in text:
            grid_text, component_text = text.split(".", 1)
            kept.append((int(grid_text), int(component_text)))
            continue
        grid = int(text)
        for component in components:
            kept.append((grid, component))
    return kept


def _keep_physical(payload: dict, delivery: Delivery) -> list[tuple[int, int]]:
    kept = _parse_keep_grid(payload.get("keep_grid") or [], delivery)
    patch_grids = payload.get("patch_grids")
    if patch_grids is None or patch_grids == "":
        patch_grids = delivery.default_patch_grids
    else:
        patch_grids = int(patch_grids)
    if patch_grids:
        origin = _as_int(payload.get("patch_origin"))
        kept.extend(nearest_bset_patch(delivery, int(patch_grids), origin_grid=origin))
    return kept


def _load_residual(payload: dict, delivery: Delivery) -> str | None:
    raw = payload.get("load_residual")
    if raw is None or raw == "":
        return delivery.default_load_residual
    if str(raw).lower() in {"none", "off", "0"}:
        return None
    return str(raw)


def _delivery_roots(start: Path) -> list[Path]:
    roots = []
    current = start.resolve()
    for _ in range(6):
        candidate = current / "data" / "craig_bampton_deliveries"
        if candidate.is_dir():
            roots.append(candidate)
            break
        if current.parent == current:
            break
        current = current.parent
    return roots


def list_deliveries(start: Path | None = None) -> list[dict]:
    found = []
    seen = set()
    for root in _delivery_roots(start or Path.cwd()):
        for path in sorted(root.iterdir()):
            if not path.is_dir() or not (path / "identity.json").exists():
                continue
            key = str(path.resolve())
            if key in seen:
                continue
            seen.add(key)
            identity = json.loads((path / "identity.json").read_text())
            found.append(
                {
                    "name": path.name,
                    "path": key,
                    "source": identity.get("source", ""),
                    "load_points": identity.get("load_points", []),
                    "default_patch_grids": identity.get("default_patch_grids"),
                }
            )
    return found


def describe_delivery(path: Path) -> dict:
    delivery = read_delivery(path)
    return {
        "path": str(path.resolve()),
        "source": delivery.source,
        "craig_bampton_dof": delivery.ndof,
        "bset": delivery.n_bset,
        "qset": delivery.n_qset,
        "default_patch_grids": delivery.default_patch_grids,
        "default_load_residual": delivery.default_load_residual,
        "has_displacement_otm": delivery.displacement_otm is not None,
        "has_force_ltm": delivery.force_ltm is not None
        or (delivery.force_ltm_a is not None and delivery.force_ltm_d is not None),
        "load_points": [
            {"name": point.name, "grid": point.grid, "component": point.component, "where": point.where}
            for point in delivery.load_points
        ],
        "bset_preview": [
            {"index": index, "grid": int(item["grid"]), "component": int(item["component"])}
            for index, item in enumerate(delivery.bset[:12])
        ],
    }


def _bset_table(delivery: Delivery | None, values) -> list[dict]:
    array = np.asarray(values).reshape(-1)
    rows = []
    for index, item in enumerate(array):
        row = {"index": index, "mag": float(np.abs(item))}
        if np.iscomplexobj(array):
            row["real"] = float(np.real(item))
            row["imag"] = float(np.imag(item))
        else:
            row["real"] = float(item)
            row["imag"] = 0.0
        if delivery is not None and index < len(delivery.bset):
            row["grid"] = int(delivery.bset[index]["grid"])
            row["component"] = int(delivery.bset[index]["component"])
        rows.append(row)
    return rows


def _force_table(values) -> list[dict]:
    array = np.asarray(values).reshape(-1)
    rows = []
    for index, item in enumerate(array):
        rows.append(
            {
                "index": index,
                "real": float(np.real(item)),
                "imag": float(np.imag(item)) if np.iscomplexobj(array) else 0.0,
                "mag": float(np.abs(item)),
            }
        )
    return rows


class Session:
    """Working directories and the current reduced or coupled model."""

    def __init__(self, workdir: Path):
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.model: Path | None = None
        self.kind: str | None = None
        self.delivery: Path | None = None
        self.left: Path | None = None
        self.right: Path | None = None
        self.solve_dir: Path | None = None
        self.expand_dir: Path | None = None
        self.recover_dir: Path | None = None
        self.last: dict = {}

    def snapshot(self) -> dict:
        return {
            "workdir": str(self.workdir),
            "model": None if self.model is None else str(self.model),
            "kind": self.kind,
            "delivery": None if self.delivery is None else str(self.delivery),
            "left": None if self.left is None else str(self.left),
            "right": None if self.right is None else str(self.right),
            "solve": None if self.solve_dir is None else str(self.solve_dir),
            "expand": None if self.expand_dir is None else str(self.expand_dir),
            "recover": None if self.recover_dir is None else str(self.recover_dir),
            "commands": list(COMMANDS),
            "last": self.last,
        }

    def _out(self, name: str) -> Path:
        path = self.workdir / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def reduce(self, payload: dict) -> dict:
        delivery_path = _as_path(payload.get("delivery"))
        if delivery_path is None:
            raise ValueError("reduce needs a delivery directory")
        modes = _as_int(payload.get("modes"))
        if modes is None:
            raise ValueError("reduce needs --modes")
        delivery = read_delivery(delivery_path)
        load_residual = _load_residual(payload, delivery)
        basis = None if not load_residual else load_residual_interface_basis(delivery, modes, load_residual=load_residual)
        reduced = reduce_bset(
            delivery,
            modes,
            keep_physical=_keep_physical(payload, delivery) or None,
            basis=basis,
        )
        out = self._out("reduced")
        write_reduced_delivery(delivery, reduced, out)
        result = {
            "command": "reduce",
            "delivery": str(delivery_path),
            "craig_bampton_dof": delivery.ndof,
            "bset": delivery.n_bset,
            "qset": delivery.n_qset,
            "interface_modes": reduced.n_interface_kept,
            "reduced_dof": reduced.ndof,
            "physical_bset": delivery.n_bset,
            "out": str(out),
            "check": None,
        }
        if _as_bool(payload.get("check")):
            report = check_delivery(
                delivery,
                modes,
                cutoff_hz=_as_float(payload.get("cutoff")),
                loss=_as_float(payload.get("loss"), 0.02),
                keep_physical=_parse_keep_grid(payload.get("keep_grid") or [], delivery) or None,
                patch_grids=_as_int(payload.get("patch_grids")),
                patch_origin=_as_int(payload.get("patch_origin")),
                load_residual=load_residual,
            )
            result["check"] = {
                "passed": report.passed,
                "reduced_dof": report.reduced_dof,
                "cases": [{"name": case.name, "passed": case.passed} for case in report.cases],
            }
        self.model = out
        self.kind = "reduced"
        self.delivery = delivery_path.resolve()
        self.left = None
        self.right = None
        self.solve_dir = None
        self.expand_dir = None
        self.recover_dir = None
        self.last = result
        return result

    def couple(self, payload: dict) -> dict:
        left_path = _as_path(payload.get("left"))
        right_path = _as_path(payload.get("right"))
        modes = _as_int(payload.get("modes"))
        if left_path is None or right_path is None:
            raise ValueError("couple needs left and right delivery directories")
        if modes is None:
            raise ValueError("couple needs --modes")
        left = read_delivery(left_path)
        right = read_delivery(right_path)
        map_path = _as_path(payload.get("bset_map"))
        bset_map = None if map_path is None else load_bset_map(map_path)
        coupled = couple_deliveries(left, right, modes, bset_map)
        out = self._out("coupled")
        write_coupled_delivery(coupled, out)
        result = {
            "command": "couple",
            "left": str(left_path),
            "right": str(right_path),
            "physical_bset": coupled.physical.n_bset,
            "interface_modes": coupled.n_interface_kept,
            "craig_bampton_dof": coupled.physical.ndof,
            "reduced_dof": coupled.ndof,
            "reduced_below_full_bset": coupled.n_interface_kept < coupled.physical.n_bset,
            "out": str(out),
            "check": None,
        }
        if _as_bool(payload.get("check")):
            report = check_coupled_deliveries(left, right, modes, bset_map)
            result["check"] = {
                "passed": report["passed"],
                "reduced_dof": report["reduced_dof"],
                "max_frequency_error": report["max_frequency_error"],
                "bset_displacement_relative_error": report["bset_displacement_relative_error"],
                "left_force_relative_error": report["left_force_relative_error"],
                "right_force_relative_error": report["right_force_relative_error"],
            }
        self.model = out
        self.kind = "coupled"
        self.delivery = None
        self.left = left_path.resolve()
        self.right = right_path.resolve()
        self.solve_dir = None
        self.expand_dir = None
        self.recover_dir = None
        self.last = result
        return result

    def _model_path(self, payload: dict) -> Path:
        path = _as_path(payload.get("model")) or self.model
        if path is None:
            raise ValueError("reduce or couple a model first, or pass a model directory")
        return path

    def solve(self, payload: dict) -> dict:
        model = self._model_path(payload)
        static = _as_bool(payload.get("static"))
        freq = _as_float(payload.get("freq"))
        if static and freq is not None:
            raise ValueError("pass either static or freq")
        if not static and freq is None:
            raise ValueError("solve needs freq or static")
        loss = _as_float(payload.get("loss"), 0.02)
        amplitude = _as_float(payload.get("amplitude"), 1.0)
        kind = model_kind(model)
        load_point = payload.get("load_point") or None
        grid = _as_int(payload.get("grid"))
        component = _as_int(payload.get("component"))
        side = payload.get("side") or None
        if kind == "coupled":
            coupled = read_coupled_model(
                model,
                left_path=_as_path(payload.get("left")) or self.left,
                right_path=_as_path(payload.get("right")) or self.right,
            )
            used_side, point = resolve_coupled_load(
                coupled,
                name=load_point,
                grid=grid,
                component=component,
                side=side,
            )
            solved = solve_coupled_model(
                coupled,
                point,
                side=used_side,
                freq_hz=freq,
                loss=loss,
                static=static,
                amplitude=amplitude,
                model=str(model),
            )
        elif kind == "reduced":
            delivery, reduced = read_reduced_model(
                model,
                delivery_path=_as_path(payload.get("delivery")) or self.delivery,
            )
            point = find_load_point(delivery, load_point, grid, component)
            solved = solve_reduced_model(
                delivery,
                reduced,
                point,
                freq_hz=freq,
                loss=loss,
                static=static,
                amplitude=amplitude,
                model=str(model),
            )
        else:
            raise ValueError("solve needs a directory written by reduce or couple")
        out = self._out("solve")
        write_solve_result(solved, out, model)
        result = {"command": "solve", **solved.summary(), "out": str(out)}
        self.model = model
        self.kind = kind
        self.solve_dir = out
        self.expand_dir = None
        self.recover_dir = None
        self.last = result
        return result

    def expand(self, payload: dict) -> dict:
        source = _as_path(payload.get("solution")) or self.solve_dir
        if source is None:
            raise ValueError("expand needs a solve directory")
        expanded = expand_solution(
            source,
            delivery_path=_as_path(payload.get("delivery")) or self.delivery,
            left_path=_as_path(payload.get("left")) or self.left,
            right_path=_as_path(payload.get("right")) or self.right,
        )
        out = self._out("expand")
        write_expanded(expanded, out)
        delivery = None
        if expanded["kind"] == "reduced":
            delivery = read_delivery(expanded["delivery"])
        elif self.left is not None:
            delivery = read_delivery(self.left)
        result = {
            "command": "expand",
            "kind": expanded["kind"],
            "physical_bset": expanded["physical_bset"],
            "bset_norm": expanded["bset_norm"],
            "bset": _bset_table(delivery, expanded["bset"]),
            "out": str(out),
        }
        self.expand_dir = out
        self.last = result
        return result

    def recover(self, payload: dict) -> dict:
        source = _as_path(payload.get("result")) or self.expand_dir or self.solve_dir
        if source is None:
            raise ValueError("recover needs an expand or solve directory")
        recovered = recover_expanded(
            source,
            delivery_path=_as_path(payload.get("delivery")) or self.delivery,
            left_path=_as_path(payload.get("left")) or self.left,
            right_path=_as_path(payload.get("right")) or self.right,
        )
        out = self._out("recover")
        write_recovered(recovered, out)
        summary = recover_summary(recovered)
        result = {"command": "recover", **summary, "out": str(out)}
        if recovered["kind"] == "coupled":
            left = read_delivery(self.left) if self.left else None
            result["bset"] = _bset_table(left, recovered["bset"])
            result["left_force"] = _force_table(recovered["left_force"])
            result["right_force"] = _force_table(recovered["right_force"])
        else:
            delivery = read_delivery(recovered["delivery"]) if recovered.get("delivery") else None
            result["bset"] = _bset_table(delivery, recovered["bset"])
            if "force" in recovered:
                result["force"] = _force_table(recovered["force"])
            if "force_error" in recovered:
                result["force_error"] = recovered["force_error"]
        self.recover_dir = out
        self.last = result
        return result

    def _load_modal_target(self, payload: dict) -> tuple[str, dict]:
        models = payload.get("models")
        if models:
            paths = [Path(item) for item in models]
        elif payload.get("left") and payload.get("right") and not payload.get("model") and self.model is None:
            paths = [Path(payload["left"]), Path(payload["right"])]
        elif _as_path(payload.get("model")) is not None or self.model is not None:
            paths = [self._model_path(payload)]
        elif payload.get("delivery"):
            paths = [Path(payload["delivery"])]
        else:
            raise ValueError("modal and contribution need a model, a delivery, or two deliveries")
        map_path = _as_path(payload.get("bset_map"))
        return load_inspection_model(
            paths,
            n_keep=_as_int(payload.get("modes")),
            bset_map=None if map_path is None else load_bset_map(map_path),
            delivery_path=_as_path(payload.get("delivery_path")) or self.delivery,
            left_path=_as_path(payload.get("left_path")) or self.left,
            right_path=_as_path(payload.get("right_path")) or self.right,
        )

    def _optional_check(self, payload: dict, kind: str, loaded: dict) -> dict | None:
        if not _as_bool(payload.get("check")):
            return None
        loss = _as_float(payload.get("loss"), 0.02)
        if kind == "coupled":
            coupled = loaded["coupled"]
            pairs = [
                pair.as_dict()
                for pair in bset_pairs_from_index_map(
                    coupled.physical.left,
                    coupled.physical.right,
                    coupled.physical.bset_map,
                )
            ]
            report = check_coupled_deliveries(
                coupled.physical.left,
                coupled.physical.right,
                coupled.n_interface_kept,
                pairs,
            )
            return {"passed": report["passed"], "reduced_dof": report["reduced_dof"]}
        delivery = loaded["delivery"]
        reduced = loaded["reduced"]
        keep_physical = [
            (int(delivery.bset[int(index)]["grid"]), int(delivery.bset[int(index)]["component"]))
            for index in reduced.kept_physical_indices
        ]
        report = check_delivery(
            delivery,
            reduced.n_interface_kept,
            loss=loss,
            keep_physical=keep_physical or None,
            patch_grids=0,
        )
        return {"passed": report.passed, "reduced_dof": report.reduced_dof}

    def modal(self, payload: dict) -> dict:
        kind, loaded = self._load_modal_target(payload)
        loss = _as_float(payload.get("loss"), 0.02)
        mode = _as_int(payload.get("mode"))
        if kind == "coupled":
            report = inspect_coupled_model(loaded["coupled"], loss=loss, mode=mode, model=loaded["model"])
        else:
            report = inspect_reduced_model(
                loaded["delivery"],
                loaded["reduced"],
                loss=loss,
                mode=mode,
                model=loaded["model"],
            )
        out = self._out("modal")
        write_inspection(report, out)
        summary = inspect_summary(report)
        result = {"command": "modal", **summary, "out": str(out), "check": self._optional_check(payload, kind, loaded)}
        if "shape" in report:
            recovered = report["shape"]["recovered"]
            shape = {key: value for key, value in report["shape"].items() if key != "recovered"}
            if kind == "coupled":
                left = loaded["coupled"].physical.left
                shape["bset"] = _bset_table(left, recovered["bset"])
                shape["left_force"] = _force_table(recovered["left_force"])
                shape["right_force"] = _force_table(recovered["right_force"])
            else:
                shape["bset"] = _bset_table(loaded["delivery"], recovered["bset"])
                if "force" in recovered:
                    shape["force"] = _force_table(recovered["force"])
            result["shape"] = shape
        if kind == "reduced":
            self.kind = "reduced"
            if Path(loaded["model"]).is_dir() and (Path(loaded["model"]) / "reduced.op4").exists():
                self.model = Path(loaded["model"])
        else:
            self.kind = "coupled"
            if Path(str(loaded["model"]).split(" + ")[0]).is_dir() and (Path(loaded["model"]) / "coupled.op4").exists():
                self.model = Path(loaded["model"])
        self.last = result
        return result

    def contribution(self, payload: dict) -> dict:
        static = _as_bool(payload.get("static"))
        freq = _as_float(payload.get("freq"))
        if static and freq is not None:
            raise ValueError("pass either static or freq")
        if not static and freq is None:
            raise ValueError("contribution needs freq or static")
        kind, loaded = self._load_modal_target(payload)
        loss = _as_float(payload.get("loss"), 0.02)
        amplitude = _as_float(payload.get("amplitude"), 1.0)
        load_point = payload.get("load_point") or None
        grid = _as_int(payload.get("grid"))
        component = _as_int(payload.get("component"))
        side = payload.get("side") or None
        if kind == "coupled":
            coupled = loaded["coupled"]
            used_side, point = resolve_coupled_load(
                coupled,
                name=load_point,
                grid=grid,
                component=component,
                side=side,
            )
            report = probe_coupled_model(
                coupled,
                point,
                side=used_side,
                freq_hz=freq,
                loss=loss,
                static=static,
                amplitude=amplitude,
                model=loaded["model"],
            )
        else:
            delivery = loaded["delivery"]
            point = find_load_point(delivery, load_point, grid, component)
            report = probe_reduced_model(
                delivery,
                loaded["reduced"],
                point,
                freq_hz=freq,
                loss=loss,
                static=static,
                amplitude=amplitude,
                model=loaded["model"],
            )
        out = self._out("contribution")
        write_probe(report, out)
        summary = probe_summary(report)
        result = {
            "command": "contribution",
            **summary,
            "out": str(out),
            "check": self._optional_check(payload, kind, loaded),
        }
        if kind == "coupled":
            result["bset"] = _bset_table(loaded["coupled"].physical.left, report["bset"])
            result["left_force"] = _force_table(report["left_force"])
            result["right_force"] = _force_table(report["right_force"])
        else:
            result["bset"] = _bset_table(loaded["delivery"], report["bset"])
            if "force" in report:
                result["force"] = _force_table(report["force"])
        self.last = result
        return result


def make_handler(session: Session, start: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A003
            return

        def _send(self, code: int, body, content_type: str = "application/json") -> None:
            if isinstance(body, (dict, list)):
                payload = json.dumps(jsonable(body), indent=2).encode("utf-8")
            elif isinstance(body, bytes):
                payload = body
            else:
                payload = str(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            if not raw:
                return {}
            return json.loads(raw.decode("utf-8"))

        def do_GET(self):  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path in {"/", "/index.html"}:
                self._send(200, (STATIC_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
                return
            if parsed.path.startswith("/static/"):
                name = Path(parsed.path).name
                target = STATIC_DIR / name
                if not target.is_file():
                    self._send(404, {"error": "not found"})
                    return
                types = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8"}
                self._send(200, target.read_bytes(), types.get(target.suffix, "application/octet-stream"))
                return
            if parsed.path == "/api/session":
                self._send(200, session.snapshot())
                return
            if parsed.path == "/api/deliveries":
                self._send(200, {"deliveries": list_deliveries(start)})
                return
            if parsed.path == "/api/delivery":
                query = parse_qs(parsed.query)
                path = _as_path((query.get("path") or [""])[0])
                if path is None:
                    self._send(400, {"error": "path is required"})
                    return
                try:
                    self._send(200, describe_delivery(path))
                except Exception as exc:  # noqa: BLE001
                    self._send(400, {"error": str(exc)})
                return
            self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            parsed = urlparse(self.path)
            routes = {
                "/api/reduce": session.reduce,
                "/api/couple": session.couple,
                "/api/solve": session.solve,
                "/api/expand": session.expand,
                "/api/recover": session.recover,
                "/api/modal": session.modal,
                "/api/contribution": session.contribution,
            }
            handler = routes.get(parsed.path)
            if handler is None:
                self._send(404, {"error": "not found"})
                return
            try:
                payload = self._read_json()
                with session.lock:
                    result = handler(payload)
                    snapshot = session.snapshot()
                self._send(200, {"ok": True, "result": result, "session": snapshot})
            except Exception as exc:  # noqa: BLE001
                self._send(400, {"ok": False, "error": str(exc)})

    return Handler


def serve_ui(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    workdir: str | Path | None = None,
    start: str | Path | None = None,
) -> ThreadingHTTPServer:
    directory = Path(workdir) if workdir is not None else Path(tempfile.mkdtemp(prefix="modeset-ui-"))
    session = Session(directory)
    server = ThreadingHTTPServer((host, int(port)), make_handler(session, Path(start or Path.cwd())))
    server.session = session  # type: ignore[attr-defined]
    return server


def run_ui(*, host: str = "127.0.0.1", port: int = 8765, workdir: str | Path | None = None) -> int:
    server = serve_ui(host=host, port=port, workdir=workdir)
    bound_host, bound_port = server.server_address[:2]
    print(f"modeset ui  http://{bound_host}:{bound_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
    return 0
