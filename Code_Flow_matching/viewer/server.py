"""Serve local RNA refinement evaluations or import a downloaded evaluation archive."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import filecmp
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tempfile
from urllib.parse import unquote, urlsplit

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parent / "evaluation"
DEFAULT_REPORTS_DIR = HERE.parent.parent / "reports" / "phase6_prep"
MANIFEST = "viewer_manifest.json"
METRICS = ("lddt", "tm_score", "gdt_ts", "c3_rmsd_a")
RESULT_FILES = (MANIFEST, "summary.tsv", "paired_metrics.tsv", "export_settings.json")
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/molecule.js": ("molecule.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/vendor/ngl.js": ("vendor/ngl.js", "text/javascript; charset=utf-8"),
    "/vendor/NGL-LICENSE.txt": ("vendor/NGL-LICENSE.txt", "text/plain; charset=utf-8"),
}


def cif_routes(data):
    routes = set()
    for target in data["targets"]:
        for filename in target["structures"].values():
            if not isinstance(filename, str):
                raise ValueError("A structure path must be text")
            path = PurePosixPath(filename)
            if path.parts[:1] != ("structures",) or ".." in path.parts or path.suffix.lower() not in {".cif", ".mmcif"}:
                raise ValueError(f"Invalid structure path {filename}")
            routes.add(path.as_posix())
    return routes


def manifest_data(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or not data.get("models") or not data.get("targets"):
        raise ValueError(f"Unsupported or empty viewer manifest {path}")
    return data


def load_catalog(root):
    runs = {}
    issues = []
    for marker in sorted(root.glob(f"*/{MANIFEST}"), reverse=True):
        run = marker.parent.name
        if not RUN_ID.fullmatch(run):
            continue
        try:
            data = manifest_data(marker)
            routes = cif_routes(data)
            missing = [name for name in routes if not (marker.parent / name).is_file()]
            if missing:
                raise ValueError(f"{len(missing)} missing structures, including {sorted(missing)[0]}")
        except (ValueError, OSError, KeyError, TypeError) as error:
            issues.append({"run": run, "reason": str(error)})
            continue
        target_counts = {split: sum(row.get("split") == split for row in data["targets"])
                         for split in sorted({row["split"] for row in data["targets"]})}
        runs[run] = Run(marker.parent, data, routes, target_counts)
    return runs, issues


@dataclass(frozen=True)
class Run:
    path: Path
    manifest: dict
    routes: set[str]
    counts: dict[str, int]

    def catalog_item(self):
        return dict(id=self.path.name, counts=self.counts, openstructure_version=self.manifest.get("openstructure_version"),
                    models=list(self.manifest["models"]))


def import_archive(archive_path, root):
    """Stage allow-listed files, check paths and publish the manifest last."""
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:*") as archive:
        members = {}
        for member in archive.getmembers():
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unsafe archive path {member.name}")
            if not member.isfile():
                continue
            name = path.as_posix()
            if name in members:
                raise ValueError(f"Duplicate archive member {name}")
            members[name] = member
        markers = [name for name in members if PurePosixPath(name).name == MANIFEST]
        if len(markers) != 1:
            raise ValueError("Expected one viewer_manifest.json in the evaluation archive")
        marker = PurePosixPath(markers[0])
        prefix = marker.parent
        run_id = prefix.name if prefix != PurePosixPath(".") else archive_path.name.removesuffix(".tar.gz").removesuffix(".tar")
        if not RUN_ID.fullmatch(run_id):
            raise ValueError(f"Invalid run directory name {run_id}")
        destination = root / run_id
        if destination.is_symlink():
            raise ValueError(f"Run destination is a symlink {destination}")
        data = json.load(archive.extractfile(members[marker.as_posix()]))
        if data.get("schema_version") != 1 or not data.get("targets") or not data.get("models"):
            raise ValueError("Unsupported or empty viewer manifest")
        routes = cif_routes(data)
        needed = routes | {MANIFEST}
        missing = sorted(name for name in needed if (prefix / name).as_posix() not in members)
        if missing:
            raise ValueError(f"Missing {len(missing)} structure files, including {missing[0]}")
        needed.update(name for name in RESULT_FILES if (prefix / name).as_posix() in members)
        selected = {(prefix / name).as_posix(): name for name in needed}
        with tempfile.TemporaryDirectory(prefix=".viewer_import_", dir=root) as temp:
            staging = Path(temp)
            # Reopen and read in archive order to decompress the archive sequentially.
            with tarfile.open(archive_path, "r|*") as stream:
                for member in stream:
                    name = selected.get(PurePosixPath(member.name).as_posix())
                    if name is None:
                        continue
                    file = staging / name
                    file.parent.mkdir(parents=True, exist_ok=True)
                    with stream.extractfile(member) as source, file.open("xb") as handle:
                        shutil.copyfileobj(source, handle)
            for name in needed:
                old = destination / name
                if not old.resolve().is_relative_to(destination.resolve()):
                    raise ValueError(f"Destination path leaves the run directory {old}")
                if old.exists() and (not old.is_file() or not filecmp.cmp(old, staging / name, shallow=False)):
                    raise ValueError(f"Existing file differs {old}. Preserve both runs in separate directories.")
            for name in sorted(needed - {MANIFEST}) + [MANIFEST]:
                old = destination / name
                old.parent.mkdir(parents=True, exist_ok=True)
                if not old.exists():
                    (staging / name).replace(old)
    print(f"Imported {len(routes)} structures into {destination}")


def load_phase6_reports(reports_dir: Path) -> dict:
    """Load Phase 6 Prep QA gate audit & INF baseline TSV/JSON summaries for the 3D viewer."""
    payload = {"available": False, "qa_by_pdb": {}, "inf_by_pdb": {}, "qa_summary": None, "inf_summary": None}
    if not reports_dir.is_dir():
        return payload

    qa_sum = reports_dir / "n1_qa_gate_summary.json"
    if qa_sum.is_file():
        payload["qa_summary"] = json.loads(qa_sum.read_text(encoding="utf-8"))
        payload["available"] = True
    qa_tsv = reports_dir / "n1_qa_gate_val_clean_audit.tsv"
    if qa_tsv.is_file():
        with qa_tsv.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                payload["qa_by_pdb"][row["pdb_id"].upper()] = row
        payload["available"] = True

    inf_sum = reports_dir / "test_frozen_inf_summary.json"
    if inf_sum.is_file():
        payload["inf_summary"] = json.loads(inf_sum.read_text(encoding="utf-8"))
        payload["available"] = True
    inf_tsv = reports_dir / "test_frozen_inf_baseline.tsv"
    if inf_tsv.is_file():
        with inf_tsv.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                pid = row["pdb_id"].upper()
                payload["inf_by_pdb"].setdefault(pid, {})[row["model"]] = row
        payload["available"] = True
    return payload


def handler_for(root, reports_dir=DEFAULT_REPORTS_DIR):
    class Handler(BaseHTTPRequestHandler):
        def send_file(self, path, content_type):
            if not path.is_file():
                return self.send_error(HTTPStatus.NOT_FOUND)
            with path.open("rb") as file:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(path.stat().st_size))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                shutil.copyfileobj(file, self.wfile)

        def send_json(self, data):
            payload = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            path = unquote(urlsplit(self.path).path)
            if path in STATIC:
                file, content_type = STATIC[path]
                return self.send_file(HERE / "dist" / file, content_type)
            if path == "/api/runs":
                runs, issues = load_catalog(root)
                return self.send_json({"runs": [run.catalog_item() for run in runs.values()], "issues": issues})
            if path == "/api/phase6-reports":
                return self.send_json(load_phase6_reports(reports_dir))
            parts = path.strip("/").split("/")
            if len(parts) == 3 and parts[:2] == ["api", "runs"] and RUN_ID.fullmatch(parts[2]):
                marker = root / parts[2] / MANIFEST
                if marker.is_file() and marker.resolve().is_relative_to(root):
                    return self.send_json(manifest_data(marker))
            if len(parts) >= 3 and parts[0] == "structure" and RUN_ID.fullmatch(parts[1]):
                folder = root / parts[1]
                route = "/".join(parts[2:])
                marker = folder / MANIFEST
                target = folder / route
                if (marker.is_file() and marker.resolve().is_relative_to(root)
                        and target.resolve().is_relative_to(folder.resolve())
                        and route in cif_routes(manifest_data(marker))):
                    return self.send_file(target, "chemical/x-mmcif")
            return self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Folder containing evaluation runs")
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR, help="Folder containing Phase 6 QA/INF reports")
    commands = parser.add_subparsers(dest="command", required=True)
    server = commands.add_parser("serve")
    server.add_argument("--port", type=int, default=8765)
    importer = commands.add_parser("import")
    importer.add_argument("archives", nargs="+", type=Path)
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    reports_dir = args.reports_dir.expanduser().resolve()
    if args.command == "import":
        for archive in args.archives:
            import_archive(archive.expanduser(), root)
    else:
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(root, reports_dir)) as http:
            print(f"RNA Refinement Lab  http://127.0.0.1:{http.server_port} (reports={reports_dir})", flush=True)
            try:
                http.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
