"""Launch the standalone Blender-free interactive 3D Web Studio.

Serves an offline Three.js + ONNX Runtime Web application directly from the
local repository without requiring Blender or an internet build step:
  - Live interactive 3D patch sculpting & neural ONNX inference in browser
  - Segmented 3D model inspector (Bunny, Dog, Kitten) with seam explosion
  - Optional Stage 2 SciPy interior refinement (/api/postprocess)
  - Optional A4 unfolded papercraft PDF generator (/api/papercraft_pdf)
"""

from __future__ import annotations

import argparse
import http.server
import json
import mimetypes
import socketserver
import sys
import tempfile
import time
import webbrowser
from pathlib import Path
from typing import Dict
from urllib.parse import unquote

import numpy as np
from scipy.spatial import cKDTree
import trimesh

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_web_studio_assets import build_all_studio_assets
from patch_dev.evaluation.metrics import compute_developability_metrics, compute_hausdorff_metrics
from patch_dev.fabrication.papercraft import export_papercraft_pdf
from patch_dev.geometry.mesh_utils import save_obj_with_uv
from patch_dev.postprocess.interior_opt import optimize_patch_interior

WEB_DIR = REPO_ROOT / "src" / "patch_dev" / "web"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"


def ensure_studio_cache(cache_dir: Path) -> Path:
    """Return path containing studio/patches/*.json and studio/models/*.json."""
    prebuilt = REPO_ROOT / "project_page" / "assets" / "studio"
    if (prebuilt / "manifest.json").exists():
        return prebuilt

    manifest_file = cache_dir / "manifest.json"
    if manifest_file.exists():
        return cache_dir

    print(f"[Studio] Building geometry JSON cache in {cache_dir} (first run only)...")
    build_all_studio_assets(cache_dir)
    return cache_dir


def make_handler(assets_root: Path):
    """Create a request handler bound to local assets, checkpoints, and Python APIs."""

    class StudioHandler(http.server.BaseHTTPRequestHandler):
        def _send_bytes(self, code: int, content_type: str, payload: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(payload)

        def _send_json(self, code: int, obj: Dict) -> None:
            self._send_bytes(code, "application/json; charset=utf-8", json.dumps(obj).encode("utf-8"))

        def _serve_file(self, path: Path) -> None:
            if not path.is_file():
                self._send_json(404, {"error": f"Not found: {path.name}"})
                return
            ctype, _ = mimetypes.guess_type(str(path))
            if path.suffix == ".js":
                ctype = "application/javascript; charset=utf-8"
            elif path.suffix == ".onnx":
                ctype = "application/octet-stream"
            elif path.suffix == ".json":
                ctype = "application/json; charset=utf-8"
            self._send_bytes(200, ctype or "application/octet-stream", path.read_bytes())

        def do_GET(self) -> None:
            req_path = unquote(self.path.split("?", 1)[0])
            if req_path in ("/", "/index.html"):
                self._serve_file(WEB_DIR / "studio.html")
            elif req_path == "/studio.js":
                self._serve_file(WEB_DIR / "studio.js")
            elif req_path.startswith("/checkpoints/"):
                rel = Path(req_path.removeprefix("/checkpoints/")).name
                self._serve_file(CHECKPOINTS_DIR / rel)
            elif req_path.startswith("/api/assets/"):
                rel = req_path.removeprefix("/api/assets/").lstrip("/")
                target = (assets_root / rel).resolve()
                if not str(target).startswith(str(assets_root.resolve())):
                    self._send_json(403, {"error": "Forbidden path"})
                    return
                self._serve_file(target)
            else:
                self._send_json(404, {"error": f"Unknown endpoint {req_path}"})

        def do_POST(self) -> None:
            req_path = unquote(self.path.split("?", 1)[0])
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self._send_json(400, {"error": str(exc)})
                return

            if req_path == "/api/postprocess":
                t0 = time.perf_counter()
                verts = np.asarray(body["vertices"], dtype=np.float64).reshape(-1, 3)
                orig = np.asarray(body.get("orig_vertices", body["vertices"]), dtype=np.float64).reshape(-1, 3)
                faces = np.asarray(body["faces"], dtype=np.int64).reshape(-1, 3)
                kappa_th = float(body.get("kappa_th", 5e-4))

                mesh_orig = trimesh.Trimesh(vertices=orig, faces=faces, process=False)
                mesh_orig.fix_normals()
                v_normals = np.asarray(mesh_orig.vertex_normals, dtype=np.float64)

                pp = optimize_patch_interior(
                    patch_vertices=verts,
                    patch_faces=faces,
                    ref_kdtree=cKDTree(orig),
                    ref_vertices=orig,
                    ref_normals=v_normals,
                    kappa_th=kappa_th,
                )
                refined = np.asarray(pp["vertices"], dtype=np.float64)
                dev = compute_developability_metrics(refined, faces, kappa_th=kappa_th)
                haus = compute_hausdorff_metrics(orig, refined)
                ms = (time.perf_counter() - t0) * 1000.0
                self._send_json(
                    200,
                    {
                        "vertices": np.round(refined, 6).ravel().tolist(),
                        "k_mean": float(dev["K_mean"]),
                        "k_max": float(dev["K_max"]),
                        "d_ha": float(haus["d_Ha"]),
                        "ms": float(ms),
                    },
                )
            elif req_path == "/api/papercraft_pdf":
                verts = np.asarray(body["vertices"], dtype=np.float64).reshape(-1, 3)
                faces = np.asarray(body["faces"], dtype=np.int64).reshape(-1, 3)
                name = str(body.get("name", "patch")).replace("/", "_")
                with tempfile.TemporaryDirectory() as td:
                    td_path = Path(td)
                    obj_path = td_path / f"{name}.obj"
                    pdf_path = td_path / f"{name}_papercraft.pdf"
                    save_obj_with_uv(obj_path, verts, faces)
                    export_papercraft_pdf(mesh_path=obj_path, output_pdf=pdf_path)
                    pdf_bytes = pdf_path.read_bytes()
                self._send_bytes(200, "application/pdf", pdf_bytes)
            else:
                self._send_json(404, {"error": f"Unknown POST endpoint {req_path}"})

        def log_message(self, format: str, *args) -> None:
            return

    return StudioHandler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Start the local Blender-free interactive 3D Web Studio.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="HTTP port (default: 8080)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=str(Path(tempfile.gettempdir()) / "idevnet_studio_cache"),
        help="Directory for cached patch/model JSON assets",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    assets_root = ensure_studio_cache(Path(args.cache_dir))
    handler = make_handler(assets_root)

    socketserver.ThreadingTCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer((args.host, args.port), handler) as httpd:
        url = f"http://{args.host}:{args.port}/"
        print(f"I-DevNet 3D Web Studio serving at {url}", flush=True)
        print("Press Ctrl+C to stop.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down I-DevNet 3D Web Studio.")


if __name__ == "__main__":
    main()
