import json
import re
import shutil
import threading
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .pgmt_runtime import REFERENCE_DISPLAYS, validate_reset_seconds


class Dashboard:
    def __init__(self, port, catalog=None, recordings=None, *, assets=None, controls_file=None):
        self.snapshot = {}
        self.commands = deque()
        self.lock = threading.Lock()
        dashboard = self
        assets = Path(__file__).parent if assets is None else assets
        page = (assets / "pgmt_dashboard.html").read_bytes()
        controls = (controls_file or assets / "pgmt_controls.js").read_bytes()

        class Handler(BaseHTTPRequestHandler):
            def reply(self, value, code=200):
                payload = json.dumps(value, allow_nan=False).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):
                endpoint = urlparse(self.path).path
                if endpoint.startswith("/recordings/") and recordings is not None:
                    name = endpoint.removeprefix("/recordings/")
                    path = recordings / name
                    if not re.fullmatch(r"pgmt-[\w-]+\.mp4", name) or not path.is_file():
                        self.send_error(404)
                        return
                    with path.open("rb") as video:
                        self.send_response(200)
                        self.send_header("Content-Type", "video/mp4")
                        self.send_header("Content-Disposition", f'attachment; filename="{name}"')
                        self.send_header("Content-Length", str(path.stat().st_size))
                        self.end_headers()
                        try:
                            shutil.copyfileobj(video, self.wfile)
                        except ConnectionError:
                            pass
                    return
                if self.path.split("?")[0] == "/catalog" and catalog:
                    self.reply(catalog.public())
                    return
                if self.path.split("?")[0] == "/preview" and catalog:
                    try:
                        query = parse_qs(urlparse(self.path).query)
                        self.reply(catalog.preview(query.get("terrain", [""])[0], query.get("level", [""])[0]))
                    except ValueError as error:
                        self.reply(dict(error=str(error)), 400)
                    return
                if self.path.split("?")[0] == "/state":
                    with dashboard.lock:
                        payload = json.dumps(dashboard.snapshot, allow_nan=False).encode()
                    mime = "application/json"
                elif self.path.split("?")[0] == "/":
                    payload, mime = page, "text/html; charset=utf-8"
                elif self.path.split("?")[0] == "/controls.js":
                    payload, mime = controls, "text/javascript; charset=utf-8"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self):
                try:
                    length = int(self.headers.get("Content-Length", 0))
                    if self.path != "/control" or not 0 < length <= 4096:
                        raise ValueError("无效控制请求")
                    request = json.loads(self.rfile.read(length))
                    value = request["command"]
                    if value == "scene" and catalog:
                        value = dict(
                            command="scene",
                            settings=catalog.validate(request.get("settings")),
                            request_id=uuid.uuid4().hex,
                        )
                    elif value == "reset_time":
                        value = dict(
                            command="reset_time",
                            seconds=validate_reset_seconds(request.get("seconds")),
                            request_id=uuid.uuid4().hex,
                        )
                    elif value == "height_source" and getattr(catalog, "height_sources", None):
                        source = request.get("source")
                        if not isinstance(source, str) or source not in catalog.height_sources:
                            raise ValueError("请选择有效的高程图来源")
                        value = dict(command=value, source=source, request_id=uuid.uuid4().hex)
                    elif value == "reference_display":
                        mode = request.get("mode")
                        if not isinstance(mode, str) or mode not in REFERENCE_DISPLAYS:
                            raise ValueError("参考显示必须是 terrain（地形适配）或 source（原始 NPZ）")
                        value = dict(command="reference_display", mode=mode, request_id=uuid.uuid4().hex)
                    elif value in ("record_start", "record_stop") and recordings is not None:
                        value = dict(command=value, request_id=uuid.uuid4().hex)
                    elif value not in (
                        "pause",
                        "reset",
                        "real",
                        "flat",
                        "off",
                        "shuffled",
                        "ghost",
                        "scan",
                        "reference_toggle",
                    ) and value not in getattr(catalog, "display_commands", ()):
                        raise ValueError("未知控制命令")
                    with dashboard.lock:
                        dashboard.commands.append(value)
                except (KeyError, ValueError, TypeError) as error:
                    self.reply(dict(error=str(error)), 400)
                    return
                if isinstance(value, dict):
                    self.reply(dict(request_id=value["request_id"], status="queued"), 202)
                    return
                self.send_response(204)
                self.end_headers()

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def update(self, snapshot):
        with self.lock:
            self.snapshot = snapshot

    def drain(self):
        with self.lock:
            commands = list(self.commands)
            self.commands.clear()
        return commands

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
