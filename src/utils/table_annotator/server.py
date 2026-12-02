"""A small local web tool for correcting the HTML table transcriptions of the table grid project in Label Studio
(see labelstudio_preannotate/preannotate_table_grid.py), as a table of editable cells instead of HTML code.

Label Studio stays where the data lives: the tool reads the project's tasks over the API and saves each table as
the task's annotation (the same TextArea result the labeling interface writes, so the export, the refresh script
and the Label Studio interface keep working). This server holds the API token and passes the scans through, the
browser never sees the token; it listens on 127.0.0.1 only.

The page (static/index.html): the scan on the left, staying in view, zoomable, and following the row being edited
(a band marks its estimated place); the table on the right, cell by cell, with buttons to add and remove rows and
columns and to split and merge cells, rows with an unusual number of cells marked; the generated HTML below it,
live. Ctrl+S saves, Ctrl+Enter saves and goes to the next task.

Setup in .env: LS_URL, LS_TOKEN, LS_GRID_PROJECT_ID (or --project).

Usage:
    uv run python -m src.utils.table_annotator            # then open http://127.0.0.1:8765
    uv run python -m src.utils.table_annotator --project 122 --port 8765
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests
from dotenv import load_dotenv

STATIC = Path(__file__).parent / "static"
FROM_NAME, TO_NAME = "caption", "image"  # the TextArea and Image names of the project's labeling config
AGREE_NOTE = "Grid and corrected text agree on every row."


class LabelStudio:
    def __init__(self, url: str, token: str, project: int):
        self.url = url.rstrip("/")
        self.project = project
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Token {token}"
        self.images: dict[int, tuple[bytes, str]] = {}
        self.lock = threading.Lock()

    def get(self, path: str, **params) -> dict | list:
        resp = self.session.get(f"{self.url}{path}", params=params, timeout=60)
        resp.raise_for_status()
        return resp.json()

    def tasks(self) -> list[dict]:
        tasks, page = [], 1
        while True:
            data = self.get("/api/tasks/", project=self.project, page_size=500, page=page)
            batch = data["tasks"] if isinstance(data, dict) else data
            tasks += batch
            if not batch or len(tasks) >= (data.get("total", 0) if isinstance(data, dict) else 0):
                break
            page += 1
        return [{
            "id": t["id"],
            "file": t["data"].get("file") or str(t["id"]),
            "done": bool(t.get("total_annotations")),
            "notes": sum(1 for line in (t["data"].get("check") or "").splitlines() if line.strip() and line.strip() != AGREE_NOTE),
        } for t in sorted(tasks, key=lambda t: t["id"])]

    def task(self, task_id: int) -> dict:
        task = self.get(f"/api/tasks/{task_id}/")
        annotations = sorted((a for a in task.get("annotations") or [] if not a.get("was_cancelled")),
                             key=lambda a: a.get("updated_at") or a.get("created_at") or "", reverse=True)
        html, annotation_id = None, None
        for annotation in annotations:
            text = _textarea(annotation.get("result"))
            if text is not None:
                html, annotation_id = text, annotation["id"]
                break
        if html is None:
            for prediction in task.get("predictions") or []:
                text = _textarea(prediction.get("result") if isinstance(prediction, dict) else None)
                if text is not None:
                    html = text
                    break
        return {"id": task["id"], "file": task["data"].get("file"), "check": task["data"].get("check") or "",
                "html": html or "", "annotation_id": annotation_id, "source_task": task["data"].get("source_task")}

    def image(self, task_id: int) -> tuple[bytes, str]:
        with self.lock:
            if task_id in self.images:
                return self.images[task_id]
        path = self.get(f"/api/tasks/{task_id}/")["data"]["captioning"]
        resp = self.session.get(f"{self.url}{path}", timeout=120)
        resp.raise_for_status()
        image = (resp.content, resp.headers.get("content-type", "image/png"))
        with self.lock:
            self.images[task_id] = image
        return image

    def save(self, task_id: int, html: str, annotation_id: int | None) -> int:
        result = [{"type": "textarea", "from_name": FROM_NAME, "to_name": TO_NAME, "value": {"text": [html]}}]
        if annotation_id:
            resp = self.session.patch(f"{self.url}/api/annotations/{annotation_id}/", json={"result": result}, timeout=60)
        else:
            resp = self.session.post(f"{self.url}/api/tasks/{task_id}/annotations/",
                                     json={"result": result, "was_cancelled": False}, timeout=60)
        resp.raise_for_status()
        annotation_id = resp.json()["id"]
        # The rendered preview in the Label Studio interface follows the saved table
        try:
            from src.utils.labelstudio_preannotate.preannotate_table_grid import preview_html
            data = self.get(f"/api/tasks/{task_id}/")["data"]
            self.session.patch(f"{self.url}/api/tasks/{task_id}/", json={"data": {**data, "table_html": preview_html(html)}},
                               timeout=60).raise_for_status()
        except requests.RequestException:
            pass
        return annotation_id


def _textarea(result: list | None) -> str | None:
    for item in result or []:
        if item.get("type") == "textarea" and item.get("value", {}).get("text"):
            return "\n".join(item["value"]["text"])
    return None


def make_handler(ls: LabelStudio):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # quiet: only errors are printed
            pass

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, status: int = 200) -> None:
            self._send(status, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def _error(self, e: Exception) -> None:
            print(f"error: {type(e).__name__}: {e}")
            self._json({"error": f"{type(e).__name__}: {e}"}, HTTPStatus.BAD_GATEWAY)

        def do_GET(self):
            try:
                if self.path in ("/", "/index.html"):
                    self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
                elif self.path == "/api/tasks":
                    self._json({"project": ls.project, "tasks": ls.tasks()})
                elif m := re.fullmatch(r"/api/task/(\d+)", self.path):
                    self._json(ls.task(int(m.group(1))))
                elif m := re.fullmatch(r"/image/(\d+)", self.path):
                    body, content_type = ls.image(int(m.group(1)))
                    self._send(200, body, content_type)
                else:
                    self._send(404, b"not found", "text/plain")
            except Exception as e:
                self._error(e)

        def do_POST(self):
            try:
                m = re.fullmatch(r"/api/task/(\d+)", self.path)
                if not m:
                    self._send(404, b"not found", "text/plain")
                    return
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                annotation_id = ls.save(int(m.group(1)), body["html"], body.get("annotation_id"))
                self._json({"annotation_id": annotation_id})
            except Exception as e:
                self._error(e)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", type=int, help="The table grid project (default: LS_GRID_PROJECT_ID)")
    parser.add_argument("--port", type=int, default=8765, help="(default: %(default)s)")
    args = parser.parse_args()

    load_dotenv(Path(".env"))
    url = os.environ.get("LS_URL") or "http://localhost:8080"
    token = os.environ.get("LS_TOKEN") or ""
    project = args.project or int(os.environ.get("LS_GRID_PROJECT_ID") or 0)
    if not token or not project:
        raise SystemExit("Set LS_TOKEN and LS_GRID_PROJECT_ID in .env (or pass --project)")

    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(LabelStudio(url, token, project)))
    print(f"Table annotator for Label Studio project {project}: http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
