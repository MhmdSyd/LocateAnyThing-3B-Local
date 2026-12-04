"""LocateAnything local app: images + PDFs, with saved run history."""
import argparse
import base64
import csv
import io
import json
import queue
import re
import shutil
import sqlite3
import threading
import time
import uuid
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageOps

import model

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "history"
MAX_UPLOAD = 300 * 1024 * 1024
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
JOBS = queue.Queue()
LOCK = threading.Lock()


def db(sql, args=()):
    with LOCK:
        con = sqlite3.connect(DATA / "history.db")
        con.row_factory = sqlite3.Row
        try:
            with con:
                return [dict(r) for r in con.execute(sql, args)]
        finally:
            con.close()


def init_storage():
    (DATA / "runs").mkdir(parents=True, exist_ok=True)
    db("""CREATE TABLE IF NOT EXISTS runs(
        id TEXT PRIMARY KEY, created TEXT, query TEXT, task TEXT, files TEXT, settings TEXT,
        status TEXT, done INTEGER DEFAULT 0, total INTEGER DEFAULT 0,
        objects INTEGER DEFAULT 0, error TEXT DEFAULT '')""")
    db("""CREATE TABLE IF NOT EXISTS pages(
        run_id TEXT, num INTEGER, source TEXT, page INTEGER,
        detections TEXT, raw TEXT, error TEXT, seconds REAL, PRIMARY KEY(run_id, num))""")
    db("UPDATE runs SET status='interrupted' WHERE status IN ('queued','running')")


def page_numbers(spec, count):
    """'1-3,7' -> [0,1,2,6]. Empty means every page."""
    if not spec.strip():
        return list(range(count))
    picked = set()
    for part in spec.split(","):
        m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", part)
        if not m:
            raise ValueError(f"Bad page range: {spec!r}. Use something like 1-3,7")
        first, last = int(m.group(1)), int(m.group(2) or m.group(1))
        picked.update(range(max(first, 1) - 1, min(last, count)))
    return sorted(picked)


def create_run(body):
    files = body.get("files") or []
    task = body.get("task", "Detection")
    query = body.get("query", "").strip()
    if not files:
        raise ValueError("Add at least one image or PDF.")
    if not query and task != "OCR":
        raise ValueError("Type what you want to locate.")
    settings = {"mode": body.get("mode", "hybrid"), "dpi": min(300, max(72, int(body.get("dpi", 150)))),
                "short_side": min(2048, max(512, int(body.get("short_side", 1024)))),
                "pages": str(body.get("pages", ""))}
    if settings["mode"] not in ("hybrid", "fast", "slow"):
        raise ValueError("Unknown mode.")
    page_numbers(settings["pages"], 1)  # validate early

    run_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    folder = DATA / "runs" / run_id
    (folder / "inputs").mkdir(parents=True)
    names = []
    try:
        for i, f in enumerate(files):
            name = re.sub(r"[^\w.\- ]", "_", Path(f["name"]).name)[-100:]
            if Path(name).suffix.lower() not in IMAGE_EXT | {".pdf"}:
                raise ValueError(f"Unsupported file type: {name}")
            (folder / "inputs" / f"{i:03d}_{name}").write_bytes(base64.b64decode(f["data"]))
            names.append(name)
    except Exception:
        shutil.rmtree(folder)
        raise
    db("INSERT INTO runs(id,created,query,task,files,settings,status) VALUES(?,?,?,?,?,?,'queued')",
       (run_id, time.strftime("%Y-%m-%d %H:%M:%S"), query, task, json.dumps(names), json.dumps(settings)))
    JOBS.put(run_id)
    return run_id


def plan(folder, settings):
    """List (source name, path, page index or None) without loading everything into memory."""
    items, errors = [], []
    for path in sorted((folder / "inputs").iterdir()):
        name = path.name[4:]
        if path.suffix.lower() != ".pdf":
            items.append((name, path, None))
            continue
        try:
            pdf = pdfium.PdfDocument(path)
            numbers = page_numbers(settings["pages"], len(pdf))
            pdf.close()
            if not numbers:
                errors.append(f"{name}: no pages in the requested range")
            items += [(name, path, n) for n in numbers]
        except Exception as e:
            errors.append(f"{name}: could not open PDF ({e})")
    return items, errors


def load_page(path, index, dpi):
    if index is None:
        with Image.open(path) as im:
            return ImageOps.exif_transpose(im).convert("RGB")
    pdf = pdfium.PdfDocument(path)
    try:
        page = pdf[index]
        # Cap the longest side so a huge page cannot exhaust memory.
        scale = min(dpi / 72, 5000 / max(page.get_size()))
        return page.render(scale=scale).to_pil().convert("RGB")
    finally:
        pdf.close()


def process(run_id, worker):
    rows = db("SELECT * FROM runs WHERE id=?", (run_id,))
    if not rows or rows[0]["status"] != "queued":
        return
    run, folder = rows[0], DATA / "runs" / run_id
    settings = json.loads(run["settings"])
    items, errors = plan(folder, settings)
    db("UPDATE runs SET status='running', total=? WHERE id=?", (len(items), run_id))
    prompt = model.build_prompt(run["task"], run["query"])
    default_label = "text" if run["task"] == "OCR" else run["query"].split(",")[0].strip()
    objects, succeeded = 0, 0
    for num, (source, path, index) in enumerate(items, 1):
        state = db("SELECT status FROM runs WHERE id=?", (run_id,))
        if not state or state[0]["status"] == "cancelled":
            return
        start, dets, raw, error = time.time(), [], "", ""
        try:
            image = load_page(path, index, settings["dpi"])
            image.save(folder / f"{num}_input.png")
            raw = worker.generate(image, prompt, settings["mode"], settings["short_side"])
            dets = model.parse(raw, default_label, *image.size)
            model.draw(image, dets).save(folder / f"{num}_output.png")
            succeeded += 1
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            errors.append(f"{source} page {(index or 0) + 1}: {error}")
        objects += len(dets)
        if not folder.exists():  # deleted while running
            return
        db("INSERT INTO pages VALUES(?,?,?,?,?,?,?,?)",
           (run_id, num, source, None if index is None else index + 1,
            json.dumps(dets), raw, error, round(time.time() - start, 2)))
        db("UPDATE runs SET done=?, objects=? WHERE id=?", (num, objects, run_id))
    status = "failed" if not succeeded else "done with errors" if errors else "done"
    db("UPDATE runs SET status=?, error=? WHERE id=? AND status='running'",
       (status, "\n".join(errors), run_id))


def worker_loop(mock, model_path):
    worker = None
    while True:
        run_id = JOBS.get()
        try:
            if worker is None:
                print("Loading model (the first time downloads several GB)...", flush=True)
                worker = model.MockWorker() if mock else model.Worker(model_path)
                print("Model ready.", flush=True)
            process(run_id, worker)
        except Exception as e:
            import traceback
            traceback.print_exc()
            db("UPDATE runs SET status='failed', error=? WHERE id=?", (str(e), run_id))


def get_run(run_id):
    rows = db("SELECT * FROM runs WHERE id=?", (run_id,))
    if not rows:
        return None
    run = rows[0]
    run["files"], run["settings"] = json.loads(run["files"]), json.loads(run["settings"])
    run["results"] = db("SELECT * FROM pages WHERE run_id=? ORDER BY num", (run_id,))
    for p in run["results"]:
        p["detections"] = json.loads(p["detections"])
    return run


def export_zip(run):
    folder = DATA / "runs" / run["id"]
    table = io.StringIO()
    writer = csv.writer(table)
    writer.writerow(["source", "page", "label", "type", "x1", "y1", "x2", "y2"])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in run["results"]:
            for d in p["detections"]:
                label = d["label"]
                if label.startswith(("=", "+", "-", "@")):  # no spreadsheet formulas
                    label = "'" + label
                writer.writerow([p["source"], p["page"] or "", label, d["type"], *d["coords"]])
            out = folder / f"{p['num']}_output.png"
            if out.exists():
                z.write(out, f"annotated/{p['num']:04d}.png")
        z.writestr("detections.csv", table.getvalue())
        z.writestr("run.json", json.dumps(run, indent=2, ensure_ascii=False))
    return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, code, body, kind="application/json", extra=None):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def allowed(self, write=False):
        # Stops other websites in your browser from reaching this local server.
        if self.server.local_only:
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            if host not in ("127.0.0.1", "localhost"):
                return False
        return not write or self.headers.get("X-Local-App") == "1"

    def do_GET(self):
        if not self.allowed():
            return self.send(403, {"error": "forbidden"})
        path = self.path.split("?")[0]
        if path == "/":
            return self.send(200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/api/runs":
            rows = db("SELECT * FROM runs ORDER BY created DESC, id DESC")
            for r in rows:
                r["files"] = json.loads(r["files"])
            return self.send(200, rows)
        m = re.fullmatch(r"/api/runs/([\w-]+)(/export)?", path)
        if m and (run := get_run(m.group(1))):
            if m.group(2):
                return self.send(200, export_zip(run), "application/zip",
                                 {"Content-Disposition": f'attachment; filename="{run["id"]}.zip"'})
            return self.send(200, run)
        m = re.fullmatch(r"/image/([\w-]+)/(\d+_(?:input|output)\.png)", path)
        if m and (f := DATA / "runs" / m.group(1) / m.group(2)).is_file():
            return self.send(200, f.read_bytes(), "image/png")
        self.send(404, {"error": "not found"})

    def do_POST(self):
        if not self.allowed(write=True):
            return self.send(403, {"error": "forbidden"})
        try:
            if m := re.fullmatch(r"/api/runs/([\w-]+)/cancel", self.path):
                db("UPDATE runs SET status='cancelled' WHERE id=? AND status IN ('queued','running')",
                   (m.group(1),))
                return self.send(200, {})
            if self.path != "/api/runs":
                return self.send(404, {"error": "not found"})
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= MAX_UPLOAD:
                return self.send(413, {"error": "Upload too large (limit about 220 MB of files)."})
            self.send(200, {"id": create_run(json.loads(self.rfile.read(size)))})
        except Exception as e:
            self.send(400, {"error": str(e)})

    def do_DELETE(self):
        if not self.allowed(write=True):
            return self.send(403, {"error": "forbidden"})
        m = re.fullmatch(r"/api/runs/([\w-]+)", self.path)
        if not m or not db("SELECT id FROM runs WHERE id=?", (m.group(1),)):
            return self.send(404, {"error": "not found"})
        db("DELETE FROM runs WHERE id=?", (m.group(1),))
        db("DELETE FROM pages WHERE run_id=?", (m.group(1),))
        shutil.rmtree(DATA / "runs" / m.group(1), ignore_errors=True)
        self.send(200, {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--model", default=model.MODEL_ID)
    ap.add_argument("--mock", action="store_true", help="fake detections, no GPU needed")
    args = ap.parse_args()
    init_storage()
    threading.Thread(target=worker_loop, args=(args.mock, args.model), daemon=True).start()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.local_only = args.host in ("127.0.0.1", "localhost")
    print(f"Open http://localhost:{args.port}" + ("  [MOCK MODE]" if args.mock else ""), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
