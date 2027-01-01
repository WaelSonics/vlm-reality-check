"""Fakes: red and green pictures, a small model that sees the colour, a local VLM server."""

import csv
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from PIL import Image

from need_a_vlm import embed

COLOURS = {"red": (200, 0, 0), "green": (0, 200, 0)}


@pytest.fixture
def case(tmp_path):
    """Write the input files for the labels given. Returns the arguments for the command line."""
    def make(labels, groups=None):
        (tmp_path / "images").mkdir(exist_ok=True)
        rows = []
        for number, label in enumerate(labels):
            name = f"images/{number}.png"
            Image.new("RGB", (8, 8), COLOURS[label]).save(tmp_path / name)
            rows.append([name, label] + ([groups[number]] if groups else []))
        with open(tmp_path / "pictures.csv", "w", newline="") as file:
            csv.writer(file).writerows([["image", "label"] + (["group"] if groups else []), *rows])
        (tmp_path / "question.json").write_text(json.dumps({
            "question": "What colour is it?",
            "labels": {"red": ["A photo of RED"], "green": ["a photo of green", "green"]}}))
        return ["--data", str(tmp_path / "pictures.csv"), "--question", str(tmp_path / "question.json"),
                "--out", str(tmp_path / "out")]
    return make


@pytest.fixture
def small_model(monkeypatch):
    """Replaces SigLIP2. `seen` counts the pictures it was given."""
    seen = []

    def embed_pictures(pictures):
        seen.extend(pictures)
        return embed.unit(np.array([[p.getpixel((0, 0))[0], p.getpixel((0, 0))[1]] for p in pictures]) + 1.0)

    def embed_sentences(sentences):
        return np.array([[1.0, 0.0] if "red" in s.lower() else [0.0, 1.0] for s in sentences])

    monkeypatch.setattr(embed, "load_model", lambda model_id: (embed_pictures, embed_sentences, "fake"))
    return seen


@pytest.fixture
def server():
    """An OpenAI-compatible server. Set `server.reply` to a function: request number to (status, answer)."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            http.requests.append(body)
            status, answer = http.reply(len(http.requests))
            data = json.dumps({"choices": [{"message": {"content": answer}}]}).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    http.requests, http.reply = [], lambda number: (200, "red")
    http.url = f"http://127.0.0.1:{http.server_port}/v1"
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield http
    http.shutdown()
    http.server_close()
