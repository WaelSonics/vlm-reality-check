"""A fake OpenAI-compatible server for tests and for the README example.

It is no model: it knows the right answers and gives a wrong one at a chosen rate.
Run it with: python tests/fake_server.py QUESTIONS_DIR --port 8001 --errors 0.2
"""

import argparse
import base64
import hashlib
import json
import random
import struct
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def fake_server(folder, errors=0.0, seed="fake", port=0, tokens_per_side=32, fail_first=0):
    """Build the server. `fail_first` requests get HTTP 503 before it starts to answer."""
    lines = (Path(folder) / "questions.jsonl").read_text().splitlines()
    questions = {}
    for row in map(json.loads, lines):
        data = (Path(folder) / row["image"]).read_bytes()
        questions[hashlib.sha256(data).hexdigest()] = row

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.requests.append((self.path, dict(self.headers), body))
            if len(self.server.requests) <= fail_first:
                return self.reply(503, {"error": "busy"})
            picture, text = body["messages"][0]["content"]
            data = base64.b64decode(picture["image_url"]["url"].split(",", 1)[1])
            question = questions[hashlib.sha256(data).hexdigest()]
            assert question["question"] in text["text"]
            wrong = random.Random(f"{seed}-{question['id']}").random() < errors
            width, height = struct.unpack(">II", data[16:24])
            tokens = (width // tokens_per_side) * (height // tokens_per_side) + 30
            answer = "I cannot read it" if wrong else f" {question['answer']}. "
            choice = {"message": {"content": answer}, "finish_reason": "stop"}
            self.reply(200, {"choices": [choice], "usage": {"prompt_tokens": tokens}})

        def reply(self, status, content):
            data = json.dumps(content).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.requests = []
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--errors", type=float, default=0.0)
    parser.add_argument("--seed", default="fake")
    args = parser.parse_args()
    fake_server(args.folder, args.errors, args.seed, args.port).serve_forever()
