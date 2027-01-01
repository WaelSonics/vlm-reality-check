"""The files of a run, and the few rules that the server side and the reference side share."""

import hashlib
import json
import re
import statistics
from io import BytesIO
from pathlib import Path

from PIL import Image

PROMPT = "{question}\nReply with the answer only. Write numbers in digits."
MAX_TOKENS = 32


class ToolError(Exception):
    """Wrong use or a failed step: shown as one line, exit code 3."""


def clean(text):
    """Upper case, no spaces, no punctuation."""
    return re.sub(r"[\W_]", "", text.upper())


def pixel_hash(image):
    """Hash of the pixels, not of the file: PNG compression differs between machines."""
    return hashlib.sha256(f"{image.size}".encode() + image.tobytes()).hexdigest()


def load_questions(folder):
    """Return the questions and what identifies the set: seed, Pillow version, hash."""
    try:
        lines = (Path(folder) / "questions.jsonl").read_text()
        question_set = json.loads((Path(folder) / "set.json").read_text())
    except FileNotFoundError:
        raise ToolError(f"{folder} holds no question set: run `serving-check draw` first")
    question_set["hash"] = hashlib.sha256((PROMPT + lines).encode()).hexdigest()
    return [json.loads(line) for line in lines.splitlines()], question_set


def read_picture(folder, question):
    """Return the picture as PNG bytes and as an image. Refuse a picture that was changed."""
    path = Path(folder) / question["image"]
    data = path.read_bytes()
    image = Image.open(BytesIO(data))
    if pixel_hash(image) != question["pixels"]:
        raise ToolError(f"{path} is not the picture that was drawn")
    return data, image


def answer_row(question, reply, prompt_tokens, cut, **more):
    """One line of an answer file. It repeats the question, so `compare` needs no pictures."""
    row = {key: question[key] for key in ("id", "group", "level", "image", "question", "answer")}
    return row | {"reply": reply, "prompt_tokens": prompt_tokens, "cut": cut} | more


def read_answers(path):
    """Return the settings (first line) and the answers by question id."""
    rows = []
    for line in Path(path).read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a line cut off when the run was stopped: that question is asked again
    if not rows or "question_set" not in rows[0]:
        raise ToolError(f"{path} is not an answer file of serving-check")
    return rows[0], {row["id"]: row for row in rows[1:]}


def start_answers(path, settings):
    """Open an answer file to add to it. Return the file and the ids that are already answered."""
    path, answers = Path(path), {}
    settings = json.loads(json.dumps(settings))
    if path.exists():
        old, answers = read_answers(path)
        changed = [key for key in settings if settings[key] != old.get(key)]
        if changed:
            raise ToolError(f"{path} was made with another {', '.join(changed)}: use a new file")
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name(path.name + ".tmp")
    draft.write_text("".join(json.dumps(row) + "\n" for row in [settings, *answers.values()]))
    draft.replace(path)
    return path.open("a"), set(answers)


def describe_tokens(answers, kind="prompt_tokens"):
    """The tokens per question, as text."""
    tokens = [row[kind] for row in answers if row[kind] is not None]
    if not tokens:
        return "not known"
    return f"median {statistics.median(tokens):g}, from {min(tokens)} to {max(tokens)}"
