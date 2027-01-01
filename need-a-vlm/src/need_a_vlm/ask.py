"""Ask the same question about every picture to a VLM behind an OpenAI-compatible server."""

import base64
import io
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPException

from .data import UserError, open_picture, read_csv

TRIES = 3
MAX_FAILED = 5  # stop early when the server or the settings are broken
TIMEOUT = 300  # seconds for one answer


def make_prompt(question):
    answers = "\n".join(f"- {label}" for label in question.labels)
    return f"{question.text}\nReply with exactly one of these answers and nothing else:\n{answers}"


def ask(pictures, question, out, url, model, parallel=4):
    """Write answers.jsonl, one line per picture. Pictures that have an answer are not asked again."""
    settings = {"model": model, "prompt": make_prompt(question)}
    info_path, answers_path = out / "ask.json", out / "answers.jsonl"
    done = read_answers(answers_path) if answers_path.exists() else {}
    info = read_info(out) if done else None
    if info and {key: info[key] for key in settings} != settings:
        raise UserError(f"{out} holds answers of another VLM or to another question; use another --out")
    if not info or info["parallel"] != parallel:  # the speed belongs to one setting
        info = {**settings, "parallel": parallel, "count": 0, "seconds": 0.0}
    info_path.write_text(json.dumps(info, indent=2))
    todo = [(name, path) for name, path in zip(pictures.names, pictures.paths) if name not in done]
    errors = []
    began, asked = time.perf_counter(), 0
    with open(answers_path, "a", encoding="utf-8") as file, ThreadPoolExecutor(parallel) as pool:
        file.write("\n")  # a stopped run can leave half a line
        jobs = {pool.submit(ask_one, url, model, settings["prompt"], path): name for name, path in todo}
        try:
            for job in as_completed(jobs):
                try:
                    answer = job.result()
                except UserError as error:
                    errors.append(f"{jobs[job]}: {error}")
                    if len(errors) == MAX_FAILED:
                        break
                    continue
                file.write(json.dumps({"image": jobs[job], "answer": answer}) + "\n")
                file.flush()
                asked += 1
                if asked % 50 == 0:
                    print(f"{asked} of {len(todo)} pictures")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
            info["count"] += asked
            info["seconds"] += time.perf_counter() - began
            info_path.write_text(json.dumps(info, indent=2))
    if errors:
        raise UserError(f"{len(todo) - asked} pictures have no answer yet. First error: {errors[0]}. "
                        "The same command asks only for the missing ones.")
    print(f"{answers_path}: {len(done) + asked} answers")


def ask_one(url, model, prompt, path):
    buffer = io.BytesIO()
    open_picture(path).save(buffer, "JPEG", quality=95)
    picture = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
    body = {"model": model, "temperature": 0, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": picture}}, {"type": "text", "text": prompt}]}]}
    key = os.environ.get("OPENAI_API_KEY", "none")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    request = urllib.request.Request(url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), headers)
    for attempt in range(1, TRIES + 1):
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                return json.load(response)["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as error:
            problem = f"HTTP {error.code} {error.read(300).decode(errors='replace')}"
            if error.code < 500 and error.code != 429:
                break
        except (OSError, HTTPException, ValueError, LookupError, TypeError) as error:
            problem = f"{type(error).__name__} {error}"
        if attempt < TRIES:
            time.sleep(2 ** attempt)
    raise UserError(problem)


def read_info(out):
    path = out / "ask.json"
    return json.loads(path.read_text()) if path.exists() else None


def read_answers(path):
    """Answers by picture, from the .jsonl of `ask` or from a CSV with the columns image,answer."""
    if path.suffix != ".jsonl":
        return {row["image"]: row["answer"] for row in read_csv(path, ["image", "answer"])}
    answers = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:  # empty, or cut when a run was stopped
            continue
        answers[row["image"]] = row["answer"]
    return answers
