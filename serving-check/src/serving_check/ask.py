"""Asks the questions to a server with the OpenAI chat API."""

import base64
import http.client
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from .store import MAX_TOKENS, PROMPT, ToolError, answer_row, describe_tokens
from .store import load_questions, read_answers, read_picture, start_answers

PARALLEL = 4
TIMEOUT = 300  # seconds for one answer
WAITS = (1, 4)  # seconds before the second and the third try
MAX_FAILED = 5  # more failed questions than this: the server is down, stop


def post(url, body, key):
    """Send one request, try again when the server is busy or away. Return the parsed reply."""
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url, json.dumps(body).encode(), headers)
    for wait in (*WAITS, None):
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as reply:
                return json.load(reply)
        except urllib.error.HTTPError as error:
            problem = f"HTTP {error.code}: {error.read(300).decode(errors='replace')}"
            if error.code < 500 and error.code != 429:
                break  # the request itself is refused: a second try gives the same
        except (OSError, http.client.HTTPException, ValueError) as error:
            problem = f"{type(error).__name__}: {error}"
        if wait is not None:
            time.sleep(wait)
    raise ToolError(f"{url} gives no answer ({problem})")


def ask_one(url, key, model, extra_body, folder, question):
    data, _ = read_picture(folder, question)
    picture = {"url": "data:image/png;base64," + base64.b64encode(data).decode()}
    text = PROMPT.format(question=question["question"])
    content = [{"type": "image_url", "image_url": picture}, {"type": "text", "text": text}]
    body = {"model": model, "messages": [{"role": "user", "content": content}]}
    reply = post(url, body | {"temperature": 0, "max_tokens": MAX_TOKENS} | extra_body, key)
    try:
        choice = reply["choices"][0]
        text = choice["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        raise ToolError(f"{url} gives a reply without an answer: {str(reply)[:300]}")
    tokens = (reply.get("usage") or {}).get("prompt_tokens")
    return answer_row(question, text, tokens, choice.get("finish_reason") == "length")


def ask(server, model, folder, out, api_key_env=None, extra_body=None):
    """Write the server's answers to `out`. Return the number of questions without an answer."""
    questions, question_set = load_questions(folder)
    extra_body = extra_body or {}
    if api_key_env and api_key_env not in os.environ:
        raise ToolError(f"the variable {api_key_env} is not set")
    key = os.environ[api_key_env] if api_key_env else None
    url = server.rstrip("/").removesuffix("/v1") + "/v1/chat/completions"
    settings = {"side": "server", "model": model, "server": url, "extra_body": extra_body}
    file, done = start_answers(out, settings | {"question_set": question_set})
    todo = [question for question in questions if question["id"] not in done]
    print(f"server: {len(done)} answers are there, {len(todo)} to ask")
    failed = []
    pool = ThreadPoolExecutor(PARALLEL)
    try:
        with file:
            jobs = [pool.submit(ask_one, url, key, model, extra_body, folder, q) for q in todo]
            for job in as_completed(jobs):
                try:
                    file.write(json.dumps(job.result()) + "\n")
                    file.flush()
                except ToolError as error:
                    failed.append(error)
                    if len(failed) > MAX_FAILED:
                        raise ToolError(f"stopped after {len(failed)} failed questions: {error}")
    finally:
        pool.shutdown(cancel_futures=True)
    tokens = describe_tokens(read_answers(out)[1].values())
    print(f"server: prompt tokens per question: {tokens}")
    if failed:
        print(f"server: {len(failed)} questions have no answer, the last: {failed[-1]}")
    return len(failed)
