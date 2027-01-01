import json

import pytest

from serving_check import ask as ask_module
from serving_check.cli import main
from serving_check.store import read_answers


def ask(server, questions, out, *more):
    return main(["ask", "--server", server.url, "--model", "fake", "--questions", str(questions),
                 "--out", str(out), *more])


@pytest.fixture(scope="session")
def saved_reference(questions, serve, tmp_path_factory):
    file = tmp_path_factory.mktemp("reference") / "reference.jsonl"
    assert ask(serve(errors=0.2), questions, file) == 0
    return str(file)


@pytest.mark.parametrize(
    "errors, seed, verdict, code",
    [
        (0.2, "fake", "SAME", 0),
        (0.4, "fake", "WORSE", 1),
        (0.25, "noisy", "NOT DECIDED", 2),  # 37 lost and 36 gained: too much noise
    ],
)
def test_the_three_answers(
    questions, serve, saved_reference, tmp_path, errors, seed, verdict, code
):
    out = tmp_path
    (out / "questions").symlink_to(questions)
    url = serve(errors=errors, seed=seed).url
    command = ["run", "--server", url, "--model", "fake", "--out", str(out)]
    assert main([*command, "--reference", saved_reference]) == code
    assert json.loads((out / "result.json").read_text())["verdict"] == verdict
    report = (out / "report.md").read_text()
    assert f"**{verdict}.**" in report and "| table | 9 px, strong | 10 |" in report
    assert ("| `I cannot read it` |" in report) == (verdict != "SAME")


def test_the_request(questions, serve, tmp_path, monkeypatch):
    monkeypatch.setenv("SOME_KEY", "secret")
    server = serve()
    more = ["--api-key-env", "SOME_KEY", "--extra-body", '{"top_k": 1}']
    assert ask(server, questions, tmp_path / "a.jsonl", *more) == 0
    path, headers, body = server.requests[0]
    assert path == "/v1/chat/completions" and headers["Authorization"] == "Bearer secret"
    assert body["temperature"] == 0 and body["top_k"] == 1
    assert "secret" not in (tmp_path / "a.jsonl").read_text()


def test_resume_asks_only_what_is_missing(questions, serve, tmp_path):
    out, server = tmp_path / "a.jsonl", serve()
    assert ask(server, questions, out) == 0
    lines = out.read_text().splitlines()
    out.write_text("\n".join(lines[:151]) + "\n" + lines[151][:20])  # stopped while writing
    assert ask(server, questions, out) == 0
    assert len(server.requests) == 200 + 50
    assert len(read_answers(out)[1]) == 200
    assert ask(server, questions, out, "--extra-body", '{"top_k": 1}') == 3  # other settings


def test_busy_and_dead_servers(questions, serve, tmp_path, monkeypatch):
    monkeypatch.setattr(ask_module, "WAITS", (0, 0))
    server = serve(fail_first=2)
    assert ask(server, questions, tmp_path / "a.jsonl") == 0
    assert len(server.requests) == 202
    dead = serve(fail_first=10**6)
    assert ask(dead, questions, tmp_path / "b.jsonl") == 3
    assert len(dead.requests) < 60


def test_wrong_use_is_exit_code_3(tmp_path):
    assert main(["ask"]) == 3
    assert main(["compare", "--server", "no", "--reference", "no", "--out", str(tmp_path)]) == 3


def test_a_reference_of_another_question_set_is_refused(saved_reference, tmp_path, capsys):
    command = ["run", "--server", "http://localhost:1", "--model", "fake", "--n", "5"]
    assert main([*command, "--reference", saved_reference, "--out", str(tmp_path)]) == 3
    assert "another question set" in capsys.readouterr().err
    assert not (tmp_path / "server.jsonl").exists()  # found before the server is asked
