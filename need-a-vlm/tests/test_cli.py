import csv
import json

import pytest

from need_a_vlm import cli, embed

MIXED = ["red", "green"] * 75


def save_answers(tmp_path, answers):
    with open(tmp_path / "saved.csv", "w", newline="") as file:
        csv.writer(file).writerows([["image", "answer"], *[[f"images/{n}.png", a] for n, a in enumerate(answers)]])
    return ["--answers", str(tmp_path / "saved.csv")]


def test_run_with_a_server(case, small_model, server, tmp_path):
    """The server sees no colour, the small model does."""
    command = ["run", *case(MIXED), "--url", server.url, "--vlm", "some-vlm"]
    assert cli.main(command) == 0
    report = (tmp_path / "out/report.md").read_text()
    assert report.startswith("# NOT NEEDED\n")
    assert "Only the best cheap contender is right: 75 pictures" in report
    assert "VLM: some-vlm" in report and "(4 requests at a time)" in report
    assert json.loads((tmp_path / "out/result.json").read_text())["verdict"] == "NOT NEEDED"

    assert cli.main(command) == 0  # nothing is computed or asked twice
    assert len(small_model) == len(server.requests) == 150


def test_needed_with_saved_answers(case, small_model, tmp_path):
    """Pictures whose colour says nothing about the label: only the saved answers are right."""
    args = case(["red"] * 150)
    data = tmp_path / "pictures.csv"
    lines = data.read_text().splitlines()
    data.write_text("\n".join([lines[0]] + [f"images/{n}.png,{label}" for n, label in enumerate(MIXED)]))
    assert cli.main(["embed", *args]) == 0
    assert cli.main(["decide", *args, *save_answers(tmp_path, MIXED)]) == 1
    report = (tmp_path / "out/report.md").read_text()
    assert report.startswith("# NEEDED\n") and "read from the file saved.csv" in report


def test_answers_outside_the_list_are_wrong_and_shown(case, small_model, tmp_path):
    args = case(MIXED)
    answers = ["Red." if label == "red" else "lime | green" for label in MIXED]
    assert cli.main(["run", *args, *save_answers(tmp_path, answers)]) == 0
    scores = json.loads((tmp_path / "out/result.json").read_text())["contenders"]["VLM"]
    assert scores["outside_list"] == 75 and scores["recall"] == {"red": 1, "green": 0}
    assert "`lime \\| green`" in (tmp_path / "out/report.md").read_text()


def test_without_a_vlm_nothing_is_decided(case, small_model, tmp_path, capsys):
    assert cli.main(["run", *case(MIXED)]) == 2
    assert "There are no VLM answers" in capsys.readouterr().out


def test_tiny_data_is_not_an_error(case, small_model, tmp_path):
    for labels, groups in [(["red", "green"], None), (MIXED[:30], ["same"] * 30)]:
        args = case(labels, groups)
        assert cli.main(["run", *args, *save_answers(tmp_path, labels)]) == 2


def test_new_pictures_are_added_to_the_vectors(case, small_model):
    assert cli.main(["embed", *case(MIXED[:30])]) == 0
    assert cli.main(["embed", *case(MIXED)]) == 0
    assert len(small_model) == 150


def test_stopped_embed_keeps_its_vectors(case, small_model, tmp_path, monkeypatch):
    monkeypatch.setattr(embed, "SAVE_EVERY", 16)
    args = case(MIXED[:50])
    (tmp_path / "images/40.png").write_text("not a picture")
    assert cli.main(["embed", *args]) == 3
    assert cli.main(["embed", *case(MIXED[:50])]) == 0
    assert len(small_model) == 50


@pytest.mark.parametrize("command", [
    [], ["decide"], ["guess"], ["decide", "--data", "x", "--question", "x", "--out", "x", "--margin", "-1"]])
def test_wrong_use_is_3(command, capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(command)
    assert stop.value.code == 3


def test_run_wants_one_source_of_vlm_answers(case, small_model, capsys):
    for more in [["--url", "http://x/v1"], ["--url", "http://x/v1", "--vlm", "v", "--answers", "saved.csv"]]:
        assert cli.main(["run", *case(MIXED[:2]), *more]) == 3
        assert "--url needs --vlm" in capsys.readouterr().err
    assert not small_model


@pytest.mark.parametrize("csv_text, problem", [
    ("image\na.png\n", "needs the columns image,label"),
    ("image,label\n", "no pictures"),
    ("image,label\na.png,blue\n", "not in the question file: blue"),
    ("image,label\na.png,red\na.png,red\n", "listed twice"),
    ("image,label,group\na.png,red,1\nb.png,red,\n", "have no group"),
    ("image,label\na.png,red\n", "cannot read the picture"),
])
def test_bad_data_is_3(case, small_model, tmp_path, capsys, csv_text, problem):
    args = case(MIXED[:2])
    (tmp_path / "pictures.csv").write_text(csv_text)
    assert cli.main(["run", *args]) == 3
    assert problem in capsys.readouterr().err


@pytest.mark.parametrize("question", [
    "{", "[]", '{"question": "q", "labels": {"red": ["a"]}}', '{"question": "q", "labels": {"red": "a", "green": "b"}}',
    '{"question": "q", "labels": {"red": ["a"], "Red.": ["b"]}}'])
def test_bad_question_is_3(case, tmp_path, question):
    args = case(MIXED[:2])
    (tmp_path / "question.json").write_text(question)
    assert cli.main(["decide", *args]) == 3


def test_decide_needs_vectors_and_all_answers(case, small_model, tmp_path, capsys):
    args = case(MIXED)
    assert cli.main(["decide", *args]) == 3
    assert "run `need-a-vlm embed` first" in capsys.readouterr().err
    assert cli.main(["run", *args, *save_answers(tmp_path, MIXED[:149])]) == 3
    assert "1 pictures have no VLM answer" in capsys.readouterr().err


def test_old_results_are_not_used_for_another_question(case, small_model, server, tmp_path, capsys):
    args = case(MIXED)
    assert cli.main(["run", *args, "--url", server.url, "--vlm", "some-vlm"]) == 0
    question = tmp_path / "question.json"
    question.write_text(question.read_text().replace("What colour", "Which colour"))
    assert cli.main(["decide", *args]) == 3
    assert "another question" in capsys.readouterr().err
    question.write_text(question.read_text().replace("A photo", "A picture"))
    assert cli.main(["decide", *args]) == 3
    assert "run `need-a-vlm embed` again" in capsys.readouterr().err


def test_a_crash_is_not_an_answer(case, monkeypatch, capsys):
    monkeypatch.setattr(cli, "embed", lambda *args: 1 / 0)
    assert cli.main(["embed", *case(MIXED[:2])]) == 3
    assert "ZeroDivisionError" in capsys.readouterr().err
