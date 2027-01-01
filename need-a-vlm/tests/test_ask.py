import base64
import io

import pytest
from PIL import Image

from need_a_vlm import ask as ask_module
from need_a_vlm.ask import ask, read_answers
from need_a_vlm.data import Pictures, Question, UserError, open_picture


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(ask_module.time, "sleep", lambda seconds: None)
    paths = [tmp_path / f"{n}.png" for n in range(12)]
    for path in paths:
        Image.new("RGB", (8, 8), (200, 0, 0)).save(path)
    pictures = Pictures([path.name for path in paths], paths, None, None, False)
    return pictures, Question("Colour?", ["red", "green"], []), tmp_path


def test_request(setup, server):
    ask(*setup, server.url, "some-vlm")
    body = server.requests[0]
    assert body["model"] == "some-vlm" and body["temperature"] == 0
    picture, text = body["messages"][0]["content"]
    assert text["text"] == ("Colour?\nReply with exactly one of these answers and nothing else:\n- red\n- green")
    sent = Image.open(io.BytesIO(base64.b64decode(picture["image_url"]["url"].split(",")[1])))
    assert sent.size == (8, 8)
    assert read_answers(setup[2] / "answers.jsonl") == {name: "red" for name in setup[0].names}


def test_resume_after_half_a_line(setup, server):
    out = setup[2]
    ask(*setup, server.url, "some-vlm")
    lines = (out / "answers.jsonl").read_text().split("\n")
    (out / "answers.jsonl").write_text("\n".join(lines[:6]) + '\n{"image": "3.p')
    left = len(read_answers(out / "answers.jsonl"))
    server.requests.clear()
    ask(*setup, server.url, "some-vlm")
    assert len(server.requests) == 12 - left
    assert len(read_answers(out / "answers.jsonl")) == 12


def test_a_short_failure_is_tried_again(setup, server):
    server.reply = lambda number: (503, "") if number <= 2 else (200, "green")
    ask(*setup, server.url, "some-vlm", parallel=1)
    assert len(server.requests) == 14


def test_a_failed_picture_is_reported_and_asked_again_later(setup, server):
    server.reply = lambda number: (400, "") if number == 1 else (200, "green")
    with pytest.raises(UserError, match="1 pictures have no answer yet.*HTTP 400"):
        ask(*setup, server.url, "some-vlm", parallel=1)
    ask(*setup, server.url, "some-vlm", parallel=1)
    assert len(server.requests) == 13


def test_a_broken_server_stops_the_run(setup, server):
    server.reply = lambda number: (404, "")
    with pytest.raises(UserError, match="12 pictures have no answer yet"):
        ask(*setup, server.url, "some-vlm", parallel=1)
    assert len(server.requests) < 12


def test_another_vlm_needs_another_folder(setup, server):
    ask(*setup, server.url, "some-vlm")
    with pytest.raises(UserError, match="another --out"):
        ask(*setup, server.url, "other-vlm")


def test_a_wrong_name_can_be_corrected_while_there_are_no_answers(setup, server):
    server.reply = lambda number: (404, "")
    with pytest.raises(UserError):
        ask(*setup, server.url, "wrong-name")
    server.reply = lambda number: (200, "red")
    ask(*setup, server.url, "some-vlm")


def test_phone_picture_is_turned_upright(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6  # turned by 90 degrees
    Image.new("RGB", (20, 10)).save(tmp_path / "phone.jpg", exif=exif)
    assert open_picture(tmp_path / "phone.jpg").size == (10, 20)
