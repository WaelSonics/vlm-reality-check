import json

import pytest
from PIL import Image

from serving_check.draw import GROUPS, LEVELS, PAPER, draw, font
from serving_check.store import ToolError, clean, load_questions, read_picture


def test_same_seed_same_pixels_other_seed_other_pixels(tmp_path):
    for name, seed in (("a", 3), ("b", 3), ("c", 4)):
        draw(tmp_path / name, seed, 20)
    a, b, c = (load_questions(tmp_path / name)[1]["hash"] for name in "abc")
    assert a == b != c


def test_every_group_and_level_has_ten_questions(questions):
    rows, _ = load_questions(questions)
    cells = [(row["group"], row["level"]) for row in rows]
    assert {cells.count((group, level[0])) for group in GROUPS for level in LEVELS} == {10}


def test_pictures_are_large_and_nothing_touches_the_border(questions):
    for row in load_questions(questions)[0]:
        with Image.open(questions / row["image"]) as image:
            assert all(1000 <= side <= 1600 for side in image.size)
            ink = image.convert("L").point(lambda grey: 255 if grey < PAPER else 0).getbbox()
            assert ink[0] > 2 and ink[1] > 2
            assert ink[2] < image.width - 2 and ink[3] < image.height - 2


def test_answers_survive_cleaning(questions):
    rows, _ = load_questions(questions)
    assert all(clean(row["answer"]) == row["answer"] for row in rows)
    assert clean(" 7k-4.x\n") == "7K4X"


def test_text_height_is_the_height_of_the_capitals():
    for _, height, _ in LEVELS:
        _, top, _, bottom = font(height).getbbox("H")
        assert bottom - top == height


def test_another_set_or_a_changed_picture_is_refused(tmp_path):
    draw(tmp_path, 0, 5)
    with pytest.raises(ToolError, match="another question set"):
        draw(tmp_path, 1, 5)
    row = json.loads((tmp_path / "questions.jsonl").read_text().splitlines()[0])
    image = Image.open(tmp_path / row["image"])
    image.resize((500, 500)).save(tmp_path / row["image"])
    with pytest.raises(ToolError, match="not the picture"):
        read_picture(tmp_path, row)
