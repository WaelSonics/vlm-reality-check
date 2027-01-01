"""Draws the questions: large, nearly empty pictures with small things to read."""

import json
import random
from functools import lru_cache
from pathlib import Path

import PIL
from PIL import Image, ImageDraw, ImageFont

from .store import ToolError, pixel_hash

PAPER = 250
RULE = 205  # grey of the table lines
STRONG, WEAK = 20, 165  # grey of the text
LEVELS = [
    ("24 px, strong", 24, STRONG),
    ("14 px, strong", 14, STRONG),
    ("14 px, weak", 14, WEAK),
    ("9 px, strong", 9, STRONG),
]
# Of signs that look alike in small text (0OQD, 1IL, 2Z, 5S, 6G, 8B, UV) at most one is used.
CODE_SIGNS = "ACEFHJKMNPRTUWXY34679"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]
GOODS = [
    "Apples", "Bread", "Butter", "Carrots", "Cheese", "Coffee", "Eggs", "Flour", "Honey", "Lemons",
    "Milk", "Onions", "Pasta", "Pears", "Pepper", "Rice", "Salt", "Sugar", "Tea", "Tomatoes",
]


@lru_cache
def font(height):
    """The font that ships with Pillow, at the size where capitals are `height` pixels high."""
    size = height
    while True:
        candidate = ImageFont.load_default(size)
        _, top, _, bottom = candidate.getbbox("H")
        if bottom - top >= height:
            return candidate
        size += 1


def random_place(rng, size, width, height, margin=40):
    """A random top left corner for something of this size."""
    return (
        rng.randint(margin, size[0] - margin - width),
        rng.randint(margin, size[1] - margin - height),
    )


def draw_number(rng, picture, size, height, ink):
    answer = str(rng.randint(10000, 99999))
    place = random_place(rng, size, 5 * height, 2 * height)
    picture.text(place, answer, fill=ink, font=font(height))
    return "Which number is written in the picture?", answer


def draw_table(rng, picture, size, height, ink):
    goods = rng.sample(GOODS, 12)
    values = [[str(rng.randint(100, 999)) for _ in DAYS] for _ in goods]
    rows = [["", *DAYS]] + [[name, *line] for name, line in zip(goods, values)]
    first, column, row = 8 * height, 4 * height, 2 * height
    edges = [0] + [first + column * i for i in range(len(DAYS) + 1)]
    x, y = random_place(rng, size, edges[-1], row * len(rows))
    for i in range(len(rows) + 1):
        picture.line((x, y + row * i, x + edges[-1], y + row * i), fill=(RULE,) * 3)
    for edge in edges:
        picture.line((x + edge, y, x + edge, y + row * len(rows)), fill=(RULE,) * 3)
    for i, cells in enumerate(rows):
        for edge, cell in zip(edges, cells):
            place = (x + edge + height // 2, y + row * i + row // 2)
            picture.text(place, cell, fill=ink, font=font(height), anchor="lm")
    i, j = rng.randrange(len(goods)), rng.randrange(len(DAYS))
    return f"Which number is in the row {goods[i]} and the column {DAYS[j]}?", values[i][j]


def draw_code(rng, picture, size, height, ink):
    width, tall = size
    places = {
        "at the top left": (0.15, 0.1),
        "at the top right": (0.85, 0.1),
        "in the centre": (0.5, 0.5),
        "at the bottom left": (0.15, 0.9),
        "at the bottom right": (0.85, 0.9),
    }
    codes = {place: "".join(rng.choices(CODE_SIGNS, k=6)) for place in places}
    for place, (x, y) in places.items():
        spot = (int(width * x) + rng.randint(-30, 30), int(tall * y) + rng.randint(-30, 30))
        picture.text(spot, codes[place], fill=ink, font=font(height), anchor="mm")
    place = rng.choice(list(places))
    return f"Which code is written {place} of the picture?", codes[place]


def draw_count(rng, picture, size, height, ink):
    circles, triangles = rng.randint(3, 9), rng.randint(3, 9)
    cell = 3 * height
    columns, rows = (side // cell for side in size)
    spots = rng.sample(range(columns * rows), circles + triangles)
    for i, spot in enumerate(spots):
        x = spot % columns * cell + rng.randint(height // 2, cell - 2 * height)
        y = spot // columns * cell + rng.randint(height // 2, cell - 2 * height)
        if i < circles:
            picture.ellipse((x, y, x + height, y + height), fill=ink)
        else:
            corners = [(x, y + height), (x + height, y + height), (x + height // 2, y)]
            picture.polygon(corners, fill=ink)
    return "How many circles are in the picture? Do not count the triangles.", str(circles)


def draw_lines(rng, picture, size, height, ink):
    """Both lines start at the same x, so the difference is a small step at the right end."""
    short, answer = rng.randint(400, 700), rng.choice("AB")
    gap = 3 * height
    x, y = random_place(rng, size, short + 4 * height, gap + height)
    for i, name in enumerate("AB"):
        middle = y + height // 2 + gap * i
        start = x + 2 * height
        end = start + short + (height if name == answer else 0)
        picture.text((x, middle), name, fill=ink, font=font(height), anchor="lm")
        picture.line((start, middle, end, middle), fill=ink, width=3)
    return "Which line is longer, A or B?", answer


GROUPS = {
    "number": draw_number,
    "table": draw_table,
    "code": draw_code,
    "count": draw_count,
    "lines": draw_lines,
}


def draw(folder, seed=0, n=200):
    """Write the pictures, questions.jsonl and set.json. The same seed gives the same pixels."""
    folder = Path(folder)
    question_set = {"seed": seed, "n": n, "pillow": PIL.__version__}
    if n < 1:
        raise ToolError("--n must be 1 or more")
    if (folder / "set.json").exists():  # written last, so the set is complete
        old = json.loads((folder / "set.json").read_text())
        if old != question_set:
            raise ToolError(f"{folder} holds another question set ({old}): use a new folder")
        print(f"the {n} questions are already in {folder}")
        return
    (folder / "images").mkdir(parents=True, exist_ok=True)
    lines = []
    for i in range(n):
        group = list(GROUPS)[i % len(GROUPS)]
        level, height, grey = LEVELS[i // len(GROUPS) % len(LEVELS)]
        rng = random.Random(f"{seed}-{i}")
        image = Image.new("RGB", (rng.randint(1000, 1600), rng.randint(1000, 1600)), (PAPER,) * 3)
        picture, ink = ImageDraw.Draw(image), (grey,) * 3
        question, answer = GROUPS[group](rng, picture, image.size, height, ink)
        file = f"images/{i:04d}-{group}.png"
        image.save(folder / file)
        row = {"id": f"{i:04d}", "group": group, "level": level, "image": file}
        row |= {"question": question, "answer": answer, "pixels": pixel_hash(image)}
        lines.append(json.dumps(row) + "\n")
    (folder / "questions.jsonl").write_text("".join(lines))
    (folder / "set.json").write_text(json.dumps(question_set) + "\n")
    print(f"{n} questions drawn in {folder}")
