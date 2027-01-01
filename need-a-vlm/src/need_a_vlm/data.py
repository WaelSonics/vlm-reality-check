"""Read the input files: the pictures with their labels, and the question."""

import csv
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageOps


class UserError(Exception):
    """Wrong use or missing data. Shown without a traceback."""


class Pictures(NamedTuple):
    names: list  # as written in the CSV
    paths: list
    labels: np.ndarray  # position of the label in the question file
    groups: np.ndarray  # number of the group
    has_groups: bool  # False: every picture is its own group


class Question(NamedTuple):
    text: str
    labels: list
    sentences: list  # one list of sentences per label


def read_question(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise UserError(f"cannot read {path}: {error}")
    labels = data.get("labels") if isinstance(data, dict) else None
    if not isinstance(labels, dict) or len(labels) < 2 or not isinstance(data.get("question"), str):
        raise UserError(f'{path} needs "question" (a text) and "labels" (two or more)')
    for label, sentences in labels.items():
        if not isinstance(sentences, list) or not sentences or not all(isinstance(s, str) for s in sentences):
            raise UserError(f"{path}: label {label!r} needs a list of one or more sentences")
    if len({normal(label) for label in labels} - {""}) < len(labels):
        raise UserError(f"{path}: two labels are the same without capitals and punctuation, or one is empty")
    return Question(data["question"], list(labels), list(labels.values()))


def read_pictures(path, labels):
    rows = read_csv(path, ["image", "label"])
    if not rows:
        raise UserError(f"{path} has no pictures")
    names = [row["image"] for row in rows]
    if len(set(names)) < len(names):
        raise UserError(f"{path}: a picture is listed twice")
    unknown = sorted({row["label"] for row in rows} - set(labels))
    if unknown:
        raise UserError(f"{path}: labels that are not in the question file: {', '.join(unknown)}")
    has_groups = "group" in rows[0]
    if has_groups and not all(row["group"] for row in rows):
        raise UserError(f"{path}: some pictures have no group; fill the column or remove it")
    groups = np.unique([row["group"] for row in rows], return_inverse=True)[1] if has_groups else np.arange(len(rows))
    folder = Path(path).parent
    label_numbers = np.array([labels.index(row["label"]) for row in rows])
    return Pictures(names, [folder / name for name in names], label_numbers, groups, has_groups)


def read_csv(path, columns):
    try:
        with open(path, newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            rows = [{key: (value or "").strip() for key, value in row.items() if key} for row in reader]
    except (OSError, ValueError) as error:
        raise UserError(f"cannot read {path}: {error}")
    if not set(columns) <= set(reader.fieldnames or []):
        raise UserError(f"{path} needs the columns {','.join(columns)}")
    return rows


def normal(text):
    """An answer without capitals and without punctuation around it: "Red." is "red"."""
    return text.strip(" \t\r\n.,;:!?\"'`*-").casefold()


def open_picture(path):
    """The upright RGB picture. Every contender gets its pixels from here."""
    try:
        with Image.open(path) as picture:
            return ImageOps.exif_transpose(picture).convert("RGB")
    except (OSError, ValueError, SyntaxError) as error:
        raise UserError(f"cannot read the picture {path}: {error}")
