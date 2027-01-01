"""The reference side with fakes for torch and Transformers: only our own code is tested."""

import contextlib
import sys
from types import SimpleNamespace

import pytest

from serving_check.cli import main
from serving_check.draw import draw
from serving_check.store import read_answers

PICTURE = 7  # the picture token


class Batch(dict):
    def to(self, device, dtype):
        return self


class Prompt:
    shape = (1, 50)

    def __eq__(self, token):
        return SimpleNamespace(sum=lambda: 40 if token == PICTURE else 0)


@pytest.fixture
def fake_transformers(monkeypatch):
    calls = {"templates": []}

    class Processor:
        image_processor = SimpleNamespace(size={"shortest_edge": 100, "longest_edge": 900})

        @classmethod
        def from_pretrained(cls, model, **limits):
            if "max_pixels" in limits and model == "takes-limits":
                cls.image_processor.size["longest_edge"] = limits["max_pixels"]
            return cls()

        def apply_chat_template(self, messages, **options):
            calls["templates"].append((messages, options))
            return Batch(input_ids=Prompt())

        def decode(self, tokens, skip_special_tokens):
            return "".join(map(str, tokens))

    class Model:
        config = SimpleNamespace(image_token_id=PICTURE)
        dtype, device = "bfloat16", "cuda:0"

        @classmethod
        def from_pretrained(cls, model, dtype, device_map):
            return cls()

        def generate(self, input_ids, max_new_tokens, do_sample):
            assert do_sample is False
            return [[0] * 50 + [4, 2]]

    contents = {
        "torch": {"inference_mode": contextlib.nullcontext},
        "torchvision": {},
        "transformers": {"AutoProcessor": Processor, "AutoModelForImageTextToText": Model},
    }
    for name, content in contents.items():
        module = SimpleNamespace(__name__=name, __version__="5", **content)
        monkeypatch.setitem(sys.modules, name, module)
    return calls


def command(tmp_path, model, *more):
    questions, out = str(tmp_path / "questions"), str(tmp_path / "reference.jsonl")
    return ["reference", "--model", model, "--questions", questions, "--out", out, *more]


def test_settings_and_answers_are_written(fake_transformers, tmp_path):
    draw(tmp_path / "questions", 5, 5)
    more = ["--max-pixels", "500", "--template-kwargs", '{"enable_thinking": false}']
    assert main(command(tmp_path, "takes-limits", *more)) == 0
    settings, answers = read_answers(tmp_path / "reference.jsonl")
    assert settings["model"] == "takes-limits" and settings["question_set"]["seed"] == 5
    assert settings["pixel_limits"] == {"shortest_edge": 100, "longest_edge": 500}
    assert settings["versions"]["transformers"] == "5"
    row = answers["0000"]
    assert row["reply"] == "42" and row["cut"] is False
    assert (row["prompt_tokens"], row["picture_tokens"]) == (50, 40)
    _, options = fake_transformers["templates"][0]
    assert options["enable_thinking"] is False and options["add_generation_prompt"] is True


def test_a_limit_that_the_model_ignores_is_an_error(fake_transformers, tmp_path, capsys):
    draw(tmp_path / "questions", 5, 5)
    assert main(command(tmp_path, "ignores-limits", "--max-pixels", "500")) == 3
    assert "does not take max_pixels=500" in capsys.readouterr().err


def test_without_the_extra_the_message_says_what_to_install(monkeypatch, tmp_path, capsys):
    monkeypatch.setitem(sys.modules, "torch", None)
    draw(tmp_path / "questions", 5, 5)
    assert main(command(tmp_path, "any")) == 3
    assert "serving-check[reference]" in capsys.readouterr().err


def test_a_crash_is_not_taken_for_a_worse_server(fake_transformers, monkeypatch, tmp_path):
    def crash(*args, **kwargs):
        raise RuntimeError("out of memory")

    draw(tmp_path / "questions", 5, 5)
    monkeypatch.setattr(sys.modules["transformers"].AutoProcessor, "from_pretrained", crash)
    assert main(command(tmp_path, "any")) == 3
