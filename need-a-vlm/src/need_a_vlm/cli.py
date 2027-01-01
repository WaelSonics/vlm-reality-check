"""The command line."""

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np

from .ask import ask, make_prompt, read_answers, read_info
from .data import UserError, read_pictures, read_question
from .decide import COMMON, SENTENCES, TRAINED, VLM, by_sentences, by_training, decide, match
from .embed import DEFAULT_MODEL, embed, load_vectors
from .report import write_report

EXIT_CODES = {"NOT NEEDED": 0, "NEEDED": 1, "NOT DECIDED": 2}
ERROR = 3


class Parser(argparse.ArgumentParser):
    def error(self, message):  # argparse would exit with 2, which means NOT DECIDED here
        self.print_usage(sys.stderr)
        self.exit(ERROR, f"error: {message}\n")


def main(argv=None):
    args = make_parser().parse_args(argv)
    try:
        if args.command == "run" and args.url and (args.answers or not args.vlm):
            raise UserError("--url needs --vlm (the model name on the server) and no --answers")
        question = read_question(args.question)
        pictures = read_pictures(args.data, question.labels)
        args.out.mkdir(parents=True, exist_ok=True)
        if args.command in ("embed", "run"):
            embed(pictures, question, args.out, args.model)
        if args.command == "ask" or args.command == "run" and args.url:
            ask(pictures, question, args.out, args.url, args.vlm, args.parallel)
        if args.command in ("decide", "run"):
            return EXIT_CODES[run_decide(pictures, question, args.out, args.answers, args.margin / 100)]
        return 0
    except UserError as error:
        print(f"error: {error}", file=sys.stderr)
    except Exception:  # Python would exit with 1, which means NEEDED here
        traceback.print_exc()
    return ERROR


def make_parser():
    parser = Parser(prog="need-a-vlm", description="Does your question need a VLM, or is a small model enough?")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in [("embed", "compute the vectors of the small model"), ("ask", "ask the VLM about every picture"),
                       ("decide", "score the contenders and decide, needs no model"), ("run", "all three steps")]:
        command = commands.add_parser(name, help=text, description=text,
                                      formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        command.add_argument("--data", required=True, help="CSV with the columns image,label and optionally group")
        command.add_argument("--question", required=True, help="JSON with the question, the labels, their sentences")
        command.add_argument("--out", required=True, type=Path, help="folder for all results")
        if name in ("embed", "run"):
            command.add_argument("--model", default=DEFAULT_MODEL, help="small image-text model on Hugging Face")
        if name in ("ask", "run"):
            command.add_argument("--url", required=name == "ask", help="server, for example http://localhost:8000/v1")
            command.add_argument("--vlm", required=name == "ask", help="model name that the server knows")
            command.add_argument("--parallel", type=int, default=4, choices=range(1, 65), metavar="N",
                                 help="requests at the same time")
        if name in ("decide", "run"):
            command.add_argument("--answers", type=Path, help="CSV with saved VLM answers (image,answer)")
            command.add_argument("--margin", type=margin, default=3.0, help="points the VLM must be better")
    return parser


def margin(text):
    value = float(text)
    if not 0 <= value < 100:
        raise ValueError
    return value


def run_decide(pictures, question, out, answers_file, margin):
    vectors_path = out / "vectors.npz"
    if not vectors_path.exists():
        raise UserError(f"{vectors_path} is missing; run `need-a-vlm embed` first")
    saved = load_vectors(vectors_path)
    rows = {name: row for row, name in enumerate(saved["images"].tolist())}
    if not set(pictures.names) <= set(rows) or saved["sentences"].tolist() != sum(question.sentences, []):
        raise UserError(f"{vectors_path} does not fit the pictures or the sentences; run `need-a-vlm embed` again")
    vectors = saved["vectors"][[rows[name] for name in pictures.names]]

    truth, groups = pictures.labels, pictures.groups
    contenders = {COMMON: np.full(len(truth), np.bincount(truth).argmax()),
                  SENTENCES: by_sentences(vectors, saved["sentence_vectors"], question.sentences)}
    trained = by_training(vectors, truth, groups)
    if trained is not None:
        contenders[TRAINED] = trained
    small_speed = f"{saved['count'] / saved['seconds']:.1f} ({saved['device']})"
    speeds = {SENTENCES: small_speed, TRAINED: small_speed}
    sources = [f"Small model: {saved['model']}"]

    texts, info = None, read_info(out)
    if answers_file:
        answers = read_answers(answers_file)
        sources.append(f"VLM answers: read from the file {answers_file.name}")
    elif info:
        if info["prompt"] != make_prompt(question):
            raise UserError(f"the answers in {out} belong to another question; use another --out")
        answers = read_answers(out / "answers.jsonl")
        sources.append(f"VLM: {info['model']}")
        if info["count"]:
            speeds[VLM] = f"{info['count'] / info['seconds']:.1f} ({info['parallel']} requests at a time)"
    if answers_file or info:
        missing = [name for name in pictures.names if name not in answers]
        if missing:
            raise UserError(f"{len(missing)} pictures have no VLM answer, for example {missing[0]}")
        texts = [answers[name] for name in pictures.names]
        contenders[VLM] = match(texts, question.labels)

    result = decide(contenders, truth, groups, question.labels, margin)
    (out / "result.json").write_text(json.dumps(result, indent=2))
    write_report(out / "report.md", result, question, pictures, contenders, texts, speeds, sources)
    print(f"{result['verdict']}: {result['reason']}\nReport: {out / 'report.md'}")
    return result["verdict"]


if __name__ == "__main__":
    sys.exit(main())
