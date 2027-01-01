"""The command line. Exit codes: 0 good, 1 worse, 2 not decided, 3 wrong use or error."""

import argparse
import json
import sys
import traceback
from pathlib import Path

from .ask import ask
from .compare import NOT_DECIDED, SAME, WORSE, check_same_set, compare
from .draw import draw
from .reference import reference
from .store import ToolError, load_questions

EXIT_CODES = {SAME: 0, WORSE: 1, NOT_DECIDED: 2}


def json_object(text):
    try:
        value = json.loads(text)
    except ValueError:
        value = None
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError('must be a JSON object, for example {"top_k": 1}')
    return value


def parse(argv):
    title = "Does your server read pictures as well as the model can?"
    parser = argparse.ArgumentParser(prog="serving-check", description=title)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, text, **needed):
        sub = commands.add_parser(name, help=text, description=text)
        for option, value in needed.items():
            sub.add_argument(f"--{option}", required=True, metavar=value)
        return sub

    draw_it = command("draw", "Draw the pictures and the questions.", out="DIR")
    ask_it = command(
        "ask", "Ask the questions to the server.",
        server="URL", model="NAME", questions="DIR", out="FILE",
    )
    refer = command(
        "reference", "Ask the questions to plain Transformers.",
        model="HF_ID", questions="DIR", out="FILE",
    )
    command(
        "compare", "Compare the two answer files and write the report.",
        server="FILE", reference="FILE", out="DIR",
    )
    run_all = command("run", "All steps in one go.", server="URL", model="NAME", out="DIR")

    for sub in (draw_it, run_all):
        sub.add_argument("--seed", type=int, default=0)
        sub.add_argument("--n", type=int, default=200, help="number of questions (default 200)")
    for sub in (ask_it, run_all):
        sub.add_argument("--api-key-env", metavar="VAR", help="variable that holds the API key")
        sub.add_argument("--extra-body", type=json_object, metavar="JSON", help="added to requests")
    for sub in (refer, run_all):
        sub.add_argument("--min-pixels", type=int, help="smallest picture area the model gets")
        sub.add_argument("--max-pixels", type=int, help="largest picture area the model gets")
    refer.add_argument("--template-kwargs", type=json_object, metavar="JSON", help="template values")
    run_all.add_argument("--reference-model", metavar="HF_ID", help="default: the same as --model")
    run_all.add_argument("--reference", metavar="FILE", help="use this saved reference file")
    return parser.parse_args(argv)


def run(args):
    if args.reference and (args.reference_model or args.min_pixels or args.max_pixels):
        raise ToolError("--reference is a finished file, its model and pixel limits cannot change")
    out = Path(args.out)
    questions, server_file = out / "questions", out / "server.jsonl"
    reference_file = args.reference or out / "reference.jsonl"
    draw(questions, args.seed, args.n)
    if args.reference:  # find a wrong file now, not after the slow part
        check_same_set(load_questions(questions)[1], args.reference)
    ask(args.server, args.model, questions, server_file, args.api_key_env, args.extra_body)
    if not args.reference:
        template_kwargs = (args.extra_body or {}).get("chat_template_kwargs")
        model = args.reference_model or args.model
        limits = args.min_pixels, args.max_pixels
        reference(model, questions, reference_file, *limits, template_kwargs)
    return EXIT_CODES[compare(server_file, reference_file, out)]


def main(argv=None):
    try:
        args = parse(argv)
    except SystemExit as stop:  # argparse uses 2 for wrong use, which means "not decided" here
        return 3 if stop.code else 0
    try:
        if args.command == "draw":
            draw(args.out, args.seed, args.n)
        elif args.command == "ask":
            more = args.api_key_env, args.extra_body
            return 3 if ask(args.server, args.model, args.questions, args.out, *more) else 0
        elif args.command == "reference":
            limits = args.min_pixels, args.max_pixels
            reference(args.model, args.questions, args.out, *limits, args.template_kwargs)
        elif args.command == "compare":
            return EXIT_CODES[compare(args.server, args.reference, args.out)]
        else:
            return run(args)
    except (ToolError, OSError) as error:
        print(f"serving-check: {error}", file=sys.stderr)
        return 3
    except Exception:  # Python's own exit code for a crash is 1, which means "worse" here
        traceback.print_exc()
        return 3
    return 0
