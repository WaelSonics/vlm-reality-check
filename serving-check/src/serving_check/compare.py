"""Compares the two answer files question by question and writes the report."""

import json
import math
import statistics
from itertools import product
from pathlib import Path

from .store import ToolError, clean, describe_tokens, read_answers

SAME, WORSE, NOT_DECIDED = "SAME", "WORSE", "NOT DECIDED"
Z = statistics.NormalDist().inv_cdf(0.975)


def mcnemar(lost, gained):
    """Exact two-sided McNemar test: is the split of the changed answers a fair coin?"""
    n = lost + gained
    tail = sum(math.comb(n, k) for k in range(min(lost, gained) + 1))
    return min(1.0, 2 * tail / 2**n)


def wilson(right, n):
    """95 % score interval of one proportion."""
    middle = right + Z**2 / 2
    half = Z * math.sqrt(right * (n - right) / n + Z**2 / 4)
    return (middle - half) / (n + Z**2), (middle + half) / (n + Z**2)


def newcombe(both, lost, gained, neither):
    """95 % interval of server minus reference for paired answers (Newcombe 1998, method 10)."""
    n = both + lost + gained + neither
    server, reference = (both + gained) / n, (both + lost) / n
    server_low, server_high = wilson(both + gained, n)
    reference_low, reference_high = wilson(both + lost, n)
    margins = (both + lost) * (gained + neither) * (both + gained) * (lost + neither)
    link = both * neither - lost * gained
    if link > 0:  # his continuity correction
        link = max(link - n / 2, 0)
    phi = link / math.sqrt(margins) if margins else 0
    down, up = server - server_low, reference_high - reference
    low = server - reference - math.sqrt(down**2 - 2 * phi * down * up + up**2)
    up, down = server_high - server, reference - reference_low
    high = server - reference + math.sqrt(up**2 - 2 * phi * up * down + down**2)
    return low, high


def decide(both, lost, gained, neither):
    """Return the verdict, the reason, the p value and the interval."""
    n = both + lost + gained + neither
    right = 100 * (both + lost) / n
    p = mcnemar(lost, gained)
    low, high = newcombe(both, lost, gained, neither)
    interval = f"95 % interval {100 * low:+.1f} to {100 * high:+.1f} points"
    if p < 0.01 and 100 * (lost - gained) >= 3 * n:
        verdict, reason = WORSE, f"The server reads {100 * (lost - gained) / n:.1f} points less."
    elif right > 97:  # after WORSE: a loss that shows on easy or hard questions is still a loss
        verdict, reason = NOT_DECIDED, f"Too easy: the reference has {right:.1f} % right."
    elif right < 20:
        verdict, reason = NOT_DECIDED, f"Too hard: the reference has only {right:.1f} % right."
    elif low > -0.05:
        verdict, reason = SAME, f"A loss of 5 points or more is ruled out ({interval})."
    else:
        verdict = NOT_DECIDED
        reason = (
            f"A loss is not proven and a loss of 5 points is not ruled out ({interval}). "
            "Draw more questions."
        )
    return verdict, reason, p, (low, high)


def tally(pairs):
    """Count (both right, lost, gained, neither right) over pairs of (reference, server) rows."""
    marks = [tuple(clean(row["reply"]) == clean(row["answer"]) for row in pair) for pair in pairs]
    return [marks.count(mark) for mark in product((True, False), repeat=2)]


def token_difference(pairs):
    """The words are the same on both sides, so a difference comes from the picture."""
    pairs = [(ref["prompt_tokens"], srv["prompt_tokens"]) for ref, srv in pairs]
    differences = [server - ref for ref, server in pairs if None not in (ref, server)]
    if not differences:
        return "Not known: at least one side gives no token count."
    low, high = min(differences), max(differences)
    if low == high == 0:
        return "The same on every question."
    if low == high:
        return (
            f"The server counts {low:+d} tokens on every question. A constant difference often "
            "comes from the chat template and not from the picture."
        )
    changed = sum(difference != 0 for difference in differences)
    return (
        f"Different on {changed} of {len(differences)} questions: server minus reference is "
        f"{statistics.median(differences):+g} in the middle, from {low:+d} to {high:+d}. The two "
        "sides probably resize the pictures differently: look at the pixel limits first."
    )


def quote(text):
    """A model's answer as a safe table cell."""
    text = " ".join(text.split()).replace("|", "/").replace("`", "'")
    return f"`{text[:40]}`" if text else "(empty)"


def write_report(out, result, server, reference, pairs):
    both, lost, gained, neither = result["counts"].values()
    n = len(pairs)
    low, high = result["interval"]
    lines = [
        "# serving-check report",
        "",
        f"**{result['verdict']}.** {result['reason']}",
        "",
        "| | Reference | Server |",
        "|---|---|---|",
        f"| Model | {reference['model']} | {server['model']} |",
        f"| Right | {both + lost} of {n} | {both + gained} of {n} |",
        f"| Pixel limits | {reference.get('pixel_limits', 'not known')} | not known |",
    ]
    tokens = [describe_tokens([pair[side] for pair in pairs]) for side in (0, 1)]
    lines.append(f"| Prompt tokens per question | {tokens[0]} | {tokens[1]} |")
    cut = [sum(pair[side]["cut"] for pair in pairs) for side in (0, 1)]
    lines += [
        f"| Answers cut at the token limit | {cut[0]} | {cut[1]} |",
        "",
        f"- Lost (reference right, server wrong): {lost}. Gained (the other way): {gained}.",
        f"- Exact McNemar test: p = {result['p']:.2g}.",
        f"- Server minus reference: {100 * (gained - lost) / n:+.1f} points, "
        f"95 % interval {100 * low:+.1f} to {100 * high:+.1f}.",
        f"- Prompt tokens: {result['tokens']}",
        f"- Groups in the useful range (reference 20 to 97 % right): {result['useful'] or 'none'}.",
    ]
    if result["only_one_side"]:
        lines.append(f"- Left out, answered by one side only: {result['only_one_side']} questions.")
    if any(cut):
        lines.append("- Cut answers: the model may be thinking. Switch that off on both sides.")
    lines += ["", "## By group and difficulty", ""]
    lines += ["| Group | Difficulty | Questions | Reference right | Server right | Lost | Gained |"]
    lines += ["|---|---|---|---|---|---|---|"]
    cells = dict.fromkeys((ref["group"], ref["level"]) for ref, _ in pairs)
    for group, level in sorted(cells, key=lambda cell: cell[0]):  # keeps the levels in order
        cell = [pair for pair in pairs if (pair[0]["group"], pair[0]["level"]) == (group, level)]
        a, b, c, _ = tally(cell)
        lines.append(f"| {group} | {level} | {len(cell)} | {a + b} | {a + c} | {b} | {c} |")
    lines += ["", "## Examples of lost questions", ""]
    examples = [pair for pair in pairs if tally([pair])[1]][:5]
    if examples:
        lines += ["| Picture | Question | Right answer | Server |", "|---|---|---|---|"]
    for ref, srv in examples:
        cells = ref["image"], ref["question"], ref["answer"], quote(srv["reply"])
        lines.append(f"| {' | '.join(cells)} |")
    if not examples:
        lines.append("None.")
    lines += ["", "## Settings", "", "```json"]
    lines += [json.dumps({"reference": reference, "server": server}, indent=2), "```", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def check_same_set(question_set, reference_file):
    """Refuse a reference made with other pictures or other words."""
    other = read_answers(reference_file)[0]["question_set"]
    if other["hash"] != question_set["hash"]:
        raise ToolError(
            f"{reference_file} belongs to another question set ({other} and not {question_set}). "
            "Use the same seed, number of questions and Pillow version, or copy the folder."
        )


def compare(server_file, reference_file, out):
    """Write report.md and result.json. Return the verdict."""
    server, server_answers = read_answers(server_file)
    reference, reference_answers = read_answers(reference_file)
    check_same_set(server["question_set"], reference_file)
    shared = sorted(server_answers.keys() & reference_answers.keys())
    if not shared:
        raise ToolError("no question was answered by both sides")
    pairs = [(reference_answers[i], server_answers[i]) for i in shared]
    counts = tally(pairs)
    verdict, reason, p, interval = decide(*counts)
    useful = []
    for group in dict.fromkeys(ref["group"] for ref, _ in pairs):
        a, b, c, d = tally([pair for pair in pairs if pair[0]["group"] == group])
        if 20 <= 100 * (a + b) / (a + b + c + d) <= 97:
            useful.append(group)
    result = {
        "verdict": verdict,
        "reason": reason,
        "counts": dict(zip(("both_right", "lost", "gained", "neither_right"), counts)),
        "p": p,
        "interval": interval,
        "tokens": token_difference(pairs),
        "useful": ", ".join(useful),
        "only_one_side": len(server_answers.keys() ^ reference_answers.keys()),
    }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    write_report(out, result, server, reference, pairs)
    print(f"{verdict}. {reason}")
    print(f"prompt tokens: {result['tokens']}")
    print(f"report: {out / 'report.md'}")
    return verdict
