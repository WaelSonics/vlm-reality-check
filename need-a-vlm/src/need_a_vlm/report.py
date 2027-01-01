"""Write report.md from the result of the decision."""

from .data import normal
from .decide import COMMON, VLM


def percent(value):
    return "-" if value is None else f"{100 * value:.1f}"


def cell(text):
    """A text that cannot break a markdown table."""
    text = " ".join(str(text).split()).replace("|", "\\|")
    return text if len(text) <= 60 else text[:57] + "..."


def table(head, rows):
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def write_report(path, result, question, pictures, contenders, vlm_texts, speeds, sources):
    """`speeds` and `sources` are texts by contender name and a list of lines."""
    names, labels, best = list(contenders), question.labels, result["best_cheap"]
    scores = result["contenders"]
    parts = [f"# {result['verdict']}", result["reason"]]
    if "difference" in result:
        low, high = result["difference_interval"]
        parts.append(f"VLM minus best cheap contender: {100 * result['difference']:+.1f} points, "
                     f"95 % interval {100 * low:+.1f} to {100 * high:+.1f}.")
    kind = "groups" if pictures.has_groups else "groups (no group column: every picture is its own group)"
    parts.append("\n".join([f"- Question: {cell(question.text)}",
                            f"- Data: {result['pictures']} pictures, {result['groups']} {kind}, {len(labels)} labels",
                            *[f"- {line}" for line in sources]]))

    rows = []
    for name in names:
        s = scores[name]
        between = "-" if s["interval"] is None else f"{percent(s['interval'][0])} to {percent(s['interval'][1])}"
        rows.append([name, percent(s["balanced_accuracy"]), between, percent(s["accuracy"]),
                     str(s["outside_list"]), speeds.get(name, "-")])
    parts += ["## Scores", table(["contender", "balanced accuracy", "95 % interval", "accuracy",
                                  "answers outside the list", "pictures per second"], rows)]
    parts += ["## Recall of each label", table(["label", "pictures", *names], [
        [cell(label), str((pictures.labels == number).sum()), *[percent(scores[n]["recall"][label]) for n in names]]
        for number, label in enumerate(labels)])]

    if vlm_texts:
        vlm_right, cheap_right = contenders[VLM] == pictures.labels, contenders[best] == pictures.labels
        for title, chosen in [("Only the VLM is right", vlm_right & ~cheap_right),
                              ("Only the best cheap contender is right", cheap_right & ~vlm_right)]:
            found = chosen.nonzero()[0]
            parts.append(f"## {title}: {len(found)} pictures")
            if len(found):
                parts.append(table(["picture", "label", "VLM", best], [
                    [cell(pictures.names[i]), cell(labels[pictures.labels[i]]), cell(vlm_texts[i]),
                     cell(labels[contenders[best][i]])] for i in found[:10]]))
        outside = sorted({normal(text) for text, number in zip(vlm_texts, contenders[VLM]) if number == -1})
        if outside:
            parts.append("Answers outside the list, counted as wrong: "
                         + ", ".join(f"`{cell(text) or '(empty)'}`" for text in outside[:10]))

    parts += ["## How to read this", "\n".join([
        "- Balanced accuracy is the mean of the recall of each label, so a rare label counts as much as a common one.",
        "- The best cheap contender was chosen on these same pictures. The interval includes this choice.",
        "- The trained layer is scored on groups it was not trained on. It needs labelled pictures, sentences do not.",
        f"- '{COMMON}' always gives the same answer: the floor for every other score.",
    ])]
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
