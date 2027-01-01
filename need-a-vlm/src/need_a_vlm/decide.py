"""Score the contenders on the same pictures and decide. No model and no network here."""

import math

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from .data import normal
from .embed import unit

COMMON, SENTENCES, TRAINED = "most common answer", "small model, sentences only", "small model, trained layer"
VLM = "VLM"
SAMPLES = 2000
FOLDS = 5
SCALE = 10  # vectors of length 1 are too short for the default regularisation of the trained layer
MIN_GROUPS = 20
MIN_PER_LABEL = 5
# An event that never happened in n groups can still have a true rate of up to 3.7 / n
# (0.975 confidence: -ln(0.025) = 3.7). The bootstrap alone would say 0.
UNSEEN = 3.7


def by_sentences(vectors, sentence_vectors, sentences):
    """The label whose mean sentence vector is closest to the picture."""
    ends = np.cumsum([len(group) for group in sentences])[:-1]
    means = [part.mean(axis=0) for part in np.split(unit(sentence_vectors), ends)]
    return (vectors @ unit(np.array(means)).T).argmax(axis=1)


def by_training(vectors, labels, groups):
    """Every picture is answered by a layer that never saw a picture of its group.
    None when the data cannot be split into training and test."""
    folds = min(FOLDS, groups.max() + 1, np.bincount(labels).max())
    if folds < 2:
        return None
    vectors = vectors * SCALE
    answers = np.full(len(labels), -1)
    splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=0)
    for train, test in splitter.split(vectors, labels, groups):
        if len(set(labels[train])) == 1:
            answers[test] = labels[train][0]
            continue
        layer = LogisticRegression(class_weight="balanced", max_iter=2000)
        answers[test] = layer.fit(vectors[train], labels[train]).predict(vectors[test])
    return answers


def match(texts, labels):
    """Position of each answer in the list of labels, -1 when it is not in the list."""
    numbers = {normal(label): number for number, label in enumerate(labels)}
    return np.array([numbers.get(normal(text), -1) for text in texts])


def recalls(answers, truth, n_labels):
    """Share of right answers for each label. A label without pictures gives nan."""
    return np.array([(answers[truth == label] == label).mean() if (truth == label).any() else np.nan
                     for label in range(n_labels)])


def bootstrap(answers, truth, groups, n_labels):
    """Balanced accuracy of each contender in 2,000 samples of whole groups: one row per sample."""
    hits = np.stack([np.ones(len(truth)), *[a == truth for a in answers]], axis=1)  # column 0 counts the pictures
    n_groups = groups.max() + 1
    table = np.zeros((n_groups, hits.shape[1], n_labels))
    np.add.at(table, (groups, slice(None), truth), hits)
    random = np.random.default_rng(0)
    scores = []
    for _ in range(SAMPLES // 100):
        times_drawn = random.multinomial(n_groups, np.full(n_groups, 1 / n_groups), size=100).astype(float)
        sums = np.tensordot(times_drawn, table, axes=1)
        with np.errstate(invalid="ignore"):  # a rare label can be missing in a sample
            scores.append(np.nanmean(sums[:, 1:] / sums[:, :1], axis=2))
    return np.concatenate(scores)


def interval(value, samples, unseen, lowest):
    """95 % interval, never narrower than what a sample of this size can rule out."""
    low, high = np.percentile(samples, [2.5, 97.5])
    return [float(max(min(low, value - unseen), lowest)), float(min(max(high, value + unseen), 1))]


def decide(contenders, truth, groups, labels, margin):
    """`contenders` maps a name to its answers (label numbers, -1 for an answer outside the list).
    All scores are shares between 0 and 1, `margin` too."""
    names, n_groups, n_labels = list(contenders), int(groups.max()) + 1, len(labels)
    groups_per_label = [len(set(groups[truth == label])) for label in range(n_labels)]
    unseen = UNSEEN / (n_labels * max(min(groups_per_label), 1))
    samples = bootstrap(list(contenders.values()), truth, groups, n_labels)
    table = {}
    for column, name in enumerate(names):
        recall = recalls(contenders[name], truth, n_labels)
        score = float(np.nanmean(recall))
        table[name] = {
            "balanced_accuracy": score,
            # Always the same answer: this score is known, it has no interval.
            "interval": None if name == COMMON else interval(score, samples[:, column], unseen, 0),
            "accuracy": float((contenders[name] == truth).mean()),
            "recall": {label: None if np.isnan(r) else float(r) for label, r in zip(labels, recall)},
            "outside_list": int((contenders[name] == -1).sum()),
        }
    score = {name: table[name]["balanced_accuracy"] for name in names}
    cheap = [name for name in names if name != VLM]
    best = max(cheap, key=score.get)
    result = {"verdict": "NOT DECIDED", "best_cheap": best, "margin": margin, "groups": n_groups,
              "pictures": len(truth), "contenders": table}
    if VLM in contenders:
        # The best cheap contender is chosen again inside every sample.
        gains = samples[:, names.index(VLM)] - samples[:, [names.index(name) for name in cheap]].max(axis=1)
        difference = score[VLM] - score[best]
        low, high = interval(difference, gains, unseen, -1)
        result.update(difference=difference, difference_interval=[low, high])

    problems = []
    if n_groups < MIN_GROUPS:
        problems.append(f"There are only {n_groups} groups, at least {MIN_GROUPS} are needed.")
    for number, count in enumerate(groups_per_label):
        if count < MIN_PER_LABEL:
            problems.append(f"The label '{labels[number]}' has only {(truth == number).sum()} pictures "
                            f"in {count} groups, at least {MIN_PER_LABEL} groups are needed.")
    winner = max(names, key=score.get)
    if not problems and (winner == COMMON or table[winner]["interval"][0] <= score[COMMON]):
        problems.append("No contender is clearly better than always giving the most common answer. "
                        "The labels or the question may be the problem.")
    if VLM not in contenders:
        problems.append(f"There are no VLM answers. A VLM without a single mistake would be "
                        f"{100 * (1 - score[best]):.1f} points better than the best cheap contender ({best}).")
    if problems:
        result["reason"] = " ".join(problems)
    elif low > margin:
        result.update(verdict="NEEDED", reason=f"The VLM is at least {100 * low:.1f} points better than the best "
                      f"cheap contender ({best}). The margin is {100 * margin:g} points.")
    elif high < margin:
        gain = f"at most {100 * high:.1f} points" if high > 0 else "not"
        result.update(verdict="NOT NEEDED", reason=f"The VLM is {gain} better than the best cheap contender ({best}). "
                      f"The margin is {100 * margin:g} points.")
    else:
        result["reason"] = (f"The margin of {100 * margin:g} points lies inside the interval of the difference. "
                            + more_groups(difference, low, high, margin, n_groups))
    return result


def more_groups(difference, low, high, margin, n_groups):
    """The interval shrinks with the square root of the number of groups."""
    gap = abs(difference - margin)
    side = difference - low if difference > margin else high - difference
    if gap * 10 <= side:  # more than 100 times the groups
        return "The difference is so close to the margin that more pictures may never decide it."
    more = math.ceil(n_groups * ((side / gap) ** 2 - 1)) or 1
    return f"About {more} more groups would decide it, if the difference stays the same."
