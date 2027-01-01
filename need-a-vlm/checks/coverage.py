"""Does the 95 % interval of (VLM minus best cheap) cover the true difference? Made-up right/wrong answers, known rates."""
import sys
import numpy as np
from need_a_vlm.decide import COMMON, SENTENCES, TRAINED, VLM, decide

REPEATS = int(sys.argv[1]) if len(sys.argv) > 1 else 400
LABELS = ["a", "b"]
rng = np.random.default_rng(7)

def one(n_groups, size, rare, rates, spread):
    """rates: true recall for (sentences, trained, vlm). spread: how much a group shares its luck (beta distribution)."""
    group_label = np.zeros(n_groups, int); group_label[:max(5, int(rare * n_groups))] = 1
    truth, groups = np.repeat(group_label, size), np.repeat(np.arange(n_groups), size)
    contenders = {COMMON: np.zeros(len(truth), int)}
    for name, rate in zip((SENTENCES, TRAINED, VLM), rates):
        p = rng.beta(rate * spread, (1 - rate) * spread, n_groups) if spread else np.full(n_groups, rate)
        right = rng.random(len(truth)) < p[groups]
        contenders[name] = np.where(right, truth, 1 - truth)
    return decide(contenders, truth, groups, LABELS, 0.03)

cases = {
    "100 pictures, 80/70/85": (100, 1, .5, (.80, .70, .85), 0),
    "300 pictures, 80/70/85": (300, 1, .5, (.80, .70, .85), 0),
    "300 pictures, rare label 20 %": (300, 1, .2, (.80, .70, .85), 0),
    "300 pictures, cheap tied 80/80/85": (300, 1, .5, (.80, .80, .85), 0),
    "300 pictures, true gain = margin 82/70/85": (300, 1, .5, (.82, .70, .85), 0),
    "60 groups of 5, 80/70/85": (60, 5, .5, (.80, .70, .85), 2),
    "20 groups of 10, 80/60/85": (20, 10, .5, (.80, .60, .85), 2),
    "40 pictures near the ceiling 97/90/98": (40, 1, .5, (.97, .90, .98), 0),
    "300 pictures near the ceiling 98/95/99": (300, 1, .5, (.98, .95, .99), 0),
    "40 pictures, needed 93/90/99": (40, 1, .5, (.93, .90, .99), 0),
}
inside_all = total = 0
for name, case in cases.items():
    true = case[3][2] - max(case[3][:2])
    right_verdict = "NEEDED" if true > .03 + 1e-9 else "NOT NEEDED"
    inside, below, above, wrong, verdicts = 0, 0, 0, 0, {}
    for _ in range(REPEATS):
        r = one(*case); low, high = r["difference_interval"]
        inside += low <= true <= high; below += high < true; above += low > true
        verdicts[r["verdict"]] = verdicts.get(r["verdict"], 0) + 1
        wrong += r["verdict"] not in (right_verdict, "NOT DECIDED")
    inside_all += inside; total += REPEATS
    print(f"{name:45s} true {100*true:4.1f}  covered {100*inside/REPEATS:5.1f} %  interval too low {100*below/REPEATS:4.1f} too high {100*above/REPEATS:4.1f}  wrong verdict {100*wrong/REPEATS:4.1f} %  {verdicts}", flush=True)
print(f"all: {100*inside_all/total:.1f} % of {total}")
