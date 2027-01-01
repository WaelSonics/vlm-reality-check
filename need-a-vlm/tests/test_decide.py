import numpy as np
import pytest

from need_a_vlm.decide import COMMON, SENTENCES, TRAINED, VLM, by_sentences, by_training, decide, match, more_groups

LABELS = ["cat", "dog"]


def answers(truth, share_right, seed):
    """Made-up answers with exactly this share right for each label."""
    random, result = np.random.default_rng(seed), truth.copy()
    for label in set(truth):
        places = random.permutation(np.flatnonzero(truth == label))
        result[places[round(share_right * len(places)):]] = 1 - label
    return result


def judge(cheap, vlm, pictures=400, groups=None, margin=0.03):
    truth = np.arange(pictures) % 2
    contenders = {COMMON: np.zeros(pictures, int), SENTENCES: answers(truth, cheap, 1), VLM: answers(truth, vlm, 2)}
    return decide(contenders, truth, np.arange(pictures) if groups is None else groups, LABELS, margin)


def test_needed():
    result = judge(cheap=0.70, vlm=0.95)
    assert result["verdict"] == "NEEDED"
    assert result["difference"] == pytest.approx(0.25)
    assert result["difference_interval"][0] > 0.03


def test_not_needed():
    result = judge(cheap=0.97, vlm=0.96)
    assert result["verdict"] == "NOT NEEDED"
    assert result["best_cheap"] == SENTENCES


def test_not_decided_says_how_many_more_groups():
    result = judge(cheap=0.80, vlm=0.90, pictures=100)
    assert result["verdict"] == "NOT DECIDED"
    assert "more groups would decide it" in result["reason"]


def test_a_worse_vlm_is_not_needed():
    assert "The VLM is not better" in judge(cheap=1.0, vlm=0.9)["reason"]


def test_margin_changes_the_verdict():
    assert judge(cheap=0.70, vlm=0.95, margin=0.40)["verdict"] == "NOT NEEDED"


def test_few_groups_never_decide():
    result = judge(cheap=0.5, vlm=1.0, pictures=400, groups=np.arange(400) // 2 % 19)
    assert result["verdict"] == "NOT DECIDED"
    assert "only 19 groups" in result["reason"]


def test_rare_label_is_named():
    truth = np.array([0] * 200 + [1] * 4)
    contenders = {COMMON: truth * 0, SENTENCES: truth * 0, VLM: truth}
    result = decide(contenders, truth, np.arange(204), LABELS, 0.03)
    assert result["verdict"] == "NOT DECIDED"
    assert "'dog' has only 4 pictures" in result["reason"]


def test_label_without_pictures_is_named():
    truth = np.arange(200) % 2
    result = decide({COMMON: truth * 0, VLM: truth}, truth, np.arange(200), [*LABELS, "bird"], 0.03)
    assert result["verdict"] == "NOT DECIDED"
    assert "'bird' has only 0 pictures" in result["reason"]
    assert result["contenders"][VLM]["balanced_accuracy"] == 1


def test_many_pictures_of_few_objects_do_not_count_as_many():
    truth = np.array([0] * 200 + [1] * 200)
    groups = np.where(truth == 0, np.arange(400), 1000 + np.arange(400) % 4)
    groups = np.unique(groups, return_inverse=True)[1]
    result = decide({COMMON: truth * 0, VLM: truth}, truth, groups, LABELS, 0.03)
    assert result["verdict"] == "NOT DECIDED"
    assert "200 pictures in 4 groups" in result["reason"]


def test_small_sample_without_mistakes_is_not_an_answer():
    result = judge(cheap=1, vlm=1, pictures=40)
    assert result["verdict"] == "NOT DECIDED"
    assert result["contenders"][VLM]["interval"][0] < 0.95
    assert judge(cheap=1, vlm=1, pictures=400)["verdict"] == "NOT NEEDED"


def test_nobody_better_than_the_most_common_answer():
    result = judge(cheap=0.5, vlm=0.5)
    assert result["verdict"] == "NOT DECIDED"
    assert "labels or the question" in result["reason"]


def test_no_vlm_answers():
    truth = np.arange(100) % 2
    result = decide({COMMON: truth * 0, SENTENCES: answers(truth, 0.9, 1)}, truth, np.arange(100), LABELS, 0.03)
    assert result["verdict"] == "NOT DECIDED"
    assert "10.0 points better" in result["reason"]


def test_interval_counts_groups_not_pictures():
    truth = np.repeat(np.arange(40) % 2, 20)
    blocks = np.repeat(np.arange(40), 20)
    vlm = np.where(blocks < 30, truth, 1 - truth)  # right or wrong for a whole group
    contenders = {COMMON: truth * 0, VLM: vlm}
    low, high = decide(contenders, truth, blocks, LABELS, 0.03)["contenders"][VLM]["interval"]
    low_wrong, high_wrong = decide(contenders, truth, np.arange(800), LABELS, 0.03)["contenders"][VLM]["interval"]
    assert high - low > 3 * (high_wrong - low_wrong)


def test_best_cheap_is_chosen_in_every_sample():
    truth = np.arange(200) % 2
    first, vlm = answers(truth, 0.51, 1), answers(truth, 0.9, 2)
    second = np.where(first == truth, 1 - truth, truth)  # right exactly where the first one is wrong
    alone = decide({COMMON: truth * 0, SENTENCES: first, VLM: vlm}, truth, np.arange(200), LABELS, 0.03)
    both = decide({COMMON: truth * 0, SENTENCES: first, TRAINED: second, VLM: vlm}, truth, np.arange(200), LABELS, 0.03)
    assert both["best_cheap"] == alone["best_cheap"] == SENTENCES
    assert both["difference_interval"][1] < alone["difference_interval"][1]


def test_more_groups():
    assert "About 300 more groups" in more_groups(0.06, 0.0, 0.12, 0.03, 100)
    assert "About 300 more groups" in more_groups(0.0, -0.06, 0.06, 0.03, 100)
    assert "may never decide" in more_groups(0.0301, 0.0, 0.06, 0.03, 100)


def test_match():
    assert match(["Cat", " dog.\n", "**cat**", "a cat", "", "bird"], LABELS).tolist() == [0, 1, 0, -1, -1, -1]


def test_by_sentences_uses_the_mean_of_each_label():
    pictures = np.array([[1.0, 0.0], [0.0, 1.0]])
    sentences = np.array([[0.0, 2.0], [3.0, 0.1], [3.0, -0.1]])
    assert by_sentences(pictures, sentences, [["a"], ["b", "c"]]).tolist() == [1, 0]


def test_no_leak_between_training_and_test():
    """The pictures of a group are the same, the labels are random. Only a leak can score above chance."""
    random = np.random.default_rng(0)
    vectors = np.repeat(random.normal(size=(100, 300)), 6, axis=0)
    labels = np.repeat(random.integers(0, 2, 100), 6)
    groups = np.repeat(np.arange(100), 6)
    mixed = random.permutation(600)
    result = by_training(vectors[mixed], labels[mixed], groups[mixed])
    assert set(result) == {0, 1}
    assert (result == labels[mixed]).mean() < 0.65
    # The same data with the groups hidden does leak, so this test can see a leak.
    assert (by_training(vectors[mixed], labels[mixed], np.arange(600)) == labels[mixed]).mean() > 0.95


def test_training_learns_and_survives_tiny_data():
    labels = np.arange(60) % 2
    vectors = np.stack([labels, 1 - labels], axis=1).astype(float)
    assert (by_training(vectors, labels, np.arange(60)) == labels).all()
    assert by_training(vectors, labels, np.zeros(60, int)) is None
    assert by_training(vectors[:2], labels[:2], np.arange(2)) is None
    assert by_training(vectors, labels, labels) is not None  # each label in one group only
