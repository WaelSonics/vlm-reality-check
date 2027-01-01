# need-a-vlm

**You ask the same question about every picture. Does it need a vision-language model (VLM), or is a small image-text model enough?**

"Is it a cat or a dog?" "What colour is the car?" "Is there smoke?" Such a question has a short, fixed list of answers.
A small model such as SigLIP 2 can answer it too, with one sentence per answer, or with a thin trained layer on top.
This tool scores both on your own labelled pictures and tells you whether the VLM is better by more than chance and by enough to matter.

Two papers give a reason to check:

- [Why are Visually-Grounded Language Models Bad at Image Classification?](https://arxiv.org/abs/2405.18415): the VLMs they tested, such as GPT-4V and LLaVA, "significantly underperform CLIP on standard image classification benchmarks like ImageNet". With enough training data for the classes, VLMs can match state-of-the-art classifiers.
- [CARPE](https://arxiv.org/abs/2601.13622): the way large VLMs are trained can make them "underperform their base vision encoders on tasks such as image classification".

Neither paper tested your question on your pictures. That is what this tool is for.

## Example

296 pictures of pets, 8 of each of 37 breeds. Two questions, no VLM yet. The first run downloads the small model (1.5 GB).

```
pip install ".[model]"
python examples/pets.py --out pets
need-a-vlm run --data pets/cat_or_dog.csv --question pets/cat_or_dog.json --out out/cat_or_dog
need-a-vlm run --data pets/breed.csv --question pets/breed.json --out out/breed
```

Real scores from the two reports (balanced accuracy, 95 % interval), each run took 54 seconds on a laptop processor, without the download:

| contender | cat or dog? | which of 37 breeds? |
|---|---|---|
| most common answer | 50.0 | 2.7 |
| small model, sentences only | 100.0 (98.1 to 100.0) | 95.3 (92.5 to 97.4) |
| small model, trained layer | 100.0 (98.1 to 100.0) | 91.2 (87.9 to 94.1) |

And what the tool prints:

```
NOT DECIDED: There are no VLM answers. A VLM without a single mistake would be 0.0 points better than the best cheap contender (small model, sentences only).
NOT DECIDED: There are no VLM answers. A VLM without a single mistake would be 4.7 points better than the best cheap contender (small model, sentences only).
```

For "cat or dog" there is nothing left for a VLM to win on these pictures. For the breed there may be: now it is worth asking a VLM (`--url` and `--vlm`, see below).
These pictures are well known and public. The small model may have seen them in training, so do not expect such scores on your own pictures.

With VLM answers, the report starts like this. **The VLM answers behind this example are made up** (a random 3 % was made wrong). They show the form of the report and say nothing about any real VLM:

```
# NOT NEEDED

The VLM is not better than the best cheap contender (small model, sentences only). The margin is 3 points.

VLM minus best cheap contender: -2.8 points, 95 % interval -4.9 to -0.9.
```

Then come the scores, the recall of each label, and up to ten pictures where only the VLM is right and ten where only the best cheap contender is right.

## Your own pictures

A CSV. `group` is optional: give pictures of the same object, person, camera or video the same group.

```
image,label,group
images/001.jpg,red,car-17
images/002.jpg,blue,car-18
```

A JSON file with the question and one or more sentences for each label:

```json
{
  "question": "What colour is the car?",
  "labels": {
    "red": ["a photo of a red car"],
    "blue": ["a photo of a blue car"]
  }
}
```

Then run all steps. The VLM runs behind any server with the OpenAI chat API (for example vLLM, llama.cpp or Ollama). The key, if needed, is read from `OPENAI_API_KEY`.
Every picture is sent to the server at `--url`.

```
need-a-vlm run --data cars.csv --question cars.json --out out --url http://localhost:8000/v1 --vlm my-vlm
```

| command | what it does | files in `--out` |
|---|---|---|
| `embed` | computes the picture and sentence vectors once (`--model`, default `google/siglip2-base-patch16-224`) | `vectors.npz` |
| `ask` | asks the VLM, temperature 0, `--parallel 4` requests at a time | `answers.jsonl`, `ask.json` |
| `decide` | scores and decides, needs no model (`--margin 3`, or `--answers saved.csv` with the columns `image,answer`) | `report.md`, `result.json` |
| `run` | all three | all |

A stopped `ask` goes on where it was. A stopped `embed` loses at most the last 512 pictures. A picture is known by its name in the CSV: if you replace a picture, use a new `--out`.

Exit codes: **0** NOT NEEDED, **1** NEEDED, **2** NOT DECIDED, **3** wrong use or error. 0 and 1 are both answers, neither is good or bad.

## How it decides

**Contenders**, all on the same pictures:

1. The most common answer, always. This is the floor.
2. The small model with your sentences, no training. Each picture gets the label whose mean sentence vector is closest. The text is put in lower case, because SigLIP 2 [was trained that way](https://huggingface.co/google/siglip2-base-patch16-224/discussions/22).
3. The small model with a trained layer: a logistic regression on the picture vectors, in 5 rounds. Each picture is answered by a layer that never saw a picture of its group.
4. The VLM. It gets the question and the list of answers. Capitals and punctuation around its answer are ignored. Any other answer outside the list is wrong, and is counted and shown.

**Score.** Balanced accuracy: the mean of the recall of each label. A rare label counts as much as a common one.

**Interval.** VLM minus the best cheap contender (1 to 3), with a 95 % interval from 2,000 bootstrap samples of whole groups. The best cheap contender is chosen again in every sample, so the interval includes that choice.
A bootstrap cannot see what never happened: with 20 pictures and no mistake it gives an interval of width zero. So the interval always reaches at least 3.7 / (labels × groups of the rarest label) to each side. This is the largest rate that can stay unseen in that many groups (97.5 % confidence).

**Verdict.** The margin is 3 points, `--margin` changes it.

- NEEDED: the whole interval is above the margin.
- NOT NEEDED: the whole interval is under the margin.
- NOT DECIDED: the margin is inside the interval. The report estimates how many more groups you need. It is also the verdict when there are fewer than 20 groups, when a label has pictures in fewer than 5 groups, when there are no VLM answers, or when no contender is clearly better than the most common answer (then look at the labels and the question first).

**How good is the interval?** We simulated 4,000 data sets with a known true difference, in ten settings (`python checks/coverage.py`). The interval contained the true difference in 95 % of them (91 % in the worst setting, 99.5 % in the best). The worst setting had two equally good cheap contenders: there the interval leans a little towards the small model. In a second simulation, where the layer was trained again on new data each time, it was 91 %.

**How many pictures?** Hundreds, and more when the contenders make many mistakes. In the same simulation, 300 pictures with a VLM at 85 % and a small model at 80 % ended in NOT DECIDED 9 times out of 10.

## What it cannot tell you

- **Only fixed questions.** It says nothing about open questions, descriptions, reading text or reasoning over several pictures.
- **Only your pictures.** The answer holds for pictures like the ones in the CSV, and for this VLM, this prompt and these sentences. Better sentences or a better prompt can change it.
- **Not the cost of labels.** The trained layer needs labelled pictures, about as many as you give here. The sentences need none.
- **Hidden copies.** If two pictures show the same object and you do not give them the same group, the trained layer looks better than it is.
- **Training luck.** The interval does not include how the trained layer would change with other training pictures.
- **Speed is a hint.** The report gives pictures per second where the tool measured them, but the small model and the VLM may run on different machines.
- **Thinking models.** The server must return only the final answer, or it counts as outside the list.

Not tested yet: a real VLM server (only a fake one in the tests), a GPU, small models other than the default, the Dockerfile, Python versions other than 3.12.

## Install, test

```
pip install ".[model]"          # torch and transformers, for `embed`
pip install .                   # enough for `ask` and `decide`
pip install ".[test]" && pytest # no model, no network, under 30 seconds
```

With Docker (processor only):

```
docker build -t need-a-vlm .
docker run --rm -v "$PWD":/data -v need-a-vlm-models:/root/.cache/huggingface need-a-vlm run --data cars.csv --question cars.json --out out
```

## Data of the example

`examples/pets.py` downloads pictures of the Oxford-IIIT Pet dataset (O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar, "Cats and Dogs", CVPR 2012), licence CC BY-SA 4.0, from [timm/oxford-iiit-pet](https://huggingface.co/datasets/timm/oxford-iiit-pet). No picture is part of this repository.
