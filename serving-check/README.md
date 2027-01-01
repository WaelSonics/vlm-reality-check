# serving-check

**Does your server read pictures as well as the model can?**

```
            200 drawn pictures, one question each
                 |                       |
        your server (HTTP)     plain Transformers (reference)
                 |                       |
            its answers             its answers
                 +-----------+-----------+
                             |
              paired comparison, report.md
           SAME  /  WORSE  /  NOT DECIDED
```

A vision-language model can lose picture detail inside a serving stack without any error message. Possible causes are a wrong resize limit, a dropped feature layer, a bad compile path or a quantised vision part. You only see slightly worse answers.

Public example: in [vLLM issue 43602](https://github.com/vllm-project/vllm/issues/43602) the same model got 116 of 601 geometry questions right on one server and 173 on another. [Pull request 43617](https://github.com/vllm-project/vllm/pull/43617) found that the compiled path could skip a part of the picture features. The matter is not simple: [issue 53516](https://github.com/vllm-project/vllm/issues/53516) reports that the same fix made another task worse, and [pull request 53529](https://github.com/vllm-project/vllm/pull/53529) added a test but left that question open.

## Not tested yet

- **It is not tested yet whether drawn text reveals the public vLLM fault.** That test is the next step.
- The tool was tested with a fake server only. The Transformers side was written from the public documentation and has not been run with a real model.
- It is not known yet how many of the questions a given model gets right.

## Example in 30 seconds

This example needs no model and no GPU. Two fake servers know the right answers and give a wrong one at a chosen rate: 20 % for the "reference", 35 % for the "server".

```bash
pip install .
serving-check draw --out questions
python tests/fake_server.py questions --port 8001 --errors 0.20 &
python tests/fake_server.py questions --port 8002 --errors 0.35 &

serving-check ask --server http://localhost:8001 --model fake --questions questions --out reference.jsonl
serving-check run --server http://localhost:8002 --model fake --reference reference.jsonl --out check
echo $?
```

Output of the last two commands:

```
200 questions drawn in check/questions
server: 0 answers are there, 200 to ask
server: prompt tokens per question: median 1518, from 1053 to 2382
WORSE. The server reads 12.5 points less.
prompt tokens: The same on every question.
report: check/report.md
1
```

## Use it on your server

On a machine that can hold the model, make the reference once. It needs Python packages of several GB:

```bash
pip install '.[reference]'
serving-check draw --out questions
serving-check reference --model Qwen/Qwen3-VL-2B-Instruct --questions questions --out reference.jsonl
```

Then check any server of that model, as often as you like:

```bash
serving-check run --server http://localhost:8000 --model Qwen/Qwen3-VL-2B-Instruct --reference reference.jsonl --out check
```

Without `--reference`, `run` also makes the reference. The machine then holds the model twice, in the server and in Transformers.

| Command | What it does |
|---|---|
| `draw` | Draws the pictures and writes `questions.jsonl`. `--seed` and `--n` choose the set. |
| `ask` | Asks an OpenAI-compatible server, temperature 0, four requests at a time. |
| `reference` | Asks the same in plain Transformers, greedy, one picture at a time. |
| `compare` | Compares two answer files and writes `report.md` and `result.json`. |
| `run` | All of these in one go. |

- **Stopped half way?** Run the same command again. Only the missing questions are asked.
- **Thinking models:** an answer may use 32 tokens, so switch thinking off on both sides. For Qwen3 chat templates this is `--extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'`. `run` gives the same values to the reference. The `reference` command takes them as `--template-kwargs '{"enable_thinking": false}'`.
- **Pixel limits:** `--min-pixels` and `--max-pixels` set the resize limits of the reference. Use the limits that your server should have. The limits that were really used are written in the file. A model that does not take them gives an error.
- **API key:** `--api-key-env NAME` reads the key from that variable. The key is not written to any file.
- **No room for Transformers?** The reference file can also come from `ask` against a server that you trust.

Exit codes: 0 same, 1 worse, 2 not decided, 3 wrong use or error.

Docker: `docker build -t serving-check .` gives a small image without the reference side. The Dockerfile shows how to add it.

## The questions

Five groups, each at four levels of difficulty, ten questions per level. The pictures are 1,000 to 1,600 pixels a side and nearly empty. The things to read are small, because lost detail should hurt small things first.

| Group | Question |
|---|---|
| number | Read a number of five digits. |
| table | Read one cell of a table. |
| code | Read the code of letters and digits at a named place. Five codes are in the picture. |
| count | Count the circles among the triangles. |
| lines | Say which of two lines is longer. The difference is as large as the text height of the level. |

The levels are 24 pixels strong, 14 pixels strong, 14 pixels weak (light grey) and 9 pixels strong. The size is the height of a capital letter or of a shape.

An answer is right when it is exactly the expected one, after upper case and without spaces and punctuation.

## How the answer is decided

Only questions that both sides answered count. *Lost* means that the reference is right and the server is wrong. *Gained* is the other way. The rules are tried in this order:

| Verdict | When |
|---|---|
| WORSE | The exact McNemar test gives p < 0.01 and the server is at least 3 points lower. |
| NOT DECIDED, too easy | The reference has more than 97 % right, so a small loss cannot show. |
| NOT DECIDED, too hard | The reference has less than 20 % right, so there is little to lose. |
| SAME | The 95 % interval of the difference lies wholly above -5 points (Newcombe 1998, method 10). |
| NOT DECIDED | Everything else. Draw more questions, for example `--n 800`. |

What this means for 200 questions when the reference has 154 right and nothing is gained: up to 4 lost answers give SAME, 5 to 7 give NOT DECIDED, 8 or more give WORSE.

Look at the **prompt tokens** in the report too. The words are the same on both sides. If the token counts differ from picture to picture, the two sides probably resize the pictures differently.

## What it cannot tell you

- It does not say **why** a server reads worse.
- SAME means that a loss of 5 points or more on *these* drawn questions is unlikely. Smaller losses stay possible, and so do losses on photos, video or long answers.
- It says nothing about whether the model itself is good. A fault that both sides share stays hidden.
- Half of the line questions are right by guessing. This adds noise.
- The reference keeps the model's own generation settings, for example a repetition penalty. If your server uses other values, send them with `--extra-body`.
- One level of one group has only ten questions. Use the table in the report as a hint, not as a result.

## Same pictures everywhere

The same seed gives the same pixels with the same Pillow version. Another Pillow version can draw a little differently: 10.1.0 and 13.0.0 do. Each answer file holds a hash of the question set, and `compare` refuses two files with different hashes. If in doubt, copy the question folder instead of drawing it again.

## Data

All pictures are drawn by this tool. No outside data is used. The font is [Aileron](https://dotcolon.net/fonts/aileron) (CC0), which comes with [Pillow](https://pillow.readthedocs.io/en/stable/releasenotes/10.1.0.html).

## Tests

```bash
pip install '.[test]'
pytest
```

They need no GPU, no network and no model.
