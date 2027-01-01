# vlm-reality-check

Quick tests to run on a vision-language model (VLM) before you trust it. Each tool answers one question, lives in its own folder and installs alone.

| Tool | The question it answers | State |
|---|---|---|
| [serving-check](serving-check) | Does your server read pictures as well as the model can? | Works with a fake server. Not yet run on a real model |
| [need-a-vlm](need-a-vlm) | Does your question need a VLM, or is a small model enough? | Works; the small models were run on real pictures. Not yet run with a real VLM |

Every tool may answer "not decided". It says so when your data cannot carry an answer.

```bash
git clone <this repository> && cd vlm-reality-check/serving-check && pip install .
serving-check --help
```

Exit codes are the same in every tool: 0 and 1 are the two answers, 2 is "not decided", 3 is an error. So they work in a CI job.
