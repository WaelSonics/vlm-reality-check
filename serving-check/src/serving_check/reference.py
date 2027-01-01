"""Asks the questions to the same model in plain Transformers."""

import json
import platform

from .store import MAX_TOKENS, PROMPT, ToolError, answer_row, describe_tokens
from .store import load_questions, read_answers, read_picture, start_answers


def reference(model_id, folder, out, min_pixels=None, max_pixels=None, template_kwargs=None):
    """Write the reference answers to `out`: greedy, one picture at a time."""
    questions, question_set = load_questions(folder)
    try:
        import torch
        import torchvision
        import transformers
    except ImportError as error:
        raise ToolError(f"{error}. Install the extra: pip install 'serving-check[reference]'")

    asked = {"min_pixels": min_pixels, "max_pixels": max_pixels}
    asked = {name: value for name, value in asked.items() if value is not None}
    processor = transformers.AutoProcessor.from_pretrained(model_id, **asked)
    # Read the limits back: a model family may ignore them without a word.
    limits = dict(getattr(processor.image_processor, "size", None) or {})
    for name, value in asked.items():
        if value not in limits.values():
            raise ToolError(f"{model_id} does not take {name}={value}, its limits are {limits}")
    model = transformers.AutoModelForImageTextToText.from_pretrained(
        model_id, dtype="auto", device_map="auto"
    )
    picture_token = getattr(model.config, "image_token_id", None)

    template_kwargs = template_kwargs or {}
    versions = {lib.__name__: lib.__version__ for lib in (torch, torchvision, transformers)}
    settings = {
        "side": "reference",
        "model": model_id,
        "pixel_limits": limits,
        "template_kwargs": template_kwargs,
        "dtype": str(model.dtype),
        "device": str(model.device),
        "versions": {"python": platform.python_version(), **versions},
        "question_set": question_set,
    }
    file, done = start_answers(out, settings)
    todo = [question for question in questions if question["id"] not in done]
    print(f"reference: {len(done)} answers are there, {len(todo)} to ask")
    with file:
        for count, question in enumerate(todo, 1):
            _, image = read_picture(folder, question)
            text = PROMPT.format(question=question["question"])
            content = [{"type": "image", "image": image}, {"type": "text", "text": text}]
            inputs = processor.apply_chat_template(
                [{"role": "user", "content": content}],
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                **template_kwargs,
            ).to(model.device, dtype=model.dtype)
            prompt = inputs["input_ids"]
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=MAX_TOKENS, do_sample=False)
            new = output[0][prompt.shape[1] :]
            reply = processor.decode(new, skip_special_tokens=True)
            pictures = None if picture_token is None else int((prompt == picture_token).sum())
            row = answer_row(
                question, reply, prompt.shape[1], len(new) >= MAX_TOKENS, picture_tokens=pictures
            )
            file.write(json.dumps(row) + "\n")
            file.flush()
            if count % 20 == 0:
                print(f"reference: {count} of {len(todo)}")
    answers = read_answers(out)[1].values()
    print(f"reference: prompt tokens per question: {describe_tokens(answers)}")
    print(f"reference: picture tokens in them: {describe_tokens(answers, 'picture_tokens')}")
