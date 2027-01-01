"""Turn the pictures and the sentences into vectors with a small image-text model."""

import os
import time

import numpy as np

from .data import UserError, open_picture

DEFAULT_MODEL = "google/siglip2-base-patch16-224"
BATCH = 16
SAVE_EVERY = 512  # pictures


def load_model(model_id):
    """Return two functions (pictures to vectors, sentences to vectors) and the device name."""
    try:
        import torch
        from transformers import AutoModel, AutoProcessor
    except ImportError as error:
        raise UserError(f"the small model needs more packages: pip install torch transformers ({error})")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(model_id).to(device).eval()
    processor = AutoProcessor.from_pretrained(model_id)
    text_length = model.config.text_config.max_position_embeddings

    def vectors(function, inputs):
        with torch.inference_mode():
            output = function(**inputs.to(device))
        output = getattr(output, "pooler_output", output)  # transformers 5 wraps the vectors
        return unit(output.float().cpu().numpy())

    def embed_pictures(pictures):
        return vectors(model.get_image_features, processor(images=pictures, return_tensors="pt"))

    def embed_sentences(sentences):
        # SigLIP2 was trained on lower case text padded to the full length.
        inputs = processor(text=[s.lower() for s in sentences], padding="max_length",
                           max_length=text_length, truncation=True, return_tensors="pt")
        return vectors(model.get_text_features, inputs)

    return embed_pictures, embed_sentences, device


def unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def embed(pictures, question, out, model_id=DEFAULT_MODEL):
    """Write vectors.npz. Pictures that are already in it are not computed again."""
    path = out / "vectors.npz"
    sentences = [s for group in question.sentences for s in group]
    saved = load_vectors(path) if path.exists() else {}
    if saved and saved["model"] != model_id:
        raise UserError(f"{path} was made with {saved['model']}; use another --out for {model_id}")
    done = dict(zip(saved["images"].tolist(), saved["vectors"])) if saved else {}
    todo = [(name, file) for name, file in zip(pictures.names, pictures.paths) if name not in done]
    if saved and not todo and saved["sentences"].tolist() == sentences:
        print(f"{path} is complete")
        return

    embed_pictures, embed_sentences, device = load_model(model_id)
    sentence_vectors = embed_sentences(sentences)
    count, seconds = (int(saved["count"]), float(saved["seconds"])) if saved else (0, 0.0)

    def save():
        temporary = path.with_suffix(".tmp.npz")
        np.savez(temporary, model=model_id, device=device, images=list(done), vectors=np.array(list(done.values())),
                 sentences=sentences, sentence_vectors=sentence_vectors, count=count, seconds=seconds)
        os.replace(temporary, path)

    for start in range(0, len(todo), BATCH):
        batch = todo[start:start + BATCH]
        began = time.perf_counter()
        batch_vectors = embed_pictures([open_picture(file) for _, file in batch])
        seconds += time.perf_counter() - began
        count += len(batch)
        done.update(zip([name for name, _ in batch], batch_vectors))
        if (start // BATCH + 1) % (SAVE_EVERY // BATCH) == 0:
            save()
            print(f"{start + len(batch)} of {len(todo)} pictures")
    save()
    print(f"{path}: {len(done)} pictures")


def load_vectors(path):
    with np.load(path) as file:
        return dict(file)
