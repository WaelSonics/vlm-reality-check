"""Make the input of need-a-vlm from a small part of the Oxford-IIIT Pet dataset.

Pictures: O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar, "Cats and Dogs", CVPR 2012, CC BY-SA 4.0,
from https://huggingface.co/datasets/timm/oxford-iiit-pet. They are downloaded, not part of this repository.

    python examples/pets.py --out pets
"""

import argparse
import csv
import json
import urllib.request
from collections import Counter
from pathlib import Path

ROWS = ("https://datasets-server.huggingface.co/rows?dataset=timm/oxford-iiit-pet&config=default&split=test"
        "&offset={}&length=100")


def pick(per_breed):
    """The first pictures of each breed: (file name, breed, cat or dog, url)."""
    counts, picked, offset, total = Counter(), [], 0, 1
    while offset < total:
        with urllib.request.urlopen(ROWS.format(offset), timeout=60) as response:
            page = json.load(response)
        names = {f["name"]: f["type"].get("names") for f in page["features"]}
        for row in (item["row"] for item in page["rows"]):
            breed = names["label"][row["label"]].replace("_", " ")
            if counts[breed] < per_breed:
                counts[breed] += 1
                kind = names["label_cat_dog"][row["label_cat_dog"]]
                picked.append((f"{row['image_id']}.jpg", breed, kind, row["image"]["src"]))
        if len(picked) == per_breed * len(names["label"]):
            break
        offset, total = offset + 100, page["num_rows_total"]
    return sorted(picked)


def write(out, name, question, rows, sentences):
    with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows([("image", "label"), *rows])
    (out / f"{name}.json").write_text(json.dumps({"question": question, "labels": sentences}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("pets"))
    parser.add_argument("--per-breed", type=int, default=8, help="pictures of each of the 37 breeds (default 8)")
    args = parser.parse_args()
    (args.out / "images").mkdir(parents=True, exist_ok=True)

    pets = pick(args.per_breed)
    for file, _, _, url in pets:
        path = args.out / "images" / file
        if not path.exists():
            with urllib.request.urlopen(url, timeout=60) as response:
                path.write_bytes(response.read())
    write(args.out, "cat_or_dog", "Is the animal in the picture a cat or a dog?",
          [(f"images/{file}", kind) for file, _, kind, _ in pets],
          {"cat": ["a photo of a cat"], "dog": ["a photo of a dog"]})
    kinds = {breed: kind for _, breed, kind, _ in pets}
    write(args.out, "breed", "What is the breed of the animal in the picture?",
          [(f"images/{file}", breed) for file, breed, _, _ in pets],
          {breed: [f"a photo of a {breed}, a type of {kind}"] for breed, kind in sorted(kinds.items())})
    print(f"{len(pets)} pictures, cat_or_dog.csv/.json and breed.csv/.json in {args.out}")


if __name__ == "__main__":
    main()
