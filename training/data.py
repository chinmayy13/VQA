"""Collect questions about counting and missing objects, and encode their images once.

The image encoder stays frozen during training, so its output can be computed a single
time and reused. That is what makes training possible on a laptop CPU.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from vqa.images import load_image
from vqa.scenes import write_scenes

FEATURES = (577, 768)  # patches and channels from the image encoder of BLIP base
SOURCES = {
    "tally_train": ("vikhyatk/tallyqa-test", "data/test-00000-of-00019.parquet"),
    "tally_test": ("vikhyatk/tallyqa-test", "data/test-00009-of-00019.parquet"),
    "vqa": ("merve/vqav2-small", "data/validation-00000-of-00007.parquet"),
    "pope_hard": ("lmms-lab-encoder/POPE", "Full/adversarial-00000-of-00001.parquet"),
    "pope_common": ("lmms-lab-encoder/POPE", "Full/popular-00000-of-00001.parquet"),
}
# Images per task: (training, test)
SIZES = {"count": (1250, 350), "exists": (300, 200), "general": (900, 400), "shapes": (300, 60)}


# Choosing the strength needs a precise score on general questions. With the 77 that one
# photo in twelve gives, a single wrong answer would already count for more than a point.
EXTRA_VALIDATION = 600


@dataclass
class Photo:
    image: Image.Image
    task: str
    test: bool
    qa: list[tuple[str, str]]
    validation: bool = False


def fingerprint(image: Image.Image) -> int:
    """64 bits that stay almost the same when a photo is resized or saved again."""
    small = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.BOX), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def rows(source: str, limit: int):
    table = pq.ParquetFile(hf_hub_download(*SOURCES[source], repo_type="dataset"))
    for batch in table.iter_batches(batch_size=64):
        for row in batch.to_pylist():
            if limit <= 0:
                return
            limit -= 1
            yield row


def picture(row: dict) -> Image.Image:
    return load_image(Image.open(io.BytesIO(row["image"]["bytes"])))


def collect() -> list[Photo]:
    photos = []
    for source, test in (("tally_train", False), ("tally_test", True)):
        for row in rows(source, SIZES["count"][test]):
            qa = [(q["question"], q["answer"]) for q in row["qa"]]
            photos.append(Photo(picture(row), "count", test, qa))

    # POPE asks several questions about each photo, so the split has to be by photo.
    pope: dict[str, Photo] = {}
    for source in ("pope_hard", "pope_common"):
        for row in rows(source, 10**6):
            name = row["image_source"]
            if name not in pope:
                pope[name] = Photo(picture(row), "exists", False, [])
            pair = (row["question"], row["answer"])
            if pair not in pope[name].qa:
                pope[name].qa.append(pair)
    names = sorted(pope, key=lambda n: hashlib.sha1(n.encode()).hexdigest())
    for name in names[: SIZES["exists"][1]]:
        pope[name].test = True
    photos += pope.values()

    n_train, n_test = SIZES["general"]
    for i, row in enumerate(rows("vqa", n_train + n_test + EXTRA_VALIDATION)):
        qa = [(row["question"], row["multiple_choice_answer"])]
        extra = i >= n_train + n_test
        photos.append(Photo(picture(row), "general", i < n_test, qa, extra))

    # Seeds differ from the ones in the README, so no published scene is trained on.
    for count, seed, test in ((SIZES["shapes"][0], 5001, False), (SIZES["shapes"][1], 9001, True)):
        with tempfile.TemporaryDirectory() as folder:
            items = json.loads(write_scenes(Path(folder), count, seed).read_text())
            for name in dict.fromkeys(item["image"] for item in items):
                qa = [(i["question"], i["answers"][0]) for i in items if i["image"] == name]
                photos.append(Photo(load_image(Path(folder) / name), "shapes", test, qa))
    return without_leaks(photos)


def without_leaks(photos: list[Photo]) -> list[Photo]:
    """Drop training photos that also appear in the test set, in any dataset."""
    tests = [fingerprint(p.image) for p in photos if p.test and p.task != "shapes"]

    def leaks(photo: Photo) -> bool:
        if photo.test or photo.task == "shapes":
            return False
        own = fingerprint(photo.image)
        return any((own ^ other).bit_count() <= 4 for other in tests)

    kept = [p for p in photos if not leaks(p)]
    print(
        f"Removed {len(photos) - len(kept)} training photos that are also in the test set.",
        flush=True,
    )
    return kept


def prepare(vision_model, image_processor, folder: Path, batch_size: int = 16) -> None:
    """Write features.npy (one row per image) and questions.json."""
    folder.mkdir(parents=True, exist_ok=True)
    photos = collect()
    random.Random(0).shuffle(photos)
    features = np.lib.format.open_memmap(
        folder / "features.npy", "w+", dtype=np.float16, shape=(len(photos), *FEATURES)
    )
    questions = []
    for start in range(0, len(photos), batch_size):
        batch = photos[start : start + batch_size]
        pixels = image_processor(images=[p.image for p in batch], return_tensors="pt").pixel_values
        with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16):
            output = vision_model(pixel_values=pixels).last_hidden_state
        features[start : start + len(batch)] = output.float().numpy().astype(np.float16)
        for i, photo in enumerate(batch, start):
            # One photo in twelve is set aside to choose the best checkpoint.
            split = "test" if photo.test else "val" if photo.validation or i % 12 == 0 else "train"
            questions += [
                {"row": i, "task": photo.task, "split": split, "question": q, "answer": a}
                for q, a in photo.qa
            ]
        if start // batch_size % 10 == 0:
            print(f"Encoded {start + len(batch)} of {len(photos)} images", flush=True)
    features.flush()
    (folder / "questions.json").write_text(json.dumps(questions))
