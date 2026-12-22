"""Fine-tune BLIP on counting and on saying "no" when an object is missing.

    python -m training.finetune prepare     download data and encode the images
    python -m training.finetune train       train the adapter
    python -m training.finetune tune        choose how strongly to apply it
    python -m training.finetune test        compare it with the original model

Only small LoRA adapters in the text layers are trained, about 2.4 million numbers
next to BLIP's 361 million.

Training on counting alone makes the model forget other things: in a first attempt,
general questions fell from 78% to 69%. So on general questions it is trained to keep
giving the same answers as the original model.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import BlipForQuestionAnswering, BlipProcessor

from vqa.backend import DEFAULT_MODEL
from vqa.text import clean_question, normalize

WORK = Path("training/cache")
ADAPTER = Path("adapters/blip-count-exists")
# How many questions of each kind go into a batch of 16.
MIX = {"count": 6, "exists": 5, "shapes": 2}
# General questions per batch that must keep the original model's answers. Half of them
# are put to an unrelated photo, which covers far more situations than the data itself.
KEEP = 8
TASKS = (*MIX, "general")
TARGETS = r"text_(encoder|decoder).*\.(query|value)"


class Data:
    def __init__(self, folder: Path):
        self.features = np.load(folder / "features.npy", mmap_mode="r")
        self.items = json.loads((folder / "questions.json").read_text())

    def split(self, name: str, limit_per_task: int = 10**6) -> list[dict]:
        groups = defaultdict(list)
        for item in self.items:
            if item["split"] == name:
                groups[item["task"]].append(item)
        rng = random.Random(0)
        return [
            i for g in groups.values() for i in rng.sample(g, min(len(g), limit_per_task))
        ]  # fmt: skip

    def embeds(self, items: list[dict]) -> torch.Tensor:
        return torch.from_numpy(
            np.stack([self.features[i["row"]] for i in items]).astype(np.float32)
        )


class Trainee:
    """BLIP without its image half, which has already been run."""

    def __init__(self, model, tokenizer):
        self.model, self.tokenizer = model, tokenizer
        self.config = model.config.text_config

    def read(self, embeds: torch.Tensor, items: list[dict]):
        q = self.tokenizer(
            [clean_question(i["question"]) for i in items],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=64,
        )
        states = self.model.text_encoder(
            input_ids=q.input_ids,
            attention_mask=q.attention_mask,
            encoder_hidden_states=embeds,
            encoder_attention_mask=torch.ones(embeds.shape[:2], dtype=torch.long),
        ).last_hidden_state
        return states, q.attention_mask

    def logits(self, embeds: torch.Tensor, items: list[dict]) -> tuple:
        """What the decoder predicts at each step of the given answers, and those answers."""
        states, mask = self.read(embeds, items)
        a = self.tokenizer([i["answer"].lower() for i in items], return_tensors="pt", padding=True)
        ids = a.input_ids.clone()
        ids[:, 0] = self.config.bos_token_id
        logits = self.model.text_decoder(
            input_ids=ids,
            attention_mask=a.attention_mask,
            encoder_hidden_states=states,
            encoder_attention_mask=mask,
            use_cache=False,
        ).logits
        targets = ids[:, 1:].masked_fill(a.attention_mask[:, 1:] == 0, -100)
        return logits[:, :-1].float().flatten(0, 1), targets.flatten()

    def loss(self, embeds: torch.Tensor, items: list[dict]) -> torch.Tensor:
        """How far the model is from the right answers."""
        return torch.nn.functional.cross_entropy(*self.logits(embeds, items))

    def drift(self, wrapped: PeftModel, embeds: torch.Tensor, items: list[dict]) -> torch.Tensor:
        """How far the model has moved from the original one, right or wrong."""
        with torch.no_grad(), wrapped.disable_adapter():
            before, targets = self.logits(embeds, items)
        after, _ = self.logits(embeds, items)
        used = targets != -100
        return torch.nn.functional.kl_div(
            after[used].log_softmax(-1),
            before[used].log_softmax(-1),
            log_target=True,
            reduction="batchmean",
        )

    @torch.inference_mode()
    def answers(self, embeds: torch.Tensor, items: list[dict]) -> list[str]:
        states, mask = self.read(embeds, items)
        output = self.model.text_decoder.generate(
            input_ids=torch.full((len(items), 1), self.config.bos_token_id),
            encoder_hidden_states=states,
            encoder_attention_mask=mask,
            eos_token_id=self.config.sep_token_id,
            pad_token_id=self.config.pad_token_id,
            max_new_tokens=8,
            num_beams=1,
            do_sample=False,
        )
        return self.tokenizer.batch_decode(output, skip_special_tokens=True)


def load(adapter: Path | None = None) -> tuple:
    model = BlipForQuestionAnswering.from_pretrained(DEFAULT_MODEL).eval()
    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload().eval()
    return model, BlipProcessor.from_pretrained(DEFAULT_MODEL)


def score(trainee: Trainee, data: Data, items: list[dict], batch_size: int = 32) -> dict:
    """Accuracy per task. "exists" is also split by the right answer, to expose a bias."""
    right = defaultdict(list)
    items = sorted(items, key=lambda i: len(i["question"]))  # similar lengths, less padding
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        with torch.autocast("cpu", torch.bfloat16):
            replies = trainee.answers(data.embeds(batch), batch)
        for item, reply in zip(batch, replies, strict=True):
            got, want = normalize(reply), normalize(item["answer"])
            right[item["task"]].append(got == want)
            if item["task"] == "exists":
                right[f"exists, answer is {want}"].append(got == want)
            if item["task"] == "count":
                near = got.isdigit() and want.isdigit() and abs(int(got) - int(want)) <= 1
                right["count, off by one allowed"].append(near)
    return {
        task: {"accuracy": round(sum(r) / len(r), 4), "questions": len(r)}
        for task, r in sorted(right.items())
    }


def average(result: dict) -> float:
    return sum(result[t]["accuracy"] for t in TASKS) / len(TASKS)


def tune() -> None:
    """Try the adapter at several strengths on the validation questions and keep the best.

    A strength that costs more than one point on general questions is not considered.
    """
    data = Data(WORK)
    held_out = data.split("val")
    model, processor = load()
    config_file = ADAPTER / "adapter_config.json"
    config = json.loads(config_file.read_text())
    full = 2 * config["r"]
    wrapped = PeftModel.from_pretrained(model, str(ADAPTER)).eval()
    layers = [m for m in wrapped.modules() if hasattr(m, "scaling") and "default" in m.scaling]
    trainee = Trainee(model, processor.tokenizer)
    best, floor = None, None
    for strength in (0.0, 0.25, 0.5, 0.75, 1.0):
        for layer in layers:
            layer.scaling["default"] = strength * full / config["r"]
        result = score(trainee, data, held_out)
        mean, general = average(result), result["general"]["accuracy"]
        print(strength, round(mean, 4), {t: result[t]["accuracy"] for t in TASKS}, flush=True)
        if strength == 0:
            floor = general - 0.01
        if general >= floor and (best is None or mean > best[0]):
            best = (mean, strength)
    config["lora_alpha"] = best[1] * full
    config_file.write_text(json.dumps(config, indent=2) + "\n")
    print(f"Using strength {best[1]}")

    # Half precision halves the file. Scores move no more than between two identical runs.
    weights = ADAPTER / "adapter_model.safetensors"
    save_file({k: v.half().contiguous() for k, v in load_file(weights).items()}, weights)
    weights.chmod(0o644)


def train(steps: int, rate: float, rank: int, check_every: int) -> None:
    torch.manual_seed(0)
    rng = random.Random(0)
    data = Data(WORK)
    pools = defaultdict(list)
    for item in data.split("train"):
        pools[item["task"]].append(item)
    held_out = data.split("val", 120)
    print({k: len(v) for k, v in pools.items()}, "validation:", len(held_out))

    model, processor = load()
    model.requires_grad_(False)
    config = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules=TARGETS)
    wrapped = get_peft_model(model, config)
    trainee = Trainee(model, processor.tokenizer)
    weights = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(weights, lr=rate, weight_decay=0.01)
    warmup = max(steps // 20, 1)

    def pace(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(steps - warmup, 1)))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, pace)

    def check(step: int) -> float:
        wrapped.eval()
        result = score(trainee, data, held_out)
        wrapped.train()
        # Every task counts the same, so a gain in one cannot hide a loss in another.
        mean = average(result)
        tasks = {t: result[t]["accuracy"] for t in TASKS}
        print(f"step {step}: validation {mean:.3f} {tasks}", flush=True)
        return mean

    best = check(0)
    started, recent = time.time(), []
    for step in range(1, steps + 1):
        batch = [item for task, n in MIX.items() for item in rng.sample(pools[task], n)]
        keep = rng.sample(pools["general"], KEEP)
        for item in range(KEEP // 2):
            other = rng.choice(pools[rng.choice(["count", "exists", "general"])])
            keep[item] = {**keep[item], "row": other["row"]}
        with torch.autocast("cpu", torch.bfloat16):
            loss = trainee.loss(data.embeds(batch), batch)
            loss = loss + 2 * trainee.drift(wrapped, data.embeds(keep), keep)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad()
        recent.append(loss.item())
        if step % 50 == 0:
            pace_s = (time.time() - started) / step
            print(f"step {step}/{steps} loss {np.mean(recent):.3f} {pace_s:.2f}s", flush=True)
            recent = []
        if step % check_every == 0 or step == steps:
            mean = check(step)
            if mean > best:
                best = mean
                wrapped.save_pretrained(ADAPTER)
                print(f"saved, best so far {best:.3f}", flush=True)


def test(limit: int) -> None:
    data = Data(WORK)
    items = data.split("test", limit)
    report = {}
    for name, adapter in (("original", None), ("fine-tuned", ADAPTER)):
        model, processor = load(adapter)
        report[name] = score(Trainee(model, processor.tokenizer), data, items)
    print("| Test | Questions | Original | Fine-tuned |\n|---|---:|---:|---:|")
    for task, row in report["original"].items():
        after = report["fine-tuned"][task]["accuracy"]
        print(f"| {task} | {row['questions']} | {row['accuracy']:.1%} | {after:.1%} |")
    (ADAPTER / "results.json").write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["prepare", "train", "tune", "test"])
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--rate", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--check-every", type=int, default=200)
    parser.add_argument("--limit", type=int, default=1000, help="test questions per task")
    args = parser.parse_args()
    if args.action == "prepare":
        from .data import prepare

        model, processor = load()
        prepare(model.vision_model, processor.image_processor, WORK)
    elif args.action == "train":
        train(args.steps, args.rate, args.rank, args.check_every)
    elif args.action == "tune":
        tune()
    else:
        test(args.limit)


if __name__ == "__main__":
    main()
