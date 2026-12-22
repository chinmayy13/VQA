"""The only module that knows about BLIP. Everything else uses these three methods:

encode(images)               image embeddings, one row per image
propose(embeds, question)    likely answers for one image
score(embeds, question, answers)   log-probability of each answer for each image
"""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from transformers import BlipForQuestionAnswering, BlipProcessor

DEFAULT_MODEL = "Salesforce/blip-vqa-base"
ADAPTER = Path(__file__).parent.parent / "adapters" / "blip-count-exists"
MAX_QUESTION_TOKENS = 64


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class BlipBackend:
    def __init__(self, model, processor, device: str = "auto", adapter: str | None = None):
        self.adapter = adapter
        self.device = pick_device(device)
        self.model = model.to(self.device).eval()
        self.processor = processor

    @classmethod
    def load(
        cls, name: str | None = None, device: str = "auto", adapter: str | None = "auto"
    ) -> BlipBackend:
        """``adapter`` is a folder, None for the original model, or "auto"."""
        if adapter == "auto":
            # The adapter in this project only fits the default model.
            adapter = str(ADAPTER) if name is None and ADAPTER.is_dir() else None
        name = name or DEFAULT_MODEL
        model = BlipForQuestionAnswering.from_pretrained(name)
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        return cls(model, BlipProcessor.from_pretrained(name), device, adapter)

    @torch.inference_mode()
    def encode(self, images: list[Image.Image]) -> torch.Tensor:
        pixels = self.processor.image_processor(images=images, return_tensors="pt").pixel_values
        return self.model.vision_model(pixel_values=pixels.to(self.device)).last_hidden_state

    def _read_question(self, embeds: torch.Tensor, question: str):
        """Run the question encoder, which looks at the image while reading the question."""
        tokens = self.processor.tokenizer(
            [question] * len(embeds),
            return_tensors="pt",
            truncation=True,
            max_length=MAX_QUESTION_TOKENS,
        ).to(self.device)
        states = self.model.text_encoder(
            input_ids=tokens.input_ids,
            attention_mask=tokens.attention_mask,
            encoder_hidden_states=embeds,
            encoder_attention_mask=torch.ones(
                embeds.shape[:2], dtype=torch.long, device=self.device
            ),
        ).last_hidden_state
        return states, tokens.attention_mask

    @torch.inference_mode()
    def propose(self, embeds: torch.Tensor, question: str, count: int = 5) -> list[str]:
        """Beam-search candidate answers for a single image."""
        states, mask = self._read_question(embeds, question)
        config = self.model.config.text_config
        output = self.model.text_decoder.generate(
            input_ids=torch.full((1, 1), config.bos_token_id, device=self.device),
            encoder_hidden_states=states,
            encoder_attention_mask=mask,
            eos_token_id=config.sep_token_id,
            pad_token_id=config.pad_token_id,
            max_new_tokens=12,
            num_beams=count,
            num_return_sequences=count,
            do_sample=False,
        )
        texts = self.processor.batch_decode(output, skip_special_tokens=True)
        # dict.fromkeys drops repeats and keeps the order.
        return list(dict.fromkeys(t.strip() for t in texts if t.strip()))

    @torch.inference_mode()
    def score(self, embeds: torch.Tensor, question: str, answers: list[str]) -> torch.Tensor:
        """Log-probability that the model gives exactly this answer. Shape: images x answers."""
        states, mask = self._read_question(embeds, question)
        n_images, n_answers = len(embeds), len(answers)
        states = states.repeat_interleave(n_answers, dim=0)
        mask = mask.repeat_interleave(n_answers, dim=0)
        tokens = self.processor.tokenizer(answers, return_tensors="pt", padding=True).to(
            self.device
        )
        ids = tokens.input_ids.clone()
        ids[:, 0] = self.model.config.text_config.bos_token_id  # answers start with [DEC]
        ids = ids.repeat(n_images, 1)
        answer_mask = tokens.attention_mask.repeat(n_images, 1)
        logits = self.model.text_decoder(
            input_ids=ids,
            attention_mask=answer_mask,
            encoder_hidden_states=states,
            encoder_attention_mask=mask,
            use_cache=False,
        ).logits
        steps = logits[:, :-1].float().log_softmax(-1)
        picked = steps.gather(-1, ids[:, 1:, None]).squeeze(-1)
        totals = (picked * answer_mask[:, 1:]).sum(-1)
        return totals.view(n_images, n_answers).cpu()
