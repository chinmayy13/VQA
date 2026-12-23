---
base_model: Salesforce/blip-vqa-base
library_name: peft
---

# BLIP adapter for counting and object presence

A LoRA adapter (rank 16, text layers only) for `Salesforce/blip-vqa-base`. It was made by
`training/finetune.py`, and `app.py` and `vqa_demo.py` load it by default. `results.json` has
its scores on pictures that were not used for training.
