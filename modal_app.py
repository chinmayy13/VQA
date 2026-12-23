"""Puts the website online with Modal: modal deploy modal_app.py"""

from pathlib import Path

import modal

HERE = Path(__file__).parent
DOWNLOAD = (
    "from transformers import BlipForQuestionAnswering, BlipProcessor; "
    "name = 'Salesforce/blip-vqa-base'; "
    "BlipForQuestionAnswering.from_pretrained(name); BlipProcessor.from_pretrained(name)"
)

image = (
    modal.Image.debian_slim("3.12")
    # The CPU build of PyTorch leaves out the CUDA libraries.
    .uv_pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .uv_pip_install(requirements=[str(HERE / "requirements.txt")])
    # The model is stored in the image, so that waking up needs no download.
    .env({"HF_HOME": "/models"})
    .run_commands(f'python -c "{DOWNLOAD}"')
    .env({"HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "4"})
    .add_local_file(HERE / "app.py", "/root/app.py")
)
for folder in ("vqa", "web", "adapters", "sample_images"):
    image = image.add_local_dir(HERE / folder, f"/root/{folder}", ignore=["**/__pycache__"])

app = modal.App("eyewitness", image=image)


@app.function(
    cpu=(4, 4),  # the second number is a limit, which also limits the cost
    memory=4096,
    max_containers=1,  # photos are kept in memory, so all visitors need the same server
    scaledown_window=300,  # goes to sleep after five minutes without a request
)
@modal.concurrent(max_inputs=50)
@modal.asgi_app(label="eyewitness")
def web():
    from app import create_app
    from vqa import VQA

    return create_app(VQA.load)
