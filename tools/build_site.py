"""Build the version of the website that needs no server.

    pip install -r requirements-site.txt
    python tools/build_site.py site

The model is converted so that browsers can run it, and its numbers are stored in 4 or 8 bits
instead of 32. The folder can then be put on any static host, such as GitHub Pages.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization.matmul_nbits_quantizer import (
    DefaultWeightOnlyQuantConfig,
    MatMulNBitsQuantizer,
)
from PIL import Image

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from vqa.backend import BlipBackend  # noqa: E402
from vqa.engine import GRAY  # noqa: E402

# With 4 bits the download is smaller, but only a graphics card runs that quickly.
BITS = {"card": 4, "processor": 8}
BLOCK = 32  # numbers that share one scale
PIECE = 24 * 1024 * 1024  # smaller files can be loaded side by side and repeated on failure

RUNTIME = "https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.31.1.tgz"
RUNTIME_SHA512 = (
    "5GeH+bWQ+HxM10z7erGlsWqryrwMbSvm/1tkIsKTT48g0fI19VXVVC435t4t7VsPdSQeS7NmuZPXrQ73k82URw=="
)
RUNTIME_FILES = (
    "ort.wasm.min.mjs",
    "ort-wasm-simd-threaded.mjs",
    "ort-wasm-simd-threaded.wasm",
    "ort.webgpu.min.mjs",
    "ort-wasm-simd-threaded.asyncify.mjs",
    "ort-wasm-simd-threaded.asyncify.wasm",
)


class Vision(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.inner = model.vision_model

    def forward(self, pixels):
        return self.inner(pixel_values=pixels).last_hidden_state


class Encoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.inner = model.text_encoder

    def forward(self, ids, mask, image):
        seen = torch.ones(image.shape[:2], dtype=torch.long)
        return self.inner(
            input_ids=ids,
            attention_mask=mask,
            encoder_hidden_states=image,
            encoder_attention_mask=seen,
        ).last_hidden_state


class Decoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.inner = model.text_decoder

    def forward(self, ids, mask, states):
        return self.inner(
            input_ids=ids,
            attention_mask=mask,
            encoder_hidden_states=states,
            encoder_attention_mask=torch.ones(states.shape[:2], dtype=torch.long),
            use_cache=False,
        ).logits


def export(model) -> dict[str, onnx.ModelProto]:
    """Convert the three parts. The example inputs only show their shapes."""
    ids = torch.randint(1000, 2000, (2, 9))
    mask = torch.ones_like(ids)
    parts = {
        "vision": (Vision, {"pixels": torch.randn(2, 3, 384, 384)}, "image"),
        "encoder": (
            Encoder,
            {"ids": ids, "mask": mask, "image": torch.randn(2, 577, 768)},
            "states",
        ),
        "decoder": (
            Decoder,
            {"ids": ids[:, :4], "mask": mask[:, :4], "states": torch.randn(2, 9, 768)},
            "logits",
        ),
    }
    flexible = {
        "pixels": {0: "n"},
        "image": {0: "n"},
        "ids": {0: "n", 1: "pieces"},
        "mask": {0: "n", 1: "pieces"},
        "states": {0: "n", 1: "question"},
        "logits": {0: "n", 1: "pieces"},
    }
    result = {}
    with tempfile.TemporaryDirectory() as folder, torch.inference_mode():
        for name, (wrapper, example, output) in parts.items():
            path = Path(folder) / f"{name}.onnx"
            torch.onnx.export(
                wrapper(model).eval(),
                tuple(example.values()),
                str(path),
                input_names=list(example),
                output_names=[output],
                dynamic_axes={key: flexible[key] for key in (*example, output)},
                opset_version=17,
                dynamo=False,
            )
            result[name] = onnx.load(path)
            path.unlink()
    return result


def compress(model: onnx.ModelProto, bits: int) -> onnx.ModelProto:
    config = DefaultWeightOnlyQuantConfig(
        block_size=BLOCK, bits=bits, accuracy_level=4, op_types_to_quantize=("MatMul",)
    )
    quantizer = MatMulNBitsQuantizer(model, algo_config=config)
    quantizer.process()
    model = quantizer.model.model
    compress_words(model.graph)
    return model


def compress_words(graph: onnx.GraphProto) -> None:
    """Store the table of word pieces in 8 bits, with one scale per piece."""
    tables = {t.name: t for t in graph.initializer if len(t.dims) == 2 and t.dims[0] > 30000}
    nodes = []
    for node in graph.node:
        if node.op_type != "Gather" or node.input[0] not in tables:
            nodes.append(node)
            continue
        (table, index), out = node.input, node.output[0]
        weights = numpy_helper.to_array(tables[table])
        scale = np.maximum(np.abs(weights).max(axis=1, keepdims=True), 1e-8) / 127
        small = np.round(weights / scale).astype(np.int8)
        graph.initializer.extend(
            [
                numpy_helper.from_array(small, f"{table}_small"),
                numpy_helper.from_array(scale.astype(np.float32), f"{table}_scale"),
            ]
        )
        nodes += [
            helper.make_node("Gather", [f"{table}_small", index], [f"{out}_small"], axis=0),
            helper.make_node("Cast", [f"{out}_small"], [f"{out}_float"], to=TensorProto.FLOAT),
            helper.make_node("Gather", [f"{table}_scale", index], [f"{out}_scale"], axis=0),
            helper.make_node("Mul", [f"{out}_float", f"{out}_scale"], [out]),
        ]
    del graph.node[:]
    graph.node.extend(nodes)
    used = {name for node in graph.node for name in node.input}
    kept = [t for t in graph.initializer if t.name in used]
    del graph.initializer[:]
    graph.initializer.extend(kept)


def write_model(folder: Path) -> None:
    folder.mkdir()
    backend = BlipBackend.load(device="cpu")
    # The page compares these with its own result, to notice a graphics card that miscalculates.
    gray = backend.encode([Image.new("RGB", (384, 384), GRAY)])[0, :8, 0].tolist()
    vocabulary = backend.processor.tokenizer.get_vocab()
    (folder / "vocabulary.txt").write_text(
        "\n".join(sorted(vocabulary, key=vocabulary.get)), encoding="utf-8"
    )
    versions = {device: [] for device in BITS}
    for name, model in export(backend.model).items():
        for device, bits in BITS.items():
            copy = onnx.ModelProto()
            copy.CopyFrom(model)
            data = compress(copy, bits).SerializeToString()
            pieces = []
            for start in range(0, len(data), PIECE):
                piece = data[start : start + PIECE]
                # The name changes with the content, so browsers never mix two versions.
                file = f"{name}-{bits}-{hashlib.sha256(piece).hexdigest()[:12]}.bin"
                (folder / file).write_bytes(piece)
                pieces.append({"file": f"model/{file}", "size": len(piece)})
            versions[device].append({"name": name, "pieces": pieces})
            print(f"{name} for a {device}: {len(data) / 1e6:.0f} MB")
    (folder / "manifest.json").write_text(json.dumps({"gray": gray, "versions": versions}))


def write_runtime(folder: Path) -> None:
    with urllib.request.urlopen(RUNTIME, timeout=120) as reply:
        package = reply.read()
    if base64.b64encode(hashlib.sha512(package).digest()).decode() != RUNTIME_SHA512:
        sys.exit("The ONNX Runtime package is not the expected one.")
    folder.mkdir()
    with tarfile.open(fileobj=io.BytesIO(package)) as archive:
        for name in RUNTIME_FILES:
            source = archive.extractfile(f"package/dist/{name}")
            (folder / name).write_bytes(source.read())


def write_pages(folder: Path) -> None:
    shutil.copytree(ROOT / "web", folder)
    shutil.copytree(ROOT / "sample_images", folder / "samples")
    local = folder / "js" / "local"
    (local / "api.js").replace(folder / "js" / "api.js")
    (local / "isolate.js").replace(folder / "isolate.js")
    page = folder / "index.html"
    html = page.read_text(encoding="utf-8")
    changed = html.replace('data-runs-on="server"', 'data-runs-on="browser"')
    if changed == html:
        sys.exit("index.html does not say where it runs.")
    page.write_text(changed, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="where to put the site; must not exist yet")
    folder = parser.parse_args().folder
    if folder.exists():
        sys.exit(f"{folder} already exists.")
    write_pages(folder)
    write_runtime(folder / "runtime")
    write_model(folder / "model")
    total = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
    print(f"The site is in {folder} ({total / 1e6:.0f} MB).")


if __name__ == "__main__":
    main()
