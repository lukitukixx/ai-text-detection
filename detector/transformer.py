"""The Transformer detector: ELECTRA-small, fine-tuned to tell AI-written text from human text.

A Transformer reads the words in context instead of counting them. We start from ELECTRA-small,
a 14-million-parameter model Google pre-trained on ordinary English, add a two-way output
("human" or "ai") and train it a little more on our labelled texts: that is fine-tuning.

For the web page the model is exported to ONNX (a portable format) and its weights are rounded
to 8-bit integers (quantization), which makes it about four times smaller (~14 MB) so it can
download and run in the visitor's browser with Transformers.js. Only the stored weights are
8-bit: the maths runs in ordinary 32-bit floats, so the browser and Python compute the same
scores. The project's reported numbers come from that same file, so the page and the analysis agree.
"""

import math
import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

MODEL_NAME = "google/electra-small-discriminator"
MAX_TOKENS = 256  # longer texts are cut to their first 256 tokens (roughly 190 words)
CHECKPOINT_DIR = Path("checkpoints/electra")
EXPORT_DIR = Path("docs/model")
LABELS = {0: "human", 1: "ai"}
BROWSER_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json")


def pick_device(device: str | None = None) -> str:
    """Use the Mac's GPU (MPS) when there is one, unless a device is named."""
    if device:
        return device
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _batches_by_length(texts: list[str], batch_size: int):
    """Indices of the texts in batches of similar length, so little time is spent on padding."""
    order = np.argsort([len(t) for t in texts], kind="stable")
    for start in range(0, len(order), batch_size):
        yield order[start : start + batch_size]


def fine_tune(
    train: pd.DataFrame,
    out_dir: Path = CHECKPOINT_DIR,
    epochs: int = 2,
    batch_size: int = 32,
    lr: float = 5e-5,
    seed: int = 0,
    device: str | None = None,
    max_steps: int | None = None,
) -> Path:
    """Fine-tune ELECTRA-small on train["text"] / train["is_ai"] and save it to out_dir.

    A plain PyTorch loop: shuffle, take a batch, measure how wrong the model is (the loss),
    nudge every weight a little in the direction that reduces it, repeat.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = pick_device(device)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.model_max_length = MAX_TOKENS  # saved with the model, so Transformers.js truncates the same way
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2, id2label=LABELS, label2id={v: k for k, v in LABELS.items()}
    ).to(device)

    texts = train["text"].tolist()
    labels = torch.tensor(train["is_ai"].to_numpy(dtype=np.int64, copy=True))  # pandas 3 arrays are read-only
    steps_per_epoch = math.ceil(len(texts) / batch_size)
    total_steps = epochs * steps_per_epoch if max_steps is None else min(max_steps, epochs * steps_per_epoch)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    # Warm up gently for the first 6% of steps, then let the learning rate fall to zero.
    schedule = get_linear_schedule_with_warmup(optimizer, int(0.06 * total_steps), total_steps)

    model.train()
    step = 0
    while step < total_steps:
        order = rng.permutation(len(texts))  # a new random order for every pass over the data (epoch)
        for start in range(0, len(texts), batch_size):
            idx = order[start : start + batch_size]
            batch = tokenizer(
                [texts[i] for i in idx], truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt"
            ).to(device)
            loss = model(**batch, labels=labels[idx].to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            step += 1
            if step % 200 == 0 or step == total_steps:
                print(f"step {step}/{total_steps}  loss {loss.item():.4f}", flush=True)
            if step >= total_steps:
                break

    out_dir = Path(out_dir)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    return out_dir


@torch.no_grad()
def torch_scores(model_dir, texts, batch_size: int = 64, device: str | None = None) -> np.ndarray:
    """The fine-tuned PyTorch model's probability that each text was written by an AI."""
    device = pick_device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    texts = list(texts)
    scores = np.empty(len(texts))
    for idx in _batches_by_length(texts, batch_size):
        batch = tokenizer(
            [texts[i] for i in idx], truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt"
        ).to(device)
        scores[idx] = torch.softmax(model(**batch).logits.float(), dim=-1)[:, 1].cpu().numpy()
    return scores


def quantize_weights(src: Path, dst: Path, min_size: int = 4096) -> None:
    """Store each large weight of an ONNX model as 8-bit integers, keeping the maths in floats.

    Every weight matrix (a MatMul's second input) and embedding table (a Gather's first input)
    with at least min_size numbers is rounded to int8 with one scale per output channel, and a
    DequantizeLinear node turns it back into floats when the model runs. Rounding the activations
    as well (onnxruntime's quantize_dynamic) would be faster, but its results depend on tiny
    differences between engines, so the browser and Python disagreed on some texts.
    """
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(src)
    graph = model.graph
    weights = {init.name: init for init in graph.initializer}
    dequantized: dict[str, str] = {}  # weight name -> name of its float copy
    new_weights, new_nodes = [], []

    def int8_copy(name: str, axis: int) -> str:
        if name not in dequantized:
            w = numpy_helper.to_array(weights[name]).astype(np.float32)
            other_axes = tuple(i for i in range(w.ndim) if i != axis)
            scale = np.abs(w).max(axis=other_axes) / 127.0
            scale[scale == 0] = 1.0
            shape = [1] * w.ndim
            shape[axis] = -1
            q = np.clip(np.round(w / scale.reshape(shape)), -127, 127).astype(np.int8)
            new_weights.extend([
                numpy_helper.from_array(q, f"{name}_int8"),
                numpy_helper.from_array(scale.astype(np.float32), f"{name}_scale"),
                numpy_helper.from_array(np.zeros(scale.shape, dtype=np.int8), f"{name}_zero"),
            ])
            out = f"{name}_dequantized"
            new_nodes.append(helper.make_node(
                "DequantizeLinear", [f"{name}_int8", f"{name}_scale", f"{name}_zero"], [out], axis=axis))
            dequantized[name] = out
        return dequantized[name]

    def is_large(name: str) -> bool:
        return name in weights and math.prod(weights[name].dims) >= min_size

    for node in graph.node:
        if node.op_type == "MatMul" and is_large(node.input[1]):
            node.input[1] = int8_copy(node.input[1], axis=1)  # one scale per output column
        elif node.op_type == "Gather" and is_large(node.input[0]):
            node.input[0] = int8_copy(node.input[0], axis=0)  # one scale per embedding row

    kept = [init for init in graph.initializer if init.name not in dequantized]
    del graph.initializer[:]
    graph.initializer.extend(kept + new_weights)
    nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(new_nodes + nodes)
    onnx.checker.check_model(model)
    onnx.save(model, dst)


def export_for_browser(model_dir, out_dir: Path = EXPORT_DIR) -> Path:
    """Export to ONNX, quantize to 8-bit and lay the files out the way Transformers.js expects.

    The full-precision ONNX file stays next to the checkpoint (model_dir/onnx/model.onnx);
    only the quantized one goes to out_dir.
    """
    from optimum.exporters.onnx import main_export

    model_dir, out_dir = Path(model_dir), Path(out_dir)
    full_dir = model_dir / "onnx"
    with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
        # optimum exports through PyTorch's older TorchScript exporter, which prints deprecation
        # and tracing notices about the libraries themselves, not about our model.
        warnings.simplefilter("ignore", DeprecationWarning)
        warnings.simplefilter("ignore", torch.jit.TracerWarning)
        main_export(str(model_dir), output=tmp, task="text-classification", opset=18, device="cpu")
        full_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(Path(tmp) / "model.onnx", full_dir / "model.onnx")

    (out_dir / "onnx").mkdir(parents=True, exist_ok=True)
    quantize_weights(full_dir / "model.onnx", out_dir / "onnx" / "model_quantized.onnx")
    for name in BROWSER_FILES:
        shutil.copy(model_dir / name, out_dir / name)
    return out_dir


def onnx_scores(model_dir, texts, file: str = "onnx/model_quantized.onnx") -> np.ndarray:
    """Score texts with an ONNX file on the CPU, one at a time as the browser does: P(AI) for each text.

    The session runs the 8-bit weights the way the browser does, turning them back into floats:
    onnxruntime would otherwise fuse each weight and its matrix product into one 8-bit operation
    (MatMulNBits), whose rounding moved some scores by up to 0.05.
    """
    import onnxruntime as ort

    model_dir = Path(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_quant_qdq", "1")  # keep DequantizeLinear + MatMul apart
    session = ort.InferenceSession(str(model_dir / file), options, providers=["CPUExecutionProvider"])
    inputs = {i.name for i in session.get_inputs()}
    texts = list(texts)
    scores = np.empty(len(texts))
    for i, text in enumerate(texts):
        encoded = tokenizer([text], truncation=True, max_length=MAX_TOKENS, return_tensors="np")
        logits = session.run(None, {k: v.astype(np.int64) for k, v in encoded.items() if k in inputs})[0][0]
        logits = logits - logits.max()
        scores[i] = np.exp(logits[1]) / np.exp(logits).sum()
    return scores
