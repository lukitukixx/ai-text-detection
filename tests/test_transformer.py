"""Tests for the Transformer detector (detector/transformer.py): training, browser export and scoring.

They fine-tune ELECTRA-small for two steps on 16 toy texts on the CPU, so they check the plumbing
(labels, files, the ONNX copies agreeing with PyTorch, truncation), not how well it detects AI.
"""

import json

import pandas as pd
import pytest
from transformers import AutoConfig, AutoTokenizer

from detector.transformer import MAX_TOKENS, export_for_browser, fine_tune, onnx_scores, torch_scores

AI_LIKE = [
    "In today's fast-paced world, it is important to consider the many benefits of regular exercise.",
    "Furthermore, this multifaceted approach fosters collaboration and drives meaningful innovation.",
    "Ultimately, striking a balance between work and leisure is essential for overall well-being.",
    "This comprehensive overview delves into the key factors that shape modern urban planning.",
    "In conclusion, technology offers numerous advantages, but it also presents significant challenges.",
    "It is worth noting that effective communication plays a crucial role in any successful team.",
    "By leveraging these strategies, individuals can unlock their full potential and thrive.",
    "Overall, the evidence suggests that a holistic perspective yields the most robust outcomes.",
]
HUMAN_LIKE = [
    "ok so i finally tried the new ramen place and honestly?? worth the wait lol",
    "My grandad used to fix bikes in his shed every Sunday, radio on, tea gone cold.",
    "Bus was late again. Third time this week. Stood in the rain like an idiot.",
    "idk why everyone hates the ending, i thought it was kinda perfect tbh",
    "We lost 3-1 but our keeper saved a penalty so that's something I guess.",
    "Planted tomatoes in May, got exactly four. Four! The slugs got the rest.",
    "Anyone know if the library on 5th is open Sundays? Website says nothing.",
    "Mum's lasagne > any restaurant lasagne, I will not be taking questions.",
]
TOY = pd.DataFrame({"text": AI_LIKE + HUMAN_LIKE, "is_ai": [1] * 8 + [0] * 8})
TEXTS = TOY["text"].tolist()


@pytest.fixture(scope="module")
def tuned(tmp_path_factory):
    out = tmp_path_factory.mktemp("checkpoint")
    return fine_tune(TOY, out_dir=out, epochs=1, batch_size=8, max_steps=2, device="cpu")


@pytest.fixture(scope="module")
def exported(tuned, tmp_path_factory):
    return export_for_browser(tuned, out_dir=tmp_path_factory.mktemp("browser"))


def test_fine_tune_saves_a_two_label_model(tuned):
    config = AutoConfig.from_pretrained(tuned)
    assert config.id2label == {0: "human", 1: "ai"}
    scores = torch_scores(tuned, TEXTS[:3], device="cpu")
    assert scores.shape == (3,) and ((scores > 0) & (scores < 1)).all()


def test_export_has_the_browser_layout(exported):
    files = {str(p.relative_to(exported)) for p in exported.rglob("*") if p.is_file()}
    assert files == {"config.json", "tokenizer.json", "tokenizer_config.json", "onnx/model_quantized.onnx"}
    # Transformers.js truncates to the tokenizer's model_max_length, so the page reads the same 256 tokens.
    assert json.loads((exported / "tokenizer_config.json").read_text())["model_max_length"] == MAX_TOKENS


def test_onnx_matches_torch(tuned, exported):
    from_torch = torch_scores(tuned, TEXTS, device="cpu")
    from_onnx = onnx_scores(tuned, TEXTS, file="onnx/model.onnx")  # the full-precision export
    assert from_onnx == pytest.approx(from_torch, abs=1e-4)


def test_quantized_is_close_to_torch(tuned, exported):
    from_torch = torch_scores(tuned, TEXTS, device="cpu")
    assert onnx_scores(exported, TEXTS) == pytest.approx(from_torch, abs=0.05)


def test_long_text_is_truncated(tuned, exported):
    long_text = "the river carried old leaves past the quiet mill " * 560  # about 5,000 words
    tokenizer = AutoTokenizer.from_pretrained(tuned)
    first_tokens = tokenizer(long_text)["input_ids"][1 : MAX_TOKENS - 1]  # without [CLS] and [SEP]
    head = tokenizer.decode(first_tokens)
    assert torch_scores(tuned, [long_text], device="cpu") == pytest.approx(torch_scores(tuned, [head], device="cpu"), abs=1e-6)
    assert onnx_scores(exported, [long_text]) == pytest.approx(onnx_scores(exported, [head]), abs=1e-6)


def test_quantized_score_does_not_depend_on_the_other_texts(exported):
    # The 8-bit model scales its numbers by the largest value it sees in the input. Scored in a
    # batch, that input holds the other texts too, so a text's score shifted with its neighbours;
    # the page scores one text at a time, so Python must as well.
    together = onnx_scores(exported, TEXTS)
    alone = [onnx_scores(exported, [text])[0] for text in TEXTS]
    assert together == pytest.approx(alone, abs=1e-6)
