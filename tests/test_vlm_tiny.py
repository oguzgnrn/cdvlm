"""Runs the Qwen3-VL code path with a tiny randomly initialised model (no weights are downloaded).

Checks the plumbing only: token counts, time stamps in the prompt, latency fields.
Skipped when transformers or the processor files are not available.
"""
import re

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"


@pytest.fixture(scope="module")
def runner():
    from cdvlm.vlm import tiny_random_runner

    try:
        return tiny_random_runner(MODEL_ID)
    except OSError as exc:  # no network, processor files missing
        pytest.skip(f"processor not available: {exc}")


def frames(n, h=448, w=800):
    from PIL import Image

    rng = np.random.default_rng(0)
    return [Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)) for _ in range(n)]


def test_visual_token_count(runner):
    from cdvlm.vlm import build_prompt

    prompt = build_prompt("What is shown?", ["A. a", "B. b", "C. c", "D. d"])
    ans = runner.answer(frames(8), [0, 30, 60, 90, 120, 150, 180, 210], fps=30.0, total_frames=300, prompt=prompt)
    # 448x800 gives a 14x25 token grid; two frames share one token group
    assert ans.visual_tokens == 4 * 14 * 25
    assert ans.input_tokens > ans.visual_tokens
    assert ans.first_token_s > 0 and ans.generate_s >= ans.first_token_s
    half = runner.answer(frames(4), [0, 60, 120, 180], fps=30.0, total_frames=300, prompt=prompt)
    assert half.visual_tokens == ans.visual_tokens // 2


def test_time_stamps_follow_frame_indices(runner):
    inputs = runner.prepare(frames(4, 64, 64), [30, 90, 600, 900], fps=30.0, total_frames=1000, prompt="Q")
    text = runner.processor.tokenizer.decode(inputs["input_ids"][0])
    stamps = re.findall(r"<([0-9.]+) seconds>", text)
    assert stamps == ["2.0", "25.0"]  # mean time of each frame pair


def test_single_frame_is_duplicated(runner):
    ans = runner.answer(frames(1, 64, 64), [10], fps=30.0, total_frames=100, prompt="Q")
    assert ans.visual_tokens == 2 * 2


def test_prompt_and_letter():
    from cdvlm.vlm import build_prompt, extract_letter

    p = build_prompt("Who wins?", ["A. Red.", "B. Blue.", "C. Nobody.", "D. Both."])
    assert p.endswith("The best answer is:")
    assert "B. Blue." in p
    assert extract_letter("B") == "B"
    assert extract_letter("The best answer is: C.") == "C"
    assert extract_letter(" (D) Both") == "D"
    assert extract_letter("unknown") == ""


def test_token_order_is_row_major(runner):
    """A token mask of shape (th, tw) must address the tokens row by row, as the processor lays them out."""
    from PIL import Image

    h, w, th, tw = 96, 160, 3, 5
    row, col = 1, 3
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[row * 32:(row + 1) * 32, col * 32:(col + 1) * 32] = 255
    frames_ = [Image.fromarray(img), Image.fromarray(img)]
    inputs = runner.prepare(frames_, [0, 1], 30.0, 10, "Q")
    assert [int(x) for x in inputs["video_grid_thw"][0]] == [1, 2 * th, 2 * tw]
    patches = inputs["pixel_values_videos"]            # (th * tw * 4, features): four patches per token
    per_token = patches.reshape(th * tw, 4, -1)
    background = per_token[0, 0]
    changed = [k for k in range(th * tw) if not np.allclose(per_token[k].numpy(), background.numpy())]
    assert changed == [row * tw + col]
