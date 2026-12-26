"""Patch removal before the vision encoder (Qwen3-VL).

Exact checks that need no trained weights:
* keeping every token gives the output of the unchanged vision encoder;
* the vision encoder attends inside one frame group only, so removing whole
  frame groups must leave the tokens of the other groups unchanged;
* removed tokens come back as zeros on the full token grid;
* for masks made of whole frame groups, removal before the vision encoder and
  removal after it give the same logits.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def runner():
    from cdvlm.vlm import tiny_random_runner

    try:
        return tiny_random_runner()
    except OSError as exc:
        pytest.skip(f"processor not available: {exc}")


def frames(n, h=96, w=160):
    from PIL import Image

    rng = np.random.default_rng(5)
    return [Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)) for _ in range(n)]


def vision(runner, inputs):
    visual = runner.model.model.visual
    with torch.inference_mode():
        return visual(inputs["pixel_values_videos"].type(visual.dtype), grid_thw=inputs["video_grid_thw"], return_dict=True)


def grid(inputs):
    groups, gh, gw = (int(x) for x in inputs["video_grid_thw"][0])
    return groups, gh // 2, gw // 2


def last_logits(model, inputs):
    with torch.inference_mode():
        return model(**inputs).logits[0, -1].float()


@pytest.fixture(scope="module")
def inputs(runner):
    return runner.prepare(frames(6), [0, 30, 60, 90, 120, 150], 30.0, 300, "What happens?")


def test_keep_everything_equals_unchanged_encoder(runner, inputs):
    from cdvlm.vitdrop import prune_patches

    groups, th, tw = grid(inputs)
    ref = vision(runner, inputs)
    with prune_patches(runner.model, np.ones(groups * th * tw, dtype=bool)) as info:
        got = vision(runner, inputs)
    assert info["patches_kept"] == info["patches_total"] == groups * th * tw * 4
    assert torch.allclose(ref.pooler_output, got.pooler_output, atol=1e-5)
    assert len(ref.deepstack_features) == len(got.deepstack_features) > 0
    for a, b in zip(ref.deepstack_features, got.deepstack_features):
        assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("dropped_group", [0, 1, 2])
def test_removing_a_whole_group_leaves_the_others_unchanged(runner, inputs, dropped_group):
    from cdvlm.vitdrop import prune_patches

    groups, th, tw = grid(inputs)
    assert groups == 3
    keep = np.ones((groups, th, tw), dtype=bool)
    keep[dropped_group] = False
    flat = torch.as_tensor(keep.reshape(-1))
    ref = vision(runner, inputs)
    with prune_patches(runner.model, keep.reshape(-1)) as info:
        got = vision(runner, inputs)
    assert got.pooler_output.shape == ref.pooler_output.shape
    assert info["patches_kept"] == (groups - 1) * th * tw * 4
    assert torch.allclose(ref.pooler_output[flat], got.pooler_output[flat], atol=1e-5)
    assert torch.count_nonzero(got.pooler_output[~flat]) == 0
    for a, b in zip(ref.deepstack_features, got.deepstack_features):
        assert torch.allclose(a[flat], b[flat], atol=1e-5)
        assert torch.count_nonzero(b[~flat]) == 0


def test_removal_inside_a_group_changes_only_that_group(runner, inputs):
    from cdvlm.vitdrop import prune_patches

    groups, th, tw = grid(inputs)
    rng = np.random.default_rng(1)
    keep = np.ones((groups, th, tw), dtype=bool)
    keep[1] = rng.random((th, tw)) < 0.5
    keep[1, 0, 0] = True  # at least one token stays
    flat = torch.as_tensor(keep.reshape(-1))
    untouched = torch.zeros(groups, th * tw, dtype=torch.bool)
    untouched[[0, 2]] = True
    untouched = untouched.reshape(-1)
    ref = vision(runner, inputs)
    with prune_patches(runner.model, keep.reshape(-1)) as info:
        got = vision(runner, inputs)
    assert info["patches_kept"] == int(keep.sum()) * 4
    assert torch.isfinite(got.pooler_output).all()
    assert torch.allclose(ref.pooler_output[untouched], got.pooler_output[untouched], atol=1e-5)
    assert torch.count_nonzero(got.pooler_output[~flat]) == 0
    # tokens that stay in the thinned group see fewer neighbours, so they change
    stay = flat & ~untouched
    assert not torch.allclose(ref.pooler_output[stay], got.pooler_output[stay], atol=1e-5)


def test_wrong_mask_length_is_rejected(runner, inputs):
    from cdvlm.vitdrop import prune_patches

    with pytest.raises(ValueError):
        with prune_patches(runner.model, np.ones(7, dtype=bool)):
            vision(runner, inputs)


def test_encoder_is_restored_after_the_block(runner, inputs):
    from cdvlm.vitdrop import prune_patches

    groups, th, tw = grid(inputs)
    ref = vision(runner, inputs)
    keep = np.ones(groups * th * tw, dtype=bool)
    keep[::2] = False
    with prune_patches(runner.model, keep):
        vision(runner, inputs)
    again = vision(runner, inputs)
    assert torch.equal(ref.pooler_output, again.pooler_output)


def test_group_masks_give_the_same_logits_before_and_after_the_encoder(runner, inputs):
    from cdvlm.tokendrop import drop_tokens, keep_vector
    from cdvlm.vitdrop import prune_patches

    groups, th, tw = grid(inputs)
    masks = np.ones((groups, th, tw), dtype=bool)
    masks[1] = False
    keep = keep_vector(inputs["input_ids"][0], runner._video_pad, masks)
    with drop_tokens(runner.model, keep):
        post = last_logits(runner.model, inputs)
    with prune_patches(runner.model, masks.reshape(-1)), drop_tokens(runner.model, keep):
        pre = last_logits(runner.model, inputs)
    assert torch.allclose(post, pre, atol=1e-4)


def test_runner_answers_with_patch_removal(runner):
    from cdvlm.vlm import build_prompt

    prompt = build_prompt("What is shown?", ["A. a", "B. b", "C. c", "D. d"])
    fr = frames(4, 448, 800)
    masks = np.ones((2, 14, 25), dtype=bool)
    masks[1, :, :12] = False
    post = runner.answer(fr, [0, 30, 60, 90], fps=30.0, total_frames=200, prompt=prompt, token_masks=masks)
    pre = runner.answer(fr, [0, 30, 60, 90], fps=30.0, total_frames=200, prompt=prompt, token_masks=masks, prune="pre")
    assert pre.visual_tokens == post.visual_tokens == int(masks.sum())
    assert pre.input_tokens == post.input_tokens
    assert pre.vision_patches == int(masks.sum()) * 4
    assert post.vision_patches == masks.size * 4
    with pytest.raises(ValueError):
        runner.answer(fr, [0, 30, 60, 90], fps=30.0, total_frames=200, prompt=prompt, token_masks=masks, prune="x")


def test_parse_spec():
    from cdvlm.methods import parse_method, parse_spec

    assert parse_spec("uniform") == ("uniform", 1.0, None)
    assert parse_spec("shot_irap+m50") == ("shot_irap", 0.5, "post")
    assert parse_spec("shot+p40") == ("shot", 0.4, "pre")
    assert parse_method("shot+p40") == ("shot", 0.4)
    for bad in ("shot+q50", "shot+p0", "shot+p", "nothing+p50"):
        with pytest.raises(ValueError):
            parse_spec(bad)
