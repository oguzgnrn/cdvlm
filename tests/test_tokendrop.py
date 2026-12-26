"""Token removal must give the same result as hiding the tokens from attention."""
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

    rng = np.random.default_rng(3)
    return [Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)) for _ in range(n)]


def last_logits(model, inputs, **extra):
    with torch.inference_mode():
        return model(**inputs, **extra).logits[0, -1].float()


def test_keep_everything_changes_nothing(runner):
    from cdvlm.tokendrop import drop_tokens

    inputs = runner.prepare(frames(4), [0, 30, 60, 90], 30.0, 200, "What happens?")
    ref = last_logits(runner.model, inputs)
    keep = torch.ones(inputs["input_ids"].shape[1], dtype=torch.bool)
    with drop_tokens(runner.model, keep) as dropped:
        got = last_logits(runner.model, inputs)
    assert dropped == 0
    assert torch.allclose(ref, got, atol=1e-5)


def test_removal_equals_attention_masking(runner):
    from cdvlm.tokendrop import drop_tokens, keep_vector

    model = runner.model
    inputs = runner.prepare(frames(4), [0, 30, 60, 90], 30.0, 200, "What happens?")
    ids = inputs["input_ids"][0]
    groups, gh, gw = (int(x) for x in inputs["video_grid_thw"][0])
    th, tw = gh // 2, gw // 2
    rng = np.random.default_rng(0)
    masks = rng.random((groups, th, tw)) < 0.5
    masks[0] = True
    keep = keep_vector(ids, runner._video_pad, masks)
    assert 0 < int((~keep).sum()) < groups * th * tw

    # reference: full sequence, but nobody may attend to the hidden tokens; positions as in the full sequence
    seen = {}
    lm = model.model.language_model
    handle = lm.register_forward_pre_hook(lambda mod, args, kwargs: seen.update(pos=kwargs["position_ids"].clone()),
                                          with_kwargs=True)
    full = last_logits(model, inputs)
    handle.remove()
    masked_inputs = dict(inputs)
    masked_inputs["attention_mask"] = inputs["attention_mask"] * keep.to(inputs["attention_mask"].dtype)[None]
    ref = last_logits(model, masked_inputs, position_ids=seen["pos"])

    with drop_tokens(model, keep) as dropped:
        got = last_logits(model, inputs)
    assert dropped == int((~keep).sum())
    assert torch.allclose(ref, got, atol=1e-4), float((ref - got).abs().max())
    assert not torch.allclose(full, got, atol=1e-4)  # removing tokens does change the output


def test_generate_with_masks_counts_tokens(runner):
    from cdvlm.selector import group_masks

    fr = frames(6)
    idx = [0, 30, 60, 90, 120, 150]
    base = runner.answer(fr, idx, 30.0, 200, "What happens?")
    change = np.random.default_rng(1).random((6, 3, 5))
    masks = group_masks(change, keep_ratio=0.4)
    assert masks.shape == (3, 3, 5) and masks[0].all()
    ans = runner.answer(fr, idx, 30.0, 200, "What happens?", token_masks=masks)
    assert base.visual_tokens == 3 * 3 * 5
    assert ans.visual_tokens == 15 + 6 + 6
    assert ans.input_tokens == base.input_tokens - (base.visual_tokens - ans.visual_tokens)
    # the model is left as it was
    again = runner.answer(fr, idx, 30.0, 200, "What happens?")
    assert again.text == base.text and again.visual_tokens == base.visual_tokens


def test_only_visual_tokens_can_be_removed(runner):
    from cdvlm.tokendrop import drop_tokens

    inputs = runner.prepare(frames(2), [0, 30], 30.0, 100, "Q")
    keep = torch.ones(inputs["input_ids"].shape[1], dtype=torch.bool)
    keep[-1] = False  # a text token
    with pytest.raises(ValueError):
        with drop_tokens(runner.model, keep):
            last_logits(runner.model, inputs)


def test_second_decoding_step_matches_reference(runner):
    """With the cache in use, the step after the prefill must also match the attention masked reference."""
    from cdvlm.tokendrop import drop_tokens, keep_vector

    model = runner.model
    inputs = runner.prepare(frames(4), [0, 30, 60, 90], 30.0, 200, "What happens?")
    ids = inputs["input_ids"][0]
    groups, gh, gw = (int(x) for x in inputs["video_grid_thw"][0])
    masks = np.random.default_rng(5).random((groups, gh // 2, gw // 2)) < 0.5
    keep = keep_vector(ids, runner._video_pad, masks)

    with torch.inference_mode(), drop_tokens(model, keep):
        out = model.generate(**inputs, max_new_tokens=2, do_sample=False, output_scores=True,
                             return_dict_in_generate=True)
    first_token = out.sequences[0, ids.numel()]
    got = out.scores[1][0].float()

    # reference: the sequence with the first new token appended, no cache, hidden tokens masked from attention
    ext = dict(inputs)
    ext["input_ids"] = torch.cat([inputs["input_ids"], first_token.view(1, 1)], dim=1)
    ext["attention_mask"] = torch.cat([inputs["attention_mask"], torch.ones(1, 1, dtype=inputs["attention_mask"].dtype)], dim=1)
    ext["mm_token_type_ids"] = torch.cat([inputs["mm_token_type_ids"], torch.zeros(1, 1, dtype=inputs["mm_token_type_ids"].dtype)], dim=1)
    seen = {}
    handle = model.model.language_model.register_forward_pre_hook(
        lambda mod, args, kwargs: seen.update(pos=kwargs["position_ids"].clone()), with_kwargs=True)
    last_logits(model, ext)
    handle.remove()
    keep_ext = torch.cat([keep, torch.ones(1, dtype=torch.bool)])
    ext["attention_mask"] = ext["attention_mask"] * keep_ext.to(ext["attention_mask"].dtype)[None]
    ref = last_logits(model, ext, position_ids=seen["pos"])
    assert torch.allclose(ref, got, atol=1e-4), float((ref - got).abs().max())
