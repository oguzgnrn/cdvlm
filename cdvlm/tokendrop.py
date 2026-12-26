"""Remove visual tokens from the input of the language model (Qwen3-VL), without training.

The vision encoder runs on full frames. Before the language model starts,
the positions of the hidden tokens are removed from the sequence; every token
that stays keeps the position it had in the full sequence. The result is the
same as if the language model could not attend to the hidden tokens, but the
sequence is shorter, so the prefill is cheaper.
"""
from __future__ import annotations

from contextlib import contextmanager


@contextmanager
def drop_tokens(model, keep):
    """Context manager: inside it, ``model.generate`` and ``model(...)`` skip the hidden positions.

    ``keep`` is a boolean tensor over the full input sequence (batch size 1);
    ``False`` marks a visual token to remove. Only visual tokens may be removed.
    """
    import torch

    lm = model.model.language_model
    original = lm.forward
    keep = keep.to(torch.bool).flatten()
    full_len = int(keep.numel())
    dropped = int((~keep).sum())
    state = {"prefill_done": False, "steps": 0, "last_pos": None}

    def forward(*args, **kwargs):
        embeds = kwargs.get("inputs_embeds")
        if embeds is None:
            return original(*args, **kwargs)
        idx = torch.nonzero(keep.to(embeds.device), as_tuple=False).flatten()
        if not state["prefill_done"] and embeds.shape[1] == full_len:
            state["prefill_done"] = True
            kwargs["inputs_embeds"] = embeds[:, idx]
            if kwargs.get("attention_mask") is not None:
                kwargs["attention_mask"] = kwargs["attention_mask"][:, idx.to(kwargs["attention_mask"].device)]
            if kwargs.get("position_ids") is not None:
                pos = kwargs["position_ids"]
                state["last_pos"] = pos[..., -1].clone()  # position of the last prompt token, per axis
                kwargs["position_ids"] = pos[..., idx.to(pos.device)]
            vis = kwargs.get("visual_pos_masks")
            if vis is not None:
                k = keep.to(vis.device)
                if bool((~k & ~vis[0]).any()):
                    raise ValueError("only visual tokens can be removed")
                rows = k[vis[0]]  # which of the visual tokens stay
                if kwargs.get("deepstack_visual_embeds") is not None:
                    kwargs["deepstack_visual_embeds"] = [e[rows.to(e.device)] for e in kwargs["deepstack_visual_embeds"]]
                kwargs["visual_pos_masks"] = vis[:, idx.to(vis.device)]
            elif dropped:
                raise ValueError("the language model call carries no visual token mask")
        elif state["prefill_done"] and dropped:
            # Later decoding steps. The cache is shorter than the full sequence, so make sure that the new
            # token still gets the position it would have after the full prompt.
            mask = kwargs.get("attention_mask")
            if mask is not None and mask.shape[1] >= full_len:
                i = idx.to(mask.device)
                kwargs["attention_mask"] = torch.cat([mask[:, :full_len][:, i], mask[:, full_len:]], dim=1)
            pos = kwargs.get("position_ids")
            if pos is not None and state["last_pos"] is not None:
                expected = state["last_pos"].to(pos.device) + 1 + state["steps"]
                shift = int((expected - pos[..., 0]).flatten()[0])
                if shift == dropped:  # positions were counted from the shortened cache
                    kwargs["position_ids"] = pos + shift
                elif shift != 0:
                    raise RuntimeError(f"unexpected position of a new token (off by {shift})")
            state["steps"] += embeds.shape[1]
        return original(*args, **kwargs)

    lm.forward = forward
    try:
        yield dropped
    finally:
        lm.forward = original


def keep_vector(input_ids, video_token_id: int, group_masks):
    """Boolean keep vector over the input sequence from per group token masks.

    ``group_masks`` has shape (groups, th, tw); group g covers the g-th block of
    ``th * tw`` video tokens in the sequence (one block per frame pair).
    """
    import torch

    ids = input_ids.flatten()
    pos = torch.nonzero(ids == video_token_id, as_tuple=False).flatten()
    masks = torch.as_tensor(group_masks, dtype=torch.bool)
    if pos.numel() != masks.numel():
        raise ValueError(f"{pos.numel()} video tokens in the prompt but {masks.numel()} mask entries")
    keep = torch.ones(ids.numel(), dtype=torch.bool)
    keep[pos] = masks.flatten()
    return keep
