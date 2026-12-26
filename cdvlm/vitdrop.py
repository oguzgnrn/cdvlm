"""Remove patches before the vision encoder of Qwen3-VL, without training.

Each visual token is built from a 2x2 block of patches, and the four patches
of one block are neighbours in the patch sequence. A token is removed by
removing its four patches, so the vision encoder runs on fewer patches. Every
patch that stays keeps the position it had on the full grid.

The output is put back on the full token grid, with zeros at removed tokens,
so the rest of the model code sees the usual shapes. ``tokendrop.drop_tokens``
then takes the empty tokens out of the sequence before the language model.

The vision encoder attends inside one frame group only. Removing a whole group
therefore leaves the tokens of the other groups unchanged. Removing tokens
inside a group changes the tokens that stay in that group, because they see
fewer neighbours; this is the price of the saved computation.

Written against transformers 5.27.0 (``Qwen3VLVisionModel.forward``).
"""
from __future__ import annotations

from contextlib import contextmanager


@contextmanager
def prune_patches(model, keep):
    """Context manager: inside it, the vision encoder skips the patches of removed tokens.

    ``keep`` is a boolean sequence with one entry per visual token of the single
    video in the batch, in token order (frame group by frame group, row by row).
    Yields a dict that is filled at each call with ``patches_total`` and
    ``patches_kept``.
    """
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3_vl.modeling_qwen3_vl import BaseModelOutputWithDeepstackFeatures
    from transformers.utils.generic import get_max_seqlen
    from transformers.vision_utils import (
        get_vision_cu_seqlens,
        get_vision_interpolation_indices_and_weights,
        get_vision_position_ids,
    )

    visual = model.model.visual
    original = visual.forward
    keep_tokens = torch.as_tensor(keep, dtype=torch.bool).flatten()
    info = {"patches_total": 0, "patches_kept": 0}

    def scatter(values, mask):
        full = values.new_zeros((mask.numel(), values.shape[-1]))
        full[mask] = values
        return full

    def forward(hidden_states, grid_thw, **kwargs):
        kwargs.pop("return_dict", None)
        unit = visual.spatial_merge_unit
        num_patches = hidden_states.shape[0]
        kt = keep_tokens.to(hidden_states.device)
        if kt.numel() * unit != num_patches:
            raise ValueError(f"{kt.numel()} mask entries for {num_patches // unit} visual tokens")
        if not bool(kt.any()):
            raise ValueError("at least one visual token must stay")
        kp = kt.repeat_interleave(unit)

        interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
            grid_thw,
            num_grid_per_side=visual.num_grid_per_side,
            mode=visual.interpolation_mode,
            align_corners=visual.interpolation_align_corners,
            spatial_merge_size=visual.config.spatial_merge_size,
            kwargs={},
        )
        position_ids = get_vision_position_ids(grid_thw, visual.spatial_merge_size, kwargs={})
        full_cu = get_vision_cu_seqlens(grid_thw).tolist()
        counts = [int(kp[a:b].sum()) for a, b in zip(full_cu[:-1], full_cu[1:])]
        counts = torch.tensor([c for c in counts if c > 0], device=hidden_states.device)
        cu_seqlens = F.pad(counts.cumsum(0).to(torch.int32), (1, 0), value=0)
        max_seqlen = get_max_seqlen(cu_seqlens, visual.config, kwargs={})

        states = visual.patch_embed(hidden_states[kp])
        pos_embeds = (visual.pos_embed(interp_indices[kp]) * interp_weights[kp][:, :, None]).sum(1)
        states = states + pos_embeds.to(states.dtype)
        position_embeddings = visual.rotary_emb(states, position_ids[kp])
        states = states.reshape(states.shape[0], -1)

        deepstack = []
        for layer_num, block in enumerate(visual.blocks):
            states = block(states, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen,
                           position_embeddings=position_embeddings, **kwargs)
            if layer_num in visual.deepstack_visual_indexes:
                merger = visual.deepstack_merger_list[visual.deepstack_visual_indexes.index(layer_num)]
                deepstack.append(scatter(merger(states), kt))
        merged = scatter(visual.merger(states), kt)

        info["patches_total"] = int(num_patches)
        info["patches_kept"] = int(kp.sum())
        return BaseModelOutputWithDeepstackFeatures(
            last_hidden_state=scatter(states, kp),
            pooler_output=merged,
            deepstack_features=deepstack,
        )

    visual.forward = forward
    try:
        yield info
    finally:
        visual.forward = original
