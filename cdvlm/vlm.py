"""Video language model runner (Qwen3-VL through Hugging Face transformers).

The model is used as published: no weights are changed and nothing is trained.
The runner takes frames that were already selected, tells the processor their
real time stamps, and measures tokens and latency.
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass

PROMPT_HEAD = ("Select the best answer to the following multiple-choice question based on the video. "
               "Respond with only the letter (A, B, C, or D) of the correct option.")


def build_prompt(question: str, options) -> str:
    """Video-MME multiple choice prompt (setting without subtitles)."""
    return PROMPT_HEAD + "\n" + question.strip() + "\n" + "\n".join(str(o).strip() for o in options) + "\nThe best answer is:"


def extract_letter(text: str) -> str:
    """First option letter in a model reply, or an empty string."""
    text = text.strip()
    for prefix in ("The best answer is", "The correct answer is", "The answer is", "Best answer:", "Answer:"):
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].strip(" :")
    m = re.search(r"[ABCD]", text)
    return m.group(0) if m else ""


@dataclass
class Answer:
    text: str
    letter: str
    visual_tokens: int
    input_tokens: int
    preprocess_s: float   # processor: resize, patches, prompt
    first_token_s: float  # model: from the start of generate to the first new token
    generate_s: float     # model: whole generation
    vision_patches: int = 0  # patches that the vision encoder processed

    def as_dict(self) -> dict:
        return asdict(self)


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class QwenRunner:
    """Qwen3-VL Instruct runner for pre-selected frames."""

    def __init__(self, model_id: str = "Qwen/Qwen3-VL-2B-Instruct", device: str | None = None,
                 dtype=None, model=None, processor=None, max_new_tokens: int = 8):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_id = model_id
        self.device = device or pick_device()
        self.max_new_tokens = max_new_tokens
        if dtype is None:
            dtype = torch.float32 if self.device == "cpu" else torch.float16
        self.processor = processor or AutoProcessor.from_pretrained(model_id)
        if model is None:
            model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype)
            model = model.to(self.device)
        self.model = model.eval()
        tok = self.processor.tokenizer
        self._video_pad = tok.convert_tokens_to_ids("<|video_pad|>")
        self._image_pad = tok.convert_tokens_to_ids("<|image_pad|>")

    def versions(self) -> dict:
        import torch
        import transformers

        return {"model": self.model_id, "device": self.device, "torch": torch.__version__,
                "transformers": transformers.__version__, "dtype": str(next(self.model.parameters()).dtype)}

    def _sync(self):
        import torch

        if self.device == "cuda":
            torch.cuda.synchronize()
        elif self.device == "mps":
            torch.mps.synchronize()

    def prepare(self, frames, frame_indices, fps: float, total_frames: int, prompt: str):
        """Build model inputs. ``frame_indices`` are the positions of the frames in the source video."""
        from transformers.video_utils import VideoMetadata

        frames = list(frames)
        frame_indices = [int(i) for i in frame_indices]
        if len(frames) != len(frame_indices):
            raise ValueError("one index per frame is needed")
        if len(frames) == 1:  # the model groups frames in pairs
            frames, frame_indices = frames * 2, frame_indices * 2
        meta = VideoMetadata(total_num_frames=int(total_frames), fps=float(fps), frames_indices=frame_indices)
        messages = [{"role": "user", "content": [{"type": "video", "video": frames},
                                                 {"type": "text", "text": prompt}]}]
        return self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            processor_kwargs={"do_sample_frames": False, "video_metadata": meta})

    def answer(self, frames, frame_indices, fps: float, total_frames: int, prompt: str,
               token_masks=None, prune: str = "post") -> Answer:
        """Answer one question.

        ``token_masks`` is an optional boolean array (frame groups, th, tw); tokens
        with ``False`` are removed before the language model runs. With
        ``prune="pre"`` their patches are also left out of the vision encoder.
        """
        import torch
        from transformers import LogitsProcessor, LogitsProcessorList

        from .tokendrop import drop_tokens, keep_vector
        from .vitdrop import prune_patches

        if prune not in ("post", "pre"):
            raise ValueError("prune must be 'post' or 'pre'")

        t0 = time.perf_counter()
        inputs = self.prepare(frames, frame_indices, fps, total_frames, prompt)
        ids = inputs["input_ids"][0]
        visual = int(((ids == self._video_pad) | (ids == self._image_pad)).sum())
        keep = None
        masks = None
        if token_masks is not None:
            groups, grid_h, grid_w = (int(x) for x in inputs["video_grid_thw"][0])
            th, tw = grid_h // 2, grid_w // 2
            masks = _fit_masks(token_masks, groups, th, tw)
            keep = keep_vector(ids, self._video_pad, masks)
            visual = int(masks.sum())
        patches = int(inputs["pixel_values_videos"].shape[0]) if "pixel_values_videos" in inputs else 0
        inputs = inputs.to(self.device)
        preprocess_s = time.perf_counter() - t0

        runner = self

        class _FirstToken(LogitsProcessor):
            def __init__(self):
                self.t = None

            def __call__(self, input_ids, scores):
                if self.t is None:
                    runner._sync()
                    self.t = time.perf_counter()
                return scores

        first = _FirstToken()
        self._sync()
        t1 = time.perf_counter()
        with torch.inference_mode():
            kwargs = dict(max_new_tokens=self.max_new_tokens, do_sample=False,
                          logits_processor=LogitsProcessorList([first]))
            if keep is None:
                out = self.model.generate(**inputs, **kwargs)
            elif prune == "pre":
                with prune_patches(self.model, masks.reshape(-1)) as pruned, drop_tokens(self.model, keep):
                    out = self.model.generate(**inputs, **kwargs)
                patches = pruned["patches_kept"]
            else:
                with drop_tokens(self.model, keep):
                    out = self.model.generate(**inputs, **kwargs)
        self._sync()
        t2 = time.perf_counter()
        new = out[0, inputs["input_ids"].shape[1]:]
        text = self.processor.tokenizer.decode(new, skip_special_tokens=True)
        input_tokens = int(len(ids)) if keep is None else int(keep.sum())
        return Answer(text=text, letter=extract_letter(text), visual_tokens=visual, input_tokens=input_tokens,
                      preprocess_s=preprocess_s, first_token_s=(first.t or t2) - t1, generate_s=t2 - t1,
                      vision_patches=patches)


def _fit_masks(token_masks, groups: int, th: int, tw: int):
    """Bring masks to the token grid that the processor produced (nearest neighbour)."""
    import numpy as np

    m = np.asarray(token_masks, dtype=bool)
    if m.shape == (groups, th, tw):
        return m
    if m.shape[0] != groups:
        raise ValueError(f"{m.shape[0]} mask groups for {groups} frame groups")
    rows = np.minimum((np.arange(th) * m.shape[1] / th).astype(int), m.shape[1] - 1)
    cols = np.minimum((np.arange(tw) * m.shape[2] / tw).astype(int), m.shape[2] - 1)
    return m[:, rows][:, :, cols]


def tiny_random_runner(base_id: str = "Qwen/Qwen3-VL-2B-Instruct", max_new_tokens: int = 2) -> QwenRunner:
    """A Qwen3-VL with the real processor but a tiny randomly initialised network.

    For smoke tests of the pipeline on a CPU: token counts and timing fields are
    real, the answers are meaningless.
    """
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(base_id)
    config = AutoConfig.from_pretrained(base_id)
    t, v = config.text_config, config.vision_config
    t.hidden_size, t.intermediate_size, t.num_hidden_layers = 64, 128, 2
    t.num_attention_heads, t.num_key_value_heads = 4, 2
    if hasattr(t, "head_dim"):
        t.head_dim = 16
    v.hidden_size, v.intermediate_size, v.depth, v.num_heads = 64, 128, 3, 4
    v.out_hidden_size = 64
    v.deepstack_visual_indexes = [0, 1, 2]
    torch.manual_seed(0)
    model = AutoModelForImageTextToText.from_config(config)
    return QwenRunner("tiny-random", device="cpu", model=model, processor=processor, max_new_tokens=max_new_tokens)
