# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import gc

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from sana_robot.data.format.prompt import build_prompts

MAX_TEXT_TOKENS = 300
DEFAULT_MAX_CACHED_PROMPTS = 2048
ENCODE_BATCH_SIZE = 64


def load_text_encoder(model_path: str, device, dtype=torch.bfloat16):
    """Load the text encoder of the policies, the decoder of Gemma 2 2B.

    Args:
        model_path: The directory of the Gemma weights.
        device: The device to run on.
        dtype: The dtype of the weights.

    Returns:
        A function ``encode(prompt_rows)``. ``prompt_rows`` holds, per sample, the prompts of its text groups; the
        function returns the float32 embeddings [B, G, 1, 300, C_text], zero on the padding, and the token mask
        [B, G, 300]. Every distinct prompt is encoded once. Calling ``encode.warm_storage(storage, release_model=True)``
        pre-encodes all dataset prompts into a GPU cache and frees Gemma 2 2B from VRAM when the prompt set is bounded.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).get_decoder().to(device).eval()
    cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    @torch.no_grad()
    def _encode_distinct(distinct: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        if model is None or tokenizer is None:
            raise RuntimeError("Text encoder model was released after caching, but an uncached prompt was requested.")
        emb_parts, mask_parts = [], []
        for start in range(0, len(distinct), ENCODE_BATCH_SIZE):
            chunk = distinct[start : start + ENCODE_BATCH_SIZE]
            tokens = tokenizer(
                chunk, max_length=MAX_TEXT_TOKENS, padding="max_length", truncation=True, return_tensors="pt"
            ).to(device)
            used = int(tokens.attention_mask.sum(1).max())
            hidden = model(tokens.input_ids[:, :used], attention_mask=tokens.attention_mask[:, :used])[0]
            emb = hidden.new_zeros(len(chunk), MAX_TEXT_TOKENS, hidden.shape[-1])
            emb[:, :used] = hidden
            emb_parts.append(emb)
            mask_parts.append(tokens.attention_mask)
        return torch.cat(emb_parts, dim=0), torch.cat(mask_parts, dim=0)

    @torch.no_grad()
    def encode(prompt_rows) -> tuple[torch.Tensor, torch.Tensor]:
        prompts = [prompt for row in prompt_rows for prompt in row]
        shape = (len(prompt_rows), len(prompt_rows[0]))
        if cache and all(prompt in cache for prompt in prompts):
            distinct = list(dict.fromkeys(prompts))
            cached_emb = torch.stack([cache[p][0] for p in distinct], dim=0)
            cached_mask = torch.stack([cache[p][1] for p in distinct], dim=0)
            position = {prompt: index for index, prompt in enumerate(distinct)}
            index = torch.tensor([position[prompt] for prompt in prompts], device=device)
            embeddings = cached_emb[index].unflatten(0, shape).unsqueeze(2).float()
            return embeddings, cached_mask[index].unflatten(0, shape)
        distinct = list(dict.fromkeys(prompts))
        embeddings, mask = _encode_distinct(distinct)
        position = {prompt: index for index, prompt in enumerate(distinct)}
        index = torch.tensor([position[prompt] for prompt in prompts], device=device)
        embeddings = embeddings[index].unflatten(0, shape).unsqueeze(2).float()
        return embeddings, mask[index].unflatten(0, shape)

    @torch.no_grad()
    def warm_storage(storage, release_model: bool = True, max_cached_prompts: int = DEFAULT_MAX_CACHED_PROMPTS) -> int:
        """Pre-encode all conditional and unconditional prompts of ``storage``; optionally free Gemma from GPU."""
        nonlocal model, tokenizer
        info = storage.info
        descriptions = [view.description for view in info.views]
        instructions = [None, *dict.fromkeys(inst for record in storage.episodes for inst in record.instructions)]
        all_prompts = list(
            dict.fromkeys(
                prompt
                for inst in instructions
                for prompt in build_prompts(info.embodiment, info.action_mode, descriptions, inst)
            )
        )
        if len(all_prompts) > int(max_cached_prompts):
            return 0
        embeddings, masks = _encode_distinct(all_prompts)
        for index, prompt in enumerate(all_prompts):
            cache[prompt] = (embeddings[index].contiguous(), masks[index].contiguous())
        if release_model:
            model = None
            tokenizer = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return len(cache)

    encode.warm_storage = warm_storage
    encode.cache = cache
    return encode
