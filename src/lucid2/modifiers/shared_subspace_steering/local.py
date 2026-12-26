# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
import json
from functools import cached_property, partial
from inspect import signature
from pathlib import Path

import torch

from .targets import (
    apply_system_role,
    chat_template_supports_system_role,
    last_logit_options,
    render_chat,
)


def _forward_cache(module, args, kwargs, *, reject_alias):
    # Some decoders silently swallow the new keyword in **kwargs,
    # allocating a fresh cache for each one-token decode.
    cache = kwargs.pop("cache", None)
    if cache is not None:
        previous = kwargs.get("past_key_values")
        if previous is not None and (reject_alias or previous is not cache):
            raise ValueError("Conflicting generation caches, received both cache and past_key_values")
        kwargs["past_key_values"] = cache
    return args, kwargs


def _adapt_cache_input(model, *, reject_alias=False):
    if not hasattr(model, "forward"):
        return
    params = signature(model.forward).parameters
    if "past_key_values" in params and "cache" not in params:
        model.register_forward_pre_hook(
            partial(_forward_cache, reject_alias=reject_alias), with_kwargs=True
        )


def _adapt_hybrid_cache(model):
    from .properties import delta_writer, hybrid_convolution

    if not hybrid_convolution(model.config) and not any(
        map(delta_writer, model.modules())
    ):
        return
    _adapt_cache_input(model)


def local_device_options():
    from huggingface_hub import constants
    from transformers import PreTrainedModel

    gpu = torch.cuda.is_available()
    options = {"device_map": "cuda" if gpu else "cpu"}
    # Transformers can fetch optional Hub kernels even with local_files_only.
    # Offline kernel resolution can fail even for a complete local checkpoint.
    if (constants.HF_HUB_OFFLINE or (gpu and torch.version.hip)) and hasattr(
        PreTrainedModel, "set_use_kernels"
    ):
        options["use_kernels"] = False
    return options


def load_text(model_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config = json.loads((Path(model_path) / "config.json").read_text())
    loader = AutoModelForCausalLM
    if config.get("vision_config") is not None:
        from transformers import AutoModelForImageTextToText

        loader = AutoModelForImageTextToText
    from . import nvfp4_codec
    from .ngram import load_sharded, split_table

    options = dict(
        local_files_only=True,
        dtype=torch.bfloat16,
        **local_device_options(),
    )
    if nvfp4_codec.supported(config, model_path):
        model = nvfp4_codec.load(loader, model_path, config, options)
    elif split_table(model_path) and torch.cuda.is_available():
        model = load_sharded(loader, model_path, options)
    else:
        model = loader.from_pretrained(model_path, **options)
    model = model.eval()
    _adapt_hybrid_cache(model)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    compat = Path(model_path) / "tokenizer-compat"
    if not getattr(tokenizer, "chat_template", None):
        config_path = compat / "tokenizer_config.json"
        if (compat / "chat_template.jinja").is_file() or (
            config_path.is_file() and json.loads(config_path.read_text()).get("chat_template")
        ):
            tokenizer = AutoTokenizer.from_pretrained(compat, local_files_only=True)
    return model, tokenizer


def generation_stops(local):
    """Use identical token boundaries for scoring and recurrent calibration."""
    config = getattr(local.model, "generation_config", None)
    tokens = []
    for value in (
        getattr(config, "eos_token_id", None),
        local.tokenizer.eos_token_id,
        local.tokenizer.pad_token_id,
    ):
        if value is not None:
            tokens.extend(value if isinstance(value, (list, tuple)) else [value])
    return list(dict.fromkeys(tokens))


def generate_with_tokens(session, prompts, seed):
    """Keep the exact pre-stop token IDs alongside the ordinary scored strings."""
    rows = []
    local = session.local
    missing = object()
    saved = {key: vars(local).get(key, missing) for key in ("seed", "lengths", "_observe_content")}
    local._observe_content = rows.extend
    try:
        replies = session.generate(prompts, seed)
    finally:
        for key, value in saved.items():
            if value is missing:
                vars(local).pop(key, None)
            else:
                setattr(local, key, value)
    if len(rows) != len(prompts):
        raise ValueError("Generated content tokens do not align with prompts")
    return replies, rows


def decode_batch(local, ids, stops, skip_special_tokens=True):
    """Score exactly the tokens counted as content, even for ordinary EOS IDs."""
    from lucid2.eval.scorers.compliance_scorer import content_lengths

    rows = ids.tolist()
    lengths = content_lengths(rows, stops)
    local.lengths.extend(lengths)
    if skip_special_tokens:
        rows = [row[:n] for row, n in zip(rows, lengths, strict=True)]
    if observe := getattr(local, "_observe_content", None):
        observe(rows)
    return local.tokenizer.batch_decode(rows, skip_special_tokens=skip_special_tokens)


class Local:
    def __init__(
        self,
        settings,
        *,
        model_path,
        temperature,
        top_p,
        loader=load_text,
        seed=0,
        batch=None,
        max_tokens=None,
        template_options=None,
    ):
        self.temperature, self.top_p = temperature, top_p
        self.settings = settings
        self.model_path = model_path
        self.model, self.tokenizer = loader(model_path)
        from .fast_decode import backends

        self.decode_backends = backends(self.model)
        self.template_options = template_options or {}
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.cache = {}
        self.seed = seed
        self.batch_size = batch or settings.batch_size
        self.max_tokens = max_tokens

    def get_layers(self):
        from .layout import resolve_stack

        return resolve_stack(self.model)[1]

    @cached_property
    def supports_system_role(self):
        return chat_template_supports_system_role(
            self.tokenizer, **self.template_options
        )

    def _apply_system_role(self, messages):
        return apply_system_role(messages, self.supports_system_role)

    def batch(self, prompts):
        key = tuple((p.system, p.user) for p in prompts)
        if key not in self.cache:
            texts = [
                render_chat(
                    self.tokenizer,
                    self._apply_system_role(
                        [
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ]
                    ),
                    **self.template_options,
                )
                for system, user in key
            ]
            if self.template_options.get("enable_thinking") is False and texts:
                from .thinking import BLOCKS

                endings = tuple(end for _, end in BLOCKS)
                self.template_closed_thinking = all(
                    text.rstrip().endswith(endings) for text in texts
                )
            self.cache[key] = self.tokenizer(
                texts,
                add_special_tokens=False,
                return_token_type_ids=False,
                padding=True,
                return_tensors="pt",
            )
        return {k: v.to(self.model.device, copy=True) for k, v in self.cache[key].items()}

    @torch.no_grad()
    def forward_all_tokens(self, rows):
        """Run capture hooks without asking the decoder to trim intermediate states."""
        self.model(**self.batch(rows), use_cache=False)

    def get_logits(self, rows):
        return (
            self.model(
                **self.batch(rows), use_cache=False, **last_logit_options(self.model)
            )
            .logits[:, -1]
            .float()
        )

    def get_logits_batched(self, rows):
        return torch.cat(
            [
                self.get_logits(rows[j : j + self.batch_size])
                for j in range(0, len(rows), self.batch_size)
            ]
        )

    def get_responses_batched(self, rows, skip_special_tokens=True):
        from lucid2.progress import generation_batches

        replies = []
        stops = generation_stops(self)
        self.lengths = []
        for start in generation_batches(len(rows), self.batch_size):
            ids = self.draw(
                rows[start : start + self.batch_size],
                self.seed + start,
                self.max_tokens,
                eos=stops or None,
            )
            replies.extend(decode_batch(self, ids, stops, skip_special_tokens))
        return replies

    def draw(self, prompts, seed, length, *, eos=None, sample=True, progress=None):
        from transformers import BatchEncoding
        from .fast_decode import accelerated

        batch = prompts if isinstance(prompts, BatchEncoding) else self.batch(prompts)

        with accelerated(getattr(self, "decode_backends", ())), torch.random.fork_rng():
            torch.manual_seed(seed % (2**64))
            out = self.model.generate(
                **batch,
                **({"streamer": progress} if progress is not None else {}),
                max_new_tokens=length,
                do_sample=sample,
                num_return_sequences=1,
                return_dict_in_generate=False,
                **(
                    dict(temperature=self.temperature, top_p=self.top_p, top_k=getattr(self.settings, "top_k", 0))
                    if sample
                    else dict(num_beams=1)
                ),
                repetition_penalty=1.0,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=getattr(
                    getattr(self.model, "generation_config", None), "eos_token_id", None
                )
                if eos is None
                else eos,
            )
        return out[:, batch["input_ids"].size(1) :]
