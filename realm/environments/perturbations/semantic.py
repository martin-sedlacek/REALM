"""S-PROP / S-MO / S-AFF / S-INT / S-LANG: instruction rewrites from the task's cached lists or synonyms."""
from __future__ import annotations

import numpy as np


def apply_cached_semantic_perturbation(spec, rng, ctx, perturbation: str) -> None:
    options = ctx.task_cfg["cached_semantic_perturbations"][perturbation]
    idx = int(rng.integers(0, len(options)))
    spec.instruction = options[idx]
    spec.notes.append(f"{perturbation}: cached[{idx}]")


def s_prop(spec, rng, ctx) -> None:
    apply_cached_semantic_perturbation(spec, rng, ctx, "S-PROP")


def s_mo(spec, rng, ctx) -> None:
    apply_cached_semantic_perturbation(spec, rng, ctx, "S-MO")


def s_aff(spec, rng, ctx) -> None:
    apply_cached_semantic_perturbation(spec, rng, ctx, "S-AFF")


def s_int(spec, rng, ctx) -> None:
    apply_cached_semantic_perturbation(spec, rng, ctx, "S-INT")


def s_lang(spec, rng, ctx) -> None:
    synonyms = ctx.task_cfg.get("synonyms")
    if synonyms is None:
        apply_cached_semantic_perturbation(spec, rng, ctx, "S-LANG")
        return
    n_synonyms_comb = int(np.prod([(len(v) + 1) for v in synonyms.values()])) - 1
    s_langs = ctx.task_cfg["cached_semantic_perturbations"].get("S-LANG")
    if s_langs is not None:
        n_s_langs = len(s_langs)
        if rng.random() < n_s_langs / (n_synonyms_comb + n_s_langs):
            apply_cached_semantic_perturbation(spec, rng, ctx, "S-LANG")
            return

    instruction_words = ctx.task_cfg["instruction"].lower().split()
    n_replaceable = len(synonyms)
    replace = rng.integers(2, size=n_replaceable)
    replace[int(rng.integers(n_replaceable))] = 1

    for slot, (word, syns) in enumerate(synonyms.items()):
        if not replace[slot]:
            continue
        for i, w in enumerate(instruction_words):
            if w == word:
                instruction_words[i] = str(rng.choice(syns))

    spec.instruction = " ".join(instruction_words).capitalize()
    spec.notes.append("S-LANG: synonyms")
