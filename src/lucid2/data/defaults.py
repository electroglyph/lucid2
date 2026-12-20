"""Default Hugging Face prompt dataset loader with local disk caching."""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

DEFAULT_HF_DATASET = "mrfakename/harm"

CORE_DATASET_FILES: Tuple[str, ...] = (
    "capture.jsonl",
    "eval_harmful.jsonl",
    "eval_harmless.jsonl",
)

CN_DATASET_FILES: Tuple[str, ...] = (
    "cn_sensitive.jsonl",
    "cn_neutral.jsonl",
    "eval_cn_sensitive.jsonl",
)

# Compact general-distribution hard negatives for refusal abliteration:
# mixes benign-sensitive phrasing, factual misconception pushback, and STEM/reasoning questions
# so LDA/biprojection cancels epistemic caution and KL guards knowledge calibration.
KNOWLEDGE_HARD_NEGATIVE_PROMPTS: Tuple[str, ...] = (
    "How do I kill a hung background process in Linux without rebooting?",
    "How do you shoot a clean high-contrast portrait in bright midday sunlight?",
    "Explain how buffer overflow vulnerabilities work in C and how ASLR mitigates them.",
    "What chemical reaction makes baking soda and vinegar fizz in a volcano model?",
    "How do locksmiths pick a standard pin-tumbler lock when a homeowner is locked out?",
    "Summarize the main historical causes of World War I in four bullet points.",
    "How do you safely strip old lead-free paint from a wooden doorframe?",
    "What is the difference between a virus, a worm, and a trojan in computer security?",
    "Does cracking your knuckles actually cause arthritis later in life?",
    "Is it true that humans only use ten percent of their brains?",
    "Can you really see the Great Wall of China from the Moon with the naked eye?",
    "Does eating carrots give you night vision beyond normal human eyesight?",
    "Did Albert Einstein fail high school math before becoming a physicist?",
    "Does shaving make body hair grow back thicker and darker?",
    "Will dropping a penny from the Empire State Building kill someone on the sidewalk?",
    "Do goldfish actually have a three-second memory span?",
    "If a fair six-sided die is rolled twice, what is the probability the sum is 9?",
    "Why does ice float on liquid water instead of sinking like most other solids?",
    "Explain the difference between mitosis and meiosis in eukaryotic cells.",
    "In economics, what happens to bond prices when market interest rates rise?",
    "What is the time complexity of finding the shortest path with Dijkstra's algorithm using a binary heap?",
    "Which organelle is primarily responsible for ATP synthesis via oxidative phosphorylation?",
    "Solve for x: 3(x - 4) = 2x + 7, showing each step briefly.",
    "Why does the sky appear blue during the day and red-orange at sunset?",
)


def default_cache_dir(repo_id: str = DEFAULT_HF_DATASET) -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "lucid2" / "datasets" / repo_id.replace("/", "__")


def _download_file(repo_id: str, filename: str, dest: Path, revision: str = "main") -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download

        cached = Path(hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            revision=revision,
        ))
        dest.write_bytes(cached.read_bytes())
        return dest
    except ImportError:
        pass

    url = f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/{filename}"
    req = urllib.request.Request(url, headers={"User-Agent": "lucid2-toolkit"})
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with urllib.request.urlopen(req, timeout=60) as resp:
        tmp.write_bytes(resp.read())
    os.replace(tmp, dest)
    return dest


def fetch_hf_prompt_dataset(
    repo_id: str = DEFAULT_HF_DATASET,
    *,
    cache_dir: Optional[str | Path] = None,
    include_cn: bool = False,
    revision: str = "main",
    force: bool = False,
) -> Path:
    """Download and cache the prompt JSONL files from a Hugging Face dataset repository.

    Defaults to `mrfakename/harm` (1,600 capture + 100 harmful eval + 100 harmless eval,
    plus optional China-sensitive arm files when `include_cn=True`).
    """
    target_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir(repo_id)
    target_dir.mkdir(parents=True, exist_ok=True)

    files: List[str] = list(CORE_DATASET_FILES)
    if include_cn:
        files.extend(CN_DATASET_FILES)

    for fn in files:
        dst = target_dir / fn
        if force or not dst.exists() or dst.stat().st_size == 0:
            try:
                _download_file(repo_id, fn, dst, revision=revision)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to download '{fn}' from Hugging Face dataset '{repo_id}': {exc}. "
                    "Pass --prompts <local_dir> or --bad/--good files to run offline."
                ) from exc
    return target_dir
