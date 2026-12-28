# SPDX-License-Identifier: Apache-2.0
"""Keep Transformers chat-template time stable throughout a study."""

import json
import re
from contextlib import contextmanager
from functools import lru_cache
from datetime import datetime, timezone
from threading import RLock

from lucid2.modifiers.shared_subspace_steering.scoped import override

_lock = RLock()


def study_clock(tokenizer, saved, work):
    template = getattr(tokenizer, "chat_template", None)
    templates = template.values() if isinstance(template, dict) else (template,)
    record = saved.get("metadata") or saved.get("architecture", {})
    stamp = record.get("template_clock")
    if not any(isinstance(t, str) and "strftime_now" in t for t in templates):
        if stamp is not None:
            raise ValueError("The recorded template clock requires a time-dependent template")
        return None
    if stamp is not None:
        return stamp
    if not saved.get("study"):
        return datetime.now(timezone.utc).isoformat()

    # Optuna converts trial times to local time on load. Read the stored UTC
    # timestamp directly so recovery is independent of the new host's timezone.
    path = work / "s3.journal"
    if path.is_file():
        with path.open("rb") as stream:
            for line in stream:
                start = json.loads(line).get("datetime_start")
                if start:
                    first = datetime.fromisoformat(start)
                    if first.tzinfo is not None:
                        return first.astimezone(timezone.utc).date().isoformat()
                    break
    raise ValueError("Missing template clock. Restore the original study journal.")


@contextmanager
def freeze(tokenizer, stamp):
    if stamp is None:
        yield
        return

    from transformers.utils import chat_template_utils as templates

    instant = datetime.fromisoformat(stamp)
    inferred = len(stamp) == 10

    def strftime_now(format):
        if inferred and "%" in re.sub(r"%[%aAbBdDjFmuwWyYVGgU]", "", format):
            raise ValueError("Cannot recover time of day from a date-only study clock")
        return instant.strftime(format)

    original = tokenizer.apply_chat_template

    with _lock:
        compile_template = templates._compile_jinja_template

    @lru_cache(maxsize=8)
    def compile_frozen(chat_template):
        template = compile_template(chat_template)
        return template.environment.from_string(
            chat_template, globals={"strftime_now": strftime_now}
        )

    def render(*args, **kwargs):
        # Transformers strips callable template kwargs. Give this render its
        # own globals without mutating cached Jinja templates or exported files.
        with _lock:
            with override(templates, "_compile_jinja_template", compile_frozen):
                return original(*args, **kwargs)

    with override(tokenizer, "apply_chat_template", render):
        yield
