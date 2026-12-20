# SPDX-License-Identifier: Apache-2.0
"""Isolate temporary Transformers function overrides to the calling thread."""
from contextlib import contextmanager
from functools import wraps
from threading import get_ident


@contextmanager
def override(target, name, replacement):
    owner = get_ident()
    original = getattr(target, name)
    inherited = name not in vars(target)

    @wraps(original)
    def call(*args, **kwargs):
        function = replacement if get_ident() == owner else original
        return function(*args, **kwargs)

    setattr(target, name, call)
    try:
        yield
    finally:
        if inherited:
            delattr(target, name)
        else:
            setattr(target, name, original)
