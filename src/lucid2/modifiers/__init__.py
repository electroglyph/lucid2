# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Canonical editing method. Import the tensor implementation only on use."""

from lucid2.registry import Registry

MODIFIERS = Registry("modifier")


@MODIFIERS.register("shared_subspace_steering")
def shared_subspace_steering(local, good, bad):
    from .shared_subspace_steering.engine import Session

    return Session(local, good, bad)
