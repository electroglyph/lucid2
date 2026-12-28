# SPDX-License-Identifier: Apache-2.0
"""Reconstruct edits from stock weights, low-rank factors and exact rounding deltas."""

import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from lucid2.edit.safetensors_io import read_safetensors_header, read_weight_index

from . import ternary

CHUNK = 4 << 20
NAME = "lucid2-edit.zip"


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
        return h.hexdigest()


def segments(path, *, check_payload=True):
    if path.suffix not in (".safetensors", ".st"):
        return {}, 0
    h, offset = read_safetensors_header(path, check_payload=check_payload)
    return {k: v for k, v in h.items() if k != "__metadata__"}, offset


def predict(data, left, right):
    # Fixed accumulation order gives the same result independent of BLAS.
    import torch

    x = (
        torch.frombuffer(bytearray(data), dtype=torch.bfloat16)
        .view(len(left), right.shape[1])
        .float()
    )
    for a, b in zip(left.T, right, strict=True):
        x.add_(a[:, None] * b)
    return x.bfloat16().view(torch.uint8).numpy().tobytes()


def xor(a, b):
    import numpy as np

    if len(a) != len(b):
        raise ValueError("Invalid delta length")
    return np.bitwise_xor(
        np.frombuffer(a, dtype="u1"), np.frombuffer(b, dtype="u1")
    ).tobytes()


def _check_tensors(old, new):
    if old.keys() != new.keys():
        raise ValueError("Mismatched compact edit keys in weight layout")
    for name, info in old.items():
        if any(info[field] != new[name][field] for field in ("dtype", "shape")):
            raise ValueError(f"Incompatible tensor layout: {name}")


def encode_file(archive, src, dst, factors):
    from safetensors.torch import save

    old, start = segments(src)
    new, offset = segments(dst)
    _check_tensors(old, new)
    if src.stat().st_size - start != dst.stat().st_size - offset:
        raise ValueError("Weight layout changed")
    records = []
    spans = sorted(new, key=lambda k: new[k]["data_offsets"])
    with src.open("rb") as a, dst.open("rb") as b:
        header = b.read(offset)
        base = len(archive.filelist)
        if header:
            archive.writestr(f"{base}.header", header)
        for key in spans or [None]:
            if key is None:
                length = dst.stat().st_size
            else:
                begin, end = new[key]["data_offsets"]
                length = end - begin
                a.seek(start + old[key]["data_offsets"][0])
            pair = factors.get(key)
            if (
                pair
                and new[key]["dtype"] == "BF16"
                and new[key]["shape"] == [pair[0].size(0), pair[1].size(1)]
            ):
                # Predict with the exact CPU float32 factors the reader will load.
                left, right = (v.detach().cpu().float().contiguous() for v in pair)
                actual = b.read(length)
                predicted = predict(a.read(length), left, right)
                index = str(len(archive.filelist))
                archive.writestr(
                    index + ".factors",
                    save({"left": left, "right": right}),
                )
                archive.writestr(index, xor(predicted, actual))
                records.append(
                    [key, 0, length, index, True, hashlib.sha256(actual).hexdigest()]
                )
                continue
            for i in range(0, length, CHUNK):
                size = min(length - i, CHUNK)
                original, actual = a.read(size), b.read(size)
                if original != actual:
                    index = str(len(archive.filelist))
                    archive.writestr(index, xor(original, actual))
                    records.append(
                        [key, i, size, index, False, hashlib.sha256(actual).hexdigest()]
                    )
    return {
        "original": digest(src),
        "edited": digest(dst),
        "header": f"{base}.header" if header else None,
        "changes": records,
    }


def _check_shards(source, files):
    """A compact edit must include every original weight shard it needs to rebuild."""
    if not source.is_dir():
        return
    required = {p.name for p in source.glob("*.safetensors") if p.is_file()}
    for index in source.glob("*.safetensors.index.json"):
        required.update(
            Path(name).as_posix() for name in read_weight_index(index).values()
        )
    pack = source / "pack.json"
    if pack.is_file():
        required.update(
            Path(name).as_posix() for name in ternary.packed_files(json.loads(pack.read_text()))
        )
    if missing := required.difference(files):
        raise ValueError(f"Missing compact edit shards: {sorted(missing)}")


def build(source, stage, row, session):
    """Only model tensors are encoded. Never include prompts or local paths."""
    files = sorted(
        p
        for p in stage.rglob("*")
        if p.is_file() and p.suffix in (".gguf", ".safetensors", ".st")
    )
    _check_shards(source, {p.relative_to(stage).as_posix() for p in files})
    if not files:
        return
    factors = {id(w): v for w, v in getattr(session, "factors", {}).items()}
    named = {}
    if factors:
        for name, module in session.local.model.named_modules():
            # Decoding a frozen packed weight cannot produce a fitted parameter.
            weight = module._parameters.get("weight")
            if id(weight) in factors:
                key = getattr(module, "native_key", name + ".weight")
                key = getattr(session.codec, "storage", {}).get(name, key)
                named[key] = factors[id(weight)]
    record = {
        "format": 1,
        "lucid2_version": row.get("lucid2_version"),
        "checkpoint": row["checkpoint"],
        "files": {},
    }
    path = stage / NAME
    with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=1) as archive:
        for dst in files:
            relative = dst.relative_to(stage).as_posix()
            src = source if source.is_file() else source / relative
            if not src.is_file():
                raise ValueError(
                    "Reorganized shards cannot be represented by a compact edit"
                )
            record["files"][relative] = encode_file(archive, src, dst, named)
        archive.writestr("manifest.json", json.dumps(record, sort_keys=True))
    row["compact_edit"] = {"file": NAME, "bytes": path.stat().st_size}


def reconstruct(archive, src, dst, entry):
    from safetensors.torch import load

    if digest(src) != entry["original"]:
        raise ValueError("Compact edit source hash mismatch")
    old, start = segments(src)
    if bool(start) != (entry["header"] is not None) or src.suffix.lower() != dst.suffix:
        raise ValueError("Incompatible compact edit header")
    with src.open("rb") as inp, dst.open("wb") as out:
        if entry["header"] is not None:
            out.write(archive.read(entry["header"]))
            out.flush()
            new, offset = segments(dst, check_payload=False)
            _check_tensors(old, new)
            if out.tell() != offset:
                raise ValueError("Unexpected bytes after compact edit header")
            for key in sorted(new, key=lambda k: new[k]["data_offsets"]):
                begin, end = old[key]["data_offsets"]
                inp.seek(start + begin)
                for i in range(begin, end, CHUNK):
                    out.write(inp.read(min(CHUNK, end - i)))
        else:
            new, offset = {}, 0
            shutil.copyfileobj(inp, out, CHUNK)
    with dst.open("r+b") as out:
        for key, pos, size, index, low_rank, expected in entry["changes"]:
            begin, end = (
                new[key]["data_offsets"] if key is not None else (0, dst.stat().st_size)
            )
            if (
                pos < 0
                or size <= 0
                or pos + size > end - begin
                or archive.getinfo(index).file_size != size
            ):
                raise ValueError("Invalid compact edit span")
            at = offset + begin + pos
            out.seek(at)
            data = out.read(size)
            if low_rank:
                pair = load(archive.read(index + ".factors"))
                data = predict(data, pair["left"], pair["right"])
            actual = xor(data, archive.read(index))
            if hashlib.sha256(actual).hexdigest() != expected:
                raise ValueError("Compact edit tensor mismatch")
            out.seek(at)
            out.write(actual)
    if digest(dst) != entry["edited"]:
        raise ValueError("Reconstructed shard hash mismatch")


def apply_compact_edit(source, artifact, output):
    """Rebuild an export in a new folder, verifying the stock and edited shards."""
    from lucid2.search.runner import checkpoint_id

    from .weight_format import checkpoint_path
    from .hub import _model_file
    from .model_code import checkpoint_sources

    source, artifact, output = map(Path, (source, artifact, output))
    if output.exists() or output.resolve().is_relative_to(source.resolve()):
        raise FileExistsError(output)
    source = checkpoint_path(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(artifact) as archive, TemporaryDirectory(dir=output.parent) as tmp:
        record = json.loads(archive.read("manifest.json"))
        if record["format"] != 1 or not record["files"]:
            raise ValueError("Unsupported compact edit")
        stage = Path(tmp) / "model"
        stage.mkdir()
        if source.is_dir():
            if checkpoint_id(source) != record["checkpoint"]:
                raise ValueError("Compact edit checkpoint mismatch")
            _check_shards(source, record["files"])
            packed = set()
            if (source / "pack.json").exists():
                packed = {
                    line.split("  ", 1)[1]
                    for line in (source / "SHA256SUMS").read_text().splitlines()
                }
            code = checkpoint_sources(source)
            for f in source.rglob("*"):
                rel = f.relative_to(source)
                if (
                    f.is_file()
                    and (f in code or _model_file(rel) or rel.as_posix() in packed)
                    and f.suffix not in (".safetensors", ".gguf", ".st")
                ):
                    dest = stage / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(f, dest)
        for name, entry in record["files"].items():
            rel = Path(name)
            if (
                rel.is_absolute()
                or any(p.startswith(".") for p in rel.parts)
                or rel.suffix not in (".safetensors", ".gguf", ".st")
            ):
                raise ValueError("Unsafe compact edit path")
            dest = stage / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            reconstruct(
                archive, source if source.is_file() else source / rel, dest, entry
            )
        if ternary.supports(stage):
            ternary.write_checksums(stage)
        elif (stage / "pack.json").is_file():
            sums = stage / "SHA256SUMS"
            names = [
                name for line in sums.read_text().splitlines()
                if (name := line.split("  ", 1)[1]) != "README.md"
            ]
            sums.write_text(
                "".join(f"{digest(stage / name)}  {name}\n" for name in names)
            )
        stage.rename(output)
    return output
