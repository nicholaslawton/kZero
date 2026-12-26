#!/usr/bin/env python3
"""One-time conversion of legacy TorchScript checkpoints to state dicts.

Legacy checkpoints are zip archives written by ``torch.jit.save``.  This script
reads them (using the now-private TorchScript loader as a last resort), extracts
their state dict, and writes a new-format checkpoint next to each source file as
``<stem>.state.pt`` (for example ``network.pt`` -> ``network.state.pt``).

The source ``.pt`` files are opened read-only and are never modified or removed.
The new files are plain CPU state dicts, loadable with::

    torch.load(path, map_location="cpu", weights_only=True)

and can be consumed with ``module.load_state_dict(state_dict, strict=True)``.
"""

import argparse
import os
import stat
import sys
import tempfile
import warnings
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Iterable

import torch


NEW_SUFFIX = ".state.pt"


def find_legacy_checkpoints(roots: Iterable[Path]) -> list[Path]:
    found: set[Path] = set()
    for root in roots:
        if root.is_file():
            candidates = [root]
        elif root.is_dir():
            candidates = []
            for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
                for filename in filenames:
                    if filename.endswith(".pt") and not filename.endswith(NEW_SUFFIX):
                        candidates.append(Path(dirpath) / filename)
        else:
            raise FileNotFoundError(f"Path does not exist: {root}")

        for path in candidates:
            path = path.resolve()
            if path.exists():
                found.add(path)
    return sorted(found)


def is_torchscript_archive(path: Path) -> bool:
    if not zipfile.is_zipfile(path):
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            return any("/code/" in name for name in archive.namelist())
    except (OSError, zipfile.BadZipFile):
        return False


def load_legacy_torchscript(path: Path):
    if hasattr(torch.jit, "load"):
        return torch.jit.load(str(path), map_location="cpu")

    from torch.jit._serialization import load as legacy_load

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"`torch\.jit\.load` (is not supported in Python 3\.14\+ and may break|is deprecated).*",
            category=FutureWarning,
        )
        return legacy_load(str(path), map_location="cpu")


def extract_state_dict(module) -> OrderedDict[str, torch.Tensor]:
    state_dict = module.state_dict()
    result: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key, value in state_dict.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Unexpected non-tensor value for state_dict[{key!r}]: {type(value)!r}")
        result[key] = value.detach().to("cpu").contiguous().clone()
    if not result:
        raise ValueError("TorchScript checkpoint produced an empty state_dict")
    return result


def save_state_dict_atomic(state_dict: OrderedDict[str, torch.Tensor], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=output_path.name + ".",
        suffix=".tmp",
        dir=str(output_path.parent),
    )
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        torch.save(state_dict, temp_path)
        os.replace(temp_path, output_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def verify_converted(
    expected: OrderedDict[str, torch.Tensor],
    output_path: Path,
) -> None:
    loaded = torch.load(output_path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict):
        raise TypeError(f"Converted checkpoint is {type(loaded)!r}, expected a state dict")

    expected_keys = list(expected.keys())
    actual_keys = list(loaded.keys())
    if expected_keys != actual_keys:
        raise ValueError(
            f"State dict keys differ: expected {len(expected_keys)} keys, got {len(actual_keys)}"
        )

    for key in expected_keys:
        expected_tensor = expected[key]
        actual_tensor = loaded[key]
        if not isinstance(actual_tensor, torch.Tensor):
            raise TypeError(f"Converted value for {key!r} is not a tensor")
        if expected_tensor.shape != actual_tensor.shape or expected_tensor.dtype != actual_tensor.dtype:
            raise ValueError(
                f"Mismatch for {key!r}: expected {tuple(expected_tensor.shape)}/{expected_tensor.dtype}, "
                f"got {tuple(actual_tensor.shape)}/{actual_tensor.dtype}"
            )
        if not torch.equal(expected_tensor, actual_tensor):
            raise ValueError(f"Tensor data differs for {key!r}")


def output_path_for(source: Path) -> Path:
    return source.with_name(source.stem + NEW_SUFFIX)


def convert_checkpoint(source: Path, *, force: bool, verify: bool) -> tuple[str, int, int]:
    if source.name.endswith(NEW_SUFFIX):
        return "skip-new-format", 0, 0
    if not is_torchscript_archive(source):
        return "skip-not-torchscript", 0, 0

    destination = output_path_for(source)
    if destination == source:
        raise ValueError(f"Refusing to overwrite source checkpoint: {source}")
    if destination.exists() and not force:
        return "skip-exists", 0, destination.stat().st_size

    module = load_legacy_torchscript(source)
    state_dict = extract_state_dict(module)
    save_state_dict_atomic(state_dict, destination)

    if verify:
        verify_converted(state_dict, destination)

    return "converted", len(state_dict), destination.stat().st_size


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "roots",
        nargs="*",
        type=Path,
        help="Directory or checkpoint file paths to scan (default: kZero/data/loop)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing new-format checkpoint files (never the legacy .pt sources)",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip loading and comparing each converted checkpoint",
    )
    args = parser.parse_args(argv)

    roots = args.roots
    if not roots:
        default_root = Path(__file__).resolve().parents[2] / "data" / "loop"
        roots = [default_root]

    candidates = find_legacy_checkpoints(roots)
    if not candidates:
        print("No .pt checkpoint files found.")
        return 0

    print(f"Scanning {len(candidates)} checkpoint file(s):")
    failures = 0
    converted = 0
    skipped = 0

    for source in candidates:
        source_stat = source.stat()
        try:
            status, key_count, output_size = convert_checkpoint(
                source,
                force=args.force,
                verify=not args.no_verify,
            )
        except Exception as error:
            failures += 1
            print(f"FAILED   {source}: {type(error).__name__}: {error}")
            continue

        if status == "converted":
            converted += 1
            destination = output_path_for(source)
            print(
                f"CONVERTED {source} -> {destination} "
                f"({key_count} tensors, {output_size} bytes)"
            )
            # Make sure reading the source never altered it.
            after_stat = source.stat()
            if (
                after_stat.st_size != source_stat.st_size
                or after_stat.st_mtime_ns != source_stat.st_mtime_ns
                or not stat.S_ISREG(after_stat.st_mode)
            ):
                failures += 1
                print(f"FAILED   {source}: source file metadata changed during conversion")
        else:
            skipped += 1
            print(f"SKIPPED  {source}: {status}")

    print(f"Done: {converted} converted, {skipped} skipped, {failures} failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
