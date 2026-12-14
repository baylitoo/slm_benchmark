#!/usr/bin/env python3
"""Seal and verify an offline install bundle. Stdlib-only.

A bundle directory holds:

    manifest.json          every payload file with its sha256 and size
    images/*.tar           `docker save` archives, one per image
    images/images.tsv      ref <TAB> image id <TAB> archive path
    models/*               model weights
    models.manifest.json   models to register (see models.manifest.schema.json)
    repo/                  compose files, .env examples, configs, infra, deploy

    verify_bundle.py stage-models MANIFEST BUNDLE_DIR
                                          copy each model's `source` into the
                                          bundle, write models.manifest.json
    verify_bundle.py seal BUNDLE_DIR      hash the payload, write manifest.json
    verify_bundle.py verify BUNDLE_DIR    exit 1 on any missing, extra,
                                          resized or corrupted file
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from typing import Any

SCHEMA_VERSION = 1
MANIFEST = "manifest.json"
MODELS_MANIFEST = "models.manifest.json"
IMAGES_INDEX = "images/images.tsv"
PAYLOAD_DIRS = ("images", "models", "repo")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_CHUNK = 1024 * 1024


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_relpath(path: str) -> bool:
    """Bundle-relative POSIX path that cannot escape the bundle."""
    if not path or path.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", path):
        return False
    return ".." not in path.replace("\\", "/").split("/")


def payload_files(root: str) -> list[str]:
    found: list[str] = []
    for top in PAYLOAD_DIRS:
        base = os.path.join(root, top)
        for dirpath, _dirs, files in os.walk(base):
            for name in files:
                rel = os.path.relpath(os.path.join(dirpath, name), root)
                found.append(rel.replace(os.sep, "/"))
    if os.path.isfile(os.path.join(root, MODELS_MANIFEST)):
        found.append(MODELS_MANIFEST)
    return sorted(found)


def read_images_index(root: str) -> list[dict[str, str]]:
    path = os.path.join(root, IMAGES_INDEX)
    if not os.path.isfile(path):
        return []
    images = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 3 and parts[0]:
                images.append({"ref": parts[0], "id": parts[1], "file": parts[2]})
    return images


def validate_models_manifest(data: object) -> list[str]:
    """Structural checks mirroring models.manifest.schema.json."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["models manifest must be a JSON object"]
    if data.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION}")
    models = data.get("models")
    if not isinstance(models, list):
        return errors + ["models must be a list"]
    names = set()
    for index, model in enumerate(models):
        where = f"models[{index}]"
        if not isinstance(model, dict):
            errors.append(f"{where} must be an object")
            continue
        for key in ("name", "family", "file"):
            if not isinstance(model.get(key), str) or not model.get(key):
                errors.append(f"{where}.{key} is required")
        name = model.get("name")
        if name in names:
            errors.append(f"{where}.name {name!r} is duplicated")
        names.add(name)
        for key in ("file", "mmproj"):
            value = model.get(key)
            if value is None or (key == "file" and not isinstance(value, str)):
                continue
            if not (isinstance(value, str) and safe_relpath(value) and value.startswith("models/")):
                errors.append(f"{where}.{key} must be a relative path under models/")
        sha = model.get("sha256")
        if sha is not None and not (isinstance(sha, str) and _SHA256.match(sha)):
            errors.append(f"{where}.sha256 must be 64 lowercase hex characters")
        size = model.get("size_bytes")
        if size is not None and not (isinstance(size, int) and size >= 0):
            errors.append(f"{where}.size_bytes must be a non-negative integer")
    return errors


def stage_models(manifest_path: str, root: str) -> int:
    """Copy each model's `source` to its bundle `file`; the copy drops `source`."""
    with open(manifest_path, encoding="utf-8") as handle:
        data = json.load(handle)
    errors = validate_models_manifest(data)
    if errors:
        raise ValueError("; ".join(errors))
    staged = []
    for model in data["models"]:
        for key, source_key in (("file", "source"), ("mmproj", "mmproj_source")):
            if key not in model:
                continue
            source = model.get(source_key)
            target = os.path.join(root, *model[key].split("/"))
            if source:
                if not os.path.isfile(source):
                    raise ValueError("{}: source not found: {}".format(model["name"], source))
                os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.copyfile(source, target)
            elif not os.path.isfile(target):
                raise ValueError(
                    f"{model['name']}: no {source_key} and {model[key]} is not in the bundle"
                )
        staged.append({k: v for k, v in model.items() if k not in ("source", "mmproj_source")})
    with open(os.path.join(root, MODELS_MANIFEST), "w", encoding="utf-8") as handle:
        json.dump({"schema_version": SCHEMA_VERSION, "models": staged}, handle, indent=2)
        handle.write("\n")
    return len(staged)


def seal(root: str) -> dict[str, Any]:
    """Hash the payload, fill sha256/size into the models manifest, write manifest.json."""
    models_path = os.path.join(root, MODELS_MANIFEST)
    if os.path.isfile(models_path):
        with open(models_path, encoding="utf-8") as handle:
            models = json.load(handle)
        errors = validate_models_manifest(models)
        if errors:
            raise ValueError("; ".join(errors))
        for model in models["models"]:
            path = os.path.join(root, model["file"])
            if not os.path.isfile(path):
                raise ValueError("model file missing: {}".format(model["file"]))
            model["sha256"] = sha256_file(path)
            model["size_bytes"] = os.path.getsize(path)
        with open(models_path, "w", encoding="utf-8") as handle:
            json.dump(models, handle, indent=2)
            handle.write("\n")

    files = []
    for rel in payload_files(root):
        path = os.path.join(root, rel)
        files.append(
            {"path": rel, "sha256": sha256_file(path), "size_bytes": os.path.getsize(path)}
        )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "images": read_images_index(root),
        "files": files,
    }
    with open(os.path.join(root, MANIFEST), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    return manifest


def verify(root: str) -> list[str]:
    """Every problem found; an empty list means the bundle is intact."""
    manifest_path = os.path.join(root, MANIFEST)
    if not os.path.isfile(manifest_path):
        return [f"{MANIFEST} not found in {root}"]
    try:
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
    except ValueError as exc:
        return [f"{MANIFEST} is not valid JSON: {exc}"]
    if manifest.get("schema_version") != SCHEMA_VERSION:
        return ["unsupported manifest schema_version {!r}".format(manifest.get("schema_version"))]

    problems: list[str] = []
    listed: dict[str, dict[str, Any]] = {}
    for entry in manifest.get("files", []):
        rel = entry.get("path", "")
        if not safe_relpath(rel):
            problems.append(f"unsafe path in manifest: {rel!r}")
            continue
        listed[rel] = entry

    for rel, entry in sorted(listed.items()):
        path = os.path.join(root, *rel.split("/"))
        if not os.path.isfile(path):
            problems.append(f"missing: {rel}")
            continue
        size = os.path.getsize(path)
        if size != entry.get("size_bytes"):
            problems.append(f"size mismatch: {rel} ({size} != {entry.get('size_bytes')})")
            continue
        if sha256_file(path) != entry.get("sha256"):
            problems.append(f"sha256 mismatch: {rel}")

    for rel in payload_files(root):
        if rel not in listed:
            problems.append(f"not in manifest: {rel}")

    for image in manifest.get("images", []):
        if image.get("file") not in listed:
            problems.append(
                f"image {image.get('ref')}: archive {image.get('file')} not in manifest"
            )

    models_path = os.path.join(root, MODELS_MANIFEST)
    if os.path.isfile(models_path):
        with open(models_path, encoding="utf-8") as handle:
            models = json.load(handle)
        problems.extend(f"models manifest: {e}" for e in validate_models_manifest(models))
        for model in models.get("models", []) if isinstance(models, dict) else []:
            entry = listed.get(model.get("file"))
            if entry is None:
                problems.append(
                    f"model {model.get('name')}: {model.get('file')} not in manifest"
                )
            elif model.get("sha256") and model["sha256"] != entry.get("sha256"):
                problems.append("model {}: sha256 differs from manifest".format(model.get("name")))
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage, seal or verify an offline bundle.")
    parser.add_argument("command", choices=("stage-models", "seal", "verify"))
    parser.add_argument("paths", nargs="+", metavar="PATH")
    args = parser.parse_args(argv)
    expected = 2 if args.command == "stage-models" else 1
    if len(args.paths) != expected:
        parser.error(f"{args.command} takes {expected} path(s)")
    root = os.path.abspath(args.paths[-1])
    if args.command == "stage-models":
        try:
            count = stage_models(args.paths[0], root)
        except ValueError as exc:
            print(f"stage-models: {exc}", file=sys.stderr)
            return 1
        print(f"staged {count} model(s)")
        return 0
    if args.command == "seal":
        try:
            manifest = seal(root)
        except ValueError as exc:
            print(f"seal: {exc}", file=sys.stderr)
            return 1
        print(f"sealed {len(manifest['files'])} files, {len(manifest['images'])} images")
        return 0
    problems = verify(root)
    for problem in problems:
        print(f"FAIL {problem}")
    if problems:
        return 1
    print(f"bundle OK: {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
