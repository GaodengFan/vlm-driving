#!/usr/bin/env python3
"""Fail-closed scoring and selection for the formal B1P protocol.

This module deliberately owns the small interchange schemas below so formal
selection cannot silently inherit a parser, class set, or fallback policy from
an exploratory evaluator.

Input index JSON (``b2dvl-p2-b1p-input-index-v2``)::

    {
      "schema": "b2dvl-p2-b1p-input-index-v2",
      "state": "INPUT_INDEX_FROZEN",
      "split": "validation",
      "count": 1,
      "source": {
        "evaluation_release_lock": {"path": "/absolute/release-lock.json", "bytes": 1, "sha256": "<64 lowercase hex>"},
        "evaluation_release_lock_sha256": "<same SHA-256>",
        "evaluation_release_protected_inputs": {"...": "the generation-safe release subset"},
        "evaluation_release_experiment_id": "P2-B1P-EVAL-R0-S1-Q50-20260913-r06"
      },
      "inputs": [
        {"sample_id": "route::00001", "input_sha256": "<64 lowercase hex>"}
      ]
    }

Labels index JSON (``b2dvl-p2-b1p-labels-index-v2``)::

    {
      "schema": "b2dvl-p2-b1p-labels-index-v2",
      "state": "LABELS_INDEX_FROZEN",
      "split": "validation",
      "count": 1,
      "evaluation_release_lock": {"path": "/absolute/release-lock.json", "bytes": 1, "sha256": "<64 lowercase hex>"},
      "evaluation_release_lock_sha256": "<same SHA-256>",
      "evaluation_release_protected_inputs": {"...": "the full scoring release closure"},
      "evaluation_release_experiment_id": "P2-B1P-EVAL-R0-S1-Q50-20260913-r06",
      "direction_labels": ["FOLLOW_LANE", "TURN_LEFT"],
      "direction_labels_sha256": "<canonical JSON-array SHA-256>",
      "speed_labels": ["KEEP", "STOP"],
      "speed_labels_sha256": "<canonical JSON-array SHA-256>",
      "labels": [
        {
          "sample_id": "route::00001",
          "input_sha256": "<same input hash>",
          "direction": "FOLLOW_LANE",
          "speed": "KEEP"
        }
      ]
    }

Prediction JSONL (one JSON object per line,
``b2dvl-p2-b1p-prediction-v2``)::

    {
      "schema": "b2dvl-p2-b1p-prediction-v2",
      "subject": "b1p",
      "checkpoint_step": 991,
      "sample_id": "route::00001",
      "input_sha256": "<same input hash>",
      "evaluation_release_lock_sha256": "<same SHA-256 as input index>",
      "status": "ok",
      "timed_out": false,
      "raw_output": "Direction Key = FOLLOW_LANE, Speed Key = KEEP",
      "serializer_evidence": {
        "prompt_sha256": "<64 lowercase hex>",
        "input_ids_sha256": "<64 lowercase hex>",
        "attention_mask_sha256": "<64 lowercase hex>",
        "image_grid_thw_sha256": "<64 lowercase hex>",
        "pixel_values_sha256": "<64 lowercase hex>"
      }
    }

``raw_output`` may be ``null`` for an inference failure. ``status`` and
``timed_out`` are mandatory execution evidence. It is a post-hoc elapsed-time
validity flag, not a preemptive inference deadline: a usable system output needs
``status == "ok"``, ``timed_out == false``, and a strict parser success.
Extra diagnostic fields are allowed, but the fields above are mandatory.  The
P2 r03 scorer rejects unbound legacy indexes and predictions before calculating a
metric.
Validation consumes all and only B1P checkpoints 991/1981/2971/3961.  A
paired open-loop test consumes B0 records with ``subject="b0",
checkpoint_step=null`` and B1P records at the checkpoint selected by a
validation score document.

The scorer runs the frozen R0 strict parser itself.  Invalid output therefore
has two deliberately different views:

* ``effective_command`` replaces parser-invalid, execution-error, and timed
  out output with the R0 fallback FOLLOW_LANE/STOP;
* ``strict_parse_only`` assigns no command only for a parser-invalid response.
  It is intentionally a parser diagnostic, separate from usable-system
  validity, and can never gain a true positive through a fallback.

Both views expose every contract class, while macro-F1 averages only the
labels with frozen ground-truth support in the whole evaluated split.  Formal
selection uses the effective-command metric after the strict validity gate.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import pathlib
import re
import sys
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Iterable, Mapping, Sequence


INPUT_INDEX_SCHEMA = "b2dvl-p2-b1p-input-index-v2"
LABELS_INDEX_SCHEMA = "b2dvl-p2-b1p-labels-index-v2"
PREDICTION_SCHEMA = "b2dvl-p2-b1p-prediction-v2"
VALIDATION_SCORE_SCHEMA = "b2dvl-p2-b1p-validation-score-v1"
PAIRED_OPEN_LOOP_SCORE_SCHEMA = "b2dvl-p2-b1p-paired-open-loop-score-v1"
INPUT_INDEX_SCOPE = "canonical P2 B1P input index with integrity omitted"
LABELS_INDEX_SCOPE = "canonical P2 B1P labels index with integrity omitted"
SAMPLE_TIMEOUT_S = 30.0
SAMPLE_TIMEOUT_SEMANTICS = "post_hoc_elapsed_validity_limit_not_preemptive_deadline"

CHECKPOINT_STEPS = (991, 1981, 2971, 3961)
DIRECTION_LABELS = (
    "FOLLOW_LANE",
    "CHANGE_LANE_LEFT",
    "CHANGE_LANE_RIGHT",
    "GO_STRAIGHT",
    "TURN_LEFT",
    "TURN_RIGHT",
    "DEVIATE_LEFT",
    "DEVIATE_RIGHT",
)
SPEED_LABELS = ("KEEP", "ACCELERATE", "DECELERATE", "STOP")
FALLBACK_COMMAND = {"direction": "FOLLOW_LANE", "speed": "STOP"}
VALIDITY_PERCENT = 99
SERIALIZER_EVIDENCE_FIELDS = (
    "prompt_sha256",
    "input_ids_sha256",
    "attention_mask_sha256",
    "image_grid_thw_sha256",
    "pixel_values_sha256",
)
P2_B1P_EVALUATION_EXP_ID = "P2-B1P-EVAL-R0-S1-Q50-20260913-r06"
P2_B1P_RELEASE_PROTECTED_INPUT_NAMES = (
    "formal_cpu_preflight",
    "formal_cpu_preflight_sidecar",
    "formal_training_release_lock",
    "formal_training_release_lock_sidecar",
    "r0_contract",
    "validation_dataset",
    "validation_dataset_sidecar",
)
P2_B1P_GENERATION_SAFE_PROTECTED_INPUT_NAMES = (
    "formal_cpu_preflight",
    "formal_cpu_preflight_sidecar",
    "formal_training_release_lock",
    "formal_training_release_lock_sidecar",
    "r0_contract",
)
P2_B1P_RELEASE_PROTECTED_SIDECAR_PAIRS = (
    ("formal_cpu_preflight", "formal_cpu_preflight_sidecar"),
    ("formal_training_release_lock", "formal_training_release_lock_sidecar"),
    ("validation_dataset", "validation_dataset_sidecar"),
)
INPUT_INDEX_TOP_KEYS = {
    "schema",
    "state",
    "split",
    "count",
    "source",
    "inputs",
    "assertions",
    "integrity",
}
INPUT_INDEX_SOURCE_KEYS = {
    "formal_cpu_preflight",
    "formal_cpu_preflight_payload_sha256",
    "formal_model_tree",
    "formal_runtime_versions",
    "source_dataset_sha256",
    "r0_contract",
    "evaluation_release_lock",
    "evaluation_release_lock_sha256",
    "evaluation_release_protected_inputs",
    "evaluation_release_runtime_executables",
    "evaluation_release_formal_stack_evidence",
    "evaluation_release_experiment_id",
    "payload_root",
    "labels_not_embedded",
}
INPUT_INDEX_ROW_KEYS = {
    "sequence_index",
    "sample_id",
    "user_content",
    "image",
    "input_sha256",
}
INPUT_INDEX_ASSERTION_NAMES = {
    "all_expected_rows_present_once",
    "one_current_hashed_image_per_input",
    "all_current_images_rehashed_at_index_time",
    "assistant_labels_not_in_generation_index",
    "input_hashes_are_unique",
    "current_evaluation_release_and_protected_inputs_reverified",
}
LABELS_INDEX_TOP_KEYS = {
    "schema",
    "state",
    "split",
    "count",
    "input_index",
    "evaluation_release_lock",
    "evaluation_release_lock_sha256",
    "evaluation_release_protected_inputs",
    "evaluation_release_runtime_executables",
    "evaluation_release_formal_stack_evidence",
    "evaluation_release_experiment_id",
    "class_set_definition",
    "direction_labels",
    "direction_labels_sha256",
    "speed_labels",
    "speed_labels_sha256",
    "labels",
    "assertions",
    "integrity",
}
LABELS_INDEX_ASSERTION_NAMES = {
    "all_expected_rows_present_once",
    "rows_match_input_index_by_sample_id_and_input_hash",
    "direction_labels_are_gt_supported_contract_keys",
    "speed_labels_are_gt_supported_contract_keys",
    "labels_are_not_for_generation",
    "current_evaluation_release_and_protected_inputs_reverified",
}

_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_DIRECTION_PATTERN = "|".join(sorted(DIRECTION_LABELS, key=lambda item: (-len(item), item)))
_SPEED_PATTERN = "|".join(sorted(SPEED_LABELS, key=lambda item: (-len(item), item)))
_ACTION_TOKEN_RE = re.compile(r"\b(" + _DIRECTION_PATTERN + "|" + _SPEED_PATTERN + r")\b")
_Q50_SUFFIX_RE = re.compile(
    r"(?<![A-Za-z0-9_])Direction Key = (?P<direction>"
    + _DIRECTION_PATTERN
    + r"), Speed Key = (?P<speed>"
    + _SPEED_PATTERN
    + r")\Z"
)


class ScoreError(ValueError):
    """Raised when a formal scoring input violates the frozen protocol."""


@dataclass(frozen=True)
class InputRecord:
    sequence_index: int
    sample_id: str
    input_sha256: str


@dataclass(frozen=True)
class LabelRecord:
    sample_id: str
    input_sha256: str
    direction: str
    speed: str


@dataclass(frozen=True)
class InputIndex:
    path: pathlib.Path
    file_sha256: str
    split: str
    records: tuple[InputRecord, ...]
    by_sample_id: Mapping[str, InputRecord]
    evaluation_release_lock: Mapping[str, Any]
    evaluation_release_lock_sha256: str
    evaluation_release_protected_inputs: Mapping[str, Any]


@dataclass(frozen=True)
class LabelsIndex:
    path: pathlib.Path
    file_sha256: str
    split: str
    records_by_sample_id: Mapping[str, LabelRecord]
    direction_labels: tuple[str, ...]
    speed_labels: tuple[str, ...]
    direction_labels_sha256: str
    speed_labels_sha256: str
    evaluation_release_lock_sha256: str


@dataclass(frozen=True)
class Prediction:
    sequence_index: int
    subject: str
    checkpoint_step: int | None
    sample_id: str
    input_sha256: str
    evaluation_release_lock_sha256: str
    status: str
    timed_out: bool
    raw_output: str | None
    serializer_evidence: Mapping[str, str] | None
    phase_attempt: Mapping[str, Any]
    phase_attempt_id: str
    test_preparation: Mapping[str, Any] | None
    selected_checkpoint_step: int | None
    latency_s: float


@dataclass(frozen=True)
class ScoredCheckpoint:
    step: int | None
    payload: Mapping[str, Any]
    effective_macro_f1: Fraction
    effective_joint_exact: Fraction
    valid_count: int
    total_count: int


def _canonical_json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError) as exc:
        raise ScoreError("cannot canonicalize JSON value: {}".format(exc)) from exc


def canonical_json_sha256(value: Any) -> str:
    """Return the canonical JSON SHA-256 used for frozen label lists."""

    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _verify_integrity(value: Mapping[str, Any], scope: str, label: str) -> None:
    integrity = value.get("integrity")
    if type(integrity) is not dict or set(integrity) != {
        "algorithm",
        "canonical_payload_sha256",
        "scope",
    }:
        raise ScoreError("{} integrity object is malformed".format(label))
    if integrity.get("algorithm") != "sha256" or integrity.get("scope") != scope:
        raise ScoreError("{} integrity algorithm or scope drifted".format(label))
    expected = _sha256(
        integrity.get("canonical_payload_sha256"), label + " canonical payload sha256"
    )
    payload = dict(value)
    payload.pop("integrity")
    if canonical_json_sha256(payload) != expected:
        raise ScoreError("{} canonical payload hash mismatch".format(label))


def _sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ScoreError("cannot hash {}: {}".format(path, exc)) from exc
    return digest.hexdigest()


def _regular_file(path: pathlib.Path, label: str) -> pathlib.Path:
    try:
        if path.is_symlink() or not path.is_file():
            raise ScoreError("{} must be a regular non-symlink file: {}".format(label, path))
        return path.resolve(strict=True)
    except ScoreError:
        raise
    except OSError as exc:
        raise ScoreError("cannot inspect {} {}: {}".format(label, path, exc)) from exc


def _reject_constant(value: str) -> None:
    raise ScoreError("non-standard JSON constant is forbidden: {}".format(value))


def _reject_duplicate_keys(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ScoreError("duplicate JSON key: {!r}".format(key))
        result[key] = value
    return result


def _loads_json_strict(raw: str, label: str) -> Any:
    try:
        return json.loads(
            raw,
            parse_constant=_reject_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except ScoreError:
        raise
    except (TypeError, json.JSONDecodeError) as exc:
        raise ScoreError("invalid JSON in {}: {}".format(label, exc)) from exc


def _read_json(path: pathlib.Path, label: str) -> tuple[pathlib.Path, Any]:
    resolved = _regular_file(path, label)
    try:
        raw = resolved.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ScoreError("cannot read {} {}: {}".format(label, resolved, exc)) from exc
    return resolved, _loads_json_strict(raw, str(resolved))


def _read_jsonl(path: pathlib.Path, label: str) -> tuple[pathlib.Path, list[Any]]:
    resolved = _regular_file(path, label)
    values: list[Any] = []
    try:
        with resolved.open("r", encoding="utf-8") as handle:
            for line_number, raw in enumerate(handle, 1):
                if raw.strip():
                    values.append(_loads_json_strict(raw, "{} line {}".format(resolved, line_number)))
    except ScoreError:
        raise
    except (OSError, UnicodeError) as exc:
        raise ScoreError("cannot read {} {}: {}".format(label, resolved, exc)) from exc
    if not values:
        raise ScoreError("{} contains no JSONL records".format(label))
    return resolved, values


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if type(value) is not dict:
        raise ScoreError("{} must be a JSON object".format(label))
    return value


def _required(mapping: Mapping[str, Any], field: str, label: str) -> Any:
    if field not in mapping:
        raise ScoreError("{} lacks required field {!r}".format(label, field))
    return mapping[field]


def _nonempty_string(value: Any, label: str) -> str:
    if type(value) is not str or not value:
        raise ScoreError("{} must be a non-empty string".format(label))
    return value


def _sha256(value: Any, label: str) -> str:
    value = _nonempty_string(value, label)
    if _SHA256_RE.fullmatch(value) is None:
        raise ScoreError("{} must be a 64-character lowercase SHA-256".format(label))
    return value


def _artifact_evidence(value: Any, label: str) -> Mapping[str, Any]:
    record = _require_mapping(value, label)
    if set(record) != {"path", "bytes", "sha256"}:
        raise ScoreError("{} must contain exactly path, bytes, and sha256".format(label))
    path = _nonempty_string(record["path"], label + " path")
    if not pathlib.Path(path).is_absolute():
        raise ScoreError("{} path must be absolute".format(label))
    size = record["bytes"]
    if type(size) is not int or isinstance(size, bool) or size < 0:
        raise ScoreError("{} bytes must be a non-negative integer".format(label))
    return {"path": path, "bytes": size, "sha256": _sha256(record["sha256"], label + " sha256")}


def _release_binding(
    value: Any,
    label: str,
    *,
    protected_input_names: Sequence[str],
) -> tuple[Mapping[str, Any], str, Mapping[str, Any]]:
    mapping = _require_mapping(value, label)
    lock = _artifact_evidence(
        _required(mapping, "evaluation_release_lock", label), label + " evaluation release lock"
    )
    lock_sha256 = _sha256(
        _required(mapping, "evaluation_release_lock_sha256", label),
        label + " evaluation release lock sha256",
    )
    if lock_sha256 != lock["sha256"]:
        raise ScoreError("{} evaluation release lock SHA-256 differs from its artifact".format(label))
    if (
        _required(mapping, "evaluation_release_experiment_id", label)
        != P2_B1P_EVALUATION_EXP_ID
    ):
        raise ScoreError("{} evaluation release experiment identity drifted".format(label))
    protected_value = _require_mapping(
        _required(mapping, "evaluation_release_protected_inputs", label),
        label + " evaluation release protected inputs",
    )
    if set(protected_value) != set(protected_input_names):
        raise ScoreError("{} evaluation release protected input names drifted".format(label))
    protected = {
        name: _artifact_evidence(
            protected_value[name], label + " protected input " + name
        )
        for name in protected_input_names
    }
    for primary_name, sidecar_name in P2_B1P_RELEASE_PROTECTED_SIDECAR_PAIRS:
        if primary_name not in protected or sidecar_name not in protected:
            continue
        primary = pathlib.Path(protected[primary_name]["path"])
        sidecar = pathlib.Path(protected[sidecar_name]["path"])
        if sidecar != primary.with_suffix(primary.suffix + ".sha256"):
            raise ScoreError(
                "{} evaluation release protected sidecar path drifted: {}".format(
                    label, sidecar_name
                )
            )
    return lock, lock_sha256, protected


def _ordered_supported_labels(
    all_labels: Sequence[str], support: Iterable[str]
) -> tuple[str, ...]:
    present = set(support)
    return tuple(label for label in all_labels if label in present)


def _load_input_index(path: pathlib.Path, required_split: str) -> InputIndex:
    resolved, value = _read_json(path, "input-index")
    top = _require_mapping(value, "input-index")
    if set(top) != INPUT_INDEX_TOP_KEYS or top.get("schema") != INPUT_INDEX_SCHEMA:
        raise ScoreError("unsupported input-index schema")
    _verify_integrity(top, INPUT_INDEX_SCOPE, "input-index")
    split = _nonempty_string(_required(top, "split", "input-index"), "input-index split")
    if split != required_split:
        raise ScoreError("input-index split must be {!r}, got {!r}".format(required_split, split))
    if top.get("state") != "INPUT_INDEX_FROZEN":
        raise ScoreError("input-index is not an immutable frozen input index")
    raw_records = _required(top, "inputs", "input-index")
    if type(raw_records) is not list or not raw_records:
        raise ScoreError("input-index inputs must be a non-empty list")
    if top.get("count") != len(raw_records):
        raise ScoreError("input-index count does not match its records")
    source = _require_mapping(_required(top, "source", "input-index"), "input-index source")
    assertions = _require_mapping(
        _required(top, "assertions", "input-index"), "input-index assertions"
    )
    if (
        set(source) != INPUT_INDEX_SOURCE_KEYS
        or source.get("labels_not_embedded") is not True
        or set(assertions) != INPUT_INDEX_ASSERTION_NAMES
        or any(value is not True for value in assertions.values())
    ):
        raise ScoreError("input-index label-free schema or assertions drifted")
    _sha256(source.get("source_dataset_sha256"), "input-index source dataset sha256")
    _artifact_evidence(source.get("formal_cpu_preflight"), "input-index formal preflight")
    _artifact_evidence(source.get("r0_contract"), "input-index R0 contract")
    release_lock, release_sha256, release_protected = _release_binding(
        source,
        "input-index source",
        protected_input_names=P2_B1P_GENERATION_SAFE_PROTECTED_INPUT_NAMES,
    )
    records: list[InputRecord] = []
    by_sample_id: dict[str, InputRecord] = {}
    by_hash: dict[str, str] = {}
    for index, raw in enumerate(raw_records):
        item = _require_mapping(raw, "input-index inputs[{}]".format(index))
        if set(item) != INPUT_INDEX_ROW_KEYS:
            raise ScoreError("input-index record fields drifted")
        sequence_index = _required(item, "sequence_index", "input-index record")
        if type(sequence_index) is not int or isinstance(sequence_index, bool) or sequence_index != index:
            raise ScoreError("input-index sequence_index drifted")
        user_content = _nonempty_string(
            _required(item, "user_content", "input-index record"),
            "input-index user_content",
        )
        if user_content.count("<image>") != 1:
            raise ScoreError("input-index user_content must contain exactly one image marker")
        image = _require_mapping(
            _required(item, "image", "input-index record"), "input-index image"
        )
        if set(image) != {"path", "bytes", "sha256"}:
            raise ScoreError("input-index image fields drifted")
        image_path = pathlib.PurePosixPath(
            _nonempty_string(image.get("path"), "input-index image path")
        )
        if image_path.is_absolute() or any(part in ("", ".", "..") for part in image_path.parts):
            raise ScoreError("input-index image path is unsafe")
        image_bytes = image.get("bytes")
        if type(image_bytes) is not int or isinstance(image_bytes, bool) or image_bytes < 0:
            raise ScoreError("input-index image bytes are invalid")
        _sha256(image.get("sha256"), "input-index image sha256")
        sample_id = _nonempty_string(
            _required(item, "sample_id", "input-index record"),
            "input-index sample_id",
        )
        input_sha256 = _sha256(
            _required(item, "input_sha256", "input-index record"),
            "input-index input_sha256",
        )
        if sample_id in by_sample_id:
            raise ScoreError("input-index has duplicate sample_id {!r}".format(sample_id))
        if input_sha256 in by_hash:
            raise ScoreError(
                "input-index input_sha256 is not one-to-one: {} belongs to both {!r} and {!r}".format(
                    input_sha256, by_hash[input_sha256], sample_id
                )
            )
        record = InputRecord(
            sequence_index=sequence_index,
            sample_id=sample_id,
            input_sha256=input_sha256,
        )
        records.append(record)
        by_sample_id[sample_id] = record
        by_hash[input_sha256] = sample_id
    return InputIndex(
        path=resolved,
        file_sha256=_sha256_file(resolved),
        split=split,
        records=tuple(records),
        by_sample_id=by_sample_id,
        evaluation_release_lock=release_lock,
        evaluation_release_lock_sha256=release_sha256,
        evaluation_release_protected_inputs=release_protected,
    )


def _validate_frozen_label_list(
    value: Any,
    *,
    expected: Sequence[str],
    supplied_hash: Any,
    label: str,
) -> tuple[tuple[str, ...], str]:
    if type(value) is not list or any(type(item) is not str for item in value):
        raise ScoreError("{} must be a list of strings".format(label))
    labels = tuple(value)
    if len(set(labels)) != len(labels):
        raise ScoreError("{} contains duplicate labels".format(label))
    if labels != tuple(expected):
        raise ScoreError("{} is not the complete frozen ordered GT-supported list".format(label))
    digest = _sha256(supplied_hash, label + "_sha256")
    actual = canonical_json_sha256(list(labels))
    if digest != actual:
        raise ScoreError("{} SHA-256 differs from its canonical ordered list".format(label))
    return labels, digest


def _load_labels_index(path: pathlib.Path, inputs: InputIndex) -> LabelsIndex:
    resolved, value = _read_json(path, "labels-index")
    top = _require_mapping(value, "labels-index")
    if set(top) != LABELS_INDEX_TOP_KEYS or top.get("schema") != LABELS_INDEX_SCHEMA:
        raise ScoreError("unsupported labels-index schema")
    _verify_integrity(top, LABELS_INDEX_SCOPE, "labels-index")
    split = _nonempty_string(_required(top, "split", "labels-index"), "labels-index split")
    if split != inputs.split:
        raise ScoreError("labels-index split differs from input-index split")
    if top.get("state") != "LABELS_INDEX_FROZEN":
        raise ScoreError("labels-index is not an immutable frozen labels index")
    raw_records = _required(top, "labels", "labels-index")
    if type(raw_records) is not list or len(raw_records) != len(inputs.records):
        raise ScoreError("labels-index labels count must equal input-index count")
    if top.get("count") != len(raw_records):
        raise ScoreError("labels-index count does not match its records")
    if top.get("input_index") != {
        "path": str(inputs.path),
        "bytes": inputs.path.stat().st_size,
        "sha256": inputs.file_sha256,
    }:
        raise ScoreError("labels-index input-index artifact binding drifted")
    assertions = _require_mapping(
        _required(top, "assertions", "labels-index"), "labels-index assertions"
    )
    if (
        set(assertions) != LABELS_INDEX_ASSERTION_NAMES
        or any(value is not True for value in assertions.values())
    ):
        raise ScoreError("labels-index assertions drifted")
    release_lock, release_sha256, release_protected = _release_binding(
        top,
        "labels-index",
        protected_input_names=P2_B1P_RELEASE_PROTECTED_INPUT_NAMES,
    )
    if (
        release_lock != inputs.evaluation_release_lock
        or release_sha256 != inputs.evaluation_release_lock_sha256
        or {
            name: release_protected[name]
            for name in P2_B1P_GENERATION_SAFE_PROTECTED_INPUT_NAMES
        }
        != inputs.evaluation_release_protected_inputs
    ):
        raise ScoreError("labels-index evaluation release binding differs from input-index")
    records_by_sample_id: dict[str, LabelRecord] = {}
    hashes: dict[str, str] = {}
    for index, raw in enumerate(raw_records):
        item = _require_mapping(raw, "labels-index labels[{}]".format(index))
        if set(item) != {"sample_id", "input_sha256", "direction", "speed"}:
            raise ScoreError("labels-index record fields drifted")
        sample_id = _nonempty_string(
            _required(item, "sample_id", "labels-index record"),
            "labels-index sample_id",
        )
        input_sha256 = _sha256(
            _required(item, "input_sha256", "labels-index record"),
            "labels-index input_sha256",
        )
        direction = _nonempty_string(
            _required(item, "direction", "labels-index record"),
            "labels-index direction",
        )
        speed = _nonempty_string(
            _required(item, "speed", "labels-index record"),
            "labels-index speed",
        )
        if direction not in DIRECTION_LABELS or speed not in SPEED_LABELS:
            raise ScoreError("labels-index record has an out-of-contract command")
        expected_input = inputs.by_sample_id.get(sample_id)
        if expected_input is None:
            raise ScoreError("labels-index contains unknown sample_id {!r}".format(sample_id))
        if expected_input.input_sha256 != input_sha256:
            raise ScoreError("labels-index input_sha256 mismatch for {!r}".format(sample_id))
        if sample_id in records_by_sample_id:
            raise ScoreError("labels-index has duplicate sample_id {!r}".format(sample_id))
        if input_sha256 in hashes:
            raise ScoreError(
                "labels-index input_sha256 is not one-to-one: {} belongs to both {!r} and {!r}".format(
                    input_sha256, hashes[input_sha256], sample_id
                )
            )
        records_by_sample_id[sample_id] = LabelRecord(
            sample_id=sample_id,
            input_sha256=input_sha256,
            direction=direction,
            speed=speed,
        )
        hashes[input_sha256] = sample_id
    if set(records_by_sample_id) != set(inputs.by_sample_id):
        raise ScoreError("labels-index sample IDs are not identical to input-index sample IDs")
    expected_direction = _ordered_supported_labels(
        DIRECTION_LABELS, (record.direction for record in records_by_sample_id.values())
    )
    expected_speed = _ordered_supported_labels(
        SPEED_LABELS, (record.speed for record in records_by_sample_id.values())
    )
    direction_labels, direction_sha = _validate_frozen_label_list(
        _required(top, "direction_labels", "labels-index"),
        expected=expected_direction,
        supplied_hash=_required(top, "direction_labels_sha256", "labels-index"),
        label="direction_labels",
    )
    speed_labels, speed_sha = _validate_frozen_label_list(
        _required(top, "speed_labels", "labels-index"),
        expected=expected_speed,
        supplied_hash=_required(top, "speed_labels_sha256", "labels-index"),
        label="speed_labels",
    )
    return LabelsIndex(
        path=resolved,
        file_sha256=_sha256_file(resolved),
        split=split,
        records_by_sample_id=records_by_sample_id,
        direction_labels=direction_labels,
        speed_labels=speed_labels,
        direction_labels_sha256=direction_sha,
        speed_labels_sha256=speed_sha,
        evaluation_release_lock_sha256=release_sha256,
    )


def _serializer_evidence(value: Any, label: str) -> Mapping[str, str] | None:
    if value is None:
        return None
    mapping = _require_mapping(value, label)
    if set(mapping) != set(SERIALIZER_EVIDENCE_FIELDS):
        raise ScoreError(
            "{} must contain exactly {}".format(label, list(SERIALIZER_EVIDENCE_FIELDS))
        )
    return {
        field: _sha256(mapping[field], "{} {}".format(label, field))
        for field in SERIALIZER_EVIDENCE_FIELDS
    }


def _prediction(value: Any, label: str) -> Prediction:
    item = _require_mapping(value, label)
    common_keys = {
        "schema",
        "subject",
        "checkpoint_step",
        "sequence_index",
        "sample_id",
        "input_sha256",
        "evaluation_release_lock_sha256",
        "phase_attempt",
        "phase_attempt_id",
        "test_preparation",
        "selected_checkpoint_step",
        "sample_timeout_s",
        "sample_timeout_semantics",
        "status",
        "timed_out",
        "latency_s",
        "serializer_evidence",
        "raw_output",
        "raw_output_sha256",
    }
    ok_keys = common_keys | {"serializer_detail"}
    error_keys = common_keys | {"error_type", "error", "traceback"}
    if item.get("schema") != PREDICTION_SCHEMA:
        raise ScoreError("{} has unsupported prediction schema".format(label))
    subject = _nonempty_string(_required(item, "subject", label), label + " subject")
    if subject not in ("b0", "b1p"):
        raise ScoreError("{} subject must be 'b0' or 'b1p'".format(label))
    checkpoint_step = _required(item, "checkpoint_step", label)
    if subject == "b0":
        if checkpoint_step is not None:
            raise ScoreError("{} B0 checkpoint_step must be null".format(label))
    else:
        if type(checkpoint_step) is not int or isinstance(checkpoint_step, bool):
            raise ScoreError("{} B1P checkpoint_step must be an integer".format(label))
        if checkpoint_step not in CHECKPOINT_STEPS:
            raise ScoreError("{} has an unregistered B1P checkpoint".format(label))
    sequence_index = _required(item, "sequence_index", label)
    if type(sequence_index) is not int or isinstance(sequence_index, bool) or sequence_index < 0:
        raise ScoreError("{} sequence_index must be a non-negative integer".format(label))
    phase_attempt = _artifact_evidence(
        _required(item, "phase_attempt", label), label + " phase_attempt"
    )
    phase_attempt_id = _nonempty_string(
        _required(item, "phase_attempt_id", label), label + " phase_attempt_id"
    )
    if _SHA256_RE.fullmatch(phase_attempt_id) is None:
        raise ScoreError("{} phase_attempt_id must be 64 lowercase hexadecimal characters".format(label))
    test_preparation_value = _required(item, "test_preparation", label)
    test_preparation = (
        None
        if test_preparation_value is None
        else _artifact_evidence(test_preparation_value, label + " test_preparation")
    )
    selected = _required(item, "selected_checkpoint_step", label)
    if selected is not None and (
        type(selected) is not int
        or isinstance(selected, bool)
        or selected not in CHECKPOINT_STEPS
    ):
        raise ScoreError("{} selected_checkpoint_step is invalid".format(label))
    if (test_preparation is None) is not (selected is None):
        raise ScoreError("{} test preparation and selected checkpoint must be present together".format(label))
    if subject == "b0" and test_preparation is None:
        raise ScoreError("{} B0 prediction requires paired test authorization".format(label))
    if subject == "b1p" and selected is not None and checkpoint_step != selected:
        raise ScoreError("{} paired B1P checkpoint differs from selected checkpoint".format(label))
    timeout_s = _required(item, "sample_timeout_s", label)
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or float(timeout_s) != SAMPLE_TIMEOUT_S:
        raise ScoreError("{} sample timeout must equal the frozen 30.0 seconds".format(label))
    if _required(item, "sample_timeout_semantics", label) != SAMPLE_TIMEOUT_SEMANTICS:
        raise ScoreError("{} sample timeout semantics drifted".format(label))
    latency = _required(item, "latency_s", label)
    if (
        isinstance(latency, bool)
        or not isinstance(latency, (int, float))
        or not math.isfinite(float(latency))
        or float(latency) < 0.0
    ):
        raise ScoreError("{} latency_s must be finite and non-negative".format(label))
    latency_s = float(latency)
    raw_output = _required(item, "raw_output", label)
    if raw_output is not None and type(raw_output) is not str:
        raise ScoreError("{} raw_output must be a string or null".format(label))
    timed_out = _required(item, "timed_out", label)
    if type(timed_out) is not bool:
        raise ScoreError("{} timed_out must be a boolean".format(label))
    if timed_out is not (latency_s > SAMPLE_TIMEOUT_S):
        raise ScoreError("{} timed_out must equal latency_s > 30.0".format(label))
    status = _nonempty_string(_required(item, "status", label), label + " status")
    serializer_value = item.get("serializer_evidence")
    raw_output_sha256 = _required(item, "raw_output_sha256", label)
    if status == "error":
        if set(item) != error_keys:
            raise ScoreError("{} error row fields differ from prediction-v2 schema".format(label))
        if raw_output is not None or raw_output_sha256 is not None or serializer_value is not None:
            raise ScoreError("{} error row must not contain generated output evidence".format(label))
        for field in ("error_type", "error", "traceback"):
            _nonempty_string(_required(item, field, label), label + " " + field)
    else:
        if set(item) != ok_keys:
            raise ScoreError("{} success row fields differ from prediction-v2 schema".format(label))
        expected_status = "timeout" if timed_out else "ok"
        if status != expected_status:
            raise ScoreError("{} status is inconsistent with post-hoc elapsed validity".format(label))
        if raw_output is None:
            raise ScoreError("{} success row raw_output must be a string".format(label))
        if raw_output_sha256 != hashlib.sha256(raw_output.encode("utf-8")).hexdigest():
            raise ScoreError("{} raw_output_sha256 differs from raw_output".format(label))
        if serializer_value is None or type(item.get("serializer_detail")) is not dict:
            raise ScoreError("{} success row lacks serializer evidence".format(label))
    return Prediction(
        sequence_index=sequence_index,
        subject=subject,
        checkpoint_step=checkpoint_step,
        sample_id=_nonempty_string(_required(item, "sample_id", label), label + " sample_id"),
        input_sha256=_sha256(_required(item, "input_sha256", label), label + " input_sha256"),
        evaluation_release_lock_sha256=_sha256(
            _required(item, "evaluation_release_lock_sha256", label),
            label + " evaluation release lock sha256",
        ),
        status=status,
        timed_out=timed_out,
        raw_output=raw_output,
        serializer_evidence=_serializer_evidence(serializer_value, label + " serializer_evidence"),
        phase_attempt=phase_attempt,
        phase_attempt_id=phase_attempt_id,
        test_preparation=test_preparation,
        selected_checkpoint_step=selected,
        latency_s=latency_s,
    )


def _load_predictions(
    path: pathlib.Path,
    inputs: InputIndex,
    *,
    expected_subject: str,
    expected_steps: Sequence[int | None],
) -> tuple[pathlib.Path, str, Mapping[tuple[int | None, str], Prediction]]:
    resolved, values = _read_jsonl(path, "prediction JSONL")
    expected_step_set = set(expected_steps)
    if len(expected_step_set) != len(expected_steps):
        raise ScoreError("expected checkpoint steps must be unique")
    records: dict[tuple[int | None, str], Prediction] = {}
    frozen_authority: tuple[Any, ...] | None = None
    for line_number, value in enumerate(values, 1):
        prediction = _prediction(value, "prediction line {}".format(line_number))
        if prediction.subject != expected_subject:
            raise ScoreError(
                "prediction line {} subject {!r} differs from expected {!r}".format(
                    line_number, prediction.subject, expected_subject
                )
            )
        if prediction.checkpoint_step not in expected_step_set:
            raise ScoreError(
                "prediction line {} checkpoint {!r} is outside the frozen expected set".format(
                    line_number, prediction.checkpoint_step
                )
            )
        expected_input = inputs.by_sample_id.get(prediction.sample_id)
        if expected_input is None:
            raise ScoreError("prediction line {} has unknown sample_id".format(line_number))
        if expected_input.input_sha256 != prediction.input_sha256:
            raise ScoreError(
                "prediction input_sha256 mismatch for {!r}".format(prediction.sample_id)
            )
        if prediction.sequence_index != expected_input.sequence_index:
            raise ScoreError(
                "prediction sequence_index mismatch for {!r}".format(prediction.sample_id)
            )
        if inputs.split == "validation":
            if (
                prediction.test_preparation is not None
                or prediction.selected_checkpoint_step is not None
            ):
                raise ScoreError("validation prediction unexpectedly carries test authorization")
        elif (
            prediction.test_preparation is None
            or prediction.selected_checkpoint_step not in CHECKPOINT_STEPS
        ):
            raise ScoreError("open-loop-test prediction lacks test authorization")
        authority = (
            prediction.phase_attempt,
            prediction.phase_attempt_id,
            prediction.test_preparation,
            prediction.selected_checkpoint_step,
        )
        if frozen_authority is None:
            frozen_authority = authority
        elif authority != frozen_authority:
            raise ScoreError("prediction phase or test authorization differs within one artifact")
        if prediction.evaluation_release_lock_sha256 != inputs.evaluation_release_lock_sha256:
            raise ScoreError(
                "prediction evaluation release lock SHA-256 differs from the input-index"
            )
        key = (prediction.checkpoint_step, prediction.sample_id)
        if key in records:
            raise ScoreError("duplicate prediction for checkpoint/sample {!r}".format(key))
        records[key] = prediction
    expected_keys = {
        (step, record.sample_id) for step in expected_steps for record in inputs.records
    }
    if set(records) != expected_keys:
        missing = sorted(expected_keys - set(records), key=lambda item: (str(item[0]), item[1]))
        extra = sorted(set(records) - expected_keys, key=lambda item: (str(item[0]), item[1]))
        raise ScoreError(
            "prediction join is not complete; missing_count={}, extra_count={}, first_missing={!r}, first_extra={!r}".format(
                len(missing), len(extra), missing[:1], extra[:1]
            )
        )
    for step in expected_steps:
        hashes = [records[(step, record.sample_id)].input_sha256 for record in inputs.records]
        if len(set(hashes)) != len(hashes):
            raise ScoreError("prediction input hashes are not one-to-one at checkpoint {!r}".format(step))
    return resolved, _sha256_file(resolved), records


def strict_parse_q50(raw_output: str | None) -> tuple[tuple[str, str] | None, str | None]:
    """Apply the frozen R0 parser without importing a mutable service overlay."""

    if raw_output is None:
        return None, "raw_output_missing"
    normalized = raw_output.strip(" \t\r\n")
    if not normalized:
        return None, "raw_output_empty"
    if len(normalized) > 32768:
        return None, "raw_output_too_long"
    if any(ord(char) < 32 and char not in "\t\r\n" for char in normalized):
        return None, "raw_output_forbidden_control"
    match = _Q50_SUFFIX_RE.search(normalized)
    if match is None:
        return None, "missing_canonical_q50_suffix"
    tokens = _ACTION_TOKEN_RE.findall(normalized)
    expected = [match.group("direction"), match.group("speed")]
    if tokens != expected:
        return None, "ambiguous_action_tokens"
    return (match.group("direction"), match.group("speed")), None


def _fraction_to_float(value: Fraction) -> float:
    return float(value.numerator / value.denominator)


def _field_metrics(
    *,
    ground_truth: Sequence[str],
    predicted: Sequence[str | None],
    all_labels: Sequence[str],
    macro_labels: Sequence[str],
) -> tuple[dict[str, Any], Fraction]:
    if len(ground_truth) != len(predicted):
        raise ScoreError("internal metric vectors have unequal length")
    if not macro_labels:
        raise ScoreError("metric has no ground-truth-supported labels")
    per_label: dict[str, dict[str, Any]] = {}
    f1_values: list[Fraction] = []
    for label in all_labels:
        support = sum(value == label for value in ground_truth)
        predicted_count = sum(value == label for value in predicted)
        true_positive = sum(
            gt == label and pred == label for gt, pred in zip(ground_truth, predicted)
        )
        false_positive = sum(
            gt != label and pred == label for gt, pred in zip(ground_truth, predicted)
        )
        false_negative = support - true_positive
        denominator = 2 * true_positive + false_positive + false_negative
        f1 = Fraction(2 * true_positive, denominator) if denominator else Fraction(0, 1)
        per_label[label] = {
            "support": support,
            "predicted": predicted_count,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "precision": _fraction_to_float(
                Fraction(true_positive, true_positive + false_positive)
                if true_positive + false_positive
                else Fraction(0, 1)
            ),
            "recall": _fraction_to_float(
                Fraction(true_positive, true_positive + false_negative)
                if true_positive + false_negative
                else Fraction(0, 1)
            ),
            "f1": _fraction_to_float(f1),
        }
        if label in macro_labels:
            f1_values.append(f1)
    macro = sum(f1_values, Fraction(0, 1)) / len(f1_values)
    return {
        "all_contract_labels": list(all_labels),
        "macro_ground_truth_supported_labels": list(macro_labels),
        "macro_f1": _fraction_to_float(macro),
        "per_label": per_label,
    }, macro


def _command_metrics(
    labels: Sequence[LabelRecord],
    predictions: Sequence[tuple[str | None, str | None]],
    frozen: LabelsIndex,
    *,
    policy: str,
) -> tuple[dict[str, Any], Fraction, Fraction]:
    ground_direction = [record.direction for record in labels]
    ground_speed = [record.speed for record in labels]
    predicted_direction = [record[0] for record in predictions]
    predicted_speed = [record[1] for record in predictions]
    direction, direction_macro = _field_metrics(
        ground_truth=ground_direction,
        predicted=predicted_direction,
        all_labels=DIRECTION_LABELS,
        macro_labels=frozen.direction_labels,
    )
    speed, speed_macro = _field_metrics(
        ground_truth=ground_speed,
        predicted=predicted_speed,
        all_labels=SPEED_LABELS,
        macro_labels=frozen.speed_labels,
    )
    joint_exact_count = sum(
        label.direction == direction_value and label.speed == speed_value
        for label, (direction_value, speed_value) in zip(labels, predictions)
    )
    total = len(labels)
    joint_exact = Fraction(joint_exact_count, total)
    macro = (direction_macro + speed_macro) / 2
    return {
        "policy": policy,
        "count": total,
        "direction": direction,
        "speed": speed,
        "q50_macro_f1": _fraction_to_float(macro),
        "joint_exact_match_count": joint_exact_count,
        "joint_exact_match_rate": _fraction_to_float(joint_exact),
        "prediction_distribution": {
            "direction": {
                label: sum(value == label for value in predicted_direction)
                for label in DIRECTION_LABELS
            },
            "speed": {
                label: sum(value == label for value in predicted_speed)
                for label in SPEED_LABELS
            },
        },
    }, macro, joint_exact


def _minimum_valid_count(total: int) -> int:
    return (VALIDITY_PERCENT * total + 99) // 100


def _score_checkpoint(
    *,
    step: int | None,
    inputs: InputIndex,
    labels: LabelsIndex,
    predictions: Mapping[tuple[int | None, str], Prediction],
) -> ScoredCheckpoint:
    ordered_labels = [labels.records_by_sample_id[record.sample_id] for record in inputs.records]
    parsed: list[tuple[str, str] | None] = []
    usable: list[bool] = []
    parse_failures: collections.Counter[str] = collections.Counter()
    non_ok_statuses: collections.Counter[str] = collections.Counter()
    timeout_count = 0
    for input_record in inputs.records:
        prediction = predictions[(step, input_record.sample_id)]
        command, failure = strict_parse_q50(prediction.raw_output)
        parsed.append(command)
        if failure is not None:
            parse_failures[failure] += 1
        if prediction.status != "ok":
            non_ok_statuses[prediction.status] += 1
        if prediction.timed_out:
            timeout_count += 1
        usable.append(prediction.status == "ok" and not prediction.timed_out and command is not None)
    total = len(parsed)
    parser_valid_count = sum(command is not None for command in parsed)
    valid_count = sum(usable)
    effective_predictions = [
        command
        if command is not None and usable_flag
        else (FALLBACK_COMMAND["direction"], FALLBACK_COMMAND["speed"])
        for command, usable_flag in zip(parsed, usable)
    ]
    strict_predictions = [
        command if command is not None else (None, None) for command in parsed
    ]
    effective, effective_macro, effective_joint = _command_metrics(
        ordered_labels,
        effective_predictions,
        labels,
        policy="strict valid command; invalid output uses frozen R0 fallback FOLLOW_LANE/STOP",
    )
    strict_only, _, _ = _command_metrics(
        ordered_labels,
        strict_predictions,
        labels,
        policy="only strict valid commands can match; invalid output is an unscored command and remains a ground-truth false negative",
    )
    minimum_valid_count = _minimum_valid_count(total)
    payload = {
        "checkpoint_step": step,
        "coverage": {
            "expected_input_count": total,
            "observed_prediction_count": total,
            "one_to_one_input_hashes": True,
        },
        "structured_output_validity": {
            "strict_valid_count": valid_count,
            "invalid_count": total - valid_count,
            "total_count": total,
            "rate": _fraction_to_float(Fraction(valid_count, total)),
            "minimum_count_for_99_percent": minimum_valid_count,
            "passes_99_percent_gate": valid_count >= minimum_valid_count,
            "strict_parser_valid_count": parser_valid_count,
            "strict_parser_invalid_count": total - parser_valid_count,
            "status_ok_count": total - sum(non_ok_statuses.values()),
            "non_ok_status_counts": dict(sorted(non_ok_statuses.items())),
            "timed_out_count": timeout_count,
            "parse_failure_counts": dict(sorted(parse_failures.items())),
        },
        "effective_command": {
            **effective,
            "fallback_command": dict(FALLBACK_COMMAND),
            "fallback_applied_count": total - valid_count,
        },
        "strict_parse_only": {
            **strict_only,
            "strict_parser_valid_prediction_count": parser_valid_count,
            "no_command_count": total - parser_valid_count,
            "execution_status_and_timeout_not_applied": True,
        },
        "frozen_label_sets": {
            "direction_labels": list(labels.direction_labels),
            "direction_labels_sha256": labels.direction_labels_sha256,
            "speed_labels": list(labels.speed_labels),
            "speed_labels_sha256": labels.speed_labels_sha256,
        },
    }
    return ScoredCheckpoint(
        step=step,
        payload=payload,
        effective_macro_f1=effective_macro,
        effective_joint_exact=effective_joint,
        valid_count=valid_count,
        total_count=total,
    )


def _select_checkpoint(scored: Sequence[ScoredCheckpoint]) -> dict[str, Any]:
    if tuple(item.step for item in scored) != CHECKPOINT_STEPS:
        raise ScoreError("selection must receive exactly the four frozen checkpoints in order")
    eligible = [
        item
        for item in scored
        if item.valid_count >= _minimum_valid_count(item.total_count)
    ]
    ordered = sorted(
        eligible,
        key=lambda item: (-item.effective_macro_f1, -item.effective_joint_exact, item.step),
    )
    ranks = {item.step: index + 1 for index, item in enumerate(ordered)}
    candidates = []
    for item in scored:
        candidates.append(
            {
                "checkpoint_step": item.step,
                "eligible": item.step in ranks,
                "selection_rank": ranks.get(item.step),
                "strict_valid_count": item.valid_count,
                "total_count": item.total_count,
                "effective_q50_macro_f1": item.payload["effective_command"]["q50_macro_f1"],
                "effective_joint_exact_match_rate": item.payload["effective_command"]["joint_exact_match_rate"],
            }
        )
    return {
        "scope": "validation_only",
        "candidate_checkpoint_steps": list(CHECKPOINT_STEPS),
        "eligibility_rule": "strict_valid_count >= ceil(0.99 * validation_count)",
        "primary_metric": "effective_command.q50_macro_f1",
        "tie_breakers": [
            "higher effective_command.joint_exact_match_rate",
            "earlier checkpoint_step",
        ],
        "candidate_ranking": candidates,
        "eligible_checkpoint_steps": [item.step for item in ordered],
        "status": "SELECTED" if ordered else "NO_ELIGIBLE_CHECKPOINT",
        "selected_checkpoint_step": ordered[0].step if ordered else None,
    }


def _index_evidence(inputs: InputIndex, labels: LabelsIndex) -> dict[str, Any]:
    return {
        "input_index": {
            "path": str(inputs.path),
            "sha256": inputs.file_sha256,
            "split": inputs.split,
            "count": len(inputs.records),
            "one_to_one_input_hashes": True,
        },
        "evaluation_release": {
            "lock": dict(inputs.evaluation_release_lock),
            "lock_sha256": inputs.evaluation_release_lock_sha256,
            "protected_inputs": dict(inputs.evaluation_release_protected_inputs),
            "labels_index_lock_sha256": labels.evaluation_release_lock_sha256,
        },
        "labels_index": {
            "path": str(labels.path),
            "sha256": labels.file_sha256,
            "split": labels.split,
            "count": len(labels.records_by_sample_id),
            "one_to_one_input_hashes": True,
            "direction_labels": list(labels.direction_labels),
            "direction_labels_sha256": labels.direction_labels_sha256,
            "speed_labels": list(labels.speed_labels),
            "speed_labels_sha256": labels.speed_labels_sha256,
        },
    }


def score_validation(
    input_index_path: pathlib.Path,
    labels_index_path: pathlib.Path,
    prediction_path: pathlib.Path,
) -> dict[str, Any]:
    """Score the four preregistered B1P validation checkpoints and select one."""

    inputs = _load_input_index(input_index_path, "validation")
    labels = _load_labels_index(labels_index_path, inputs)
    prediction_file, prediction_sha256, predictions = _load_predictions(
        prediction_path,
        inputs,
        expected_subject="b1p",
        expected_steps=CHECKPOINT_STEPS,
    )
    scored = [
        _score_checkpoint(step=step, inputs=inputs, labels=labels, predictions=predictions)
        for step in CHECKPOINT_STEPS
    ]
    return {
        "schema": VALIDATION_SCORE_SCHEMA,
        "split": "validation",
        "protocol": {
            "checkpoint_steps": list(CHECKPOINT_STEPS),
            "validity_gate": "strict_valid_count >= ceil(0.99 * validation_count)",
            "selection_metric": "effective_command.q50_macro_f1",
            "selection_tie_breakers": [
                "effective_command.joint_exact_match_rate",
                "earlier checkpoint_step",
            ],
            "fallback_command": dict(FALLBACK_COMMAND),
        },
        "index_evidence": _index_evidence(inputs, labels),
        "prediction_artifact": {"path": str(prediction_file), "sha256": prediction_sha256},
        "checkpoint_scores": [dict(item.payload) for item in scored],
        "selection": _select_checkpoint(scored),
    }


def _load_validation_outcome(
    path: pathlib.Path, expected_evaluation_release_lock_sha256: str
) -> tuple[pathlib.Path, str, int | None]:
    resolved, value = _read_json(path, "validation selection score")
    top = _require_mapping(value, "validation selection score")
    if top.get("schema") != VALIDATION_SCORE_SCHEMA or top.get("split") != "validation":
        raise ScoreError("selection score is not a formal validation score document")
    index_evidence = _require_mapping(
        _required(top, "index_evidence", "validation selection score"), "selection index evidence"
    )
    release = _require_mapping(
        _required(index_evidence, "evaluation_release", "selection index evidence"),
        "selection evaluation release evidence",
    )
    if _sha256(
        _required(release, "lock_sha256", "selection evaluation release evidence"),
        "selection evaluation release lock sha256",
    ) != expected_evaluation_release_lock_sha256:
        raise ScoreError("validation selection evaluation release differs from test input-index")
    selection = _require_mapping(_required(top, "selection", "validation selection score"), "selection")
    status = selection.get("status")
    if status not in ("SELECTED", "NO_ELIGIBLE_CHECKPOINT"):
        raise ScoreError("validation selection outcome status is invalid")
    selected = selection.get("selected_checkpoint_step")
    if selection.get("candidate_checkpoint_steps") != list(CHECKPOINT_STEPS):
        raise ScoreError("validation selection does not declare the exact frozen checkpoint set")
    ranking = _required(selection, "candidate_ranking", "validation selection")
    if type(ranking) is not list or len(ranking) != len(CHECKPOINT_STEPS):
        raise ScoreError("validation selection has an incomplete candidate ranking")
    if {item.get("checkpoint_step") for item in ranking if type(item) is dict} != set(
        CHECKPOINT_STEPS
    ):
        raise ScoreError("validation selection candidate ranking checkpoint set drifted")
    eligible_steps = selection.get("eligible_checkpoint_steps")
    if type(eligible_steps) is not list:
        raise ScoreError("validation selection eligible checkpoint list is malformed")
    if status == "SELECTED":
        if type(selected) is not int or isinstance(selected, bool) or selected not in CHECKPOINT_STEPS:
            raise ScoreError("validation selection has an invalid selected checkpoint")
        selected_rows = [
            item
            for item in ranking
            if type(item) is dict and item.get("checkpoint_step") == selected
        ]
        if (
            len(selected_rows) != 1
            or selected_rows[0].get("eligible") is not True
            or selected_rows[0].get("selection_rank") != 1
            or not eligible_steps
            or eligible_steps[0] != selected
        ):
            raise ScoreError(
                "validation selection selected checkpoint is not the eligible rank-one candidate"
            )
    else:
        if selected is not None or eligible_steps != [] or any(
            type(item) is not dict
            or item.get("eligible") is not False
            or item.get("selection_rank") is not None
            for item in ranking
        ):
            raise ScoreError("validation no-eligible outcome is internally inconsistent")
    scores = _required(top, "checkpoint_scores", "validation selection score")
    if type(scores) is not list or {item.get("checkpoint_step") for item in scores if type(item) is dict} != set(CHECKPOINT_STEPS):
        raise ScoreError("validation selection score lacks exactly the four checkpoint scores")
    return resolved, _sha256_file(resolved), selected


def _load_selected_checkpoint(
    path: pathlib.Path, expected_evaluation_release_lock_sha256: str
) -> tuple[pathlib.Path, str, int]:
    resolved, digest, selected = _load_validation_outcome(
        path, expected_evaluation_release_lock_sha256
    )
    if selected is None:
        raise ScoreError(
            "validation completed with NO_ELIGIBLE_CHECKPOINT; paired open-loop is scientifically forbidden"
        )
    return resolved, digest, selected


def _verify_paired_serializer_evidence(
    inputs: InputIndex,
    b0_predictions: Mapping[tuple[int | None, str], Prediction],
    b1_predictions: Mapping[tuple[int | None, str], Prediction],
    selected_step: int,
    mode: str,
) -> dict[str, Any]:
    if mode not in ("required", "optional"):
        raise ScoreError("serializer evidence mode must be 'required' or 'optional'")
    absent: list[str] = []
    mismatches: list[dict[str, Any]] = []
    for input_record in inputs.records:
        b0 = b0_predictions[(None, input_record.sample_id)].serializer_evidence
        b1 = b1_predictions[(selected_step, input_record.sample_id)].serializer_evidence
        if b0 is None and b1 is None:
            absent.append(input_record.sample_id)
            continue
        if b0 is None or b1 is None:
            raise ScoreError(
                "serializer evidence is present for only one side of paired sample {!r}".format(
                    input_record.sample_id
                )
            )
        different = [field for field in SERIALIZER_EVIDENCE_FIELDS if b0[field] != b1[field]]
        if different:
            mismatches.append({"sample_id": input_record.sample_id, "fields": different})
    if mismatches:
        raise ScoreError("paired serializer evidence mismatch: {}".format(mismatches[:3]))
    if absent:
        if mode == "required":
            raise ScoreError(
                "paired serializer evidence is required but absent for {} samples".format(len(absent))
            )
        return {
            "mode": mode,
            "status": "OPTIONAL_EVIDENCE_NOT_PROVIDED",
            "verified_exact": False,
            "required_fields": list(SERIALIZER_EVIDENCE_FIELDS),
            "absent_sample_count": len(absent),
            "matched_sample_count": 0,
        }
    return {
        "mode": mode,
        "status": "PAIRED_SERIALIZER_EVIDENCE_EXACT",
        "verified_exact": True,
        "required_fields": list(SERIALIZER_EVIDENCE_FIELDS),
        "absent_sample_count": 0,
        "matched_sample_count": len(inputs.records),
    }


def score_paired_open_loop(
    input_index_path: pathlib.Path,
    labels_index_path: pathlib.Path,
    b0_prediction_path: pathlib.Path,
    b1_prediction_path: pathlib.Path,
    validation_selection_path: pathlib.Path,
    *,
    serializer_evidence_mode: str = "required",
) -> dict[str, Any]:
    """Score one cold B0/B1P open-loop pair after validation-only selection."""

    inputs = _load_input_index(input_index_path, "open_loop_test")
    labels = _load_labels_index(labels_index_path, inputs)
    selection_file, selection_sha256, selected_step = _load_selected_checkpoint(
        validation_selection_path, inputs.evaluation_release_lock_sha256
    )
    b0_file, b0_sha256, b0_predictions = _load_predictions(
        b0_prediction_path,
        inputs,
        expected_subject="b0",
        expected_steps=(None,),
    )
    b1_file, b1_sha256, b1_predictions = _load_predictions(
        b1_prediction_path,
        inputs,
        expected_subject="b1p",
        expected_steps=(selected_step,),
    )
    paired_predictions = tuple(b0_predictions.values()) + tuple(b1_predictions.values())
    first_prediction = paired_predictions[0]
    if any(
        prediction.selected_checkpoint_step != selected_step
        or prediction.phase_attempt != first_prediction.phase_attempt
        or prediction.phase_attempt_id != first_prediction.phase_attempt_id
        or prediction.test_preparation != first_prediction.test_preparation
        for prediction in paired_predictions
    ):
        raise ScoreError(
            "paired predictions differ from validation selection or each other's test authority"
        )
    serializer = _verify_paired_serializer_evidence(
        inputs,
        b0_predictions,
        b1_predictions,
        selected_step,
        serializer_evidence_mode,
    )
    b0 = _score_checkpoint(step=None, inputs=inputs, labels=labels, predictions=b0_predictions)
    b1 = _score_checkpoint(
        step=selected_step, inputs=inputs, labels=labels, predictions=b1_predictions
    )
    if serializer["verified_exact"]:
        delta_macro = b1.effective_macro_f1 - b0.effective_macro_f1
        delta_joint = b1.effective_joint_exact - b0.effective_joint_exact
        delta = {
            "status": "COMPUTED_FROM_SERIALIZER_EXACT_PAIR",
            "primary_metric": "B1P selected effective q50_macro_f1 minus B0 effective q50_macro_f1",
            "effective_q50_macro_f1_delta": _fraction_to_float(delta_macro),
            "effective_joint_exact_match_rate_delta": _fraction_to_float(delta_joint),
            "threshold": 0.03,
            "passes_delta_open_ge_0_03": delta_macro >= Fraction(3, 100),
        }
    else:
        delta = {
            "status": "NOT_COMPUTED_SERIALIZER_EVIDENCE_NOT_EXACT",
            "primary_metric": "B1P selected effective q50_macro_f1 minus B0 effective q50_macro_f1",
            "effective_q50_macro_f1_delta": None,
            "effective_joint_exact_match_rate_delta": None,
            "threshold": 0.03,
            "passes_delta_open_ge_0_03": False,
        }
    return {
        "schema": PAIRED_OPEN_LOOP_SCORE_SCHEMA,
        "split": "open_loop_test",
        "protocol": {
            "selection_source": "formal validation-only selection",
            "selected_b1p_checkpoint_step": selected_step,
            "primary_delta_gate": "B1P selected effective q50_macro_f1 - B0 effective q50_macro_f1 >= 0.03",
            "formal_serializer_evidence_mode": "required",
        },
        "index_evidence": _index_evidence(inputs, labels),
        "validation_selection_artifact": {
            "path": str(selection_file),
            "sha256": selection_sha256,
            "selected_checkpoint_step": selected_step,
        },
        "prediction_artifacts": {
            "b0": {"path": str(b0_file), "sha256": b0_sha256},
            "b1p_selected": {"path": str(b1_file), "sha256": b1_sha256},
        },
        "paired_serializer_evidence": serializer,
        "b0_effective_and_strict_metrics": dict(b0.payload),
        "b1p_selected_effective_and_strict_metrics": dict(b1.payload),
        "delta_open_primary": delta,
    }


def _write_json_exclusive(path: pathlib.Path, value: Mapping[str, Any]) -> pathlib.Path:
    if path.exists() or path.is_symlink():
        raise ScoreError("score output already exists: {}".format(path))
    try:
        with path.open("x", encoding="ascii") as handle:
            handle.write(json.dumps(value, ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False))
            handle.write("\n")
    except (OSError, UnicodeError) as exc:
        raise ScoreError("cannot write score output {}: {}".format(path, exc)) from exc
    return path


def _validation_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("validation", help="score and select four B1P validation checkpoints")
    parser.add_argument("--input-index", required=True, type=pathlib.Path)
    parser.add_argument("--labels-index", required=True, type=pathlib.Path)
    parser.add_argument("--predictions", required=True, type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)


def _paired_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("paired-open-loop", help="score one B0/B1P selected-checkpoint test pair")
    parser.add_argument("--input-index", required=True, type=pathlib.Path)
    parser.add_argument("--labels-index", required=True, type=pathlib.Path)
    parser.add_argument("--b0-predictions", required=True, type=pathlib.Path)
    parser.add_argument("--b1p-predictions", required=True, type=pathlib.Path)
    parser.add_argument("--validation-selection", required=True, type=pathlib.Path)
    parser.add_argument(
        "--serializer-evidence-mode",
        choices=("required", "optional"),
        default="required",
        help="formal runs must use the default 'required' mode",
    )
    parser.add_argument("--output", required=True, type=pathlib.Path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    _validation_parser(subparsers)
    _paired_parser(subparsers)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.mode == "validation":
            value = score_validation(args.input_index, args.labels_index, args.predictions)
        else:
            value = score_paired_open_loop(
                args.input_index,
                args.labels_index,
                args.b0_predictions,
                args.b1p_predictions,
                args.validation_selection,
                serializer_evidence_mode=args.serializer_evidence_mode,
            )
        output = _write_json_exclusive(args.output, value)
    except ScoreError as exc:
        print("formal B1P score failed: {}".format(exc), file=sys.stderr)
        return 2
    print("formal_b1p_score={}".format(output))
    print("formal_b1p_score_sha256={}".format(_sha256_file(output)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
