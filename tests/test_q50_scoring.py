#!/usr/bin/env python3
"""Focused unit tests for the standalone formal B1P score protocol."""

from __future__ import annotations

import hashlib
import json
import pathlib
import tempfile
import unittest

from vlm_closed_loop_driving.evaluation import q50_scoring as score


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _write_json(path: pathlib.Path, value: object) -> pathlib.Path:
    path.write_text(json.dumps(value, ensure_ascii=True, sort_keys=True), encoding="ascii")
    return path


def _write_jsonl(path: pathlib.Path, rows: list[dict[str, object]]) -> pathlib.Path:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n" for row in rows),
        encoding="ascii",
    )
    return path


def _release_evidence(*, generation_safe: bool = False) -> dict[str, object]:
    lock_sha256 = _digest("formal-evaluation-release-lock")
    protected = {
        "formal_cpu_preflight": {
            "path": "/formal/preflight.json",
            "bytes": 1,
            "sha256": _digest("formal_cpu_preflight"),
        },
        "formal_cpu_preflight_sidecar": {
            "path": "/formal/preflight.json.sha256",
            "bytes": 1,
            "sha256": _digest("formal_cpu_preflight_sidecar"),
        },
        "formal_training_release_lock": {
            "path": "/formal/training-release-lock.json",
            "bytes": 1,
            "sha256": _digest("formal_training_release_lock"),
        },
        "formal_training_release_lock_sidecar": {
            "path": "/formal/training-release-lock.json.sha256",
            "bytes": 1,
            "sha256": _digest("formal_training_release_lock_sidecar"),
        },
        "r0_contract": {
            "path": "/formal/r0_contract.py",
            "bytes": 1,
            "sha256": _digest("r0_contract"),
        },
        "validation_dataset": {
            "path": "/formal/validation-dataset.json",
            "bytes": 1,
            "sha256": _digest("validation_dataset"),
        },
        "validation_dataset_sidecar": {
            "path": "/formal/validation-dataset.json.sha256",
            "bytes": 1,
            "sha256": _digest("validation_dataset_sidecar"),
        },
    }
    if generation_safe:
        protected = {
            name: protected[name]
            for name in score.P2_B1P_GENERATION_SAFE_PROTECTED_INPUT_NAMES
        }
    return {
        "evaluation_release_lock": {
            "path": "/formal/evaluation-release-lock.json",
            "bytes": 1,
            "sha256": lock_sha256,
        },
        "evaluation_release_lock_sha256": lock_sha256,
        "evaluation_release_protected_inputs": protected,
        "evaluation_release_runtime_executables": {"python": "frozen"},
        "evaluation_release_formal_stack_evidence": {"stack": "frozen"},
        "evaluation_release_experiment_id": score.P2_B1P_EVALUATION_EXP_ID,
    }


def _input_index(samples: list[tuple[str, str]], split: str) -> dict[str, object]:
    release = _release_evidence(generation_safe=True)
    value = {
        "schema": score.INPUT_INDEX_SCHEMA,
        "state": "INPUT_INDEX_FROZEN",
        "split": split,
        "count": len(samples),
        "source": {
            "formal_cpu_preflight": release["evaluation_release_protected_inputs"][
                "formal_cpu_preflight"
            ],
            "formal_cpu_preflight_payload_sha256": _digest("preflight-payload"),
            "formal_model_tree": {"tree": "frozen"},
            "formal_runtime_versions": {"runtime": "frozen"},
            "source_dataset_sha256": _digest(split + "-source-dataset"),
            "r0_contract": release["evaluation_release_protected_inputs"]["r0_contract"],
            **release,
            "payload_root": "/formal/payload",
            "labels_not_embedded": True,
        },
        "inputs": [
            {
                "sequence_index": index,
                "sample_id": sample_id,
                "user_content": "<image>\ninput {}".format(index),
                "image": {
                    "path": "clips/fixture/{:05d}.jpg".format(index),
                    "bytes": 1,
                    "sha256": _digest("image-{}".format(index)),
                },
                "input_sha256": input_hash,
            }
            for index, (sample_id, input_hash) in enumerate(samples)
        ],
        "assertions": {name: True for name in score.INPUT_INDEX_ASSERTION_NAMES},
    }
    value["integrity"] = {
        "algorithm": "sha256",
        "canonical_payload_sha256": score.canonical_json_sha256(value),
        "scope": score.INPUT_INDEX_SCOPE,
    }
    return value


def _labels_index(
    samples: list[tuple[str, str]],
    labels: dict[str, tuple[str, str]],
    split: str,
    input_path: pathlib.Path,
) -> dict[str, object]:
    directions = [
        label for label in score.DIRECTION_LABELS if label in {value[0] for value in labels.values()}
    ]
    speeds = [label for label in score.SPEED_LABELS if label in {value[1] for value in labels.values()}]
    value = {
        "schema": score.LABELS_INDEX_SCHEMA,
        "state": "LABELS_INDEX_FROZEN",
        "split": split,
        "count": len(samples),
        **_release_evidence(),
        "input_index": {
            "path": str(input_path.resolve()),
            "bytes": input_path.stat().st_size,
            "sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        },
        "class_set_definition": "contract keys with ground-truth support in the complete frozen split before evaluating any candidate",
        "direction_labels": directions,
        "direction_labels_sha256": score.canonical_json_sha256(directions),
        "speed_labels": speeds,
        "speed_labels_sha256": score.canonical_json_sha256(speeds),
        "labels": [
            {
                "sample_id": sample_id,
                "input_sha256": input_hash,
                "direction": labels[sample_id][0],
                "speed": labels[sample_id][1],
            }
            for sample_id, input_hash in samples
        ],
        "assertions": {name: True for name in score.LABELS_INDEX_ASSERTION_NAMES},
    }
    value["integrity"] = {
        "algorithm": "sha256",
        "canonical_payload_sha256": score.canonical_json_sha256(value),
        "scope": score.LABELS_INDEX_SCOPE,
    }
    return value


def _prediction(
    *,
    subject: str,
    step: int | None,
    sample_id: str,
    input_hash: str,
    raw_output: str | None,
    status: str = "ok",
    timed_out: bool = False,
    serializer_evidence: dict[str, str] | None = None,
    paired: bool = False,
    sequence_index: int | None = None,
    latency_s: float | None = None,
) -> dict[str, object]:
    if sequence_index is None:
        if sample_id.startswith("sample-") and sample_id[7:].isdigit():
            sequence_index = int(sample_id[7:])
        elif sample_id == "two":
            sequence_index = 1
        else:
            sequence_index = 0
    if raw_output is None:
        status = "error"
    elif timed_out:
        status = "timeout"
    if latency_s is None:
        latency_s = 31.0 if timed_out else 1.0
    if serializer_evidence is None and status != "error":
        serializer_evidence = _evidence(sample_id)
    paired = paired or subject == "b0"
    value: dict[str, object] = {
        "schema": score.PREDICTION_SCHEMA,
        "subject": subject,
        "checkpoint_step": step,
        "sequence_index": sequence_index,
        "sample_id": sample_id,
        "input_sha256": input_hash,
        "evaluation_release_lock_sha256": _release_evidence()[
            "evaluation_release_lock_sha256"
        ],
        "phase_attempt": {
            "path": "/formal/phase-attempt.json",
            "bytes": 1,
            "sha256": _digest("phase-attempt"),
        },
        "phase_attempt_id": "a" * 64,
        "test_preparation": (
            {
                "path": "/formal/test-preparation-receipt.json",
                "bytes": 1,
                "sha256": _digest("test-preparation"),
            }
            if paired
            else None
        ),
        "selected_checkpoint_step": (991 if paired else None),
        "sample_timeout_s": score.SAMPLE_TIMEOUT_S,
        "sample_timeout_semantics": score.SAMPLE_TIMEOUT_SEMANTICS,
        "status": status,
        "timed_out": timed_out,
        "latency_s": latency_s,
        "raw_output": raw_output,
        "raw_output_sha256": (
            hashlib.sha256(raw_output.encode("utf-8")).hexdigest()
            if raw_output is not None
            else None
        ),
        "serializer_evidence": serializer_evidence,
    }
    if status == "error":
        value.update(
            {
                "error_type": "RuntimeError",
                "error": "fixture inference failure",
                "traceback": "fixture traceback",
            }
        )
    else:
        value["serializer_detail"] = {}
    return value


def _command(direction: str, speed: str) -> str:
    return "Direction Key = {}, Speed Key = {}".format(direction, speed)


def _evidence(sample_id: str) -> dict[str, str]:
    return {field: _digest(sample_id + "|" + field) for field in score.SERIALIZER_EVIDENCE_FIELDS}


class FormalScoreTests(unittest.TestCase):
    def test_rejects_unbound_legacy_input_index(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = pathlib.Path(raw_tmp)
            legacy = _input_index([("one", _digest("one"))], "validation")
            legacy.pop("source")
            with self.assertRaisesRegex(score.ScoreError, "unsupported input-index schema"):
                score._load_input_index(_write_json(tmp / "legacy-inputs.json", legacy), "validation")

    def test_reports_all_contract_labels_and_both_invalid_output_policies(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = pathlib.Path(raw_tmp)
            samples = [("one", _digest("one")), ("two", _digest("two"))]
            labels = {"one": ("FOLLOW_LANE", "KEEP"), "two": ("TURN_LEFT", "STOP")}
            input_path = _write_json(tmp / "inputs.json", _input_index(samples, "validation"))
            labels_path = _write_json(
                tmp / "labels.json", _labels_index(samples, labels, "validation", input_path)
            )
            rows = []
            for step in score.CHECKPOINT_STEPS:
                rows.extend(
                    [
                        _prediction(
                            subject="b1p",
                            step=step,
                            sample_id="one",
                            input_hash=samples[0][1],
                            raw_output=_command("FOLLOW_LANE", "KEEP"),
                        ),
                        _prediction(
                            subject="b1p",
                            step=step,
                            sample_id="two",
                            input_hash=samples[1][1],
                            raw_output="malformed output",
                        ),
                    ]
                )
            result = score.score_validation(input_path, labels_path, _write_jsonl(tmp / "predictions.jsonl", rows))
            checkpoint = result["checkpoint_scores"][0]
            self.assertEqual(
                checkpoint["effective_command"]["direction"]["all_contract_labels"],
                list(score.DIRECTION_LABELS),
            )
            self.assertEqual(
                checkpoint["effective_command"]["speed"]["all_contract_labels"],
                list(score.SPEED_LABELS),
            )
            self.assertEqual(
                checkpoint["effective_command"]["direction"]["macro_ground_truth_supported_labels"],
                ["FOLLOW_LANE", "TURN_LEFT"],
            )
            self.assertEqual(
                checkpoint["effective_command"]["speed"]["macro_ground_truth_supported_labels"],
                ["KEEP", "STOP"],
            )
            self.assertEqual(checkpoint["structured_output_validity"]["strict_valid_count"], 1)
            self.assertEqual(checkpoint["effective_command"]["fallback_applied_count"], 1)
            self.assertEqual(checkpoint["strict_parse_only"]["no_command_count"], 1)
            self.assertAlmostEqual(checkpoint["effective_command"]["direction"]["macro_f1"], 1.0 / 3.0)
            self.assertAlmostEqual(checkpoint["strict_parse_only"]["direction"]["macro_f1"], 0.5)
            self.assertEqual(
                checkpoint["frozen_label_sets"]["direction_labels_sha256"],
                score.canonical_json_sha256(["FOLLOW_LANE", "TURN_LEFT"]),
            )

    def test_selection_orders_validity_then_macro_then_earlier_step(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = pathlib.Path(raw_tmp)
            samples = [("sample-{:03d}".format(index), _digest("sample-{:03d}".format(index))) for index in range(100)]
            labels = {sample_id: ("FOLLOW_LANE", "KEEP") for sample_id, _ in samples}
            input_path = _write_json(tmp / "inputs.json", _input_index(samples, "validation"))
            labels_path = _write_json(
                tmp / "labels.json", _labels_index(samples, labels, "validation", input_path)
            )
            rows: list[dict[str, object]] = []
            for step in score.CHECKPOINT_STEPS:
                for index, (sample_id, input_hash) in enumerate(samples):
                    if step == 991:
                        raw = _command("FOLLOW_LANE", "KEEP") if index < 90 else _command("TURN_LEFT", "STOP")
                    elif step == 1981:
                        raw = _command("FOLLOW_LANE", "KEEP") if index < 98 else None
                    else:
                        raw = _command("FOLLOW_LANE", "KEEP") if index < 99 else None
                    rows.append(
                        _prediction(
                            subject="b1p",
                            step=step,
                            sample_id=sample_id,
                            input_hash=input_hash,
                            raw_output=raw,
                        )
                    )
            result = score.score_validation(input_path, labels_path, _write_jsonl(tmp / "predictions.jsonl", rows))
            selection = result["selection"]
            self.assertEqual(selection["selected_checkpoint_step"], 2971)
            self.assertEqual(selection["eligible_checkpoint_steps"], [2971, 3961, 991])
            by_step = {item["checkpoint_step"]: item for item in selection["candidate_ranking"]}
            self.assertFalse(by_step[1981]["eligible"])
            self.assertEqual(by_step[2971]["selection_rank"], 1)
            self.assertEqual(by_step[3961]["selection_rank"], 2)

    def test_post_hoc_timeout_is_invalid_for_selection_but_retained_as_parser_diagnostic(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = pathlib.Path(raw_tmp)
            samples = [("one", _digest("one"))]
            labels = {"one": ("FOLLOW_LANE", "KEEP")}
            input_path = _write_json(tmp / "inputs.json", _input_index(samples, "validation"))
            labels_path = _write_json(
                tmp / "labels.json", _labels_index(samples, labels, "validation", input_path)
            )
            rows = [
                _prediction(
                    subject="b1p",
                    step=step,
                    sample_id="one",
                    input_hash=samples[0][1],
                    raw_output=_command("FOLLOW_LANE", "KEEP"),
                    status="timeout",
                    timed_out=True,
                )
                for step in score.CHECKPOINT_STEPS
            ]
            result = score.score_validation(input_path, labels_path, _write_jsonl(tmp / "predictions.jsonl", rows))
            checkpoint = result["checkpoint_scores"][0]
            validity = checkpoint["structured_output_validity"]
            self.assertEqual(validity["strict_parser_valid_count"], 1)
            self.assertEqual(validity["strict_valid_count"], 0)
            self.assertEqual(validity["timed_out_count"], 1)
            self.assertEqual(validity["non_ok_status_counts"], {"timeout": 1})
            self.assertEqual(checkpoint["effective_command"]["fallback_applied_count"], 1)
            self.assertEqual(checkpoint["effective_command"]["speed"]["macro_f1"], 0.0)
            self.assertEqual(checkpoint["strict_parse_only"]["speed"]["macro_f1"], 1.0)
            self.assertEqual(result["selection"]["status"], "NO_ELIGIBLE_CHECKPOINT")
            selection_path = _write_json(tmp / "selection.json", result)
            resolved, _, selected = score._load_validation_outcome(
                selection_path,
                _release_evidence()["evaluation_release_lock_sha256"],
            )
            self.assertEqual(resolved, selection_path.resolve())
            self.assertIsNone(selected)
            with self.assertRaisesRegex(score.ScoreError, "scientifically forbidden"):
                score._load_selected_checkpoint(
                    selection_path,
                    _release_evidence()["evaluation_release_lock_sha256"],
                )

    def test_rejects_prediction_hash_mismatch_and_incomplete_checkpoint_grid(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = pathlib.Path(raw_tmp)
            samples = [("one", _digest("one"))]
            labels = {"one": ("FOLLOW_LANE", "KEEP")}
            input_path = _write_json(tmp / "inputs.json", _input_index(samples, "validation"))
            labels_path = _write_json(
                tmp / "labels.json", _labels_index(samples, labels, "validation", input_path)
            )
            mismatched = [
                _prediction(
                    subject="b1p",
                    step=991,
                    sample_id="one",
                    input_hash=_digest("wrong"),
                    raw_output=_command("FOLLOW_LANE", "KEEP"),
                )
            ]
            with self.assertRaisesRegex(score.ScoreError, "input_sha256 mismatch"):
                score.score_validation(input_path, labels_path, _write_jsonl(tmp / "bad-hash.jsonl", mismatched))
            incomplete = [
                _prediction(
                    subject="b1p",
                    step=991,
                    sample_id="one",
                    input_hash=samples[0][1],
                    raw_output=_command("FOLLOW_LANE", "KEEP"),
                )
            ]
            with self.assertRaisesRegex(score.ScoreError, "prediction join is not complete"):
                score.score_validation(input_path, labels_path, _write_jsonl(tmp / "incomplete.jsonl", incomplete))

    def test_rejects_prediction_from_a_different_release(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = pathlib.Path(raw_tmp)
            samples = [("one", _digest("one"))]
            labels = {"one": ("FOLLOW_LANE", "KEEP")}
            input_path = _write_json(tmp / "inputs.json", _input_index(samples, "validation"))
            labels_path = _write_json(
                tmp / "labels.json", _labels_index(samples, labels, "validation", input_path)
            )
            rows = [
                _prediction(
                    subject="b1p",
                    step=step,
                    sample_id="one",
                    input_hash=samples[0][1],
                    raw_output=_command("FOLLOW_LANE", "KEEP"),
                )
                for step in score.CHECKPOINT_STEPS
            ]
            rows[0]["evaluation_release_lock_sha256"] = _digest("wrong-release")
            with self.assertRaisesRegex(score.ScoreError, "evaluation release lock SHA-256 differs"):
                score.score_validation(input_path, labels_path, _write_jsonl(tmp / "wrong-release.jsonl", rows))

    def test_paired_open_loop_requires_exact_serializer_evidence_before_delta(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = pathlib.Path(raw_tmp)
            validation_samples = [("val", _digest("val"))]
            validation_labels = {"val": ("FOLLOW_LANE", "KEEP")}
            validation_inputs = _write_json(
                tmp / "validation-inputs.json", _input_index(validation_samples, "validation")
            )
            validation_label_path = _write_json(
                tmp / "validation-labels.json",
                _labels_index(
                    validation_samples, validation_labels, "validation", validation_inputs
                ),
            )
            validation_rows = [
                _prediction(
                    subject="b1p",
                    step=step,
                    sample_id="val",
                    input_hash=validation_samples[0][1],
                    raw_output=_command("FOLLOW_LANE", "KEEP"),
                )
                for step in score.CHECKPOINT_STEPS
            ]
            validation_score = score.score_validation(
                validation_inputs,
                validation_label_path,
                _write_jsonl(tmp / "validation-predictions.jsonl", validation_rows),
            )
            selection_path = _write_json(tmp / "validation-score.json", validation_score)

            samples = [("one", _digest("one")), ("two", _digest("two"))]
            labels = {"one": ("FOLLOW_LANE", "KEEP"), "two": ("TURN_LEFT", "STOP")}
            input_path = _write_json(tmp / "test-inputs.json", _input_index(samples, "open_loop_test"))
            labels_path = _write_json(
                tmp / "test-labels.json",
                _labels_index(samples, labels, "open_loop_test", input_path),
            )
            b0_rows = []
            b1_rows = []
            for sample_id, input_hash in samples:
                evidence = _evidence(sample_id)
                b0_rows.append(
                    _prediction(
                        subject="b0",
                        step=None,
                        sample_id=sample_id,
                        input_hash=input_hash,
                        raw_output=_command("FOLLOW_LANE", "KEEP"),
                        serializer_evidence=evidence,
                    )
                )
                b1_rows.append(
                    _prediction(
                        subject="b1p",
                        step=991,
                        sample_id=sample_id,
                        input_hash=input_hash,
                        raw_output=_command(*labels[sample_id]),
                        serializer_evidence=evidence,
                        paired=True,
                    )
                )
            result = score.score_paired_open_loop(
                input_path,
                labels_path,
                _write_jsonl(tmp / "b0.jsonl", b0_rows),
                _write_jsonl(tmp / "b1.jsonl", b1_rows),
                selection_path,
            )
            self.assertTrue(result["paired_serializer_evidence"]["verified_exact"])
            self.assertGreaterEqual(result["delta_open_primary"]["effective_q50_macro_f1_delta"], 0.03)
            self.assertTrue(result["delta_open_primary"]["passes_delta_open_ge_0_03"])

            b0_without_evidence = [
                _prediction(
                    subject="b0",
                    step=None,
                    sample_id=sample_id,
                    input_hash=input_hash,
                    raw_output=_command("FOLLOW_LANE", "KEEP"),
                )
                for sample_id, input_hash in samples
            ]
            b1_without_evidence = [
                _prediction(
                    subject="b1p",
                    step=991,
                    sample_id=sample_id,
                    input_hash=input_hash,
                    raw_output=_command(*labels[sample_id]),
                    paired=True,
                )
                for sample_id, input_hash in samples
            ]
            for row in b0_without_evidence + b1_without_evidence:
                row["serializer_evidence"] = None
            with self.assertRaisesRegex(score.ScoreError, "lacks serializer evidence"):
                score.score_paired_open_loop(
                    input_path,
                    labels_path,
                    _write_jsonl(tmp / "b0-optional.jsonl", b0_without_evidence),
                    _write_jsonl(tmp / "b1-optional.jsonl", b1_without_evidence),
                    selection_path,
                    serializer_evidence_mode="optional",
                )

            b1_rows[1]["serializer_evidence"] = _evidence("mismatch")
            with self.assertRaisesRegex(score.ScoreError, "serializer evidence mismatch"):
                score.score_paired_open_loop(
                    input_path,
                    labels_path,
                    _write_jsonl(tmp / "b0-again.jsonl", b0_rows),
                    _write_jsonl(tmp / "b1-mismatch.jsonl", b1_rows),
                    selection_path,
                )


if __name__ == "__main__":
    unittest.main()
