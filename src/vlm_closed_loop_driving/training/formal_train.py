#!/usr/bin/env python3
"""Run a locked formal profile through LLaMA-Factory with exact saves."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Mapping, Sequence

try:
    from . import checkpoint_contract
except ImportError:  # pragma: no cover - direct script execution
    import checkpoint_contract  # type: ignore


EVIDENCE_SCHEMA = "b2dvl-b1p-formal-train-checkpoint-evidence-v2"


def _read_profile(path: pathlib.Path) -> dict[str, Any]:
    try:
        import yaml

        value = yaml.safe_load(path.read_text(encoding="ascii"))
    except (ImportError, OSError, UnicodeError, ValueError) as exc:
        raise checkpoint_contract.CheckpointContractError(
            "cannot read formal profile: {}".format(exc)
        ) from exc
    if type(value) is not dict:
        raise checkpoint_contract.CheckpointContractError("formal profile is not a mapping")
    return value


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=pathlib.Path)
    parser.add_argument("--callback-evidence", required=True, type=pathlib.Path)
    return parser.parse_args(argv)


def _build_evidence(
    profile: Mapping[str, Any], callback: Any, output_dir: pathlib.Path
) -> dict[str, Any]:
    callback_evidence = callback.evidence()
    expected_callback = {
        "targets": list(checkpoint_contract.CHECKPOINT_STEPS),
        "requested_steps": list(checkpoint_contract.CHECKPOINT_STEPS),
        "observed_save_steps": list(checkpoint_contract.CHECKPOINT_STEPS),
        "max_steps": checkpoint_contract.MAX_STEPS,
        "save_strategy": "no",
    }
    if callback_evidence != expected_callback:
        raise checkpoint_contract.CheckpointContractError(
            "callback evidence differs from the preregistered contract"
        )
    checkpoints = checkpoint_contract.verify_checkpoint_directories(output_dir)
    checkpoint_assertions = checkpoints.get("assertions")
    if (
        type(checkpoint_assertions) is not dict
        or not checkpoint_assertions
        or any(value is not True for value in checkpoint_assertions.values())
    ):
        raise checkpoint_contract.CheckpointContractError("checkpoint verifier returned a false assertion")
    return {
        "schema": EVIDENCE_SCHEMA,
        "experiment_id": checkpoint_contract.EXP_ID,
        "training_profile": {
            "dataset": profile["dataset"],
            "max_steps": profile["max_steps"],
            "save_strategy": profile["save_strategy"],
            "save_only_model": profile["save_only_model"],
        },
        "callback": callback_evidence,
        "checkpoint_directories": checkpoints,
        "assertions": {
            "callback_observed_exact_preregistered_steps": True,
            "checkpoint_artifacts_verified_after_training": True,
            "checkpoint_artifact_hashes_recorded": True,
        },
    }


def run(profile_path: pathlib.Path, callback_evidence: pathlib.Path) -> None:
    if callback_evidence.exists() or callback_evidence.is_symlink():
        raise checkpoint_contract.CheckpointContractError("callback evidence output already exists")
    profile = _read_profile(profile_path)
    checkpoint_contract.validate_profile(profile)
    callback = checkpoint_contract.ExactCheckpointCallback()
    try:
        from llamafactory.train.tuner import run_exp
    except ImportError as exc:
        raise checkpoint_contract.CheckpointContractError(
            "cannot import isolated LLaMA-Factory trainer: {}".format(exc)
        ) from exc
    run_exp(args=profile, callbacks=[callback])
    output_dir = pathlib.Path(profile["output_dir"])
    evidence = _build_evidence(profile, callback, output_dir)
    try:
        with callback_evidence.open("x", encoding="ascii") as handle:
            handle.write(
                json.dumps(evidence, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n"
            )
    except OSError as exc:
        raise checkpoint_contract.CheckpointContractError(
            "cannot write callback evidence: {}".format(exc)
        ) from exc


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run(args.profile, args.callback_evidence)
    except checkpoint_contract.CheckpointContractError as exc:
        print("formal train contract failed: {}".format(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
