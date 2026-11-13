from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest

from vlm_closed_loop_driving.training import checkpoint_contract
from vlm_closed_loop_driving.training import formal_train


class _Args:
    max_steps = checkpoint_contract.MAX_STEPS
    save_strategy = "no"
    save_only_model = True


class _State:
    def __init__(self, step: int) -> None:
        self.global_step = step


class _Control:
    def __init__(self, should_save: bool = False) -> None:
        self.should_save = should_save


class _CompletedCallback:
    def evidence(self) -> dict[str, object]:
        return {
            "targets": list(checkpoint_contract.CHECKPOINT_STEPS),
            "requested_steps": list(checkpoint_contract.CHECKPOINT_STEPS),
            "observed_save_steps": list(checkpoint_contract.CHECKPOINT_STEPS),
            "max_steps": checkpoint_contract.MAX_STEPS,
            "save_strategy": "no",
        }


def _make_checkpoint_tree(root: Path, overrides: dict[int, int] | None = None) -> None:
    overrides = overrides or {}
    for step in checkpoint_contract.CHECKPOINT_STEPS:
        checkpoint = root / "checkpoint-{}".format(step)
        checkpoint.mkdir()
        (checkpoint / "adapter_config.json").write_text('{"peft_type":"LORA"}', encoding="ascii")
        (checkpoint / "adapter_model.safetensors").write_bytes(b"nonempty-adapter-weights")
        (checkpoint / "trainer_state.json").write_text(
            json.dumps({"global_step": overrides.get(step, step)}), encoding="ascii"
        )


class CheckpointContractTests(unittest.TestCase):
    def test_callback_requests_only_registered_steps(self) -> None:
        callback = checkpoint_contract.ExactCheckpointCallback()
        callback.on_train_begin(_Args(), _State(0), _Control())
        for step in range(1, checkpoint_contract.MAX_STEPS + 1):
            control = callback.on_step_end(_Args(), _State(step), _Control())
            self.assertEqual(control.should_save, step in checkpoint_contract.CHECKPOINT_STEPS)
            if control.should_save:
                callback.on_save(_Args(), _State(step), control)
        callback.on_train_end(_Args(), _State(checkpoint_contract.MAX_STEPS), _Control())
        self.assertEqual(callback.evidence()["observed_save_steps"], list(checkpoint_contract.CHECKPOINT_STEPS))

    def test_callback_rejects_unregistered_save(self) -> None:
        callback = checkpoint_contract.ExactCheckpointCallback()
        with self.assertRaises(checkpoint_contract.CheckpointContractError):
            callback.on_step_end(_Args(), _State(2), _Control(should_save=True))

    def test_profile_rejects_periodic_checkpointing(self) -> None:
        profile = {
            "dataset": checkpoint_contract.TRAIN_DATASET,
            "max_steps": checkpoint_contract.MAX_STEPS,
            "save_strategy": "no",
            "save_only_model": True,
            "do_eval": False,
            "eval_strategy": "no",
            "load_best_model_at_end": False,
        }
        checkpoint_contract.validate_profile(profile)
        profile["save_steps"] = 991
        with self.assertRaises(checkpoint_contract.CheckpointContractError):
            checkpoint_contract.validate_profile(profile)

    def test_checkpoint_verifier_records_exact_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _make_checkpoint_tree(root)
            result = checkpoint_contract.verify_checkpoint_directories(root)
        self.assertEqual(result["checkpoint_steps"], list(checkpoint_contract.CHECKPOINT_STEPS))
        self.assertEqual(result["checkpoint_count"], 4)
        self.assertTrue(all(result["assertions"].values()))

    def test_checkpoint_verifier_rejects_invalid_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _make_checkpoint_tree(root, {991: 992})
            with self.assertRaises(checkpoint_contract.CheckpointContractError):
                checkpoint_contract.verify_checkpoint_directories(root)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks are unavailable on this platform")
    def test_checkpoint_verifier_rejects_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _make_checkpoint_tree(root)
            checkpoint = root / "checkpoint-991"
            target = checkpoint / "adapter-weights-target"
            target.write_bytes(b"nonempty-adapter-weights")
            (checkpoint / "adapter_model.safetensors").unlink()
            os.symlink(target.name, checkpoint / "adapter_model.safetensors")
            with self.assertRaises(checkpoint_contract.CheckpointContractError):
                checkpoint_contract.verify_checkpoint_directories(root)

    def test_training_evidence_records_checkpoint_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _make_checkpoint_tree(root)
            profile = {
                "dataset": checkpoint_contract.TRAIN_DATASET,
                "max_steps": checkpoint_contract.MAX_STEPS,
                "save_strategy": "no",
                "save_only_model": True,
            }
            evidence = formal_train._build_evidence(profile, _CompletedCallback(), root)
        self.assertEqual(evidence["experiment_id"], checkpoint_contract.EXP_ID)
        self.assertTrue(all(evidence["assertions"].values()))
