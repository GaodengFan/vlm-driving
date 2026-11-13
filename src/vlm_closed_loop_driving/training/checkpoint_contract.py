"""Exact formal-B1P checkpoint contract and callback.

The frozen Transformers version only supports one periodic save interval.  The
formal protocol instead needs four absolute optimizer steps, so this callback
is deliberately the sole mechanism that can request a checkpoint save.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import stat
from typing import Any, Mapping, Sequence


EXP_ID = "B1P-FORMAL-R0-S1-Q50-20260908-r04"
MAX_STEPS = 3961
CHECKPOINT_STEPS = (991, 1981, 2971, 3961)
TRAIN_DATASET = "b1_q50_train_s1"
REQUIRED_CHECKPOINT_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "trainer_state.json",
)

try:
    from transformers import TrainerCallback
except ImportError:  # pragma: no cover - exercised by dependency-light unit tests
    class TrainerCallback:  # type: ignore[no-redef]
        pass


class CheckpointContractError(ValueError):
    """Raised when a profile or observed checkpoint violates the protocol."""


def _require_exact_targets(targets: Sequence[int]) -> tuple[int, ...]:
    normalized = tuple(targets)
    if normalized != CHECKPOINT_STEPS:
        raise CheckpointContractError(
            "checkpoint targets must equal {}".format(list(CHECKPOINT_STEPS))
        )
    return normalized


def validate_profile(profile: Mapping[str, Any]) -> None:
    """Reject any profile that could introduce periodic or resume-dependent saves."""

    if type(profile) is not dict:
        raise CheckpointContractError("formal profile must be a mapping")
    required = {
        "dataset": TRAIN_DATASET,
        "max_steps": MAX_STEPS,
        "save_strategy": "no",
        "save_only_model": True,
        "do_eval": False,
        "eval_strategy": "no",
        "load_best_model_at_end": False,
    }
    for key, expected in required.items():
        if profile.get(key) != expected:
            raise CheckpointContractError(
                "formal profile {} must equal {!r}".format(key, expected)
            )
    forbidden = (
        "save_steps",
        "save_total_limit",
        "num_train_epochs",
        "resume_from_checkpoint",
        "eval_steps",
        "metric_for_best_model",
    )
    present = [key for key in forbidden if key in profile]
    if present:
        raise CheckpointContractError(
            "formal profile contains forbidden checkpoint/eval keys: {}".format(present)
        )


class ExactCheckpointCallback(TrainerCallback):
    """Allow a save exactly at the four preregistered global optimizer steps."""

    def __init__(self, targets: Sequence[int] = CHECKPOINT_STEPS) -> None:
        self.targets = _require_exact_targets(targets)
        self._requested: list[int] = []
        self._observed: list[int] = []

    def _validate_args(self, args: Any) -> None:
        if getattr(args, "max_steps", None) != MAX_STEPS:
            raise CheckpointContractError("Trainer max_steps does not equal {}".format(MAX_STEPS))
        strategy = getattr(args, "save_strategy", None)
        normalized = getattr(strategy, "value", strategy)
        if normalized != "no":
            raise CheckpointContractError("Trainer save_strategy must be 'no'")
        if getattr(args, "save_only_model", None) is not True:
            raise CheckpointContractError("Trainer save_only_model must be true")

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        self._validate_args(args)
        if getattr(state, "global_step", None) != 0:
            raise CheckpointContractError("formal training cannot resume from a checkpoint")
        return control

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        self._validate_args(args)
        step = getattr(state, "global_step", None)
        if type(step) is not int or step < 1 or step > MAX_STEPS:
            raise CheckpointContractError("observed invalid formal global_step: {!r}".format(step))
        requested = step in self.targets
        if getattr(control, "should_save", False) and not requested:
            raise CheckpointContractError("another callback requested an unregistered checkpoint")
        control.should_save = requested
        if requested:
            self._requested.append(step)
        return control

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        self._validate_args(args)
        step = getattr(state, "global_step", None)
        if step not in self.targets:
            raise CheckpointContractError("unexpected checkpoint save at step {!r}".format(step))
        self._observed.append(step)
        return control

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        self._validate_args(args)
        if getattr(state, "global_step", None) != MAX_STEPS:
            raise CheckpointContractError("formal training did not finish at max_steps")
        if tuple(self._requested) != self.targets:
            raise CheckpointContractError(
                "checkpoint save requests differ from targets: {}".format(self._requested)
            )
        if tuple(self._observed) != self.targets:
            raise CheckpointContractError(
                "checkpoint save observations differ from targets: {}".format(self._observed)
            )
        return control

    def evidence(self) -> dict[str, Any]:
        return {
            "targets": list(self.targets),
            "requested_steps": list(self._requested),
            "observed_save_steps": list(self._observed),
            "max_steps": MAX_STEPS,
            "save_strategy": "no",
        }


def _directory(path: pathlib.Path, label: str) -> pathlib.Path:
    try:
        if path.is_symlink() or not stat.S_ISDIR(path.stat().st_mode):
            raise CheckpointContractError("{} must be a non-symlink directory: {}".format(label, path))
        return path.resolve(strict=True)
    except CheckpointContractError:
        raise
    except OSError as exc:
        raise CheckpointContractError("cannot inspect {} {}: {}".format(label, path, exc)) from exc


def _regular_nonempty_file(path: pathlib.Path, label: str) -> pathlib.Path:
    try:
        if path.is_symlink() or not stat.S_ISREG(path.stat().st_mode):
            raise CheckpointContractError(
                "{} must be a regular non-symlink file: {}".format(label, path)
            )
        if path.stat().st_size <= 0:
            raise CheckpointContractError("{} must be nonempty: {}".format(label, path))
        return path.resolve(strict=True)
    except CheckpointContractError:
        raise
    except OSError as exc:
        raise CheckpointContractError("cannot inspect {} {}: {}".format(label, path, exc)) from exc


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise CheckpointContractError("cannot hash {}: {}".format(path, exc)) from exc
    return digest.hexdigest()


def _artifact_record(path: pathlib.Path, output_dir: pathlib.Path) -> dict[str, Any]:
    path = _regular_nonempty_file(path, "checkpoint artifact")
    try:
        relative = path.relative_to(output_dir).as_posix()
    except ValueError as exc:  # pragma: no cover - internal caller invariant
        raise CheckpointContractError("checkpoint artifact escapes output directory") from exc
    return {"path": relative, "bytes": path.stat().st_size, "sha256": _sha256(path)}


def _load_json_object(path: pathlib.Path, label: str) -> dict[str, Any]:
    _regular_nonempty_file(path, label)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CheckpointContractError("cannot parse {}: {}".format(label, exc)) from exc
    if type(value) is not dict:
        raise CheckpointContractError("{} must contain a JSON object".format(label))
    return value


def _is_checkpoint_like(name: str) -> bool:
    return name == "checkpoint" or name.startswith("checkpoint-")


def _reject_checkpoint_symlinks(directory: pathlib.Path) -> None:
    """Reject symlinks and special files anywhere below a checkpoint root."""

    pending = [directory]
    while pending:
        current = pending.pop()
        try:
            entries = list(current.iterdir())
        except OSError as exc:
            raise CheckpointContractError("cannot scan checkpoint {}: {}".format(current, exc)) from exc
        for entry in entries:
            try:
                if entry.is_symlink():
                    raise CheckpointContractError("checkpoint contains a symlink: {}".format(entry))
                mode = entry.stat().st_mode
            except CheckpointContractError:
                raise
            except OSError as exc:
                raise CheckpointContractError(
                    "cannot inspect checkpoint entry {}: {}".format(entry, exc)
                ) from exc
            if stat.S_ISDIR(mode):
                if _is_checkpoint_like(entry.name):
                    raise CheckpointContractError(
                        "checkpoint contains an unexpected nested checkpoint directory: {}".format(entry)
                    )
                pending.append(entry)
            elif not stat.S_ISREG(mode):
                raise CheckpointContractError(
                    "checkpoint contains a non-regular artifact: {}".format(entry)
                )


def verify_checkpoint_directories(output_dir: pathlib.Path) -> dict[str, Any]:
    """Verify exact saves, concrete adapter artifacts, and checkpoint provenance."""

    output_dir = _directory(output_dir, "formal trainer output")
    try:
        entries = list(output_dir.iterdir())
    except OSError as exc:
        raise CheckpointContractError(
            "cannot inspect formal trainer output {}: {}".format(output_dir, exc)
        ) from exc
    checkpoints: list[tuple[int, pathlib.Path]] = []
    for entry in entries:
        if not _is_checkpoint_like(entry.name):
            continue
        if entry.is_symlink() or not entry.is_dir():
            raise CheckpointContractError("checkpoint entry is not a regular directory: {}".format(entry))
        suffix = entry.name.removeprefix("checkpoint-")
        if not suffix.isdecimal() or str(int(suffix)) != suffix:
            raise CheckpointContractError("checkpoint name is non-canonical: {}".format(entry.name))
        checkpoints.append((int(suffix), _directory(entry, "checkpoint entry")))
    checkpoints.sort(key=lambda item: item[0])
    steps = tuple(step for step, _ in checkpoints)
    if steps != CHECKPOINT_STEPS:
        raise CheckpointContractError(
            "checkpoint directory steps differ from targets: {}".format(list(steps))
        )

    checkpoint_records = []
    for step, directory in checkpoints:
        _reject_checkpoint_symlinks(directory)
        artifacts = {
            name: _artifact_record(directory / name, output_dir)
            for name in REQUIRED_CHECKPOINT_FILES
        }
        adapter_config = _load_json_object(directory / "adapter_config.json", "adapter_config.json")
        if not adapter_config:
            raise CheckpointContractError("adapter_config.json must contain at least one field")
        trainer_state = _load_json_object(directory / "trainer_state.json", "trainer_state.json")
        global_step = trainer_state.get("global_step")
        if type(global_step) is not int or global_step != step:
            raise CheckpointContractError(
                "checkpoint-{} trainer_state global_step differs: {!r}".format(step, global_step)
            )
        checkpoint_records.append(
            {
                "step": step,
                "directory": directory.relative_to(output_dir).as_posix(),
                "trainer_state_global_step": global_step,
                "artifact_hashes": artifacts,
            }
        )
    return {
        "checkpoint_steps": list(steps),
        "checkpoint_count": len(steps),
        "required_files": list(REQUIRED_CHECKPOINT_FILES),
        "checkpoints": checkpoint_records,
        "assertions": {
            "exact_checkpoint_directories": True,
            "all_trainer_state_global_steps_exact": True,
            "all_required_artifacts_regular_nonempty_and_hashed": True,
            "no_checkpoint_symlinks": True,
            "no_unexpected_checkpoint_like_entries": True,
        },
    }
