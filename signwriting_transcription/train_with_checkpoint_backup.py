import os

from pathlib import Path

from transformers import EarlyStoppingCallback, TrainerState
from transformers.trainer_utils import TrainOutput

from multimodalhugs import MultiLingualSeq2SeqTrainer
from multimodalhugs.tasks.translation import translation_training
from multimodalhugs.multimodalhugs_cli.train import main

from signwriting_transcription.s3_checkpoint_callback import (
    S3CheckpointCallback,
)


class CheckpointBackupTrainer(MultiLingualSeq2SeqTrainer):
    """Extend the original trainer with reliable checkpoint handling."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Enable S3 checkpoint backup only when explicitly requested.
        if os.environ.get("ENABLE_S3_CHECKPOINT_BACKUP") == "1":

            # Ensure that the extended tokenizer is available.
            if self.tokenizer is None:
                raise RuntimeError(
                    "S3 checkpoint backup requires a tokenizer."
                )

            for token in ("__de__", "__pose__"):
                if token not in self.tokenizer.additional_special_tokens:
                    raise RuntimeError(
                        f"Required special token is missing: {token}"
                    )

            # Read the effective early stopping configuration.
            early_stopping_callbacks = [
                callback
                for callback in self.callback_handler.callbacks
                if isinstance(callback, EarlyStoppingCallback)
            ]

            if len(early_stopping_callbacks) != 1:
                raise RuntimeError(
                    "S3 checkpoint backup requires exactly one "
                    "EarlyStoppingCallback."
                )

            early_stopping = early_stopping_callbacks[0]

            # Preserve all existing callbacks, including early stopping.
            self.add_callback(
                S3CheckpointCallback(
                    early_stopping_patience=(
                        early_stopping.early_stopping_patience
                    ),
                    early_stopping_threshold=(
                        early_stopping.early_stopping_threshold
                    ),
                )
            )

            print(
                "S3 checkpoint early stopping configuration: "
                f"patience={early_stopping.early_stopping_patience}, "
                f"threshold={early_stopping.early_stopping_threshold}",
                flush=True,
            )

            print(
                "S3 checkpoint backup enabled.",
                flush=True,
            )

    def train(
        self,
        resume_from_checkpoint=None,
        trial=None,
        ignore_keys_for_eval=None,
        **kwargs,
    ):
        """Preserve training progress when restoring a checkpoint."""

        if isinstance(resume_from_checkpoint, (str, os.PathLike)):
            checkpoint = Path(resume_from_checkpoint)

            match_name = checkpoint.name

            if not match_name.startswith("checkpoint-"):
                raise RuntimeError(
                    "Invalid resume checkpoint name."
                )

            step = int(match_name.split("-")[-1])

            state = S3CheckpointCallback._validate_trainer_state(
                checkpoint,
                step,
            )

            early_stopping_callbacks = [
                callback
                for callback in self.callback_handler.callbacks
                if isinstance(callback, EarlyStoppingCallback)
            ]

            if len(early_stopping_callbacks) != 1:
                raise RuntimeError(
                    "Resume requires exactly one "
                    "EarlyStoppingCallback."
                )

            early_stopping = early_stopping_callbacks[0]

            stopping_state = (
                S3CheckpointCallback._validate_early_stopping_state(
                    state,
                    early_stopping.early_stopping_patience,
                    early_stopping.early_stopping_threshold,
                )
            )

            # Preserve the actual batch size used before interruption.
            if self.args.world_size != 1 or self.args.n_gpu > 1:
                raise RuntimeError(
                    "Checkpoint resume requires single-device training."
                )

            self.args.per_device_train_batch_size = (
                state["train_batch_size"]
            )

            self.args.auto_find_batch_size = False
            self.args.eval_on_start = False

            if not self.args.restore_callback_states_from_checkpoint:
                raise RuntimeError(
                    "Callback state restoration must be enabled."
                )

            if self.args.ignore_data_skip:
                raise RuntimeError(
                    "Training data skipping must remain enabled."
                )

            print(
                "Resume batch size locked: "
                f"{state['train_batch_size']}",
                flush=True,
            )

            print(
                "Automatic batch size reduction disabled for resume.",
                flush=True,
            )

            # A completed training run must not perform another
            # optimization step after an infrastructure retry.
            training_complete = (
                stopping_state["should_stop"]
                or state["global_step"] >= state["max_steps"]
            )

            if training_complete:
                best_checkpoint = state["best_model_checkpoint"]

                if not best_checkpoint:
                    raise RuntimeError(
                        "Completed training has no best checkpoint."
                    )

                best_path = Path(best_checkpoint)

                if not best_path.is_dir():
                    raise RuntimeError(
                        "Completed training best checkpoint is missing."
                    )

                S3CheckpointCallback._validate_model_weights(
                    best_path
                )

                print(
                    "Training was already completed. "
                    "Restoring the best model for finalization.",
                    flush=True,
                )

                self.state = TrainerState.load_from_json(
                    str(checkpoint / "trainer_state.json")
                )

                self._load_from_checkpoint(
                    str(best_path)
                )

                self._load_callback_state()

                self.control.should_training_stop = True

                # Recover the most recent recorded training loss.
                recorded_losses = [
                    entry["loss"]
                    for entry in self.state.log_history
                    if isinstance(entry, dict)
                    and isinstance(
                        entry.get("loss"),
                        (int, float),
                    )
                ]

                last_loss = (
                    float(recorded_losses[-1])
                    if recorded_losses
                    else float("nan")
                )

                metrics = {
                    "resume_finalization_only": True,
                    "global_step": self.state.global_step,
                    "epoch": self.state.epoch,
                    "best_metric": self.state.best_metric,
                }

                return TrainOutput(
                    global_step=self.state.global_step,
                    training_loss=last_loss,
                    metrics=metrics,
                )

        # Preserve the original training implementation.
        return super().train(
            resume_from_checkpoint=resume_from_checkpoint,
            trial=trial,
            ignore_keys_for_eval=ignore_keys_for_eval,
            **kwargs,
        )

    def _save_checkpoint(self, model, trial, metrics=None):
        """Refresh early stopping state before saving a checkpoint."""

        # Transformers 4.44.2 does not refresh the early stopping
        # callback state automatically when saving a checkpoint.
        early_stopping_callbacks = [
            callback
            for callback in self.callback_handler.callbacks
            if isinstance(callback, EarlyStoppingCallback)
        ]

        if len(early_stopping_callbacks) > 1:
            raise RuntimeError(
                "Multiple early stopping callbacks detected."
            )

        if early_stopping_callbacks:
            callback = early_stopping_callbacks[0]

            self.state.stateful_callbacks[
                callback.__class__.__name__
            ] = callback.state()

            if self.state.is_world_process_zero:
                print(
                    "Saving early stopping state: "
                    f"{callback.early_stopping_patience_counter}/"
                    f"{callback.early_stopping_patience}",
                    flush=True,
                )

        # Preserve the original checkpoint saving implementation.
        return super()._save_checkpoint(
            model,
            trial,
            metrics=metrics,
        )


if __name__ == "__main__":
    # Replace the trainer only within the current training process.
    translation_training.MultiLingualSeq2SeqTrainer = (
        CheckpointBackupTrainer
    )

    # Use the original MultiModalHugs CLI dispatcher.
    main()
