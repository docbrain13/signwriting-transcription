import os

from multimodalhugs import MultiLingualSeq2SeqTrainer
from multimodalhugs.tasks.translation import translation_training
from multimodalhugs.multimodalhugs_cli.train import main

from signwriting_transcription.s3_checkpoint_callback import (
    S3CheckpointCallback,
)


class CheckpointBackupTrainer(MultiLingualSeq2SeqTrainer):
    """Extend the original trainer with optional S3 checkpoint backup."""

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

            # Preserve all existing callbacks, including early stopping.
            self.add_callback(S3CheckpointCallback())

            print(
                "S3 checkpoint backup enabled.",
                flush=True,
            )


if __name__ == "__main__":
    # Replace the trainer only within the current training process.
    translation_training.MultiLingualSeq2SeqTrainer = (
        CheckpointBackupTrainer
    )

    # Use the original MultiModalHugs CLI dispatcher.
    main()
