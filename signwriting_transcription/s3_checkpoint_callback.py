import json
import logging
import os
import subprocess
import time
import re
from pathlib import Path

from transformers import TrainerCallback


logger = logging.getLogger(__name__)


class S3CheckpointCallback(TrainerCallback):
    """Upload completed training checkpoints to AWS S3."""

    def __init__(self, max_retries=3, retry_delay=30):
        # Read the dedicated S3 destination for this training run.
        s3_run_uri = os.environ.get("S3_RUN_URI", "").rstrip("/")

        if not s3_run_uri:
            raise ValueError(
                "Environment variable S3_RUN_URI is missing."
            )

        if not s3_run_uri.startswith("s3://"):
            raise ValueError(
                f"Invalid S3 run URI: {s3_run_uri}"
            )

        self.s3_root = f"{s3_run_uri}/train"
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def _run_aws_command(self, command):
        """Execute an AWS CLI command with retries."""

        for attempt in range(1, self.max_retries + 1):
            try:
                subprocess.run(command, check=True)
                return

            except subprocess.CalledProcessError:
                logger.warning(
                    "S3 operation failed (attempt %d/%d).",
                    attempt,
                    self.max_retries,
                )

                if attempt == self.max_retries:
                    raise

                time.sleep(self.retry_delay)

    @staticmethod
    def _validate_model_weights(checkpoint_dir):
        """Validate single-file or sharded model weights."""

        for filename in (
            "model.safetensors",
            "pytorch_model.bin",
        ):
            path = checkpoint_dir / filename

            if path.is_file() and path.stat().st_size > 0:
                return

        for filename in (
            "model.safetensors.index.json",
            "pytorch_model.bin.index.json",
        ):
            index_path = checkpoint_dir / filename

            if not index_path.is_file():
                continue

            with index_path.open("r", encoding="utf-8") as file:
                index = json.load(file)

            weight_map = index.get("weight_map", {})

            if not weight_map:
                raise RuntimeError(
                    f"Empty weight map: {index_path}"
                )

            for shard_name in sorted(set(weight_map.values())):
                shard_path = checkpoint_dir / shard_name

                if (
                    not shard_path.is_file()
                    or shard_path.stat().st_size == 0
                ):
                    raise RuntimeError(
                        f"Missing or empty model shard: {shard_path}"
                    )

            return

        raise RuntimeError(
            f"No valid model weights found in {checkpoint_dir}"
        )

    @staticmethod
    def _get_protected_checkpoints(args, state):
        """Identify checkpoints that must be retained in S3."""

        output_dir = Path(args.output_dir)

        # Retain all numeric checkpoints kept by Transformers.
        protected = {
            path.name
            for path in output_dir.iterdir()
            if path.is_dir()
               and re.fullmatch(r"checkpoint-\d+", path.name)
        }

        # Always protect the current checkpoint.
        protected.add(f"checkpoint-{state.global_step}")

        # Explicitly protect the best model checkpoint.
        if state.best_model_checkpoint:
            best_checkpoint = Path(
                state.best_model_checkpoint
            ).name

            if not re.fullmatch(
                    r"checkpoint-\d+", best_checkpoint
            ):
                raise RuntimeError(
                    f"Invalid best checkpoint: {best_checkpoint}"
                )

            protected.add(best_checkpoint)

        return protected

    def _list_remote_checkpoints(self):
        """List numeric checkpoints in the current S3 training run."""

        # Extract the bucket name and training prefix.
        bucket, prefix = self.s3_root[5:].split("/", 1)
        prefix = prefix.rstrip("/") + "/"

        command = [
            "aws",
            "s3api",
            "list-objects-v2",
            "--bucket",
            bucket,
            "--prefix",
            prefix,
            "--delimiter",
            "/",
            "--output",
            "json",
        ]

        # Retrieve the checkpoint directories with retries.
        for attempt in range(1, self.max_retries + 1):
            try:
                result = subprocess.run(
                    command,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                break
            except subprocess.CalledProcessError:
                logger.warning(
                    "S3 listing failed (attempt %d/%d).",
                    attempt,
                    self.max_retries,
                )

                if attempt == self.max_retries:
                    raise

                time.sleep(self.retry_delay)

        response = json.loads(result.stdout)

        # Only consider direct numeric checkpoint directories.
        checkpoints = set()

        for entry in response.get("CommonPrefixes", []):
            remote_prefix = entry["Prefix"]

            if not remote_prefix.startswith(prefix):
                raise RuntimeError(
                    f"Unexpected S3 prefix: {remote_prefix}"
                )

            name = remote_prefix[len(prefix):].rstrip("/")

            if re.fullmatch(r"checkpoint-\d+", name):
                checkpoints.add(name)

        return checkpoints

    def _verify_remote_checkpoint(self, checkpoint_name):
        """Verify the completion marker of a remote checkpoint."""

        # Only accept numeric checkpoint directory names.
        if not re.fullmatch(r"checkpoint-\d+", checkpoint_name):
            raise RuntimeError(
                f"Unsafe checkpoint name: {checkpoint_name}"
            )

        bucket, prefix = self.s3_root[5:].split("/", 1)

        marker_key = (
            f"{prefix}/{checkpoint_name}/_SUCCESS"
        )

        # Verify that the completion marker exists in S3.
        self._run_aws_command([
            "aws",
            "s3api",
            "head-object",
            "--bucket",
            bucket,
            "--key",
            marker_key,
            "--query",
            "ContentLength",
            "--output",
            "text",
        ])

    def _rotate_remote_checkpoints(self, args, state):
        """Remove obsolete checkpoints from the current S3 training run."""

        protected = self._get_protected_checkpoints(args, state)
        remote = self._list_remote_checkpoints()

        # Never rotate if a protected checkpoint is missing remotely.
        missing = protected - remote

        if missing:
            logger.warning(
                "Skipping S3 rotation. Protected checkpoints "
                "are missing remotely: %s",
                sorted(missing),
            )
            return

        # Verify that all protected checkpoints are complete.
        for checkpoint_name in sorted(protected):
            self._verify_remote_checkpoint(checkpoint_name)

        # Determine obsolete numeric checkpoints.
        obsolete = sorted(
            remote - protected,
            key=lambda name: int(name.split("-")[-1]),
        )

        # Remove only obsolete checkpoints from this training run.
        for checkpoint_name in obsolete:
            if not re.fullmatch(
                    r"checkpoint-\d+", checkpoint_name
            ):
                raise RuntimeError(
                    f"Unsafe checkpoint name: {checkpoint_name}"
                )

            destination = (
                f"{self.s3_root}/{checkpoint_name}/"
            )

            print(
                f"Removing obsolete S3 checkpoint: {destination}",
                flush=True,
            )

            # Invalidate the completion marker before deletion.
            self._run_aws_command([
                "aws",
                "s3",
                "rm",
                f"{destination}_SUCCESS",
                "--only-show-errors",
            ])

            # Remove the obsolete checkpoint directory.
            self._run_aws_command([
                "aws",
                "s3",
                "rm",
                destination,
                "--recursive",
                "--only-show-errors",
            ])

    def on_save(self, args, state, control, **kwargs):
        """Upload a checkpoint after Transformers has saved it."""

        if not state.is_world_process_zero:
            return control

        checkpoint_name = f"checkpoint-{state.global_step}"
        checkpoint_dir = Path(args.output_dir) / checkpoint_name

        required_files = (
            # Model configuration and training state
            "config.json",
            "trainer_state.json",
            "training_args.bin",

            # Optimizer, scheduler and random number generator
            "optimizer.pt",
            "scheduler.pt",
            "rng_state.pth",

            # Tokenizer configuration and additional special tokens
            "added_tokens.json",
            "special_tokens_map.json",
            "tokenizer_config.json",
        )


        for filename in required_files:
            path = checkpoint_dir / filename

            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(
                    f"Missing or empty checkpoint file: {path}"
                )

        self._validate_model_weights(checkpoint_dir)
        destination = f"{self.s3_root}/{checkpoint_name}"
        marker = checkpoint_dir / "_SUCCESS"

        print(
            f"\nUploading completed checkpoint: {checkpoint_name}",
            flush=True,
        )

        # Remove any previous completion marker.
        self._run_aws_command([
            "aws", "s3", "rm",
            f"{destination}/_SUCCESS",
            "--only-show-errors",
        ])

        # Upload checkpoint files without the completion marker.
        self._run_aws_command([
            "aws", "s3", "sync",
            str(checkpoint_dir),
            destination,
            "--exclude", "_SUCCESS",
            "--only-show-errors",
        ])

        # Mark the remote checkpoint as complete.
        marker.write_text(
            f"global_step={state.global_step}\n",
            encoding="utf-8",
        )

        self._run_aws_command([
            "aws", "s3", "cp",
            str(marker),
            f"{destination}/_SUCCESS",
            "--only-show-errors",
        ])

        print(
            f"Checkpoint successfully uploaded: {destination}",
            flush=True,
        )

        # Rotate remote checkpoints only after a successful upload.
        # Rotation failures must not interrupt training.
        try:
            self._rotate_remote_checkpoints(args, state)
        except subprocess.CalledProcessError:
            logger.exception(
                "S3 checkpoint rotation failed. "
                "Training will continue. "
                "Rotation will be retried after the next checkpoint."
            )

        return control
