import base64
import hashlib
import math
import json
import logging
import os
import subprocess
import time
import tempfile
import re
from pathlib import Path

from transformers import TrainerCallback


logger = logging.getLogger(__name__)


class S3CheckpointCallback(TrainerCallback):
    """Upload completed training checkpoints to AWS S3."""

    def __init__(
        self,
        max_retries=3,
        retry_delay=30,
        *,
        early_stopping_patience,
        early_stopping_threshold,
    ):
        # Validate the expected early stopping configuration.
        if (
            type(early_stopping_patience) is not int
            or early_stopping_patience <= 0
        ):
            raise ValueError(
                "Invalid early stopping patience."
            )

        if type(early_stopping_threshold) not in (int, float):
            raise ValueError(
                "Invalid early stopping threshold."
            )

        try:
            valid_threshold = (
                math.isfinite(early_stopping_threshold)
                and early_stopping_threshold >= 0
            )
        except OverflowError:
            valid_threshold = False

        if not valid_threshold:
            raise ValueError(
                "Invalid early stopping threshold."
            )

        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_threshold = early_stopping_threshold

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
    def _sha256_file(path):
        """Calculate a SHA-256 checksum using bounded memory."""

        digest = hashlib.sha256()

        with path.open("rb") as file:
            while True:
                block = file.read(8 * 1024 * 1024)

                if not block:
                    break

                digest.update(block)

        return digest.hexdigest()

    @staticmethod
    def _get_checkpoint_files(checkpoint_dir):
        """Collect checkpoint payload files in deterministic order."""

        checkpoint_dir = Path(checkpoint_dir)

        if checkpoint_dir.is_symlink() or not checkpoint_dir.is_dir():
            raise RuntimeError(
                f"Invalid checkpoint directory: {checkpoint_dir}"
            )

        excluded = {
            "_SUCCESS",
            "checkpoint.sha256",
        }

        files = []

        for path in checkpoint_dir.rglob("*"):
            relative_path = path.relative_to(
                checkpoint_dir
            ).as_posix()

            if path.is_symlink():
                raise RuntimeError(
                    f"Symbolic links are not allowed: {path}"
                )

            if path.is_dir():
                continue

            if not path.is_file():
                raise RuntimeError(
                    f"Unsupported checkpoint entry: {path}"
                )

            if (
                relative_path == "checkpoint.sha256.tmp"
                or (
                    relative_path.startswith(
                        ".checkpoint.sha256."
                    )
                    and relative_path.endswith(".tmp")
                )
            ):
                raise RuntimeError(
                    f"Stale temporary checkpoint manifest: {path}"
                )

            if relative_path in excluded:
                continue

            # Reject filenames that require checksum escaping.
            if any(
                character in relative_path
                for character in ("\n", "\r", "\\")
            ):
                raise RuntimeError(
                    f"Unsupported checkpoint filename: {path}"
                )

            files.append((relative_path, path))

        if not files:
            raise RuntimeError(
                f"No checkpoint payload files found: {checkpoint_dir}"
            )

        return sorted(
            files,
            key=lambda entry: entry[0],
        )

    def _create_checkpoint_manifest(self, checkpoint_dir):
        """Create an atomic SHA-256 manifest for checkpoint files."""

        checkpoint_dir = Path(checkpoint_dir)
        manifest = checkpoint_dir / "checkpoint.sha256"

        files = self._get_checkpoint_files(checkpoint_dir)

        lines = []

        for relative_path, path in files:
            checksum = self._sha256_file(path)

            lines.append(
                f"{checksum}  {relative_path}\n"
            )

        temporary_manifest = None

        try:
            # Create a unique temporary file on the same filesystem.
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=checkpoint_dir,
                prefix=".checkpoint.sha256.",
                suffix=".tmp",
                delete=False,
            ) as file:
                temporary_manifest = Path(file.name)

                file.writelines(lines)
                file.flush()

                os.fsync(file.fileno())

            # Replace the previous manifest only after a complete write.
            os.replace(temporary_manifest, manifest)

        finally:
            if temporary_manifest is not None:
                temporary_manifest.unlink(missing_ok=True)

        print(
            f"Checkpoint integrity manifest created: "
            f"{len(files)} files",
            flush=True,
        )

        return manifest

    def _validate_checkpoint_manifest(
        self,
        checkpoint_dir,
        expected_manifest_sha256=None,
    ):
        """Validate checkpoint completeness and SHA-256 integrity."""

        checkpoint_dir = Path(checkpoint_dir)

        # Discover all actual payload files and reject unsafe entries.
        actual_files = dict(
            self._get_checkpoint_files(checkpoint_dir)
        )

        manifest = checkpoint_dir / "checkpoint.sha256"

        if (
            manifest.is_symlink()
            or not manifest.is_file()
            or manifest.stat().st_size == 0
        ):
            raise RuntimeError(
                f"Missing or invalid checkpoint manifest: {manifest}"
            )

        # Validate the manifest itself against the completion marker.
        manifest_bytes = manifest.read_bytes()

        manifest_sha256 = hashlib.sha256(
            manifest_bytes
        ).hexdigest()

        if expected_manifest_sha256 is not None:
            if not re.fullmatch(
                r"[0-9a-f]{64}",
                expected_manifest_sha256,
            ):
                raise RuntimeError(
                    "Invalid expected manifest SHA-256 checksum."
                )

            if manifest_sha256 != expected_manifest_sha256:
                raise RuntimeError(
                    "Checkpoint manifest SHA-256 mismatch."
                )

        # Parse the manifest without trusting its file paths.
        expected_files = {}

        try:
            manifest_content = manifest_bytes.decode("utf-8")
        except UnicodeDecodeError as error:
            raise RuntimeError(
                "Invalid checkpoint manifest encoding."
            ) from error

        if not manifest_content.endswith("\n"):
            raise RuntimeError(
                "Checkpoint manifest has no final newline."
            )

        for line_number, line in enumerate(
            manifest_content[:-1].split("\n"),
            start=1,
        ):
            match = re.fullmatch(
                r"([0-9a-f]{64})  (.+)",
                line,
            )

            if match is None:
                raise RuntimeError(
                    f"Invalid manifest entry at line {line_number}."
                )

            checksum, relative_path = match.groups()

            # Accept only canonical relative POSIX file paths.
            if (
                relative_path.startswith("/")
                or any(
                    part in ("", ".", "..")
                    for part in relative_path.split("/")
                )
                or any(
                    character in relative_path
                    for character in ("\r", "\n", "\\", "\x00")
                )
            ):
                raise RuntimeError(
                    f"Unsafe manifest path: {relative_path!r}"
                )

            if relative_path in (
                "_SUCCESS",
                "checkpoint.sha256",
            ):
                raise RuntimeError(
                    f"Unexpected integrity metadata entry: "
                    f"{relative_path}"
                )

            if relative_path in expected_files:
                raise RuntimeError(
                    f"Duplicate manifest entry: {relative_path}"
                )

            expected_files[relative_path] = checksum

        if not expected_files:
            raise RuntimeError(
                "Checkpoint manifest contains no payload files."
            )

        # Require an exact match between expected and actual files.
        missing = sorted(
            set(expected_files) - set(actual_files)
        )

        unexpected = sorted(
            set(actual_files) - set(expected_files)
        )

        if missing or unexpected:
            raise RuntimeError(
                f"Checkpoint file inventory mismatch. "
                f"Missing: {missing}; "
                f"Unexpected: {unexpected}"
            )

        # Verify the contents of every checkpoint payload file.
        for relative_path, expected_checksum in sorted(
            expected_files.items()
        ):
            actual_checksum = self._sha256_file(
                actual_files[relative_path]
            )

            if actual_checksum != expected_checksum:
                raise RuntimeError(
                    f"Checkpoint file SHA-256 mismatch: "
                    f"{relative_path}"
                )

        print(
            f"Checkpoint integrity validation passed: "
            f"{len(expected_files)} files",
            flush=True,
        )

        return manifest_sha256

    @staticmethod
    def _build_checkpoint_marker(
        global_step,
        manifest_sha256,
    ):
        """Build a versioned checkpoint completion marker."""

        if type(global_step) is not int or global_step <= 0:
            raise RuntimeError(
                "Invalid checkpoint global step."
            )

        if (
            not isinstance(manifest_sha256, str)
            or not re.fullmatch(
                r"[0-9a-f]{64}",
                manifest_sha256,
            )
        ):
            raise RuntimeError(
                "Invalid manifest SHA-256 checksum."
            )

        return (
            "status=complete\n"
            "format_version=1\n"
            f"global_step={global_step}\n"
            f"checkpoint=checkpoint-{global_step}\n"
            f"manifest_sha256={manifest_sha256}\n"
        )

    @staticmethod
    def _parse_checkpoint_marker(
        marker_content,
        expected_checkpoint,
    ):
        """Validate and parse a checkpoint completion marker."""

        if not isinstance(marker_content, str):
            raise RuntimeError(
                "Invalid checkpoint marker content."
            )

        if not isinstance(expected_checkpoint, str):
            raise RuntimeError(
                "Invalid expected checkpoint name."
            )

        if not re.fullmatch(
            r"checkpoint-[1-9][0-9]*",
            expected_checkpoint,
        ):
            raise RuntimeError(
                "Invalid expected checkpoint name."
            )

        if (
            not marker_content
            or not marker_content.endswith("\n")
            or "\r" in marker_content
        ):
            raise RuntimeError(
                "Invalid checkpoint marker format."
            )

        required_fields = {
            "status",
            "format_version",
            "global_step",
            "checkpoint",
            "manifest_sha256",
        }

        fields = {}

        # Parse each field exactly once.
        for line in marker_content[:-1].split("\n"):
            if line.count("=") != 1:
                raise RuntimeError(
                    "Invalid checkpoint marker entry."
                )

            key, value = line.split("=", 1)

            if key not in required_fields:
                raise RuntimeError(
                    f"Unexpected checkpoint marker field: {key}"
                )

            if key in fields:
                raise RuntimeError(
                    f"Duplicate checkpoint marker field: {key}"
                )

            if not value:
                raise RuntimeError(
                    f"Empty checkpoint marker field: {key}"
                )

            fields[key] = value

        missing = required_fields - set(fields)

        if missing:
            raise RuntimeError(
                f"Missing checkpoint marker fields: "
                f"{sorted(missing)}"
            )

        if fields["status"] != "complete":
            raise RuntimeError(
                "Checkpoint is not marked as complete."
            )

        if fields["format_version"] != "1":
            raise RuntimeError(
                "Unsupported checkpoint marker format version."
            )

        if not re.fullmatch(
            r"[1-9][0-9]*",
            fields["global_step"],
        ):
            raise RuntimeError(
                "Invalid checkpoint global step."
            )

        global_step = int(fields["global_step"])

        checkpoint_name = f"checkpoint-{global_step}"

        # Require agreement between the step and directory name.
        if fields["checkpoint"] != checkpoint_name:
            raise RuntimeError(
                "Checkpoint marker global step mismatch."
            )

        if checkpoint_name != expected_checkpoint:
            raise RuntimeError(
                "Checkpoint marker directory mismatch."
            )

        manifest_sha256 = fields["manifest_sha256"]

        if not re.fullmatch(
            r"[0-9a-f]{64}",
            manifest_sha256,
        ):
            raise RuntimeError(
                "Invalid manifest SHA-256 checksum."
            )

        return {
            "status": "complete",
            "format_version": 1,
            "global_step": global_step,
            "checkpoint": checkpoint_name,
            "manifest_sha256": manifest_sha256,
        }

    @staticmethod
    def _validate_trainer_state(
        checkpoint_dir,
        expected_global_step,
    ):
        """Validate the semantic consistency of a saved TrainerState."""

        checkpoint_dir = Path(checkpoint_dir)

        if (
            type(expected_global_step) is not int
            or expected_global_step <= 0
        ):
            raise RuntimeError(
                "Invalid expected global step."
            )

        expected_checkpoint = (
            f"checkpoint-{expected_global_step}"
        )

        if checkpoint_dir.name != expected_checkpoint:
            raise RuntimeError(
                "Trainer state checkpoint directory mismatch."
            )

        state_path = checkpoint_dir / "trainer_state.json"

        if (
            state_path.is_symlink()
            or not state_path.is_file()
            or state_path.stat().st_size == 0
        ):
            raise RuntimeError(
                f"Missing or invalid trainer state: {state_path}"
            )

        def reject_duplicate_keys(pairs):
            """Reject ambiguous JSON objects."""

            result = {}

            for key, value in pairs:
                if key in result:
                    raise RuntimeError(
                        f"Duplicate trainer state JSON key: {key}"
                    )

                result[key] = value

            return result

        try:
            state = json.loads(
                state_path.read_text(encoding="utf-8"),
                object_pairs_hook=reject_duplicate_keys,
            )

        except (OSError, UnicodeError, ValueError) as error:
            raise RuntimeError(
                f"Invalid trainer state JSON: {state_path}"
            ) from error

        if not isinstance(state, dict):
            raise RuntimeError(
                "Trainer state must be a JSON object."
            )

        required_fields = {
            "global_step",
            "epoch",
            "max_steps",
            "num_train_epochs",
            "train_batch_size",
            "best_metric",
            "best_model_checkpoint",
            "stateful_callbacks",
            "log_history",
        }

        missing = required_fields - set(state)

        if missing:
            raise RuntimeError(
                f"Missing trainer state fields: {sorted(missing)}"
            )

        global_step = state["global_step"]

        if (
            type(global_step) is not int
            or global_step <= 0
        ):
            raise RuntimeError(
                "Invalid trainer state global step."
            )

        if global_step != expected_global_step:
            raise RuntimeError(
                "Trainer state global step mismatch."
            )

        def is_finite_number(value):
            if type(value) not in (int, float):
                return False

            try:
                return math.isfinite(value)
            except OverflowError:
                return False

        epoch = state["epoch"]

        if not is_finite_number(epoch) or epoch < 0:
            raise RuntimeError(
                "Invalid trainer state epoch."
            )

        max_steps = state["max_steps"]

        if (
            type(max_steps) is not int
            or max_steps < global_step
        ):
            raise RuntimeError(
                "Invalid trainer state maximum steps."
            )

        num_train_epochs = state["num_train_epochs"]

        if (
            type(num_train_epochs) is not int
            or num_train_epochs <= 0
        ):
            raise RuntimeError(
                "Invalid trainer state number of epochs."
            )

        train_batch_size = state["train_batch_size"]

        if (
            type(train_batch_size) is not int
            or train_batch_size <= 0
        ):
            raise RuntimeError(
                "Invalid trainer state training batch size."
            )

        best_metric = state["best_metric"]

        best_checkpoint = state["best_model_checkpoint"]

        if (
            best_metric is not None
            and not is_finite_number(best_metric)
        ):
            raise RuntimeError(
                "Invalid trainer state best metric."
            )

        # A best metric and its checkpoint must exist together.
        if (
            (best_metric is None)
            != (best_checkpoint is None)
        ):
            raise RuntimeError(
                "Inconsistent trainer state best model fields."
            )

        if best_checkpoint is not None:
            if (
                not isinstance(best_checkpoint, str)
                or not best_checkpoint
                or any(
                    character in best_checkpoint
                    for character in ("\r", "\n", "\\", "\x00")
                )
            ):
                raise RuntimeError(
                    "Invalid trainer state best checkpoint path."
                )

            best_name = Path(best_checkpoint).name

            if not re.fullmatch(
                r"checkpoint-[1-9][0-9]*",
                best_name,
            ):
                raise RuntimeError(
                    "Invalid trainer state best checkpoint name."
                )

            # Accept equivalent path representations, but never
            # allow a best checkpoint outside the training directory.
            best_path = Path(best_checkpoint)

            try:
                training_directory = checkpoint_dir.parent.resolve()

                expected_best_path = (
                    training_directory / best_name
                )

                resolved_best_path = best_path.resolve()

            except (OSError, RuntimeError, ValueError) as error:
                raise RuntimeError(
                    "Unable to resolve trainer state best checkpoint path."
                ) from error

            if (
                resolved_best_path != expected_best_path
                or best_path.is_symlink()
                or expected_best_path.is_symlink()
            ):
                raise RuntimeError(
                    "Unsafe trainer state best checkpoint path."
                )

            best_step = int(
                best_name.split("-")[-1]
            )

            if best_step > global_step:
                raise RuntimeError(
                    "Best checkpoint is newer than current checkpoint."
                )

        if not isinstance(
            state["stateful_callbacks"],
            dict,
        ):
            raise RuntimeError(
                "Invalid trainer state callback states."
            )

        if not isinstance(
            state["log_history"],
            list,
        ):
            raise RuntimeError(
                "Invalid trainer state log history."
            )

        print(
            f"Trainer state validation passed: "
            f"global_step={global_step}, "
            f"epoch={epoch}, "
            f"train_batch_size={train_batch_size}",
            flush=True,
        )

        return state

    @staticmethod
    def _validate_early_stopping_state(
        trainer_state,
        expected_patience,
        expected_threshold=0.0,
    ):
        """Validate the saved early stopping callback state."""

        if (
            type(expected_patience) is not int
            or expected_patience <= 0
        ):
            raise RuntimeError(
                "Invalid expected early stopping patience."
            )

        def is_valid_threshold(value):
            if type(value) not in (int, float):
                return False

            try:
                return math.isfinite(value) and value >= 0
            except OverflowError:
                return False

        if not is_valid_threshold(expected_threshold):
            raise RuntimeError(
                "Invalid expected early stopping threshold."
            )

        if not isinstance(trainer_state, dict):
            raise RuntimeError(
                "Invalid trainer state for early stopping."
            )

        callbacks = trainer_state.get("stateful_callbacks")

        if not isinstance(callbacks, dict):
            raise RuntimeError(
                "Invalid trainer state callback states."
            )

        if "EarlyStoppingCallback" not in callbacks:
            raise RuntimeError(
                "Missing EarlyStoppingCallback state."
            )

        callback_state = callbacks["EarlyStoppingCallback"]

        # Exactly one early stopping callback is expected.
        if not isinstance(callback_state, dict):
            raise RuntimeError(
                "Invalid or ambiguous EarlyStoppingCallback state."
            )

        arguments = callback_state.get("args")
        attributes = callback_state.get("attributes")

        if not isinstance(arguments, dict):
            raise RuntimeError(
                "Invalid early stopping callback arguments."
            )

        if not isinstance(attributes, dict):
            raise RuntimeError(
                "Invalid early stopping callback attributes."
            )

        required_arguments = {
            "early_stopping_patience",
            "early_stopping_threshold",
        }

        missing_arguments = required_arguments - set(arguments)

        if missing_arguments:
            raise RuntimeError(
                f"Missing early stopping arguments: "
                f"{sorted(missing_arguments)}"
            )

        if "early_stopping_patience_counter" not in attributes:
            raise RuntimeError(
                "Missing early stopping patience counter."
            )

        patience = arguments["early_stopping_patience"]
        threshold = arguments["early_stopping_threshold"]

        counter = attributes[
            "early_stopping_patience_counter"
        ]

        if type(patience) is not int or patience <= 0:
            raise RuntimeError(
                "Invalid saved early stopping patience."
            )

        if patience != expected_patience:
            raise RuntimeError(
                "Early stopping patience configuration mismatch."
            )

        if not is_valid_threshold(threshold):
            raise RuntimeError(
                "Invalid saved early stopping threshold."
            )

        if threshold != expected_threshold:
            raise RuntimeError(
                "Early stopping threshold configuration mismatch."
            )

        if type(counter) is not int or counter < 0:
            raise RuntimeError(
                "Invalid early stopping patience counter."
            )

        # A completed early stopping condition must not be reset.
        should_stop = counter >= patience

        print(
            f"Early stopping state validation passed: "
            f"counter={counter}/{patience}, "
            f"threshold={threshold}, "
            f"should_stop={should_stop}",
            flush=True,
        )

        return {
            "patience": patience,
            "threshold": threshold,
            "counter": counter,
            "should_stop": should_stop,
        }

    @staticmethod
    def _calculate_s3_sha256_checksums(
        file_path,
        part_sizes=None,
    ):
        """Calculate full-object and optional multipart SHA-256 checksums."""

        file_path = Path(file_path)

        if (
            file_path.is_symlink()
            or not file_path.is_file()
        ):
            raise RuntimeError(
                f"Invalid checksum input file: {file_path}"
            )

        initial_stat = file_path.stat()
        file_size = initial_stat.st_size

        block_size = 8 * 1024 * 1024

        def encode_digest(digest):
            return base64.b64encode(
                digest
            ).decode("ascii")

        full_hasher = hashlib.sha256()
        composite_hasher = hashlib.sha256()

        part_checksums = []

        # Validate the actual multipart layout reported by S3.
        if part_sizes is not None:
            if (
                not isinstance(part_sizes, (list, tuple))
                or not part_sizes
                or len(part_sizes) > 10000
            ):
                raise RuntimeError(
                    "Invalid multipart size collection."
                )

            if any(
                type(size) is not int or size <= 0
                for size in part_sizes
            ):
                raise RuntimeError(
                    "Invalid multipart fragment size."
                )

            if sum(part_sizes) != file_size:
                raise RuntimeError(
                    "Multipart sizes do not match local file size."
                )

        bytes_read = 0

        with file_path.open("rb") as stream:

            if part_sizes is None:
                # Calculate a standard full-object SHA-256 checksum.
                while True:
                    block = stream.read(block_size)

                    if not block:
                        break

                    full_hasher.update(block)
                    bytes_read += len(block)

            else:
                # Calculate each multipart digest and the full digest
                # in a single sequential pass over the local file.
                for part_number, part_size in enumerate(
                    part_sizes,
                    start=1,
                ):
                    part_hasher = hashlib.sha256()
                    remaining = part_size

                    while remaining:
                        block = stream.read(
                            min(block_size, remaining)
                        )

                        if not block:
                            raise RuntimeError(
                                "Unexpected end of multipart file."
                            )

                        part_hasher.update(block)
                        full_hasher.update(block)

                        remaining -= len(block)
                        bytes_read += len(block)

                    part_digest = part_hasher.digest()

                    composite_hasher.update(part_digest)

                    part_checksums.append({
                        "part_number": part_number,
                        "size": part_size,
                        "sha256": encode_digest(part_digest),
                    })

                if stream.read(1):
                    raise RuntimeError(
                        "Unexpected data after final multipart fragment."
                    )

        final_stat = file_path.stat()

        # Reject files that changed while checksums were calculated.
        if (
            bytes_read != file_size
            or initial_stat.st_size != final_stat.st_size
            or initial_stat.st_mtime_ns != final_stat.st_mtime_ns
            or initial_stat.st_ctime_ns != final_stat.st_ctime_ns
            or initial_stat.st_ino != final_stat.st_ino
            or initial_stat.st_dev != final_stat.st_dev
        ):
            raise RuntimeError(
                f"File changed during checksum calculation: {file_path}"
            )

        composite_checksum = None

        if part_sizes is not None:
            composite_checksum = (
                encode_digest(composite_hasher.digest())
                + f"-{len(part_sizes)}"
            )

        return {
            "size": file_size,
            "full_sha256_hex": full_hasher.hexdigest(),
            "full_sha256_base64": encode_digest(
                full_hasher.digest()
            ),
            "composite_sha256": composite_checksum,
            "parts": part_checksums,
        }

    def _validate_remote_file_checksums(
        self,
        file_path,
        expected_sha256,
        remote_head,
        remote_parts=None,
    ):
        """Compare local file integrity with S3 checksum metadata."""

        file_path = Path(file_path)

        # Require a valid full-file checksum from the local manifest.
        if (
            not isinstance(expected_sha256, str)
            or not re.fullmatch(
                r"[0-9a-f]{64}",
                expected_sha256,
            )
        ):
            raise RuntimeError(
                "Invalid expected file SHA-256 checksum."
            )

        if not isinstance(remote_head, dict):
            raise RuntimeError(
                "Invalid remote object metadata."
            )

        if (
            file_path.is_symlink()
            or not file_path.is_file()
        ):
            raise RuntimeError(
                f"Invalid local checksum file: {file_path}"
            )

        local_size = file_path.stat().st_size

        remote_size = remote_head.get("ContentLength")

        if (
            type(remote_size) is not int
            or remote_size < 0
            or remote_size != local_size
        ):
            raise RuntimeError(
                f"Remote file size mismatch: {file_path}"
            )

        checksum_type = remote_head.get("ChecksumType")
        remote_checksum = remote_head.get("ChecksumSHA256")

        if checksum_type not in (
            "FULL_OBJECT",
            "COMPOSITE",
        ):
            raise RuntimeError(
                f"Unsupported remote checksum type: "
                f"{checksum_type!r}"
            )

        if (
            not isinstance(remote_checksum, str)
            or not remote_checksum
        ):
            raise RuntimeError(
                "Missing remote SHA-256 checksum."
            )

        if checksum_type == "FULL_OBJECT":

            # A full-object checksum does not require part metadata.
            if remote_parts is not None:
                raise RuntimeError(
                    "Unexpected multipart metadata for full-object checksum."
                )

            calculated = (
                self._calculate_s3_sha256_checksums(
                    file_path
                )
            )

            if (
                calculated["full_sha256_base64"]
                != remote_checksum
            ):
                raise RuntimeError(
                    f"Remote full-object SHA-256 mismatch: "
                    f"{file_path}"
                )

        else:

            # Require the complete, ordered multipart inventory.
            if (
                not isinstance(remote_parts, list)
                or not remote_parts
                or len(remote_parts) > 10000
            ):
                raise RuntimeError(
                    "Invalid remote multipart collection."
                )

            part_sizes = []

            for expected_number, part in enumerate(
                remote_parts,
                start=1,
            ):
                if not isinstance(part, dict):
                    raise RuntimeError(
                        "Invalid remote multipart entry."
                    )

                number = part.get("PartNumber")
                size = part.get("Size")
                checksum = part.get("ChecksumSHA256")

                if (
                    type(number) is not int
                    or number != expected_number
                ):
                    raise RuntimeError(
                        "Invalid remote multipart sequence."
                    )

                if (
                    type(size) is not int
                    or size <= 0
                ):
                    raise RuntimeError(
                        "Invalid remote multipart size."
                    )

                if (
                    not isinstance(checksum, str)
                    or not checksum
                ):
                    raise RuntimeError(
                        "Missing remote multipart SHA-256 checksum."
                    )

                part_sizes.append(size)

            if sum(part_sizes) != remote_size:
                raise RuntimeError(
                    "Remote multipart total size mismatch."
                )

            calculated = (
                self._calculate_s3_sha256_checksums(
                    file_path,
                    part_sizes,
                )
            )

            for local_part, remote_part in zip(
                calculated["parts"],
                remote_parts,
            ):
                if (
                    local_part["sha256"]
                    != remote_part["ChecksumSHA256"]
                ):
                    raise RuntimeError(
                        f"Remote multipart SHA-256 mismatch: "
                        f"{file_path}, "
                        f"part={local_part['part_number']}"
                    )

            if (
                calculated["composite_sha256"]
                != remote_checksum
            ):
                raise RuntimeError(
                    f"Remote composite SHA-256 mismatch: "
                    f"{file_path}"
                )

        # Bind the verified remote content to the original manifest.
        if (
            calculated["full_sha256_hex"]
            != expected_sha256
        ):
            raise RuntimeError(
                f"Local file differs from checkpoint manifest: "
                f"{file_path}"
            )

        if calculated["size"] != remote_size:
            raise RuntimeError(
                f"Calculated file size mismatch: {file_path}"
            )

        print(
            f"Remote file checksum validation passed: "
            f"{file_path.name}, "
            f"type={checksum_type}, "
            f"bytes={remote_size}",
            flush=True,
        )

        return {
            "size": remote_size,
            "checksum_type": checksum_type,
            "full_sha256_hex": expected_sha256,
            "remote_sha256": remote_checksum,
            "part_count": len(calculated["parts"]),
        }

    def _run_aws_json_command(self, command):
        """Execute an AWS CLI JSON query with retries."""

        for attempt in range(1, self.max_retries + 1):
            try:
                result = subprocess.run(
                    command,
                    check=True,
                    capture_output=True,
                    text=True,
                )

                response = json.loads(result.stdout)

                if not isinstance(response, dict):
                    raise RuntimeError(
                        "Unexpected AWS JSON response structure."
                    )

                return response

            except subprocess.CalledProcessError:
                logger.warning(
                    "AWS JSON query failed (attempt %d/%d).",
                    attempt,
                    self.max_retries,
                )

                if attempt == self.max_retries:
                    raise

                time.sleep(self.retry_delay)

            except json.JSONDecodeError as error:
                raise RuntimeError(
                    "Invalid AWS JSON response."
                ) from error

    def _get_remote_object_metadata(self, bucket, key):
        """Retrieve remote object metadata and native checksums."""

        response = self._run_aws_json_command([
            "aws",
            "s3api",
            "head-object",
            "--bucket",
            bucket,
            "--key",
            key,
            "--checksum-mode",
            "ENABLED",
            "--output",
            "json",
        ])

        size = response.get("ContentLength")
        checksum_type = response.get("ChecksumType")
        checksum = response.get("ChecksumSHA256")
        etag = response.get("ETag")

        if type(size) is not int or size < 0:
            raise RuntimeError(
                f"Invalid remote object size: {key}"
            )

        if checksum_type not in (
            "FULL_OBJECT",
            "COMPOSITE",
        ):
            raise RuntimeError(
                f"Unsupported remote checksum type: {key}"
            )

        if not isinstance(checksum, str) or not checksum:
            raise RuntimeError(
                f"Missing remote SHA-256 checksum: {key}"
            )

        if not isinstance(etag, str) or not etag:
            raise RuntimeError(
                f"Missing remote ETag: {key}"
            )

        return response

    def _get_remote_multipart_parts(
        self,
        bucket,
        key,
        remote_head,
    ):
        """Retrieve and validate all multipart metadata pages."""

        if remote_head.get("ChecksumType") != "COMPOSITE":
            raise RuntimeError(
                "Multipart metadata requires a composite checksum."
            )

        parts = []
        total_parts = None
        marker = 0

        while True:
            command = [
                "aws",
                "s3api",
                "get-object-attributes",
                "--bucket",
                bucket,
                "--key",
                key,
                "--object-attributes",
                "ETag",
                "Checksum",
                "ObjectParts",
                "ObjectSize",
                "--max-parts",
                "1000",
                "--no-paginate",
                "--output",
                "json",
            ]

            if marker:
                command.extend([
                    "--part-number-marker",
                    str(marker),
                ])

            response = self._run_aws_json_command(
                command
            )

            # Reject inconsistent object metadata between pages.
            if (
                response.get("ObjectSize")
                != remote_head["ContentLength"]
            ):
                raise RuntimeError(
                    f"Remote object size changed: {key}"
                )

            attributes_etag = response.get("ETag")
            head_etag = remote_head.get("ETag")

            if (
                not isinstance(attributes_etag, str)
                or not isinstance(head_etag, str)
                or not attributes_etag.strip('"')
                or attributes_etag.strip('"')
                != head_etag.strip('"')
            ):
                raise RuntimeError(
                    f"Remote object ETag changed: {key}"
                )

            checksum = response.get("Checksum")

            if (
                not isinstance(checksum, dict)
                or checksum.get("ChecksumType")
                != "COMPOSITE"
            ):
                raise RuntimeError(
                    f"Remote object checksum changed: {key}"
                )

            inventory = response.get("ObjectParts")

            if not isinstance(inventory, dict):
                raise RuntimeError(
                    "Missing remote multipart inventory."
                )

            reported_total = inventory.get(
                "TotalPartsCount"
            )

            if (
                type(reported_total) is not int
                or not 1 <= reported_total <= 10000
            ):
                raise RuntimeError(
                    "Invalid remote multipart total count."
                )

            # HeadObject includes the multipart count suffix,
            # while GetObjectAttributes returns the base digest.
            attributes_checksum = checksum.get("ChecksumSHA256")

            if (
                not isinstance(attributes_checksum, str)
                or not re.fullmatch(
                    r"[A-Za-z0-9+/]{43}=",
                    attributes_checksum,
                )
                or f"{attributes_checksum}-{reported_total}"
                != remote_head["ChecksumSHA256"]
            ):
                raise RuntimeError(
                    f"Remote object checksum changed: {key}"
                )

            # Verify that AWS returned the requested page.
            returned_marker = inventory.get("PartNumberMarker")

            if (
                type(returned_marker) is not int
                or returned_marker != marker
            ):
                raise RuntimeError(
                    "Unexpected remote multipart page marker."
                )

            if total_parts is None:
                total_parts = reported_total

            elif total_parts != reported_total:
                raise RuntimeError(
                    "Remote multipart total count changed."
                )

            page = inventory.get("Parts")

            if (
                not isinstance(page, list)
                or not page
                or len(page) > 1000
            ):
                raise RuntimeError(
                    "Invalid remote multipart page."
                )

            for part in page:
                if not isinstance(part, dict):
                    raise RuntimeError(
                        "Invalid remote multipart entry."
                    )

                expected_number = len(parts) + 1

                number = part.get("PartNumber")
                size = part.get("Size")
                digest = part.get("ChecksumSHA256")

                if (
                    type(number) is not int
                    or number != expected_number
                ):
                    raise RuntimeError(
                        "Invalid remote multipart sequence."
                    )

                if type(size) is not int or size <= 0:
                    raise RuntimeError(
                        "Invalid remote multipart size."
                    )

                if (
                    not isinstance(digest, str)
                    or not digest
                ):
                    raise RuntimeError(
                        "Missing remote multipart SHA-256 checksum."
                    )

                parts.append(part)

                if len(parts) > total_parts:
                    raise RuntimeError(
                        "Remote multipart count exceeded."
                    )

            truncated = inventory.get("IsTruncated")

            if type(truncated) is not bool:
                raise RuntimeError(
                    "Invalid remote multipart pagination status."
                )

            if not truncated:
                break

            next_marker = inventory.get(
                "NextPartNumberMarker"
            )

            if (
                type(next_marker) is not int
                or next_marker <= marker
                or next_marker != parts[-1]["PartNumber"]
                or len(parts) >= total_parts
            ):
                raise RuntimeError(
                    "Invalid remote multipart pagination marker."
                )

            marker = next_marker

        if len(parts) != total_parts:
            raise RuntimeError(
                "Incomplete remote multipart inventory."
            )

        if sum(part["Size"] for part in parts) != (
            remote_head["ContentLength"]
        ):
            raise RuntimeError(
                "Remote multipart total size mismatch."
            )

        print(
            f"Remote multipart metadata retrieved: "
            f"{key}, parts={len(parts)}",
            flush=True,
        )

        return parts

    def _upload_verified_checkpoint(
        self,
        checkpoint_dir,
        destination,
        expected_global_step,
    ):
        """Upload and verify a complete checkpoint before publishing its marker."""

        checkpoint_dir = Path(checkpoint_dir)

        destination = destination.rstrip("/")

        if not destination.startswith("s3://"):
            raise RuntimeError("Invalid S3 checkpoint destination.")

        bucket, separator, prefix = destination[5:].partition("/")

        if (
            not bucket
            or not separator
            or not prefix
            or prefix.split("/")[-1] != checkpoint_dir.name
        ):
            raise RuntimeError("Invalid S3 checkpoint destination.")

        prepared = self._prepare_checkpoint_for_upload(
            checkpoint_dir,
            expected_global_step,
        )

        manifest_path = prepared["manifest_path"]

        expected_files = {}

        for line in manifest_path.read_text(
            encoding="utf-8"
        ).splitlines():
            checksum, relative_path = line.split("  ", 1)
            expected_files[relative_path] = checksum

        expected_files["checkpoint.sha256"] = (
            prepared["manifest_sha256"]
        )

        marker_uri = destination + "/_SUCCESS"

        local_marker = checkpoint_dir / "_SUCCESS"

        # Invalidate any previous completion marker before uploading.
        self._run_aws_command([
            "aws", "s3", "rm",
            marker_uri,
            "--only-show-errors",
        ])

        local_marker.unlink(missing_ok=True)

        # Upload every file explicitly to avoid timestamp-based sync skips.
        for relative_path in sorted(expected_files):
            local_path = checkpoint_dir / relative_path

            self._run_aws_command([
                "aws", "s3", "cp",
                str(local_path),
                destination + "/" + relative_path,
                "--checksum-algorithm", "SHA256",
                "--only-show-errors",
            ])

        # Verify the exact remote file inventory.
        inventory = self._run_aws_json_command([
            "aws", "s3api", "list-objects-v2",
            "--bucket", bucket,
            "--prefix", prefix + "/",
            "--output", "json",
        ])

        if inventory.get("IsTruncated", False):
            raise RuntimeError(
                "Incomplete remote checkpoint inventory."
            )

        remote_objects = inventory.get("Contents", [])

        if not isinstance(remote_objects, list):
            raise RuntimeError("Invalid remote checkpoint inventory.")

        expected_keys = {
            prefix + "/" + name
            for name in expected_files
        }

        actual_keys = [
            entry["Key"]
            for entry in remote_objects
        ]

        if (
            len(actual_keys) != len(set(actual_keys))
            or set(actual_keys) != expected_keys
        ):
            raise RuntimeError(
                "Remote checkpoint file inventory mismatch."
            )

        # Verify every remote object against the original manifest.
        for relative_path, expected_checksum in sorted(
            expected_files.items()
        ):
            local_path = checkpoint_dir / relative_path
            key = prefix + "/" + relative_path

            remote_head = self._get_remote_object_metadata(
                bucket,
                key,
            )

            remote_parts = None

            if remote_head["ChecksumType"] == "COMPOSITE":
                remote_parts = self._get_remote_multipart_parts(
                    bucket,
                    key,
                    remote_head,
                )

            self._validate_remote_file_checksums(
                local_path,
                expected_checksum,
                remote_head,
                remote_parts,
            )

        # Ensure the local checkpoint still matches the original manifest.
        self._validate_checkpoint_manifest(
            checkpoint_dir,
            prepared["manifest_sha256"],
        )

        # Publish the completion marker only after successful verification.
        with tempfile.TemporaryDirectory(
            prefix="checkpoint-marker-"
        ) as temporary_directory:

            marker_path = (
                Path(temporary_directory) / "_SUCCESS"
            )

            marker_path.write_text(
                prepared["marker_content"],
                encoding="utf-8",
            )

            marker_checksum = self._sha256_file(marker_path)

            try:
                self._run_aws_command([
                    "aws", "s3", "cp",
                    str(marker_path),
                    marker_uri,
                    "--checksum-algorithm", "SHA256",
                    "--only-show-errors",
                ])

                marker_head = self._get_remote_object_metadata(
                    bucket,
                    prefix + "/_SUCCESS",
                )

                self._validate_remote_file_checksums(
                    marker_path,
                    marker_checksum,
                    marker_head,
                )

            except Exception:
                # Do not leave an unverified completion marker behind.
                self._run_aws_command([
                    "aws", "s3", "rm",
                    marker_uri,
                    "--only-show-errors",
                ])

                raise

            local_marker.write_bytes(marker_path.read_bytes())

        print(
            f"Verified checkpoint backup completed: {destination}",
            flush=True,
        )

        return prepared

    @staticmethod
    def _validate_model_weights(checkpoint_dir):
        """Validate single-file or sharded model weights."""

        checkpoint_dir = Path(checkpoint_dir)

        if (
            checkpoint_dir.is_symlink()
            or not checkpoint_dir.is_dir()
        ):
            raise RuntimeError(
                f"Invalid model checkpoint directory: {checkpoint_dir}"
            )

        def validate_weight_file(path):
            """Require a non-empty regular model weight file."""

            if (
                path.is_symlink()
                or not path.is_file()
                or path.stat().st_size == 0
            ):
                raise RuntimeError(
                    f"Missing or invalid model weight file: {path}"
                )

        def reject_duplicate_keys(pairs):
            """Reject ambiguous model index JSON objects."""

            result = {}

            for key, value in pairs:
                if key in result:
                    raise RuntimeError(
                        f"Duplicate model index JSON key: {key}"
                    )

                result[key] = value

            return result

        # Preserve support for single-file model weights.
        for filename in (
            "model.safetensors",
            "pytorch_model.bin",
        ):
            path = checkpoint_dir / filename

            if path.exists() or path.is_symlink():
                validate_weight_file(path)
                return

        # Validate all referenced shards in a model index.
        for filename, expected_suffix in (
            (
                "model.safetensors.index.json",
                ".safetensors",
            ),
            (
                "pytorch_model.bin.index.json",
                ".bin",
            ),
        ):
            index_path = checkpoint_dir / filename

            if not (
                index_path.exists()
                or index_path.is_symlink()
            ):
                continue

            if (
                index_path.is_symlink()
                or not index_path.is_file()
                or index_path.stat().st_size == 0
            ):
                raise RuntimeError(
                    f"Invalid model weight index: {index_path}"
                )

            try:
                index = json.loads(
                    index_path.read_text(encoding="utf-8"),
                    object_pairs_hook=reject_duplicate_keys,
                )

            except (OSError, UnicodeError, ValueError) as error:
                raise RuntimeError(
                    f"Invalid model weight index JSON: {index_path}"
                ) from error

            if not isinstance(index, dict):
                raise RuntimeError(
                    f"Invalid model weight index structure: {index_path}"
                )

            weight_map = index.get("weight_map")

            if (
                not isinstance(weight_map, dict)
                or not weight_map
            ):
                raise RuntimeError(
                    f"Invalid or empty weight map: {index_path}"
                )

            shard_names = set()

            for parameter_name, shard_name in weight_map.items():
                if (
                    not isinstance(parameter_name, str)
                    or not parameter_name.strip()
                ):
                    raise RuntimeError(
                        "Invalid model parameter name."
                    )

                # Standard Transformers shards are direct files
                # inside the checkpoint directory.
                if (
                    not isinstance(shard_name, str)
                    or not shard_name
                    or shard_name in (".", "..")
                    or any(
                        character in shard_name
                        for character in (
                            "/", "\\", "\r", "\n", "\x00"
                        )
                    )
                    or Path(shard_name).is_absolute()
                    or Path(shard_name).name != shard_name
                    or not shard_name.endswith(expected_suffix)
                ):
                    raise RuntimeError(
                        f"Unsafe or invalid model shard name: "
                        f"{shard_name!r}"
                    )

                shard_names.add(shard_name)

            for shard_name in sorted(shard_names):
                shard_path = checkpoint_dir / shard_name

                validate_weight_file(shard_path)

            print(
                f"Sharded model weight validation passed: "
                f"{len(shard_names)} shards",
                flush=True,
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
        """Verify remote completion metadata before checkpoint rotation."""

        if not re.fullmatch(
            r"checkpoint-[1-9][0-9]*",
            checkpoint_name,
        ):
            raise RuntimeError(
                f"Unsafe checkpoint name: {checkpoint_name}"
            )

        bucket, prefix = self.s3_root[5:].split("/", 1)

        checkpoint_prefix = f"{prefix}/{checkpoint_name}"

        with tempfile.TemporaryDirectory(
            prefix="checkpoint-retention-validation-"
        ) as directory:

            root = Path(directory)

            marker_path = root / "_SUCCESS"
            manifest_path = root / "checkpoint.sha256"

            for filename, destination in (
                ("_SUCCESS", marker_path),
                ("checkpoint.sha256", manifest_path),
            ):
                key = f"{checkpoint_prefix}/{filename}"

                self._run_aws_command([
                    "aws", "s3", "cp",
                    f"s3://{bucket}/{key}",
                    str(destination),
                    "--only-show-errors",
                ])

                if (
                    destination.is_symlink()
                    or not destination.is_file()
                    or destination.stat().st_size == 0
                ):
                    raise RuntimeError(
                        f"Invalid remote checkpoint metadata: {key}"
                    )

                digest = self._sha256_file(destination)

                remote_head = self._get_remote_object_metadata(
                    bucket,
                    key,
                )

                remote_parts = None

                if remote_head["ChecksumType"] == "COMPOSITE":
                    remote_parts = self._get_remote_multipart_parts(
                        bucket,
                        key,
                        remote_head,
                    )

                self._validate_remote_file_checksums(
                    destination,
                    digest,
                    remote_head,
                    remote_parts,
                )

            marker = self._parse_checkpoint_marker(
                marker_path.read_bytes().decode("utf-8"),
                checkpoint_name,
            )

            manifest_digest = self._sha256_file(
                manifest_path
            )

            if manifest_digest != marker["manifest_sha256"]:
                raise RuntimeError(
                    "Protected checkpoint manifest checksum mismatch: "
                    f"{checkpoint_name}"
                )

        print(
            "Protected remote checkpoint verified: "
            f"{checkpoint_name}",
            flush=True,
        )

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

    def _prepare_checkpoint_for_upload(
        self,
        checkpoint_dir,
        expected_global_step,
    ):
        """Validate a local checkpoint before any S3 upload."""

        checkpoint_dir = Path(checkpoint_dir)

        if (
            checkpoint_dir.is_symlink()
            or not checkpoint_dir.is_dir()
        ):
            raise RuntimeError(
                f"Invalid checkpoint directory: {checkpoint_dir}"
            )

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

            if (
                path.is_symlink()
                or not path.is_file()
                or path.stat().st_size == 0
            ):
                raise RuntimeError(
                    f"Missing or invalid checkpoint file: {path}"
                )

        # Validate the file inventory before reading model indexes.
        self._get_checkpoint_files(checkpoint_dir)

        # Verify model weights and serialized training state.
        self._validate_model_weights(checkpoint_dir)

        trainer_state = self._validate_trainer_state(
            checkpoint_dir,
            expected_global_step,
        )

        # Previously completed checkpoints may be republished
        # without recursively restoring historical best models.
        existing_marker = checkpoint_dir / "_SUCCESS"
        verified_restore = False

        if existing_marker.exists() or existing_marker.is_symlink():
            if (
                existing_marker.is_symlink()
                or not existing_marker.is_file()
            ):
                raise RuntimeError(
                    "Invalid existing checkpoint completion marker."
                )

            restored_marker = self._parse_checkpoint_marker(
                existing_marker.read_bytes().decode("utf-8"),
                checkpoint_dir.name,
            )

            if restored_marker["global_step"] != expected_global_step:
                raise RuntimeError(
                    "Existing checkpoint marker step mismatch."
                )

            self._validate_checkpoint_manifest(
                checkpoint_dir,
                restored_marker["manifest_sha256"],
            )

            verified_restore = True

            print(
                "Previously completed checkpoint verified.",
                flush=True,
            )

        # Newly created checkpoints must still reference
        # an available best model in the training directory.
        best_checkpoint = trainer_state["best_model_checkpoint"]

        if best_checkpoint is not None and not verified_restore:
            # The saved path has already been validated.
            # Access model files through the trusted training directory.
            best_path = (
                checkpoint_dir.parent.resolve()
                / Path(best_checkpoint).name
            )

            if (
                best_path.is_symlink()
                or not best_path.is_dir()
            ):
                raise RuntimeError(
                    f"Best checkpoint is missing or invalid: {best_path}"
                )

            self._get_checkpoint_files(best_path)
            self._validate_model_weights(best_path)

        # Validate the effective early stopping configuration.
        early_stopping_state = self._validate_early_stopping_state(
            trainer_state,
            expected_patience=self.early_stopping_patience,
            expected_threshold=self.early_stopping_threshold,
        )

        # Create and verify the complete checkpoint manifest.
        manifest_path = self._create_checkpoint_manifest(
            checkpoint_dir
        )

        manifest_sha256 = self._validate_checkpoint_manifest(
            checkpoint_dir
        )

        # Prepare the completion marker without publishing it.
        marker_content = self._build_checkpoint_marker(
            expected_global_step,
            manifest_sha256,
        )

        parsed_marker = self._parse_checkpoint_marker(
            marker_content,
            checkpoint_dir.name,
        )

        if parsed_marker["manifest_sha256"] != manifest_sha256:
            raise RuntimeError(
                "Prepared checkpoint marker checksum mismatch."
            )

        print(
            f"Local checkpoint preparation completed: "
            f"{checkpoint_dir.name}",
            flush=True,
        )

        return {
            "trainer_state": trainer_state,
            "early_stopping_state": early_stopping_state,
            "manifest_path": manifest_path,
            "manifest_sha256": manifest_sha256,
            "marker_content": marker_content,
        }

    def on_save(self, args, state, control, **kwargs):
        """Upload and verify a checkpoint after Transformers has saved it."""

        if not state.is_world_process_zero:
            return control

        checkpoint_name = f"checkpoint-{state.global_step}"

        checkpoint_dir = (
            Path(args.output_dir) / checkpoint_name
        )

        destination = (
            f"{self.s3_root}/{checkpoint_name}"
        )

        print(
            f"\nUploading completed checkpoint: {checkpoint_name}",
            flush=True,
        )

        # Upload and verify all checkpoint files before publishing
        # the completion marker or removing older checkpoints.
        self._upload_verified_checkpoint(
            checkpoint_dir,
            destination,
            state.global_step,
        )

        # Rotate remote checkpoints only after a successful upload.
        # Rotation failures must not interrupt training.
        try:
            self._rotate_remote_checkpoints(args, state)

        except (subprocess.CalledProcessError, RuntimeError):
            logger.exception(
                "S3 checkpoint rotation failed. "
                "Training will continue. "
                "Rotation will be retried after the next checkpoint."
            )

        return control
