"""Restore verified training checkpoints from previous AWS Batch attempts."""

import argparse
import hashlib
import os
import re
import subprocess

from pathlib import Path

import yaml

from signwriting_transcription.s3_checkpoint_callback import (
    S3CheckpointCallback,
)


METADATA_FILES = (
    "signs.csv",
    "data_augmented.csv",
    "data.train.tsv",
    "data.dev.tsv",
    "data.test.tsv",
    "data.tokens.txt",
)

MANIFEST_FILES = (
    "poses.sha256",
    "metadata.sha256",
    "setup.sha256",
)

REQUIRED_CHECKPOINT_FILES = (
    "config.json",
    "trainer_state.json",
    "training_args.bin",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "added_tokens.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
)


def require(condition, message):
    """Reject invalid or incomplete restoration artifacts."""
    if not condition:
        raise RuntimeError(message)


def require_file(path):
    """Require a non-empty regular file."""
    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size > 0,
        f"Missing or invalid file: {path}",
    )


def parse_run_uri():
    """Restrict restoration to previous attempts of the same job."""
    uri = os.environ.get("S3_RUN_URI", "").rstrip("/")

    match = re.fullmatch(
        r"s3://([^/]+)/"
        r"(results/runs/([^/]+))/attempt-([1-9][0-9]*)",
        uri,
    )

    require(match is not None, "Invalid S3_RUN_URI.")

    bucket, job_prefix, job_id, attempt = match.groups()

    require(
        job_id == os.environ.get("AWS_BATCH_JOB_ID"),
        "AWS Batch job ID mismatch.",
    )

    require(
        int(attempt)
        == int(os.environ.get("AWS_BATCH_JOB_ATTEMPT", "1")),
        "AWS Batch attempt mismatch.",
    )

    return bucket, job_prefix, int(attempt)


def list_entries(callback, bucket, prefix, delimiter=None):
    """List S3 entries without treating access errors as empty results."""
    command = [
        "aws", "s3api", "list-objects-v2",
        "--bucket", bucket,
        "--prefix", prefix,
        "--output", "json",
    ]

    if delimiter is not None:
        command.extend(["--delimiter", delimiter])

    response = callback._run_aws_json_command(command)

    require(
        not response.get("IsTruncated", False),
        f"Incomplete S3 listing: {prefix}",
    )

    return response


def list_keys(callback, bucket, prefix):
    """Return the exact object inventory under a prefix."""
    response = list_entries(callback, bucket, prefix)

    keys = [
        entry["Key"]
        for entry in response.get("Contents", [])
    ]

    require(
        len(keys) == len(set(keys)),
        "Duplicate S3 object keys.",
    )

    require(
        all(key.startswith(prefix) for key in keys),
        "Unexpected S3 object prefix.",
    )

    return set(keys)


def discover_checkpoints(callback, bucket, job_prefix, current_attempt):
    """Find completed checkpoints in earlier attempts."""
    candidates = []

    for attempt in range(1, current_attempt):
        attempt_prefix = f"{job_prefix}/attempt-{attempt}"
        train_prefix = f"{attempt_prefix}/train/"

        response = list_entries(
            callback,
            bucket,
            train_prefix,
            delimiter="/",
        )

        for entry in response.get("CommonPrefixes", []):
            prefix = entry["Prefix"]

            require(
                prefix.startswith(train_prefix),
                f"Unexpected checkpoint prefix: {prefix}",
            )

            name = prefix[len(train_prefix):].rstrip("/")

            match = re.fullmatch(
                r"checkpoint-([1-9][0-9]*)",
                name,
            )

            if match is None:
                continue

            keys = list_keys(
                callback,
                bucket,
                prefix,
            )

            if prefix + "_SUCCESS" not in keys:
                print(
                    f"Ignoring incomplete checkpoint: {prefix}",
                    flush=True,
                )
                continue

            candidates.append({
                "attempt": attempt,
                "step": int(match.group(1)),
                "name": name,
                "prefix": prefix.rstrip("/"),
                "attempt_prefix": attempt_prefix,
            })

    # Prefer the highest training step, then the latest attempt.
    return sorted(
        candidates,
        key=lambda item: (item["step"], item["attempt"]),
        reverse=True,
    )


def download_file(callback, bucket, key, destination):
    """Download a single object using the existing retry mechanism."""
    destination.parent.mkdir(parents=True, exist_ok=True)

    callback._run_aws_command([
        "aws", "s3", "cp",
        f"s3://{bucket}/{key}",
        str(destination),
        "--only-show-errors",
    ])

    require_file(destination)


def download_tree(callback, bucket, prefix, destination):
    """Restore a directory into an empty local destination."""
    destination.mkdir(parents=True, exist_ok=True)

    require(
        not any(destination.iterdir()),
        f"Restore destination is not empty: {destination}",
    )

    callback._run_aws_command([
        "aws", "s3", "sync",
        f"s3://{bucket}/{prefix.rstrip('/')}/",
        str(destination),
        "--only-show-errors",
    ])


def validate_setup_marker(marker, expected_uri, manifest_dir):
    """Bind the restored integrity manifests to the setup marker."""
    require_file(marker)

    content = marker.read_bytes().decode("utf-8")

    require(
        content.endswith("\n") and "\r" not in content,
        "Invalid setup completion marker format.",
    )

    lines = content.splitlines()

    require(
        len(lines) == 6,
        "Unexpected setup completion marker structure.",
    )

    require(
        lines[0] == "status=complete",
        "Setup is not marked as complete.",
    )

    require(
        re.fullmatch(
            r"completed_at=\d{4}-\d{2}-\d{2}"
            r"T\d{2}:\d{2}:\d{2}Z",
            lines[1],
        ) is not None,
        "Invalid setup completion timestamp.",
    )

    require(
        lines[2] == f"s3_destination={expected_uri}",
        "Setup completion destination mismatch.",
    )

    for filename, line in zip(MANIFEST_FILES, lines[3:]):
        manifest = manifest_dir / filename

        require_file(manifest)

        digest = hashlib.sha256(
            manifest.read_bytes()
        ).hexdigest()

        require(
            line == f"{digest}  {filename}",
            f"Setup manifest checksum mismatch: {filename}",
        )

    print("Setup completion marker validated.", flush=True)


def restore_setup(
    callback,
    bucket,
    candidate,
    data_dir,
    poses_dir,
    output_dir,
    manifest_dir,
    integrity_script,
):
    """Restore the original setup without regenerating training data."""
    prefix = candidate["attempt_prefix"]

    expected_uri = f"s3://{bucket}/{prefix}"

    marker = manifest_dir / "_SETUP_SUCCESS"

    download_file(
        callback,
        bucket,
        f"{prefix}/_SETUP_SUCCESS",
        marker,
    )

    for filename in MANIFEST_FILES:
        download_file(
            callback,
            bucket,
            f"{prefix}/integrity/{filename}",
            manifest_dir / filename,
        )

    validate_setup_marker(
        marker,
        expected_uri,
        manifest_dir,
    )

    for filename in METADATA_FILES:
        download_file(
            callback,
            bucket,
            f"{prefix}/metadata/{filename}",
            data_dir / filename,
        )

    download_file(
        callback,
        bucket,
        f"{prefix}/config.yaml",
        output_dir / "config.yaml",
    )

    download_tree(
        callback,
        bucket,
        f"{prefix}/setup",
        output_dir / "setup",
    )

    # Reuse the original integrity implementation to verify
    # every pose, metadata file and setup artifact.
    subprocess.run([
        "bash",
        str(integrity_script),
        "verify",
        str(data_dir),
        str(poses_dir),
        str(output_dir),
        str(manifest_dir),
    ], check=True)

    subprocess.run([
        "python",
        "signwriting_transcription/validate_setup.py",
        "--config",
        str(output_dir / "config.yaml"),
        "--actors",
        str(output_dir / "setup/actors_paths.yaml"),
    ], check=True)

    print("Original training setup restored.", flush=True)


def restore_checkpoint(callback, bucket, candidate, train_dir):
    """Restore and validate a complete numeric checkpoint."""
    destination = train_dir / candidate["name"]

    download_tree(
        callback,
        bucket,
        candidate["prefix"],
        destination,
    )

    marker_path = destination / "_SUCCESS"

    require_file(marker_path)

    marker = callback._parse_checkpoint_marker(
        marker_path.read_bytes().decode("utf-8"),
        candidate["name"],
    )

    require(
        marker["global_step"] == candidate["step"],
        "Restored checkpoint step mismatch.",
    )

    callback._validate_checkpoint_manifest(
        destination,
        marker["manifest_sha256"],
    )

    for filename in REQUIRED_CHECKPOINT_FILES:
        require_file(destination / filename)

    callback._validate_model_weights(destination)

    state = callback._validate_trainer_state(
        destination,
        candidate["step"],
    )

    callback._validate_early_stopping_state(
        state,
        callback.early_stopping_patience,
        callback.early_stopping_threshold,
    )

    print(
        f"Verified checkpoint restored: {destination}",
        flush=True,
    )

    return destination, state


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--poses-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--integrity-script", type=Path, required=True)
    parser.add_argument("--selection-file", type=Path, required=True)

    args = parser.parse_args()

    bucket, job_prefix, current_attempt = parse_run_uri()

    require(
        not args.selection_file.exists(),
        "Checkpoint selection file already exists.",
    )

    for directory in (
        args.data_dir,
        args.poses_dir,
        args.output_dir,
        args.manifest_dir,
    ):
        require(
            directory.is_dir(),
            f"Missing local directory: {directory}",
        )

    require(
        not any(args.output_dir.iterdir()),
        "Training output directory is not empty.",
    )

    require(
        not any(args.manifest_dir.iterdir()),
        "Integrity directory is not empty.",
    )

    # The current training configuration uses patience 20
    # and the default early stopping threshold of zero.
    callback = S3CheckpointCallback(
        early_stopping_patience=20,
        early_stopping_threshold=0.0,
    )

    candidates = discover_checkpoints(
        callback,
        bucket,
        job_prefix,
        current_attempt,
    )

    if not candidates:
        print(
            "No completed checkpoint found. "
            "Fresh training is required.",
            flush=True,
        )

        args.selection_file.write_text(
            "FRESH\n",
            encoding="utf-8",
        )

        return

    selected = candidates[0]

    print(
        f"Selected checkpoint: {selected['name']}, "
        f"attempt={selected['attempt']}",
        flush=True,
    )

    restore_setup(
        callback,
        bucket,
        selected,
        args.data_dir,
        args.poses_dir,
        args.output_dir,
        args.manifest_dir,
        args.integrity_script,
    )

    config = yaml.safe_load(
        (args.output_dir / "config.yaml").read_text(
            encoding="utf-8"
        )
    )

    training = config["training"]

    require(
        training["early_stopping_patience"]
        == callback.early_stopping_patience,
        "Restored early stopping configuration mismatch.",
    )

    require(
        training.get("restore_callback_states_from_checkpoint")
        is True,
        "Callback state restoration must be enabled.",
    )

    require(
        training.get("ignore_data_skip") is False,
        "Training data skipping must be enabled on resume.",
    )

    train_dir = args.output_dir / "train"

    train_dir.mkdir(parents=True, exist_ok=True)

    checkpoint, state = restore_checkpoint(
        callback,
        bucket,
        selected,
        train_dir,
    )

    best_path = state["best_model_checkpoint"]

    if best_path is not None:
        best_name = Path(best_path).name

        if best_name != selected["name"]:
            best_candidates = [
                candidate
                for candidate in candidates
                if candidate["name"] == best_name
                and candidate["attempt"] <= selected["attempt"]
            ]

            require(
                bool(best_candidates),
                f"Best checkpoint is missing: {best_name}",
            )

            best_candidate = best_candidates[0]

            # Ensure the best checkpoint belongs to the same
            # original dataset and setup.
            for filename in MANIFEST_FILES:
                comparison = (
                    args.manifest_dir
                    / f"best-{filename}"
                )

                download_file(
                    callback,
                    bucket,
                    f"{best_candidate['attempt_prefix']}"
                    f"/integrity/{filename}",
                    comparison,
                )

                require(
                    comparison.read_bytes()
                    == (args.manifest_dir / filename).read_bytes(),
                    f"Best checkpoint setup mismatch: {filename}",
                )

                comparison.unlink()

            restore_checkpoint(
                callback,
                bucket,
                best_candidate,
                train_dir,
            )

        require(
            Path(best_path).is_dir(),
            "Restored best model directory is missing.",
        )

    # Publish the selection only after successful restoration.
    args.selection_file.write_text(
        str(checkpoint.resolve()) + "\n",
        encoding="utf-8",
    )

    print(
        "ALL CHECKPOINT RESTORATION CHECKS PASSED",
        flush=True,
    )


if __name__ == "__main__":
    main()
