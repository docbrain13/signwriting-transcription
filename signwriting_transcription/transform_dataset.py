
import argparse
from pathlib import Path

import pandas as pd
from signwriting.formats.swu_to_fsw import swu2fsw


REQUIRED_COLUMNS = {
    "pose",
    "videoLanguage",
    "start",
    "end",
    "text",
    "split",
}

EXPECTED_SPLITS = ("train", "dev", "test")


def get_dataset_tokens(pose: str):
    if pose.startswith("dictio"):
        return ["__dictio__"]
    if pose.startswith("s2m"):
        return ["__sign2mint__"]
    if pose.startswith("ss"):
        return ["__signsuisse__"]
    if pose.startswith("fasl"):
        return ["__fleurs-asl__"]
    return []


def validate_dataset(df, poses_dir: Path):
    print("\nValidating input dataset...", flush=True)

    if df.empty:
        raise ValueError("Input dataset is empty")

    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    missing_values = df[list(REQUIRED_COLUMNS)].isna().sum().sum()

    if missing_values:
        raise ValueError(
            f"Dataset contains {missing_values} missing values"
        )

    for column in ("pose", "videoLanguage", "text", "split"):
        if df[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Empty values in column: {column}")

    actual_splits = set(df["split"].unique())

    if actual_splits != set(EXPECTED_SPLITS):
        raise ValueError(
            f"Unexpected dataset splits: {sorted(actual_splits)}"
        )

    duplicates = df.duplicated().sum()

    if duplicates:
        raise ValueError(
            f"Dataset contains {duplicates} duplicate rows"
        )

    for column in ("start", "end"):
        df[column] = pd.to_numeric(df[column], errors="raise")

        if not df[column].map(
            lambda value: float(value).is_integer()
        ).all():
            raise ValueError(
                f"Non-integer timestamps in column: {column}"
            )

        df[column] = df[column].astype("int64")

    invalid_intervals = df[
        (df["start"] < 0)
        | (df["end"] <= df["start"])
    ]

    if not invalid_intervals.empty:
        raise ValueError(
            f"Invalid time intervals: {len(invalid_intervals)}"
        )

    pose_splits = df.groupby("pose")["split"].nunique()
    overlapping_poses = pose_splits[pose_splits > 1]

    if not overlapping_poses.empty:
        raise ValueError(
            f"Pose files shared across splits: "
            f"{overlapping_poses.index.tolist()[:20]}"
        )

    if not poses_dir.is_dir():
        raise FileNotFoundError(
            f"Pose directory does not exist: {poses_dir}"
        )

    unique_poses = sorted(df["pose"].unique())

    missing_poses = [
        pose
        for pose in unique_poses
        if not (poses_dir / pose).is_file()
    ]

    if missing_poses:
        raise FileNotFoundError(
            f"Missing pose files: {len(missing_poses)}. "
            f"Examples: {missing_poses[:20]}"
        )

    print("Dataset validation successful")
    print(f"  Total samples: {len(df)}")
    print(f"  Unique pose files: {len(unique_poses)}")
    print("  Missing pose files: 0")
    print("  Duplicate rows: 0")
    print("  Invalid time intervals: 0")
    print("  Split overlaps: 0")

    for split in EXPECTED_SPLITS:
        count = (df["split"] == split).sum()
        print(f"  {split}: {count}")


def map_datum(row, poses_dir: Path):
    source_tokens = ["__pose__"] + get_dataset_tokens(
        row["pose"]
    )

    try:
        output = swu2fsw(row["text"])

        if not isinstance(output, str) or not output.strip():
            raise ValueError("Empty SignWriting conversion")

    except Exception as e:
        raise ValueError(
            f"SignWriting conversion failed for "
            f"{row['pose']}: {e}"
        ) from e

    return {
        "signal": str(poses_dir / row["pose"]),
        "signal_start": row["start"],
        "signal_end": row["end"],
        "encoder_prompt": " ".join(source_tokens),
        "decoder_prompt": f"__{row['videoLanguage']}__",
        "output": output,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input", type=Path, required=True
    )
    parser.add_argument(
        "--poses", type=Path, required=True
    )
    parser.add_argument(
        "--output", type=Path, required=True
    )

    args = parser.parse_args()

    print(f"Reading {args.input}", flush=True)

    df = pd.read_csv(args.input)

    validate_dataset(df, args.poses)

    args.output.parent.mkdir(
        parents=True, exist_ok=True
    )

    new_tokens = set()
    transformed_splits = {}

    # Convert and validate all splits before writing files.
    for split in EXPECTED_SPLITS:
        split_df = df[df["split"] == split]

        print(
            f"\nTransforming {split}: {len(split_df)} samples",
            flush=True,
        )

        transformed = pd.DataFrame(
            map_datum(row, args.poses)
            for _, row in split_df.iterrows()
        )

        if len(transformed) != len(split_df):
            raise ValueError(
                f"Unexpected sample count in {split}"
            )

        if transformed.isna().any().any():
            raise ValueError(
                f"Missing values after transforming {split}"
            )

        if transformed.duplicated().any():
            raise ValueError(
                f"Duplicate samples after transforming {split}"
            )

        transformed_splits[split] = transformed

        for field in ("encoder_prompt", "decoder_prompt"):
            for prompt in transformed[field]:
                new_tokens.update(prompt.split())

    # Write validated datasets.
    for split in EXPECTED_SPLITS:
        split_file = args.output.with_suffix(
            f".{split}.tsv"
        )

        temp_file = split_file.with_suffix(
            split_file.suffix + ".tmp"
        )

        print(f"Writing {split_file}", flush=True)

        try:
            transformed_splits[split].to_csv(
                temp_file,
                sep="\t",
                index=False,
                encoding="utf-8",
            )

            temp_file.replace(split_file)

        finally:
            if temp_file.exists():
                temp_file.unlink()

    tokens_file = args.output.with_suffix(".tokens.txt")

    temp_tokens_file = tokens_file.with_suffix(
        tokens_file.suffix + ".tmp"
    )

    print(f"Writing {tokens_file}", flush=True)

    try:
        with open(
            temp_tokens_file, "w", encoding="utf-8"
        ) as f:
            for token in sorted(new_tokens):
                f.write(f"{token}\n")

        temp_tokens_file.replace(tokens_file)

    finally:
        if temp_tokens_file.exists():
            temp_tokens_file.unlink()

    print("\nTransformation completed successfully")

    for split in EXPECTED_SPLITS:
        print(
            f"  {split}: {len(transformed_splits[split])}"
        )

    print(
        f"  Total: "
        f"{sum(len(d) for d in transformed_splits.values())}"
    )

    print(f"  Additional tokens: {len(new_tokens)}")

    for token in sorted(new_tokens):
        print(f"    {token}")


if __name__ == "__main__":
    main()
