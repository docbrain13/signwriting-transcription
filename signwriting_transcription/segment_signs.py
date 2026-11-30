
import argparse
from collections import Counter
from csv import DictReader, DictWriter
from pathlib import Path

from pose_format import Pose
from sign_language_segmentation.bin import segment_pose
from tqdm import tqdm

class SegmentQualityError(ValueError):
    """Segment does not meet augmentation quality requirements."""

def get_segmented_datum(datum, poses_dir: Path):
    file_path = poses_dir / datum["pose"]

    with open(file_path, "rb") as f:
        pose = Pose.read(f)

    eaf, _ = segment_pose(pose)
    sign_annotations = eaf.get_annotation_data_for_tier("SIGN")

    if not sign_annotations:
        raise ValueError(
            f"No sign annotations found for {datum['pose']}"
        )

    original_start = int(datum["start"])
    original_end = int(datum["end"])

    new_start = int(sign_annotations[0][0])
    new_end = int(sign_annotations[-1][1])

    # Validate segment boundaries
    if not original_start <= new_start < new_end <= original_end:
        raise ValueError(
            f"Invalid segment boundaries: {new_start}-{new_end}"
        )

    # Do not duplicate the original sample
    if new_start == original_start and new_end == original_end:
        return None

    # Quality filters for augmented training samples
    original_duration = original_end - original_start
    segment_duration = new_end - new_start

    min_segment_duration = 500  # milliseconds
    min_retained_ratio = 0.20

    if (
            segment_duration < min_segment_duration
            or segment_duration / original_duration < min_retained_ratio
    ):
        raise SegmentQualityError(
            f"Segment rejected by quality filter: "
            f"{segment_duration} ms, "
            f"{segment_duration / original_duration:.1%} "
            f"of original duration"
        )

    new_datum = datum.copy()
    new_datum["start"] = str(new_start)
    new_datum["end"] = str(new_end)

    return new_datum


def augmented_data(data, poses_dir: Path, stats):
    for datum in tqdm(data, desc="Segmenting signs"):

        # Always preserve the original sample
        yield datum
        stats["original"] += 1

        # Augment training data only
        if datum["split"] != "train":
            continue

        if int(datum["start"]) != 0:
            continue

        if int(datum["end"]) >= 10000:
            continue

        stats["eligible"] += 1

        try:
            segmented = get_segmented_datum(datum, poses_dir)

            if segmented is None:
                stats["identical"] += 1
                continue

            yield segmented
            stats["augmented"] += 1

        except SegmentQualityError as e:
            stats["quality_rejected"] += 1
            print(
                f"Quality filter rejected {datum['pose']}: {e}",
                flush=True,
            )

        except Exception as e:
            stats["skipped"] += 1
            print(
                f"Skipping augmentation for {datum['pose']}: {e}",
                flush=True,
            )


def datum_index(datum):
    return tuple(sorted(datum.items()))


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()

    with open(args.input, encoding="utf-8", newline="") as f:
        reader = DictReader(f)
        fieldnames = reader.fieldnames
        data = list(reader)

    if not data:
        raise ValueError("Input dataset is empty")

    stats = Counter()
    input_counts = Counter(d["split"] for d in data)
    output_counts = Counter()
    seen = set()

    print("\nInput dataset:")
    for split, count in sorted(input_counts.items()):
        print(f"  {split}: {count}")

    args.output.parent.mkdir(parents=True, exist_ok=True)

    temp_output = args.output.with_suffix(
        args.output.suffix + ".tmp"
    )

    try:
        with open(
            temp_output,
            "w",
            encoding="utf-8",
            newline="",
        ) as f:
            writer = DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for datum in augmented_data(data, args.poses, stats):
                key = datum_index(datum)

                if key in seen:
                    stats["duplicates"] += 1
                    continue

                seen.add(key)
                writer.writerow(datum)
                output_counts[datum["split"]] += 1

        # Validation and test datasets must remain unchanged
        for split in ("dev", "test"):
            if output_counts[split] != input_counts[split]:
                raise ValueError(
                    f"Unexpected change in {split} dataset size"
                )

        temp_output.replace(args.output)

    finally:
        if temp_output.exists():
            temp_output.unlink()

    print("\nAugmentation statistics:")
    print(f"  Original samples: {stats['original']}")
    print(f"  Eligible training samples: {stats['eligible']}")
    print(f"  Augmented samples: {stats['augmented']}")
    print(f"  Identical segments skipped: {stats['identical']}")
    print(f"  Quality filter rejections: {stats['quality_rejected']}")
    print(f"  Failed segmentations: {stats['skipped']}")
    print(f"  Duplicate rows removed: {stats['duplicates']}")

    print("\nFinal dataset:")
    for split, count in sorted(output_counts.items()):
        print(f"  {split}: {count}")

    print(f"  Total: {sum(output_counts.values())}")
    print(f"\nDataset saved to: {args.output}")


if __name__ == "__main__":
    main()
