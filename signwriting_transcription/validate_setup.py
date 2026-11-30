import argparse
from pathlib import Path

import yaml


def validate_setup(config_path, actors_path):
    """Validate generated training artifacts and configuration paths."""

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    with actors_path.open("r", encoding="utf-8") as file:
        actors = yaml.safe_load(file)

    required_artifacts = {
        "processor_name_or_path": "processor",
        "dataset_dir": "data",
        "model_name_or_path": "model",
    }

    print("\n=== Validating setup artifacts ===")

    for key, section in required_artifacts.items():
        actor_value = actors.get(key)
        config_value = config.get(section, {}).get(key)

        if not actor_value:
            raise ValueError(f"Missing artifact path: {key}")

        if not config_value:
            raise ValueError(
                f"Missing configuration value: {section}.{key}"
            )

        actor_dir = Path(actor_value).expanduser().resolve()
        config_dir = Path(config_value).expanduser().resolve()

        if actor_dir != config_dir:
            raise ValueError(
                f"Artifact path mismatch for {key}: "
                f"{actor_dir} != {config_dir}"
            )

        if not actor_dir.is_dir():
            raise FileNotFoundError(
                f"Artifact directory does not exist: {actor_dir}"
            )

        if not any(actor_dir.iterdir()):
            raise ValueError(
                f"Artifact directory is empty: {actor_dir}"
            )

        print(f"OK: {key}")
        print(f"    {actor_dir}")

    print("\nALL SETUP ARTIFACT CHECKS PASSED")


def main():
    parser = argparse.ArgumentParser(
        description="Validate MultiModalHugs setup artifacts."
    )

    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--actors", type=Path, required=True)

    args = parser.parse_args()

    validate_setup(args.config, args.actors)


if __name__ == "__main__":
    main()
