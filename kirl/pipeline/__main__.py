"""Run a Hydra task recipe or rebuild a completed run's reports."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("recipe", type=Path)
    run.add_argument("overrides", nargs="*")
    report = commands.add_parser("report")
    report.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "report":
        from .artifacts import build_run_report

        print(build_run_report(args.directory))
        return
    from hydra import compose, initialize_config_dir

    from .train import run_task

    recipe = args.recipe.resolve()
    with initialize_config_dir(version_base="1.3", config_dir=str(recipe.parent)):
        task = compose(config_name=recipe.stem, overrides=args.overrides)
    print(run_task(task))


if __name__ == "__main__":
    main()
