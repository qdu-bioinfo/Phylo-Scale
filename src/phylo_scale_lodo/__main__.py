import argparse
import json
import subprocess
from pathlib import Path

from .workflow import PROTOCOLS, run, validate_prepared


def build_parser():
    parser = argparse.ArgumentParser(description="Run the IBD and CRC Phylo-Scale LODO protocols")
    datasets = parser.add_subparsers(dest="dataset", required=True)
    for name, protocol in PROTOCOLS.items():
        dataset = datasets.add_parser(name)
        commands = dataset.add_subparsers(dest="command", required=True)
        prepare = commands.add_parser("prepare", help="Prepare the dataset-specific inputs")
        if name == "ibd":
            prepare.add_argument("--aligned-counts-dir", type=Path, required=True)
        else:
            prepare.add_argument("--biom", type=Path, required=True)
            prepare.add_argument("--metadata", type=Path, required=True)
            prepare.add_argument("--official-splits", type=Path, required=True)
        prepare.add_argument("--tree", type=Path, required=True)
        prepare.add_argument("--output-dir", type=Path, required=True)

        for command in ("validate", "train"):
            stage = commands.add_parser(command)
            stage.add_argument("--prepared-dir", type=Path, required=True)
            if command == "train":
                stage.add_argument("--run-dir", type=Path, required=True)
                stage.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
                stage.add_argument("--batch-size", type=int, default=32)
                stage.add_argument("--epochs", type=int, default=100)
                stage.add_argument("--patience", type=int, default=protocol.patience)
                stage.add_argument("--folds", type=int, nargs="+", help="Run only the given outer folds")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    protocol = PROTOCOLS[args.dataset]
    try:
        if args.command == "prepare":
            if args.dataset == "ibd":
                from .ibd.prepare import prepare

                prepare(args.aligned_counts_dir.resolve(), args.tree.resolve(), args.output_dir.resolve())
            else:
                from .crc.prepare import parse_args, prepare

                prepare(parse_args([
                    "--biom_file", str(args.biom), "--metadata_file", str(args.metadata),
                    "--lodo_dir", str(args.official_splits), "--tree_file", str(args.tree),
                    "--output_dir", str(args.output_dir), "--device", "cpu",
                ]))
            data_dir = args.output_dir
        elif args.command == "validate":
            data_dir = args.prepared_dir
        else:
            summary = run(
                protocol, args.prepared_dir, args.run_dir, args.device,
                args.batch_size, args.epochs, args.patience, args.folds,
            )
            print(json.dumps(summary, indent=2))
            return
        folds = validate_prepared(data_dir, protocol)
        print(f"{args.dataset.upper()}: {sum(map(len, folds.values()))} samples, {len(folds)} validated folds")
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"LODO error: {error}\n")


if __name__ == "__main__":
    main()
