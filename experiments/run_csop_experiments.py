"""List, validate, and run explicitly selected CSOP TDS experiments.

Examples from the repository root::

    python -m experiments.run_csop_experiments pilot --output-root /tmp/csop-pilot
    python -m experiments.run_csop_experiments validate \
        --graph amazon --size 10 --samples 20
    python -m experiments.run_csop_experiments run \
        --graph amazon --size 10 --samples 100
    python -m experiments.run_csop_experiments run \
        --graph amazon --all-sizes --samples 100
    python -m experiments.run_csop_experiments run --all --samples 100

The ``--all`` option is required to execute the full graph-by-size batch.
"""

import argparse
from collections.abc import Sequence
import math
from pathlib import Path
import sys

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.application.csop_experiment_runner import (
    run_experiment_batch,
    run_graph_transfer_experiment,
)
from src.experiments.csop_presets import (
    AVAILABLE_NODE_FEATURES,
    SUPPORTED_DATASETS,
    SUPPORTED_SUBGRAPH_SIZES,
    build_csop_configs,
)
from src.experiments.config import ExperimentConfig
from src.experiments.database import ExperimentDatabase
from src.model.lightgbm_model import LightGBMModel


# _PROJECT_ROOT = Path(__file__).resolve().parents[1]
_PILOT_SAMPLE_COUNT = 20
_PILOT_SIZE = 10
_PILOT_DATASETS = ("amazon", "citeseer")


def _add_selection_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--graph",
        dest="graphs",
        action="append",
        choices=SUPPORTED_DATASETS,
        help="Select a graph; repeat to select multiple graphs.",
    )
    parser.add_argument(
        "--size",
        dest="sizes",
        action="append",
        type=int,
        choices=SUPPORTED_SUBGRAPH_SIZES,
        help="Select a target size; repeat to select multiple sizes.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Select all supported graph and target-size combinations.",
    )
    parser.add_argument(
        "--all-sizes",
        action="store_true",
        help="Select every supported size for the explicitly selected graph(s).",
    )


def _add_run_arguments(
    parser: argparse.ArgumentParser,
    *,
    include_split_options: bool = True,
    include_sample_cache: bool = True,
) -> None:
    parser.add_argument("--samples", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-attempts", type=int, default=5_000)
    parser.add_argument("--output-root", type=Path)
    if include_sample_cache:
        parser.add_argument(
            "--sample-cache-root",
            type=Path,
            help=(
                "Directory containing experiments.sqlite3 with reusable "
                "candidate samples. Sample tables are copied into the new "
                "output database; experiment results stay under --output-root."
            ),
        )
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--min-child-samples", type=int, default=20)
    parser.add_argument("--model-jobs", type=int, default=1)
    if include_split_options:
        parser.add_argument(
            "--folds",
            type=int,
            default=5,
            help="Number of folds used for evaluation (default: 5).",
        )
        parser.add_argument(
            "--no-tuning",
            action="store_true",
            help=(
                "Disable hyperparameter search with fixed_size_bands and "
                "use the configured model values directly."
            ),
        )
        parser.add_argument(
            "--test-ratio",
            type=float,
            default=0.2,
            help="Fraction held out for final testing (default: 0.2).",
        )
        parser.add_argument(
            "--split-strategy",
            choices=(
                "random",
                "stratified_kfold",
                "time_series_size",
                "fixed_size_bands",
            ),
            default="stratified_kfold",
            help=(
                "Use a random train/validation split, stratified folds, or "
                "forward folds by ordered subgraph size, or fixed train/"
                "validation/test size bands (10-320, 330-400, 410-500)."
            ),
        )
        parser.add_argument(
            "--validation-size",
            type=float,
            default=0.25,
            help=(
                "Fraction of development data used for validation with the "
                "random split (default: 0.25)."
            ),
        )
    feature_group = parser.add_mutually_exclusive_group()
    feature_group.add_argument(
        "--node-feature",
        dest="node_features",
        action="append",
        choices=AVAILABLE_NODE_FEATURES,
        help=(
            "Add a node feature; repeat to select a subset. Defaults to "
            "degree when no feature option is given."
        ),
    )
    feature_group.add_argument(
        "--no-node-features",
        action="store_true",
        help="Use only graph-size and candidate-size features.",
    )
    parser.add_argument(
        "--node-scope",
        choices=("local", "global"),
        default="local",
        help=(
            "Compute selected node features on each candidate (local) or "
            "once on the full graph (global)."
        ),
    )


def _output_paths(root: Path) -> dict[str, str]:
    resolved_root = root.expanduser().resolve()
    return {
        "experiments_root": str(resolved_root / "runs"),
        "database_path": str(resolved_root / "experiments.sqlite3"),
        "report_path": str(resolved_root / "reports" / "experiments.xlsx"),
        "processed_root": str(resolved_root / "processed"),
    }


def _import_sample_cache(
    configs: Sequence[ExperimentConfig],
    sample_cache_root: Path | None,
) -> int | None:
    if sample_cache_root is None:
        return None
    if not configs:
        raise ValueError("Cannot import a sample cache without experiment configs.")

    source_database = (
        sample_cache_root.expanduser().resolve() / "experiments.sqlite3"
    )
    if not source_database.is_file():
        raise FileNotFoundError(
            f"No experiments.sqlite3 found under sample cache root: "
            f"{sample_cache_root}"
        )
    output_database = Path(configs[0].output["database_path"])
    with ExperimentDatabase(output_database) as database:
        sample_count = database.import_sample_cache(source_database)
    print(
        f"Imported reusable sample cache from {source_database}; "
        f"{sample_count} sample record(s) available in the results database.",
        flush=True,
    )
    return sample_count


def _selection(
    args: argparse.Namespace,
    *,
    default_all: bool = False,
    default_graphs: Sequence[str] | None = None,
    default_sizes: Sequence[int] | None = None,
) -> tuple[list[str], list[int]]:
    if args.all and (args.graphs or args.sizes or args.all_sizes):
        raise ValueError("--all cannot be combined with --graph, --size, or --all-sizes.")
    if args.all_sizes and args.sizes:
        raise ValueError("--all-sizes cannot be combined with --size.")

    if args.all:
        graphs = list(SUPPORTED_DATASETS)
        sizes = list(SUPPORTED_SUBGRAPH_SIZES)
    else:
        graphs = list(args.graphs or default_graphs or ())
        sizes = list(
            SUPPORTED_SUBGRAPH_SIZES
            if args.all_sizes
            else args.sizes or default_sizes or ()
        )
        if default_all:
            graphs = graphs or list(SUPPORTED_DATASETS)
            sizes = sizes or list(SUPPORTED_SUBGRAPH_SIZES)

    if not graphs:
        raise ValueError("Select at least one graph with --graph or --all.")
    if not sizes:
        raise ValueError("Select at least one target size with --size or --all.")
    if len(graphs) != len(set(graphs)):
        raise ValueError("Graph selections must not contain duplicates.")
    if len(sizes) != len(set(sizes)):
        raise ValueError("Target-size selections must not contain duplicates.")
    return graphs, sizes


def _model_parameters(args: argparse.Namespace) -> dict[str, int | float]:
    values = {
        "n_estimators": args.n_estimators,
        "learning_rate": args.learning_rate,
        "num_leaves": args.num_leaves,
        "min_child_samples": args.min_child_samples,
        "n_jobs": args.model_jobs,
        "verbosity": -1,
    }
    if values["n_estimators"] <= 0:
        raise ValueError("--n-estimators must be positive.")
    if not 0 < values["learning_rate"] <= 1:
        raise ValueError("--learning-rate must be greater than 0 and at most 1.")
    if values["num_leaves"] < 2:
        raise ValueError("--num-leaves must be at least 2.")
    if values["min_child_samples"] <= 0:
        raise ValueError("--min-child-samples must be positive.")
    if values["n_jobs"] == 0 or values["n_jobs"] < -1:
        raise ValueError("--model-jobs must be -1 or a positive integer.")
    return values


def _build_configs(
    *,
    graphs: Sequence[str],
    sizes: Sequence[int],
    samples: int,
    seed: int,
    max_attempts: int,
    output_root: Path,
    model_parameters: dict[str, int | float],
    node_features: Sequence[str] = ("degree",),
    node_scope: str = "local",
    folds: int = 5,
    test_ratio: float = 0.2,
    validation_size: float = 0.25,
    split_strategy: str = "stratified_kfold",
    tune_hyperparameters: bool = True,
) -> list[ExperimentConfig]:
    if not 0 <= seed <= 2**32 - 1:
        raise ValueError("--seed must be between 0 and 4294967295.")
    if samples < 2:
        raise ValueError(
            "--samples must be at least 2 for regression evaluation."
        )
    if folds < 2:
        raise ValueError("--folds must be at least 2.")
    if split_strategy in {"stratified_kfold", "fixed_size_bands"} and samples < folds:
        raise ValueError(
            "--samples must be at least --folds so every size is represented "
            "in each stratified validation fold."
        )
    if max_attempts <= 0:
        raise ValueError("--max-attempts must be positive.")
    if split_strategy == "time_series_size":
        ordered_sizes = sorted(sizes)
        if len(ordered_sizes) <= folds + 1:
            raise ValueError(
                "time_series_size needs at least one final test size group and "
                "more development size groups than folds."
            )
        if len({right - left for left, right in zip(ordered_sizes, ordered_sizes[1:])}) != 1:
            raise ValueError(
                "time_series_size requires equally spaced target sizes."
            )
    if split_strategy == "fixed_size_bands":
        if not any(size <= 320 for size in sizes):
            raise ValueError(
                "fixed_size_bands requires sizes in the train band (<=320)."
            )
        if not any(330 <= size <= 400 for size in sizes):
            raise ValueError(
                "fixed_size_bands requires sizes in the validation band (330-400)."
            )
        if not any(size >= 410 for size in sizes):
            raise ValueError(
                "fixed_size_bands requires sizes in the test band (>=410)."
            )
    return build_csop_configs(
        datasets=graphs,
        subgraph_sizes=sizes,
        sample_count=samples,
        seed=seed,
        max_attempts=max_attempts,
        model_hyperparameters=model_parameters,
        node_features=node_features,
        node_scope=node_scope,
        n_splits=folds,
        tune_hyperparameters=tune_hyperparameters,
        test_ratio=(None if split_strategy == "fixed_size_bands" else test_ratio),
        validation_size=(
            None if split_strategy != "random" else validation_size
        ),
        split_strategy=split_strategy,
        output_paths=_output_paths(output_root),
    )


def _validate_config(config: ExperimentConfig) -> tuple[int, int]:
    """Validate inputs without loading the potentially large graph into RAM."""
    graph_path = _PROJECT_ROOT / "data" / "raw" / str(config.graph.source)
    metadata_path = graph_path / "metadata"
    adjacency_path = graph_path / "adjlists"
    if not graph_path.is_dir():
        raise FileNotFoundError(f"Graph directory does not exist: {graph_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Graph metadata does not exist: {metadata_path}")
    if not adjacency_path.is_file() and not (graph_path / "adjlist").is_file():
        raise FileNotFoundError(f"Graph adjacency list is missing in {graph_path}")

    header = metadata_path.read_text(encoding="utf-8").split()
    if len(header) != 2:
        raise ValueError(f"Invalid graph metadata in {metadata_path}.")
    vertex_count, edge_count = (int(value) for value in header)
    target_size = config.subgraph_generation.parameters["subgraph_size"]
    if target_size > vertex_count:
        raise ValueError(
            f"Target size {target_size} exceeds {config.graph.source} "
            f"vertex count {vertex_count}."
        )

    sample_count = config.subgraph_generation.sample_count
    folds = config.dataset_split.parameters.get("n_splits", 5)
    test_ratio = config.dataset_split.test_ratio or 0.2
    minimum_samples_per_size = (
        folds
        if config.dataset_split.strategy == "fixed_size_bands"
        else math.ceil(folds / (1 - test_ratio))
    )
    if (
        config.dataset_split.strategy in {
            "stratified_kfold", "time_series_size", "fixed_size_bands"
        }
        and sample_count < minimum_samples_per_size
    ):
        raise ValueError(
            f"{config.graph.source} k={target_size}: samples ({sample_count}) "
            f"must be at least {minimum_samples_per_size} per size to reserve "
            "to form the configured stratified validation folds."
        )
    return vertex_count, edge_count


def _describe(config: ExperimentConfig, vertex_count: int, edge_count: int) -> str:
    return (
        f"{config.name}: graph={config.graph.source} "
        f"(V={vertex_count}, E={edge_count}), "
        f"k={config.subgraph_generation.parameters['subgraph_size']}, "
        f"samples={config.subgraph_generation.sample_count}, "
        f"seed={config.random_seed}, model={config.model.model_type}"
        f"{config.model.hyperparameters}, "
        f"split={config.dataset_split.strategy}"
        f"({config.dataset_split.parameters}), "
        f"features={config.features.feature_names}"
    )


def _run_configs(configs: Sequence[ExperimentConfig]) -> int:
    groups: dict[str, list[ExperimentConfig]] = {}
    for config in configs:
        groups.setdefault(config.graph.source, []).append(config)
    for index, (graph, graph_configs) in enumerate(groups.items(), start=1):
        sizes = sorted(
            config.subgraph_generation.parameters["subgraph_size"]
            for config in graph_configs
        )
        print(
            f"[{index}/{len(groups)}] Running one {graph} experiment "
            f"with one shared model across sizes {sizes}",
            flush=True,
        )
        experiment_id = run_experiment_batch(
            graph_configs,
            model_factory=lambda model_config: LightGBMModel(
                **model_config.hyperparameters
            ),
            model_serializer=lambda model: (
                model._estimator.booster_.model_to_string()
            ),
        )
        print(f"Completed {experiment_id}", flush=True)
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    for name in ("list", "validate", "run"):
        command_parser = subparsers.add_parser(name)
        _add_selection_arguments(command_parser)
        _add_run_arguments(command_parser)

    pilot_parser = subparsers.add_parser("pilot")
    pilot_parser.add_argument(
        "--graph",
        dest="graphs",
        action="append",
        choices=SUPPORTED_DATASETS,
        help="Select a graph; defaults to both Amazon and CiteSeer.",
    )
    _add_run_arguments(pilot_parser)

    transfer_parser = subparsers.add_parser(
        "transfer",
        help="Train on one graph and evaluate on a different graph.",
    )
    transfer_actions = transfer_parser.add_subparsers(
        dest="transfer_action", required=True
    )
    for action in ("list", "validate", "run"):
        action_parser = transfer_actions.add_parser(action)
        action_parser.add_argument(
            "--train-graph", required=True, choices=SUPPORTED_DATASETS
        )
        action_parser.add_argument(
            "--test-graph", required=True, choices=SUPPORTED_DATASETS
        )
        action_parser.add_argument(
            "--size",
            dest="sizes",
            action="append",
            type=int,
            choices=SUPPORTED_SUBGRAPH_SIZES,
        )
        action_parser.add_argument(
            "--all-sizes",
            action="store_true",
            help="Select sizes 10, 20, ..., 500.",
        )
        _add_run_arguments(
            action_parser,
            include_split_options=False,
            include_sample_cache=False,
        )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "transfer":
            if args.train_graph == args.test_graph:
                raise ValueError("--train-graph and --test-graph must differ.")
            if args.all_sizes and args.sizes:
                raise ValueError("--all-sizes cannot be combined with --size.")
            sizes = (
                list(SUPPORTED_SUBGRAPH_SIZES)
                if args.all_sizes
                else list(args.sizes or ())
            )
            if not sizes:
                raise ValueError("Select target sizes with --size or --all-sizes.")
            if len(sizes) != len(set(sizes)):
                raise ValueError("Target-size selections must not contain duplicates.")
            output_root = args.output_root or Path(
                f"experiments/csop-transfer-{args.train_graph}-to-{args.test_graph}"
            )
            node_features = (
                [] if args.no_node_features else args.node_features or ["degree"]
            )
            transfer_configs = _build_configs(
                graphs=[args.train_graph, args.test_graph],
                sizes=sizes,
                samples=args.samples if args.samples is not None else 100,
                seed=args.seed,
                max_attempts=args.max_attempts,
                output_root=output_root,
                model_parameters=_model_parameters(args),
                node_features=node_features,
                node_scope=args.node_scope,
                folds=5,
                split_strategy="stratified_kfold",
            )
            validated = [
                (config, *_validate_config(config))
                for config in transfer_configs
            ]
            if args.transfer_action in {"list", "validate"}:
                for config, vertex_count, edge_count in validated:
                    print(_describe(config, vertex_count, edge_count))
                verb = "listed" if args.transfer_action == "list" else "validated"
                print(
                    f"{len(transfer_configs)} graph/size configurations {verb}; "
                    "none executed. One model will train on "
                    f"{args.train_graph} and evaluate on unseen graph "
                    f"{args.test_graph}."
                )
                return 0
            experiment_id = run_graph_transfer_experiment(
                transfer_configs,
                train_graph=args.train_graph,
                test_graph=args.test_graph,
                model_factory=lambda model_config: LightGBMModel(
                    **model_config.hyperparameters
                ),
                model_serializer=lambda model: (
                    model._estimator.booster_.model_to_string()
                ),
            )
            print(f"Completed {experiment_id}", flush=True)
            return 0

        pilot = args.command == "pilot"
        if pilot:
            graphs = list(args.graphs or _PILOT_DATASETS)
            if len(graphs) != len(set(graphs)):
                raise ValueError("Graph selections must not contain duplicates.")
            sizes = [_PILOT_SIZE]
            samples = (
                args.samples
                if args.samples is not None
                else _PILOT_SAMPLE_COUNT
            )
            output_root = args.output_root or Path("experiments/csop-pilot")
        else:
            graphs, sizes = _selection(args, default_all=args.command == "list")
            samples = args.samples if args.samples is not None else 100
            output_root = args.output_root or Path("experiments/")
            if args.command == "run" and args.all is False and (
                not args.graphs or (not args.sizes and not args.all_sizes)
            ):
                raise ValueError(
                    "run requires explicit --graph and --size selections, "
                    "or --all for the full configured batch."
                )

        model_parameters = _model_parameters(args)
        node_features = (
            []
            if args.no_node_features
            else args.node_features or ["degree"]
        )
        configs = _build_configs(
            graphs=graphs,
            sizes=sizes,
            samples=samples,
            seed=args.seed,
            max_attempts=args.max_attempts,
            output_root=output_root,
            model_parameters=model_parameters,
            node_features=node_features,
            node_scope=args.node_scope,
            folds=args.folds,
            test_ratio=args.test_ratio,
            validation_size=args.validation_size,
            split_strategy=args.split_strategy,
            tune_hyperparameters=not args.no_tuning,
        )

        validated = []
        for config in configs:
            vertex_count, edge_count = _validate_config(config)
            validated.append((config, vertex_count, edge_count))

        if args.command in {"list", "validate"}:
            for config, vertex_count, edge_count in validated:
                print(_describe(config, vertex_count, edge_count))
            action = "validated" if args.command == "validate" else "listed"
            print(
                f"{len(configs)} experiment configuration(s) {action}; "
                f"none executed. They form "
                f"{len({config.graph.source for config in configs})} graph "
                "group(s) when run."
            )
            return 0

        if pilot:
            print("Validated pilot configurations; starting selected pilot runs.")
        _import_sample_cache(configs, args.sample_cache_root)
        return _run_configs(configs)
    except (FileNotFoundError, TypeError, ValueError) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    sys.exit(main())
