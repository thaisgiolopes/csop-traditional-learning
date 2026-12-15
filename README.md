# CSOP Traditional Learning

Research project investigating the use of machine learning to predict objective-function values for  andidate solutions in the **Connected Subgraph Optimization Problem (CSOP)**.

The project uses structural graph features to estimate the objective value of candidate subgraphs. In the long term, these predictions may support graph optimization algorithms by reducing the number of expensive direct objective evaluations.

## Project Overview

The problem is not simply to predict a property of a single graph.

Given an input graph \(G\), the optimization problem considers multiple candidate subgraphs:

```text
Input graph G
│
├── Candidate subgraph S1
├── Candidate subgraph S2
├── Candidate subgraph S3
└── ...
```

Each candidate subgraph has an objective-function value. The machine learning model receives a representation of the input graph and a candidate subgraph, then predicts the objective value of that candidate:

$$
X(G, S) \rightarrow \widehat{f(S)}
$$

The first objective function implemented in the project is the **Triangle Densest Subgraph (TDS)** objective:

$$
TDS(S) = \frac{T(S)}{|V(S)|}
$$

where:

- \(T(S)\) is the number of triangles in candidate subgraph \(S\);
- \(|V(S)|\) is the number of vertices in \(S\).

The number of triangles is calculated using NetworkX:

```python
triangle_counts = nx.triangles(graph)
num_triangles = sum(triangle_counts.values()) // 3
```

The initial implementation is exploratory. Its primary goal is to validate the architecture and the complete data-processing pipeline before optimizing prediction quality.

---

## Current Status

The current implementation supports the following workflow:

```text
Raw graph instance
        ↓
Graph loading
        ↓
Candidate subgraph generation
        ↓
Feature extraction
        ↓
Feature pooling
        ↓
TDS objective calculation
        ↓
Dataset construction
        ↓
CSV persistence
        ↓
Dataset loading
        ↓
LightGBM training
        ↓
Prediction
        ↓
Evaluation
```

The current experiment is an integration experiment rather than a final machine learning benchmark.

At this stage:

- candidate subgraphs can be generated from random paths or by connected
        expansion to an exact target vertex count;
- only one graph instance is used by the integration experiment;
- the same dataset is used for training and prediction;
- no train/test split or cross-validation is performed;
- the results should not be interpreted as evidence of model generalization.

---

## Installation

Install the project dependencies from the repository root:

```bash
pip install -r `requirements.txt`
```

The main dependencies include:

- NetworkX for graph representation and subgraph generation;
- pandas and NumPy for tabular data processing;
- scikit-learn for regression metrics;
- LightGBM for model training;
- ONNXMLTools for converting LightGBM models to ONNX and ONNX Runtime for
  model validation and deployment;
- PyTorch Geometric for future graph-learning experiments;
- pytest for automated testing.

---

## Running the Integration Experiment

The complete exploratory pipeline can be executed with:

```bash
python `first_test.py`
```

The script performs the following steps:

1. loads the graph instance from `data/raw/graph_test`;
2. generates candidate connected subgraphs;
3. extracts global and local features;
4. applies pooling strategies to node-level features;
5. calculates the TDS value for each candidate subgraph;
6. builds and persists a tabular dataset;
7. reloads the persisted dataset;
8. trains a LightGBM regression model;
9. generates predictions;
10. calculates evaluation metrics.

The processed dataset is written to:

```text
`integration_test_graph.csv`
```

The experiment output is written to:

```text
`result_first_test.txt`
```

The integration experiment can also be used as an executable demonstration of the complete architecture.

Experiments select the strategy through `SubgraphGenerationConfig.method`.
For example, connected expansion uses `method="networkx_connected_expansion"`
and `parameters={"subgraph_size": 50}`; an optional
`parameters={"subgraph_size": 50, "max_attempts": 5000}` sets the bounded
generation-attempt limit.

---

## Input Graph Format

Each graph instance is stored in its own directory:

```text
instance/
├── metadata
└── adjlists
```

### Metadata

The `metadata` file contains two integers:

```text
number_of_vertices number_of_edges
```

For example:

```text
5 6
```

### Adjacency List

The `adjlists` file contains one line per vertex.

Each adjacency entry uses the format:

```text
neighbor_id,edge_id
```

Multiple entries are separated by spaces:

```text
1,0 3,1 5,2
```

The same edge identifier must appear in the adjacency lists of both endpoints of an undirected edge.

The `GraphLoader` validates:

- that the required files exist;
- that the number of adjacency-list lines matches the number of vertices;
- that vertex identifiers are valid;
- that self-loops are not present;
- that edge identifiers are consistent;
- that the number of loaded edges matches the metadata.

---

## Feature Representation

Features have two independent classifications.

### Feature Scope

The scope identifies which graph is used during computation.

#### Global features

Global features are calculated from the input graph and can be reused for all candidate subgraphs derived from that graph.

Examples:

```text
Input graph
│
└── Global feature
```

#### Local features

Local features are calculated independently for each candidate subgraph.

```text
Input graph
│
├── S1 → Local feature
├── S2 → Local feature
└── S3 → Local feature
```

### Feature Level

The structural level identifies the entities associated with the feature values:

- graph-level;
- node-level;
- edge-level.

These dimensions are independent. A feature can therefore be:

```text
Global + Graph-level
Global + Node-level
Global + Edge-level

Local + Graph-level
Local + Node-level
Local + Edge-level
```

Node-level and edge-level features can be converted into fixed-size feature vectors using pooling strategies.

---

## Features Currently Implemented

The current integration experiment uses the following features.

### Local graph-level features

- `num_vertices`: number of vertices in the candidate subgraph;
- `num_edges`: number of edges in the candidate subgraph.

### Local node-level feature

- `degree`: degree of each vertex in the candidate subgraph.

The local degree feature is transformed into the following pooled features:

```text
degree_mean
degree_max
degree_min
degree_std
```

Therefore, the current dataset contains these feature columns:

```text
num_vertices
num_edges
degree_mean
degree_max
degree_min
degree_std
```

The input graph's total vertex and edge counts remain in graph metadata and
reports, but they are not model inputs. `subgraph_size` is derived from the
candidate vertex count and used to group temporal folds; it is not duplicated
as a second model feature.

---

## Pooling Strategies

The current pooling strategies are:

- mean;
- maximum;
- minimum;
- standard deviation.

For example, a node-level degree representation:

```python
{
    0: 2,
    1: 3,
    2: 1
}
```

can be converted into graph-level values such as:

```text
degree_mean = 2.0
degree_max  = 3.0
degree_min  = 1.0
degree_std  = ...
```

This produces a fixed-size numerical representation suitable for regression models.

---

## Candidate Subgraph Generation

The current implementation uses
`NetworkXSubgraphGenerator`.

Candidate subgraphs are generated from random paths in the input graph:

- `num_subgraphs` controls the requested number of paths;
- `path_length` controls the maximum path length;
- `seed` makes the generation reproducible.

Each generated path is converted into a vertex set, and the induced subgraph is created using NetworkX.

Example configuration:

```python
subgraph_generator = NetworkXSubgraphGenerator(
    num_subgraphs=8,
    path_length=3,
    seed=42,
)
```

The generator returns connected candidate subgraphs whenever valid candidates can be produced.

Alternative subgraph-generation strategies can be added through the `SubgraphGenerator` abstraction without changing the dataset-building logic.

---

## Dataset Representation

Each candidate subgraph becomes one `Sample`.

A sample contains:

```text
graph_id
subgraph_id
features
target
```

Example:

```python
Sample(
    graph_id="graph_001",
    subgraph_id=3,
    features={
        "num_vertices": 5,
        "num_edges": 6,
        "degree_mean": 5.4,
        "degree_max": 9.0,
        "degree_min": 1.0,
        "degree_std": 2.1,
    },
    target=0.37,
)
```

The `target` is the true TDS value of the candidate subgraph.

The `Dataset` class converts ordered samples into:

- a feature matrix `X`;
- a target vector `y`;
- graph identifiers;
- subgraph identifiers;
- the original samples.

The dataset validates that:

- at least one sample exists;
- all samples have the same feature schema;
- all feature values are numerical and finite;
- all target values are numerical and finite.

---

## Processed CSV Format

The persisted dataset contains metadata, feature columns, and the target:

```text
graph_id,subgraph_id,num_vertices,num_edges,degree_mean,degree_max,degree_min,degree_std,target
```

Example:

```text
integration_test_graph,0,3,2,1.3333333333333333,2.0,1.0,0.4714045207910317,0.0
integration_test_graph,1,4,4,2.0,3.0,1.0,0.7071067811865476,0.25
```

The `DatasetLoader` reconstructs `Sample` objects from the CSV without loading the original graph or recalculating features.

---

## Machine Learning Model

The current model is `LightGBMModel`, an adapter around LightGBM's scikit-learn-compatible `LGBMRegressor`.

Example configuration:

```python
model = LightGBMModel(
    n_estimators=5,
    learning_rate=0.1,
    num_leaves=5,
    min_child_samples=1,
    verbosity=-1,
    random_state=42,
)
```

The model receives the prepared feature matrix and target vector:

```text
Dataset.X → model.fit(...)
Dataset.X → model.predict(...)
```

Feature extraction, preprocessing, dataset splitting, and evaluation are handled outside the model class.

---

## Evaluation

The evaluation pipeline currently calculates:

- **MAE**: Mean Absolute Error;
- **RMSE**: Root Mean Squared Error;
- **R²**: coefficient of determination.

The result is represented by `EvaluationResult` and includes:

```text
mae
rmse
r2
num_samples
```

Example:

```text
Evaluation metrics:
MAE: ...
RMSE: ...
R2: ...
```

### Evaluation limitation

The current integration experiment trains and evaluates the model on the same dataset. This is intentional for the initial architecture validation, but it does not provide a reliable estimate of performance on unseen data.

Future experiments should include:

- separate training and test datasets;
- validation across different graph instances;
- cross-validation;
- evaluation of ranking quality among candidate subgraphs;
- comparison with direct objective-function evaluations.

---

## Project Structure

```text
.
├── data/
│   ├── processed/
│   │   └── `integration_test_graph.csv`
│   └── raw/
│       └── graph_test/
│           ├── adjlists
│           └── metadata
├── docs/
│   └── `architecture.md`
├── experiments/
│   ├── `first_test.py`
│   └── results/
│       └── `result_first_test.txt`
├── src/
│   ├── dataset/
│   │   ├── `builder.py`
│   │   ├── `dataset.py`
│   │   ├── loader.py
│   │   └── `sample.py`
│   ├── evaluation/
│   │   ├── `evaluator.py`
│   │   ├── `metrics.py`
│   │   └── `result.py`
│   ├── features/
│   │   ├── base.py
│   │   ├── `engine.py`
│   │   ├── `graph_features.py`
│   │   ├── `node_features.py`
│   │   └── `pooling.py`
│   ├── graph/
│   │   ├── graph.py
│   │   └── loader.py
│   ├── model/
│   │   ├── base.py
│   │   ├── `lightgbm_model.py`
│   │   └── predictor.py
│   ├── objectives/
│   │   ├── base.py
│   │   └── `tds.py`
│   ├── pipeline/
│   │   ├── `dataset_pipeline.py`
│   │   ├── `prediction_pipeline.py`
│   │   └── `training_pipeline.py`
│   └── subgraphs/
│       ├── base.py
│       └── `networkx_generator.py`
├── tests/
├── `README.md`
├── `requirements.txt`
└── ...
```

Detailed architectural decisions are documented in [docs/architecture.md](docs/architecture.md).

---

## Module Responsibilities

| Module | Responsibility |
| --- | --- |
| `graph` | Graph representation and input-file loading |
| `features` | Feature definitions, feature extraction, and pooling |
| `subgraphs` | Candidate subgraph generation |
| `objectives` | Objective-function implementations |
| `dataset` | Samples, dataset construction, and CSV loading |
| `model` | Generic model interfaces, LightGBM, and prediction |
| `evaluation` | Regression metrics and evaluation results |
| `pipeline` | High-level orchestration of the complete workflow |

The main components are intentionally independent:

```text
GraphLoader
    ↓
Graph
    ├── FeatureEngine
    ├── SubgraphGenerator
    └── ObjectiveFunction
             ↓
       DatasetBuilder
             ↓
          Dataset
             ↓
       TrainingPipeline
             ↓
          Model
             ↓
     PredictionPipeline
             ↓
        Evaluation
```

---

## Design Principles

The architecture emphasizes:

- **Modularity**: each component has a focused responsibility;
- **Low coupling**: components communicate through explicit interfaces;
- **Experimentability**: features, pooling, generators, objectives, and models
  can be replaced independently;
- **Reusability**: global features can be cached and reused;
- **Extensibility**: new feature levels, objectives, models, and generation
  strategies can be added;
- **Separation of concerns**: dataset construction, training, prediction, and
  evaluation are separate stages.

The project primarily uses the Strategy pattern through abstractions such as:

- `Feature`;
- `Pooling`;
- `SubgraphGenerator`;
- `ObjectiveFunction`;
- `Model`.

---

## Testing

The project includes automated tests for:

- graph representation and loading;
- dataset construction and loading;
- feature extraction;
- feature-engine caching;
- pooling strategies;
- candidate subgraph generation;
- TDS calculation;
- LightGBM training;
- prediction;
- evaluation;
- pipeline integration.

Run the complete test suite with:

```bash
pytest -v
```

The main test files include:

```text
tests/
├── `test_builder.py`
├── test_dataset.py
├── test_dataset_loader.py
├── `test_engine.py`
├── test_evaluator.py
├── test_features.py
├── test_graph.py
├── test_graph_loader.py
├── test_integration.py
├── test_lightgbm_model.py
├── test_networkx_generator.py
├── test_pooling.py
├── `test_predictor.py`
├── test_sample.py
└── test_tds.py
```

---

## Controlled Graph Experiments

`experiments.run_csop_experiments` builds configurations from the existing CSOP presets. It supports Amazon, CiteSeer, and Patents, target sizes from 10 through 500 vertices in steps of 10, configurable candidate counts and seeds, and LightGBM settings. For a selected graph, all selected sizes form one experiment. Random splitting uses random holdouts, `stratified_kfold` uses a stratified 20% final test set, and `time_series_size` reserves the latest size groups as its final test set before running forward folds on earlier development sizes. Each fold records training and validation metrics, then the selected development model is evaluated once on the untouched test set. After recording those metrics, the deployable model is refit on the complete labeled dataset. The workbook records train, validation, and test predictions with their split labels. `--test-ratio` changes the held-out fraction. `--split-strategy random` runs a random train/validation/test split, with `--validation-size` controlling validation within the development portion. Candidate size is fold-grouping metadata, not a duplicate feature. `list` and `validate` do not run experiments.

### Building a shareable ONNX model

For a deployment model from an existing candidate run, use the focused model
builder. It selects LightGBM hyperparameters on forward folds, evaluates on
the largest size groups, then refits on all available labels before export:

```bash
python -m experiments.export_tds_model \
  --experiment-root experiments/runs/EXP_20261111_307605b45817 \
  --output-dir models/tds-amazon-onnx \
  --folds 5 --test-ratio 0.2 --seed 42
```

The TDS builder uses scikit-learn's `GridSearchCV` to evaluate all 144
combinations in its fixed grid. The grid
covers `n_estimators` (100, 200, 350, 500), `learning_rate` (0.035, 0.05,
0.075), `num_leaves` (11, 15, 23, 31), and `min_child_samples` (10, 20, 30);
other LightGBM settings stay at their baseline values.

The output directory contains `model.onnx`, the native LightGBM model,
`model_manifest.json`, and evaluation metrics. The sibling ZIP file is the
shareable package for inference. Its manifest defines the six-column `float32`
input order; use it as-is in the search pipeline and do not calculate the TDS
target while scoring candidates.

Run the 20-sample size-10 pilot for both datasets:

```bash
python -m experiments.run_csop_experiments pilot --output-root /tmp/csop-pilot
```

List or validate the full configured batch without executing it:

```bash
python -m experiments.run_csop_experiments list --all --samples 100
python -m experiments.run_csop_experiments validate --all --samples 100
```

Run one experiment, a selected subset, or the explicitly requested full batch:

```bash
python -m experiments.run_csop_experiments run --graph amazon --size 10 --samples 100 --seed 42
python -m experiments.run_csop_experiments run --graph amazon --size 10 --size 20 --samples 100 --seed 42
python -m experiments.run_csop_experiments run --graph amazon --all-sizes --samples 100 --seed 42
python -m experiments.run_csop_experiments run --all --samples 100 --seed 42
```

Measure generalization to larger sizes on one graph using forward folds:

```bash
python -m experiments.run_csop_experiments validate --graph amazon \
  --all-sizes --samples 100 --seed 42 \
  --split-strategy time_series_size --folds 5
python -m experiments.run_csop_experiments run --graph amazon \
  --all-sizes --samples 100 --seed 42 \
  --split-strategy time_series_size --folds 5
```

Use fixed size bands with five nonrepeating, stratified validation folds:

```bash
python -m experiments.run_csop_experiments run --graph amazon \
  --all-sizes --samples 100 --seed 42 \
  --split-strategy fixed_size_bands --folds 5
```

Run the same split without searching, using the supplied model values directly,
by adding `--no-tuning`.

This keeps sizes 10-320 for training and 330-400 for validation, partitioning
each validation size across the five folds so every validation sample is used
once. The runner uses scikit-learn's `GridSearchCV` to evaluate all 81
combinations of four parameters
(`n_estimators`, `learning_rate`, `num_leaves`, and `min_child_samples`), using
the configured values and their half/double neighbors, ranks candidates by mean validation RMSE
(breaking ties by lower fold-to-fold RMSE deviation), and refits the winner on
sizes 10-400. It evaluates that model once on the isolated 410-500 test band.
The candidate comparison is saved as `tuning_results.json`; the selected
hyperparameters are also recorded in `metrics.json` and the model manifest.

To read previously sampled candidates from one directory while saving the new
run elsewhere, pass `--sample-cache-root`. The cache directory must contain
`experiments.sqlite3`; only its candidate-sample tables are copied into the new
results database, leaving the source cache unchanged. For example:

```bash
python -m experiments.run_csop_experiments run --graph amazon \
  --all-sizes --samples 100 --seed 42 \
  --split-strategy fixed_size_bands --folds 5 \
  --sample-cache-root experiments/csop-fixed-bands-amazon \
  --output-root experiments/grid-search-amazon
```

The cache must match the graph, seed, generation settings, and NetworkX
version. Check each run's `metadata/*/sample_request.json` for `reused_count`
and `generated_count` to confirm the cache matched.

Measure transfer to an unseen input graph with a source-only model:

```bash
python -m experiments.run_csop_experiments transfer validate \
  --train-graph amazon --test-graph patents --all-sizes --samples 100 --seed 42
python -m experiments.run_csop_experiments transfer run \
  --train-graph amazon --test-graph patents --all-sizes --samples 100 --seed 42
```

The size-forward experiment evaluates the later size groups and records each
fold's train/test size counts. The graph-transfer experiment extracts separate
datasets for the source and target graphs, trains only on the source, and
reports metrics on the unseen graph overall and by size. Patents contains over
2.7 million vertices; `validate` reads only its metadata, while `run` loads the
full graph and can require substantial memory and time. Neither validation
command starts an experiment.

Select a subset of node features by repeating `--node-feature`. The available
values are `degree`, `pagerank`, `betweenness_centrality`,
`closeness_centrality`, `eigenvector_centrality`, `k_core_number`,
`triangle_count`, `local_clustering_coefficient`, `square_clustering`,
`average_neighbor_degree`, and `normalized_degree`. If no node feature is
specified, the default is `degree`; when specifying any feature explicitly,
list every feature desired, including `degree` if it should remain enabled.
Each selected node feature produces mean, max, min, and standard-deviation
pooled columns.

For a cheaper first comparison on CiteSeer, keep the default local degree and
add local triangle count and normalized degree:

```bash
python -m experiments.run_csop_experiments validate \
  --graph citeseer --size 10 --size 20 --samples 100 --seed 42 \
  --node-feature degree --node-feature triangle_count \
  --node-feature normalized_degree --node-scope local
```

Change `validate` to `run` after reviewing the selected feature columns.
`local` computes a feature separately on each candidate. `global` computes it
on the complete graph and pools the values for each candidate. Global
betweenness is especially expensive on the 334,863 vertex Amazon graph, so
begin with a pilot before enabling it there. Feature selection is persisted in
the run configuration and changes the feature dataset, while compatible
candidate subgraphs can still be reused.

The default output root is `experiments/`. Pass the same `--output-root`
and seed to let the SQLite candidate store reuse or extend a compatible
candidate stream. Candidate compatibility includes the graph fingerprint,
generation method and version, NetworkX version, seed, and sample-defining
parameters such as target size. For connected expansion, `max_attempts` is an
execution limit and does not change candidate identity. Processed feature
datasets are rebuilt for each experiment and checked against their recorded
feature configuration; the runner does not use them as a candidate cache.

Each experiment stores its effective configuration, environment, candidate
request and structures, datasets, per-fold sample IDs and size distributions,
fold models' validation metrics, final test metrics and predictions, CV
predictions, a final model trained on the 80% development set, and stage
time/RSS measurements. The fold count can be changed with `--folds`, and the
final test fraction with `--test-ratio`. Re-running a selection creates a new
experiment record; persistence can resume compatible candidate generation,
not a partially trained model or an interrupted experiment stage.

---

## Project Status

**Status:** In development.

The project is currently focused on implementing and validating the first experimental dataset-generation pipeline, including graph loading, candidate subgraph generation, feature extraction, pooling, TDS evaluation, and dataset construction.
