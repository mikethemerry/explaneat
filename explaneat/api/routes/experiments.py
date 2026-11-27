"""
Experiment-related API routes.
"""

import tempfile
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sqlalchemy import func
import neat

from ..dependencies import get_db
from ..schemas import (
    ExperimentListItem,
    ExperimentListResponse,
    ExperimentDetailResponse,
    ExperimentSplitResponse,
    LinkDatasetRequest,
    GenomeDetail,
    ModelStateResponse,
    NodeSchema,
    ConnectionSchema,
    ModelMetadata,
    ExperimentCreateRequest,
    ExperimentCreateResponse,
    ExperimentProgressResponse,
)
from ...db import Experiment, Population, Genome

# The experiments' selection rule (compute_runs.py): best training fitness, ties to the earliest
# generation, then the lowest NEAT key. Without the tie-break the query can return either of two
# genomes with equal fitness (e.g. 10seed-heart-s1, generations 31 and 39).
BEST_ORDER = (Genome.fitness.desc(), Population.generation.asc(), Genome.genome_id.asc())
from ...db.models import Dataset, DatasetSplit, ConfigTemplate
from ...db.dataset_utils import create_or_get_split
from ...db.serialization import deserialize_genome
from ...core.explaneat import ExplaNEAT
from ...core.genome_network import NetworkStructure
from ...core.config_resolution import resolve_config, config_to_neat_text


router = APIRouter()


def _get_neat_config(experiment: Experiment) -> neat.Config:
    """Load NEAT config from experiment's config text and JSON."""
    from ...core.config_utils import load_neat_config

    return load_neat_config(
        experiment.neat_config_text or "",
        experiment.config_json,
    )


def _network_to_response(network: NetworkStructure) -> ModelStateResponse:
    """Convert NetworkStructure to API response."""
    nodes = [
        NodeSchema(
            id=node.id,
            type=node.type.value if hasattr(node.type, "value") else node.type,
            bias=node.bias,
            activation=node.activation,
            response=node.response,
            aggregation=node.aggregation,
            display_name=getattr(node, "display_name", None),
        )
        for node in network.nodes
    ]

    connections = [
        ConnectionSchema(
            **{
                "from": conn.from_node,
                "to": conn.to_node,
                "weight": conn.weight,
                "enabled": conn.enabled,
            }
        )
        for conn in network.connections
    ]

    metadata = ModelMetadata(
        input_nodes=network.input_node_ids,
        output_nodes=network.output_node_ids,
        is_original=network.metadata.get("is_original", True),
    )

    return ModelStateResponse(
        nodes=nodes,
        connections=connections,
        metadata=metadata,
    )


@router.get("", response_model=ExperimentListResponse)
async def list_experiments(
    db: Session = Depends(get_db),
    limit: int = Query(default=50, le=200),
    offset: int = Query(default=0, ge=0),
    q: Optional[str] = Query(default=None, description="Case-insensitive name filter"),
    ids: Optional[str] = Query(default=None, description="Comma-separated experiment ids (e.g. the favourites)"),
):
    """
    List experiments sorted by creation date (most recent first).

    This matches the CLI's experiment listing order. ``q`` filters by a
    case-insensitive substring of the name; ``ids`` restricts the list to those experiments.
    """
    from sqlalchemy import func

    base = db.query(Experiment)
    if q:
        base = base.filter(Experiment.name.ilike(f"%{q}%"))
    if ids is not None:
        import uuid as _uuid
        try:
            wanted = [_uuid.UUID(i.strip()) for i in ids.split(",") if i.strip()]
        except ValueError:
            raise HTTPException(status_code=400, detail="ids must be comma-separated UUIDs")
        base = base.filter(Experiment.id.in_(wanted))
    total = base.count()

    experiments = (
        base.order_by(Experiment.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    ids = [e.id for e in experiments]

    # Aggregate per experiment in two queries instead of three per row.
    gens = dict(
        db.query(Population.experiment_id, func.count(Population.id))
        .filter(Population.experiment_id.in_(ids))
        .group_by(Population.experiment_id)
        .all()
    ) if ids else {}
    genome_stats = {
        row[0]: (row[1], row[2])
        for row in (
            db.query(Population.experiment_id, func.count(Genome.id), func.max(Genome.fitness))
            .join(Genome, Genome.population_id == Population.id)
            .filter(Population.experiment_id.in_(ids))
            .group_by(Population.experiment_id)
            .all()
        )
    } if ids else {}

    result = []
    for exp in experiments:
        n_genomes, best = genome_stats.get(exp.id, (0, None))
        result.append(
            ExperimentListItem(
                id=str(exp.id),
                name=exp.name,
                status=exp.status,
                dataset_name=exp.dataset_name,
                dataset_id=str(exp.dataset_id) if exp.dataset_id else None,
                has_split=exp.split_id is not None,
                generations=gens.get(exp.id, 0),
                total_genomes=n_genomes,
                best_fitness=best,
                created_at=exp.created_at,
            )
        )

    return ExperimentListResponse(
        experiments=result,
        total=total,
    )


@router.get("/{experiment_id}/best-genome")
async def get_best_genome(
    experiment_id: UUID,
    db: Session = Depends(get_db),
):
    """
    Get the best genome from an experiment.

    This matches the CLI's behavior when selecting an experiment (s 0).
    Returns the genome with the highest fitness.
    """
    experiment = db.get(Experiment, experiment_id)
    if not experiment:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} not found")

    # Get best genome by fitness
    best_genome = (
        db.query(Genome)
        .join(Population)
        .filter(
            Population.experiment_id == experiment_id,
            Genome.fitness.isnot(None),
        )
        .order_by(*BEST_ORDER)
        .first()
    )

    if not best_genome:
        raise HTTPException(
            status_code=404,
            detail=f"No genomes with fitness found in experiment {experiment_id}",
        )

    return {
        "genome_id": str(best_genome.id),
        "neat_genome_id": best_genome.genome_id,
        "fitness": best_genome.fitness,
        "num_nodes": best_genome.num_nodes,
        "num_connections": best_genome.num_connections,
        "experiment_id": str(experiment_id),
        "experiment_name": experiment.name,
    }


@router.get("/{experiment_id}/best-genome/phenotype", response_model=ModelStateResponse)
async def get_best_genome_phenotype(
    experiment_id: UUID,
    db: Session = Depends(get_db),
):
    """
    Get the phenotype of the best genome from an experiment.

    Combines experiment selection and phenotype loading in one call.
    """
    experiment = db.get(Experiment, experiment_id)
    if not experiment:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} not found")

    # Get best genome by fitness
    best_genome = (
        db.query(Genome)
        .join(Population)
        .filter(
            Population.experiment_id == experiment_id,
            Genome.fitness.isnot(None),
        )
        .order_by(*BEST_ORDER)
        .first()
    )

    if not best_genome:
        raise HTTPException(
            status_code=404,
            detail=f"No genomes with fitness found in experiment {experiment_id}",
        )

    # Load phenotype
    config = _get_neat_config(experiment)
    neat_genome = deserialize_genome(best_genome.genome_data, config)
    explaneat = ExplaNEAT(neat_genome, config)
    phenotype = explaneat.get_phenotype_network()
    phenotype.metadata["is_original"] = True

    return _network_to_response(phenotype)


@router.get("/{experiment_id}", response_model=ExperimentDetailResponse)
async def get_experiment_detail(
    experiment_id: UUID,
    db: Session = Depends(get_db),
):
    """Get full details of an experiment including resolved config."""
    experiment = db.get(Experiment, experiment_id)
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")

    resolved_config = None
    if experiment.config_json:
        resolved_config = experiment.config_json.get("resolved_config")

    template_name = None
    if experiment.config_template_id:
        template = db.get(ConfigTemplate, experiment.config_template_id)
        if template:
            template_name = template.name

    dataset_name = None
    if experiment.dataset_id:
        dataset = db.get(Dataset, experiment.dataset_id)
        if dataset:
            dataset_name = dataset.name

    return ExperimentDetailResponse(
        id=str(experiment.id),
        name=experiment.name,
        description=experiment.description,
        status=experiment.status,
        dataset_id=str(experiment.dataset_id) if experiment.dataset_id else None,
        dataset_name=dataset_name,
        config_template_id=str(experiment.config_template_id) if experiment.config_template_id else None,
        config_template_name=template_name,
        resolved_config=resolved_config,
        created_at=experiment.created_at,
    )


@router.get("/{experiment_id}/split", response_model=ExperimentSplitResponse)
async def get_experiment_split(
    experiment_id: UUID,
    db: Session = Depends(get_db),
):
    """
    Get the dataset split linked to an experiment.

    Returns split info + dataset metadata, or 404 if no split exists.
    """
    experiment = db.get(Experiment, experiment_id)
    if not experiment or not experiment.split_id:
        raise HTTPException(
            status_code=404,
            detail=f"No dataset split found for experiment {experiment_id}",
        )

    split = db.get(DatasetSplit, experiment.split_id)
    if not split:
        raise HTTPException(
            status_code=404,
            detail=f"Dataset split {experiment.split_id} not found",
        )

    dataset = db.get(Dataset, split.dataset_id)
    if not dataset:
        raise HTTPException(
            status_code=404,
            detail=f"Dataset {split.dataset_id} not found",
        )

    return ExperimentSplitResponse(
        split_id=str(split.id),
        dataset_id=str(split.dataset_id),
        dataset_name=dataset.name,
        num_samples=dataset.num_samples,
        num_features=dataset.num_features,
        num_classes=dataset.num_classes,
        split_type=split.split_type,
        test_size=split.test_size,
        random_state=split.random_state,
        train_size=split.train_size,
        test_size_actual=split.test_size_actual,
        validation_size=split.validation_size,
        feature_names=dataset.feature_names,
        feature_types=dataset.feature_types,
        feature_descriptions=dataset.feature_descriptions,
        target_name=dataset.target_name,
        target_description=dataset.target_description,
        class_names=dataset.class_names,
    )


@router.put("/{experiment_id}/dataset", response_model=ExperimentSplitResponse)
async def link_dataset_to_experiment(
    experiment_id: UUID,
    request: LinkDatasetRequest,
    db: Session = Depends(get_db),
):
    """
    Link a dataset to an experiment and create a train/test split.

    Sets experiment.dataset_id and creates a DatasetSplit in one call.
    """
    experiment = db.get(Experiment, experiment_id)
    if not experiment:
        raise HTTPException(
            status_code=404,
            detail=f"Experiment {experiment_id} not found",
        )

    dataset = db.get(Dataset, UUID(request.dataset_id))
    if not dataset:
        raise HTTPException(
            status_code=404,
            detail=f"Dataset {request.dataset_id} not found",
        )

    # Create or get split
    try:
        split = create_or_get_split(
            dataset_id=str(dataset.id),
            test_proportion=request.test_proportion,
            random_seed=request.random_seed,
            stratify=request.stratify,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Link dataset and split to experiment
    experiment.dataset_id = dataset.id
    experiment.split_id = split.id
    db.commit()

    return ExperimentSplitResponse(
        split_id=str(split.id),
        dataset_id=str(split.dataset_id),
        dataset_name=dataset.name,
        num_samples=dataset.num_samples,
        num_features=dataset.num_features,
        num_classes=dataset.num_classes,
        split_type=split.split_type,
        test_size=split.test_size,
        random_state=split.random_state,
        train_size=split.train_size,
        test_size_actual=split.test_size_actual,
        validation_size=split.validation_size,
        feature_names=dataset.feature_names,
        feature_types=dataset.feature_types,
        feature_descriptions=dataset.feature_descriptions,
        target_name=dataset.target_name,
        target_description=dataset.target_description,
        class_names=dataset.class_names,
    )


# =============================================================================
# Experiment creation and monitoring
# =============================================================================


@router.post("/run", response_model=ExperimentCreateResponse)
async def create_and_run_experiment(
    request: ExperimentCreateRequest,
    db_session: Session = Depends(get_db),
):
    """Create and start a new NEAT experiment.

    Launches evolution in a background thread. Poll progress with
    GET /api/experiments/jobs/{job_id}.
    """
    from ..experiment_runner import experiment_runner

    dataset = db_session.get(Dataset, UUID(request.dataset_id))
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    split = db_session.get(DatasetSplit, UUID(request.dataset_split_id))
    if not split:
        raise HTTPException(status_code=404, detail="Dataset split not found")

    data = dataset.get_data()
    if data is None:
        raise HTTPException(status_code=400, detail="Dataset has no stored data")

    X_full, y_full = data

    # Auto-prepare dataset if it has categorical/ordinal features
    feature_names = dataset.feature_names or []
    ft_dict = dataset.feature_types or {}
    if (
        not dataset.source_dataset_id
        and any(ft in ("categorical", "ordinal") for ft in ft_dict.values())
    ):
        from ...db.encoding import build_encoding_config, prepare_dataset_arrays

        feature_types_list = [ft_dict.get(name, "numeric") for name in feature_names]
        enc_config = build_encoding_config(X_full, feature_names, feature_types_list)

        # Check for existing prepared version with same config
        prepared = (
            db_session.query(Dataset)
            .filter(
                Dataset.source_dataset_id == dataset.id,
                Dataset.encoding_config == enc_config,
            )
            .first()
        )

        if prepared is None:
            X_enc, new_names, new_types_dict = prepare_dataset_arrays(
                X_full, feature_names, feature_types_list, enc_config,
            )
            prepared = Dataset(
                name=f"{dataset.name} (prepared)",
                version=dataset.version,
                source=dataset.source,
                description=f"Auto-prepared from {dataset.name}",
                num_samples=X_enc.shape[0],
                num_features=X_enc.shape[1],
                num_classes=dataset.num_classes,
                feature_names=new_names,
                feature_types=new_types_dict,
                target_name=dataset.target_name,
                class_names=dataset.class_names,
                source_dataset_id=dataset.id,
                encoding_config=enc_config,
            )
            prepared.set_data(X_enc, y_full)
            db_session.add(prepared)
            db_session.commit()

        # Switch to prepared dataset
        dataset = prepared
        data = dataset.get_data()
        if data is None:
            raise HTTPException(status_code=500, detail="Failed to load prepared dataset")
        X_full, y_full = data
        feature_names = dataset.feature_names or []

        # The split (and the scaler we fit below) must belong to the prepared
        # dataset, not the raw source dataset. Otherwise the evidence pipeline
        # loads raw N-feature data via split.dataset_id but the stored scaler
        # and trained genome expect the encoded M-feature data -> broadcast
        # crash. One-hot encoding preserves rows, so the indices carry over.
        from ...db.dataset_utils import get_or_create_prepared_split

        split = get_or_create_prepared_split(db_session, split, prepared.id)

    train_indices = split.train_indices or []
    if not train_indices:
        raise HTTPException(status_code=400, detail="Split has no training indices")

    X_train = X_full[train_indices]
    y_train = y_full[train_indices]

    # Standardize features so the network can learn effectively.
    # Save scaler params on the split so the evidence pipeline applies
    # the same transform.
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)

    split.scaler_type = "StandardScaler"
    split.scaler_params = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
    }
    db_session.commit()

    # Resolve config from template + overrides
    template_config = None
    if request.config_template_id:
        template_obj = db_session.get(ConfigTemplate, UUID(request.config_template_id))
        if not template_obj:
            raise HTTPException(status_code=404, detail="Config template not found")
        template_config = template_obj.config

    resolved_config = resolve_config(
        template=template_config,
        overrides=request.config_overrides,
    )

    num_inputs = X_train.shape[1]
    num_outputs = 1
    if dataset.num_classes and dataset.num_classes > 2:
        num_outputs = dataset.num_classes

    config_text = config_to_neat_text(resolved_config, num_inputs, num_outputs)
    config_json = {
        "pop_size": resolved_config["training"]["population_size"],
        "num_inputs": num_inputs,
        "num_outputs": num_outputs,
        "fitness_criterion": "max",
        "fitness_threshold": 999.0,
        "resolved_config": resolved_config,
        "config_template_id": request.config_template_id,
    }

    job_id = await experiment_runner.start(
        config_text=config_text,
        config_json=config_json,
        X_train=X_train,
        y_train=y_train,
        experiment_name=request.name,
        dataset_name=dataset.name,
        n_generations=resolved_config["training"]["n_generations"],
        n_epochs_backprop=resolved_config["training"]["n_epochs_backprop"],
        fitness_function=resolved_config["training"]["fitness_function"],
        description=request.description,
        dataset_id=str(dataset.id),
        split_id=str(split.id),
        config_template_id=request.config_template_id,
    )

    return ExperimentCreateResponse(job_id=job_id)


@router.get("/jobs/{job_id}", response_model=ExperimentProgressResponse)
async def get_experiment_progress(job_id: str):
    """Poll the progress of a running experiment."""
    from ..experiment_runner import experiment_runner

    progress = experiment_runner.get_progress(job_id)
    if not progress:
        raise HTTPException(status_code=404, detail="Experiment job not found")

    return ExperimentProgressResponse(
        job_id=progress.job_id,
        experiment_id=progress.experiment_id,
        status=progress.status.value,
        current_generation=progress.current_generation,
        total_generations=progress.total_generations,
        best_fitness=progress.best_fitness,
        mean_fitness=progress.mean_fitness,
        pop_size=progress.pop_size,
        num_species=progress.num_species,
        error=progress.error,
    )


@router.post("/jobs/{job_id}/cancel")
async def cancel_experiment(job_id: str):
    """Cancel a running experiment."""
    from ..experiment_runner import experiment_runner

    if experiment_runner.cancel(job_id):
        return {"status": "cancelled"}
    progress = experiment_runner.get_progress(job_id)
    status = progress.status.value if progress else "not_found"
    return {"status": status, "message": "Cannot cancel job in current state"}


@router.post("/{experiment_id}/resume", response_model=ExperimentCreateResponse)
async def resume_experiment(
    experiment_id: UUID,
    db_session: Session = Depends(get_db),
):
    """Resume an interrupted experiment from the last saved generation."""
    from ..experiment_runner import experiment_runner
    from ...db.population import compute_remaining_generations, DatabaseBackpropPopulation

    experiment = db_session.get(Experiment, experiment_id)
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")
    if experiment.status != "interrupted":
        raise HTTPException(
            status_code=400,
            detail=f"Experiment is '{experiment.status}', only 'interrupted' can be resumed",
        )

    resolved = (experiment.config_json or {}).get("resolved_config") or {}
    training = resolved.get("training", {})
    target_generations = training.get("n_generations", 10)
    n_epochs_backprop = training.get("n_epochs_backprop", 5)
    fitness_function = training.get("fitness_function", "bce")

    last_gen = DatabaseBackpropPopulation._get_latest_generation(str(experiment_id))
    if last_gen is None:
        raise HTTPException(
            status_code=400,
            detail="No completed generations to resume from. Use restart to run from scratch.",
        )

    remaining = compute_remaining_generations(last_gen, target_generations)
    if remaining == 0:
        experiment.status = "completed"
        db_session.commit()
        return ExperimentCreateResponse(job_id="")

    if not experiment.dataset_id or not experiment.split_id:
        raise HTTPException(status_code=400, detail="Experiment missing dataset or split")

    dataset = db_session.get(Dataset, experiment.dataset_id)
    split = db_session.get(DatasetSplit, experiment.split_id)
    if not dataset or not split:
        raise HTTPException(status_code=400, detail="Dataset or split not found")

    data = dataset.get_data()
    if data is None:
        raise HTTPException(status_code=400, detail="Dataset has no stored data")
    X_full, y_full = data
    import numpy as np
    X_train = X_full[split.train_indices or []]
    y_train = y_full[split.train_indices or []]

    # Apply stored scaler if present
    if split.scaler_type == "StandardScaler" and split.scaler_params:
        mean = np.array(split.scaler_params["mean"])
        scale = np.array(split.scaler_params["scale"])
        X_train = (X_train - mean) / scale

    job_id = await experiment_runner.resume(
        experiment_id=str(experiment_id),
        X_train=X_train,
        y_train=y_train,
        fitness_function=fitness_function,
        config_text=experiment.neat_config_text,
        remaining_generations=remaining,
        n_epochs_backprop=n_epochs_backprop,
        split_id=str(experiment.split_id),
    )

    return ExperimentCreateResponse(job_id=job_id)


@router.post("/{experiment_id}/restart", response_model=ExperimentCreateResponse)
async def restart_experiment(
    experiment_id: UUID,
    db_session: Session = Depends(get_db),
):
    """Restart an experiment from scratch with the same config.

    Deletes all saved populations/genomes and runs fresh from generation 0.
    Only allowed for interrupted or failed experiments.
    """
    from ..experiment_runner import experiment_runner
    from ...db.models import Population

    experiment = db_session.get(Experiment, experiment_id)
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")
    if experiment.status not in ("interrupted", "failed"):
        raise HTTPException(
            status_code=400,
            detail=f"Experiment is '{experiment.status}', only 'interrupted' or 'failed' can be restarted",
        )

    resolved = (experiment.config_json or {}).get("resolved_config") or {}
    training = resolved.get("training", {})
    n_generations = training.get("n_generations", 10)
    n_epochs_backprop = training.get("n_epochs_backprop", 5)
    fitness_function = training.get("fitness_function", "bce")

    if not experiment.dataset_id or not experiment.split_id:
        raise HTTPException(status_code=400, detail="Experiment missing dataset or split")

    dataset = db_session.get(Dataset, experiment.dataset_id)
    split = db_session.get(DatasetSplit, experiment.split_id)
    if not dataset or not split:
        raise HTTPException(status_code=400, detail="Dataset or split not found")

    data = dataset.get_data()
    if data is None:
        raise HTTPException(status_code=400, detail="Dataset has no stored data")
    X_full, y_full = data
    import numpy as np
    X_train = X_full[split.train_indices or []]
    y_train = y_full[split.train_indices or []]

    if split.scaler_type == "StandardScaler" and split.scaler_params:
        mean = np.array(split.scaler_params["mean"])
        scale = np.array(split.scaler_params["scale"])
        X_train = (X_train - mean) / scale

    # Wipe previous populations/genomes for this experiment — cascade deletes genomes.
    db_session.query(Population).filter_by(experiment_id=experiment_id).delete()
    experiment.status = "running"
    experiment.end_time = None
    db_session.commit()

    job_id = await experiment_runner.restart(
        experiment_id=str(experiment_id),
        X_train=X_train,
        y_train=y_train,
        fitness_function=fitness_function,
        config_text=experiment.neat_config_text,
        n_generations=n_generations,
        n_epochs_backprop=n_epochs_backprop,
        split_id=str(experiment.split_id),
    )

    return ExperimentCreateResponse(job_id=job_id)


def _default_neat_config_text(num_inputs: int, num_outputs: int, pop_size: int) -> str:
    """Generate a minimal NEAT config text for experiment creation."""
    return f"""[NEAT]
fitness_criterion     = max
fitness_threshold     = 999.0
pop_size              = {pop_size}
reset_on_extinction   = False

[DefaultGenome]
activation_default      = relu
activation_mutate_rate  = 0.0
activation_options      = relu
aggregation_default     = sum
aggregation_mutate_rate = 0.0
aggregation_options     = sum
bias_init_mean          = 0.0
bias_init_stdev         = 1.0
bias_max_value          = 30.0
bias_min_value          = -30.0
bias_mutate_power       = 0.5
bias_mutate_rate        = 0.7
bias_replace_rate       = 0.1
compatibility_disjoint_coefficient = 1.0
compatibility_weight_coefficient   = 0.5
conn_add_prob           = 0.3
conn_delete_prob        = 0.1
enabled_default         = True
enabled_mutate_rate     = 0.01
feed_forward            = True
initial_connection      = full_direct
node_add_prob           = 0.15
node_delete_prob        = 0.05
num_hidden              = 0
num_inputs              = {num_inputs}
num_outputs             = {num_outputs}
response_init_mean      = 1.0
response_init_stdev     = 0.0
response_max_value      = 30.0
response_min_value      = -30.0
response_mutate_power   = 0.0
response_mutate_rate    = 0.0
response_replace_rate   = 0.0
weight_init_mean        = 0.0
weight_init_stdev       = 1.0
weight_max_value        = 30
weight_min_value        = -30
weight_mutate_power     = 0.5
weight_mutate_rate      = 0.8
weight_replace_rate     = 0.1

[DefaultSpeciesSet]
compatibility_threshold = 3.0

[DefaultStagnation]
species_fitness_func = max
max_stagnation       = 15
species_elitism      = 2

[DefaultReproduction]
elitism            = 2
survival_threshold = 0.2
"""
