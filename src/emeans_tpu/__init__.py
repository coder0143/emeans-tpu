"""emeans-tpu: Fast, scalable E-means clustering for Google TPUs, GPUs, and CPUs."""

from .datasets import evaluate_mse, generate_synthetic_dataset, lloyd_kmeans_reference
from .distributed import create_device_mesh, replicate_array, shard_data_rows
from .emeans import (
    DistributedEmeans,
    Emeans,
    IVFEmeans,
    NumpyEmeans,
    ShardedEmeans,
)
from .ivf import IndexIVFFlat
from .precision import CastQuantizer, Int8Quantizer
from .scaling_laws import (
    EmeansConfig,
    compute_alpha0,
    compute_batch_size,
    epoch_rows,
    epoch_seed,
    resolve_run_recipe,
    round_power_of_two,
    scheduled_alpha,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "Emeans",
    "DistributedEmeans",
    "ShardedEmeans",
    "IVFEmeans",
    "NumpyEmeans",
    "EmeansConfig",
    "IndexIVFFlat",
    "CastQuantizer",
    "Int8Quantizer",
    "create_device_mesh",
    "shard_data_rows",
    "replicate_array",
    "compute_alpha0",
    "compute_batch_size",
    "epoch_rows",
    "epoch_seed",
    "resolve_run_recipe",
    "round_power_of_two",
    "scheduled_alpha",
    "generate_synthetic_dataset",
    "evaluate_mse",
    "lloyd_kmeans_reference",
]
