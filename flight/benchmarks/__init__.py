"""Benchmarks subpackage."""

from flight.benchmarks.biomedical import load_medmnist_benchmark
from flight.benchmarks.continual import TASK_CLASS_PAIRS, load_split_cifar10_tasks
from flight.benchmarks.grounded_reasoning import (
    addition_loss_with_ordinal_cdf,
    build_bounded_addition_splits,
    build_grounded_flycomp_benchmark,
    evaluate_bounded_addition,
    evaluate_grounded_flycomp,
)
from flight.benchmarks.temporal_stream import load_psmnist_stream, load_scifar10_stream
from flight.benchmarks.vision_ood import CORRUPTION_REGISTRY, evaluate_cifar10c_suite, load_cifar10_splits

__all__ = [
    "CORRUPTION_REGISTRY",
    "TASK_CLASS_PAIRS",
    "addition_loss_with_ordinal_cdf",
    "build_bounded_addition_splits",
    "build_grounded_flycomp_benchmark",
    "evaluate_bounded_addition",
    "evaluate_cifar10c_suite",
    "evaluate_grounded_flycomp",
    "load_cifar10_splits",
    "load_medmnist_benchmark",
    "load_psmnist_stream",
    "load_scifar10_stream",
    "load_split_cifar10_tasks",
]
