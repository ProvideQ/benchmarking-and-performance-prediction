"""Pretrain the QUBO graph encoder, once, offline.

A heavy build-time dependency that the pipeline never needs at run time. The pipeline consumes the artifact --
`tools/qubo_gnn.npz` -- and nothing else from here.

Unsupervised, following Schuetz et al.: the network proposes a relaxed assignment
`p in (0,1)^n` and is scored on the objective it achieves, `p^T Q p`. No solver is
run, no runtime is measured and no label is needed, so the encoder is fitted from the
instances alone. What it learns is a representation of what makes a QUBO's landscape
what it is, which is the thing a downstream model wants to know about an instance.

The corpus needs no files and no dataset stage. A `qubo_synthetic` name fixes its
matrix completely, so a corpus is a list of names and the whole thing is reproducible
from `--seed` alone.

Its indices start at 100, deliberately clear of the 000-024 the experiments draw.
The encoder therefore never sees -- even unsupervised, even unlabelled -- an instance
that a downstream model is later tested on, so "the test set is seen by nothing" stays
literally true rather than nearly true.

Energies are divided by the variable count. `p^T Q p` grows like n^2, so without that
the n = 64 instances would dominate the gradient over the n = 8 ones, which defeats
the point of a corpus deliberately spread across n.

Outputs, both committed to git:

* `tools/qubo_gnn.npz` -- the weights, as a plain array bundle. No pickle, so nothing
  in the file depends on the torch version that wrote it, and it loads under
  `allow_pickle=False`.
* `tools/qubo_gnn.json` -- what produced them: corpus, seed, epochs, energies, versions.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch

from bench.plugins.datasets.qubo_synthetic import FAMILIES, generate_instance, instance_name
from bench.plugins.features.qubo_gnn_model import (
    ARCHITECTURE_SIZES,
    WEIGHT_NAMES,
    diffusion_operator,
    forward,
    initial_weights,
    node_inputs,
    normalize,
    relaxed_energy,
)

# Spread wide in n so the encoder transfers across sizes, and clear of the experiments'
# index range so nothing it sees is ever held out downstream.
CORPUS_SIZES = (8, 12, 16, 24, 32, 48, 64)
CORPUS_FIRST_INDEX = 100
CORPUS_INSTANCES_PER_SIZE = 100


class Instance:
    """One corpus instance, prepared once into the tensors the forward pass wants."""

    def __init__(self, name: str) -> None:
        normalized_matrix, _scale = normalize(generate_instance(name))
        self.name = name
        self.num_variables = normalized_matrix.shape[0]
        self.matrix = torch.from_numpy(normalized_matrix.astype(np.float32))
        self.node_features = torch.from_numpy(node_inputs(normalized_matrix).astype(np.float32))
        self.operator = torch.from_numpy(diffusion_operator(normalized_matrix).astype(np.float32))


def build_corpus(sizes, instances_per_size: int, first_index: int) -> list[Instance]:
    return [
        Instance(instance_name(family, num_variables, index))
        for family in FAMILIES
        for num_variables in sizes
        for index in range(first_index, first_index + instances_per_size)
    ]


def energy_per_variable(weights: dict, instance: Instance) -> torch.Tensor:
    """The loss for one instance: its relaxed objective, per variable."""
    probabilities, _penultimate = forward(weights, instance.node_features, instance.operator)
    return relaxed_energy(probabilities, instance.matrix) / instance.num_variables


def mean_energy(weights: dict, instances: list[Instance]) -> float:
    with torch.no_grad():
        return float(torch.stack([energy_per_variable(weights, one) for one in instances]).mean())


def pretrain(arguments: argparse.Namespace) -> dict:
    corpus = build_corpus(arguments.sizes, arguments.instances_per_size, arguments.first_index)
    random_generator = np.random.default_rng(arguments.seed)
    shuffled = random_generator.permutation(len(corpus))
    cut = int(round(len(corpus) * arguments.train_fraction))
    training = [corpus[index] for index in shuffled[:cut]]
    validation = [corpus[index] for index in shuffled[cut:]]
    print(
        f"corpus: {len(corpus)} instances "
        f"({len(training)} train, {len(validation)} validation), "
        f"n in {min(arguments.sizes)}..{max(arguments.sizes)}"
    )

    weights = {name: torch.tensor(array, requires_grad=True) for name, array in initial_weights(arguments.seed).items()}
    optimizer = torch.optim.Adam(weights.values(), lr=arguments.learning_rate)

    untrained_validation_energy = mean_energy(weights, validation)
    best_validation_energy = untrained_validation_energy
    best_weights = {name: tensor.detach().clone() for name, tensor in weights.items()}
    best_epoch = -1
    print(f"epoch   -1: validation {best_validation_energy:+.6f}  (untrained)")

    epochs_without_improvement = 0
    history = []
    for epoch in range(arguments.epochs):
        order = random_generator.permutation(len(training))
        # Dense matrices of different sizes do not stack, so a batch is accumulated
        # rather than vectorized. At these sizes the Python loop is not the cost.
        for batch_start in range(0, len(order), arguments.batch_size):
            batch = [training[index] for index in order[batch_start : batch_start + arguments.batch_size]]
            optimizer.zero_grad()
            loss = torch.stack([energy_per_variable(weights, one) for one in batch]).mean()
            loss.backward()
            optimizer.step()

        training_energy = mean_energy(weights, training)
        validation_energy = mean_energy(weights, validation)
        history.append({"epoch": epoch, "train": training_energy, "validation": validation_energy})

        if validation_energy < best_validation_energy - arguments.tolerance:
            best_validation_energy = validation_energy
            best_weights = {name: tensor.detach().clone() for name, tensor in weights.items()}
            best_epoch = epoch
            epochs_without_improvement = 0
            marker = "  [best]"
        else:
            epochs_without_improvement += 1
            marker = ""
        if epoch % 10 == 0 or marker or epoch == arguments.epochs - 1:
            print(f"epoch {epoch:>4d}: train {training_energy:+.6f}  validation {validation_energy:+.6f}{marker}")
        if epochs_without_improvement >= arguments.patience:
            print(f"no improvement for {arguments.patience} epochs; stopping at {epoch}")
            break

    output_path = Path(arguments.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        **{name: best_weights[name].numpy() for name in WEIGHT_NAMES},
    )

    provenance = {
        "architecture": ARCHITECTURE_SIZES,
        "corpus": {
            "generator": "qubo_synthetic",
            "families": list(FAMILIES),
            "sizes": list(arguments.sizes),
            "instances_per_size": arguments.instances_per_size,
            "first_index": arguments.first_index,
            "instances": len(corpus),
            "note": (
                "Indices start clear of the experiments' 000-024, so no instance a "
                "downstream model is tested on was seen by this encoder."
            ),
        },
        "objective": "unsupervised relaxed QUBO energy p^T Q_norm p, per variable",
        "seed": arguments.seed,
        "learning_rate": arguments.learning_rate,
        "batch_size": arguments.batch_size,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "untrained_validation_energy": untrained_validation_energy,
        "best_validation_energy": best_validation_energy,
        # Of the saved weights, i.e. at best_epoch.
        "best_train_energy": mean_energy(best_weights, training),
        "versions": {"torch": torch.__version__, "numpy": np.__version__},
        "host": {"platform": platform.platform(), "machine": platform.machine()},
    }
    Path(arguments.provenance).write_text(json.dumps(provenance, indent=2) + "\n")

    print(f"\nwrote {output_path} and {arguments.provenance}")
    print(f"best validation energy per variable: {best_validation_energy:+.6f} (epoch {best_epoch})")
    return provenance


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pretrain the frozen QUBO graph encoder used by the qubo_gnn extractor."
    )
    parser.add_argument("--output", default="tools/qubo_gnn.npz")
    parser.add_argument("--provenance", default="tools/qubo_gnn.json")
    parser.add_argument("--sizes", type=int, nargs="+", default=list(CORPUS_SIZES))
    parser.add_argument("--instances-per-size", type=int, default=CORPUS_INSTANCES_PER_SIZE)
    parser.add_argument(
        "--first-index",
        type=int,
        default=CORPUS_FIRST_INDEX,
        help="Corpus indices start here. Keep it clear of the experiments' range.",
    )
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    pretrain(parse_arguments())
