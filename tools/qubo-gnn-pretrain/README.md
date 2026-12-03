# The QUBO graph encoder

`pretrain.py` fits the frozen graph encoder that the `qubo_gnn` feature extractor reads.
It produces two files, both committed to git:

| | |
|---|---|
| `tools/qubo_gnn.npz` | the weights, ~13 KB, a plain array bundle — no pickle |
| `tools/qubo_gnn.json` | what produced them: corpus, seed, epochs, energies, versions |

```bash
make gnn-pretrain          # about two minutes on a laptop, CPU only
```

## Why the artifact is committed

The weights are not a tuning choice, they are **part of the definition of the 48 `gnn_*`
columns**. `gnn_mean_03` means one thing under one set of weights and something else
under another, and nothing about the number would look wrong if they were swapped. So
the weights the experiments were run with are in the repository, and
`qubo_gnn.describe_version()` records their SHA-256 in every run's `manifest.json` and
in every trained model's `model.json`.

Two runs' `gnn_*` columns are comparable only when those hashes agree.

Re-running this script is therefore not a routine step. It is how you *change* the
feature set, and a changed feature set invalidates comparisons with every model trained
before it.

## What it trains on

The corpus is generated in-process from `qubo_synthetic`, whose instance names fix their
matrices completely, so it needs no download, no files and no dataset stage — the whole
corpus is reproducible from `--seed` alone.

* both families, `random` and `maxcut`
* n ∈ {8, 12, 16, 24, 32, 48, 64} — wide, so the encoder transfers across sizes
* 100 instances per (family, size) → 1400 instances
* **indices from 100 up**, deliberately clear of the 000–024 the experiments draw from

The encoder never sees a label, but starting at index 100 also keeps it from having been
fitted on matrices a downstream model is tested on.

## The objective

Schuetz et al.'s relaxed energy. The network emits `p ∈ (0,1)^n` and is scored on the
objective that assignment achieves, `pᵀQp`, with no label of any kind:

```
loss = mean over the batch of ( pᵀ Q_norm p / n )
```

Dividing by the variable count is not cosmetic. `pᵀQp` grows like n², so without it the
n = 64 instances would dominate the gradient over the n = 8 ones — which would defeat the
point of a corpus deliberately spread across n.

The number to look at is `best_validation_energy` against
`untrained_validation_energy` in `qubo_gnn.json`: the committed run moved from −0.003
(the seed-0 initialization) to −0.199.

## The failure mode to watch for

The objective rewards proposing a good assignment, and for the `maxcut` family — every
coupling positive, every linear term negative — a near-constant output is already a
decent assignment. The encoder can therefore collapse to emitting much the same value at
every node while the training loss falls perfectly convincingly. A collapsed encoder
still produces 48 columns; they just carry nothing.

The pipeline detects this without being asked. Collapse flattens the `gnn_std_*` block
across instances, and `build_model_matrix` drops columns that do not vary and records them in
`models/<task>/<solver>/dataset/exclusions.csv` as `dropped_column_constant`. So after a
run, that file is the check: if the `gnn_std_*` block has been dropped wholesale, the
objective collapsed.

`experiments/qubo-qrisp-curve-gnn-random.toml` is the control. It is the same
architecture and the same columns with seeded random weights, and an untrained GNN is
already a respectable graph feature extractor — so if the pretrained encoder does no
better than that one downstream, pretraining bought nothing.
