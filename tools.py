"""Training and analysis helpers for the activation experiment."""

import json
import sqlite3
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import closing
from hashlib import sha256
from math import sqrt
from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np
import torch
import wandb
from IPython.display import HTML, display
from matplotlib.axes import Axes
from numpy.typing import NDArray
from pandas.io.formats.style import Styler
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from cka import LinearCKA


class SaturationLayer(TypedDict):
    per_neuron: Tensor
    neuron_ids: list[int]
    layer_ratio: float


class RankMeasurement(TypedDict):
    spectrum: NDArray[np.float64]
    effective_rank: float
    utilization: float
    mean_variance: float
    constant: bool


type RankHistory = dict[tuple[int, int], dict[str, RankMeasurement]]


class TrainingRun(TypedDict):
    seed: int
    train_losses: list[float]
    train_accuracies: list[float]
    val_losses: list[float]
    val_accuracies: list[float]
    initial_val_accuracy: float
    time_to_target: float | None
    elapsed_times: list[float]
    activation_distributions: dict[str, Tensor]
    dormancy_history: list[dict[str, float]]
    dormant_neuron_history: list[dict[str, list[int]]]
    saturation_history: list[dict[str, SaturationLayer]]
    gradient_norms: dict[str, list[float]]
    rank_history: RankHistory
    probe_gradient_rms: NotRequired[dict[int, list[float]]]


class Run(TrainingRun):
    final_train_accuracy: float
    final_test_accuracy: float


def start_wandb_run(
    name: str, experiment_version: str, config: Mapping[str, object],
) -> wandb.Run:
    """Use the same W&B run when a worker retries a seeded configuration."""
    config = {**config, "experiment_version": experiment_version}
    run_id = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:24]
    return wandb.init(
        entity="lbxa-i",
        project="activations",
        id=run_id,
        resume="allow",
        name=name,
        group=experiment_version,
        job_type="train",
        config=config,
    )


def log_wandb_epoch(
    run: wandb.Run | None,
    epoch: int,
    metrics: dict[str, float],
    ranks: dict[str, RankMeasurement],
    probe_gradients: list[float] | None,
) -> None:
    if run is None or epoch < run.starting_step:
        return
    history = {"epoch": epoch, **metrics}
    for layer, rank in ranks.items():
        history[f"activation_variance/{layer}"] = rank["mean_variance"]
        history[f"effective_rank/{layer}"] = rank["effective_rank"]
    for i, rms in enumerate(probe_gradients or (), start=1):
        history[f"preactivation_gradient_rms/Hidden {i}"] = rms
    run.log(history, step=epoch, commit=True)


def log_wandb_checkpoint(run: wandb.Run, result: Run, checkpoint: Path) -> None:
    run.summary.update({
        "initial_val_accuracy": result["initial_val_accuracy"],
        "final_train_accuracy": result["final_train_accuracy"],
        "final_val_accuracy": result["val_accuracies"][-1],
        "final_test_accuracy": result["final_test_accuracy"],
        "time_to_target_seconds": result["time_to_target"],
    })
    artifact = wandb.Artifact(f"checkpoint-{run.id}", type="model")
    artifact.add_file(str(checkpoint), name=checkpoint.name)
    logged = run.log_artifact(artifact)
    if not run.offline:
        logged.wait()


class DepthResult(TypedDict):
    activation: str
    width: int
    depth: int
    initialization: str
    seed: int
    train_losses: list[float]
    train_accuracies: list[float]
    val_accuracies: list[float]
    gradient_rms: list[list[float]]
    variance: list[list[float]]
    effective_rank: list[list[float]]
    final_cka: list[list[float | None]]
    dormancy: list[list[float]]
    saturation: list[list[float]]


type Job = tuple[str, int, int, str, int]


def read_sweep_records(store: sqlite3.Connection) -> dict[Job, DepthResult]:
    return {tuple(json.loads(job)): json.loads(result)
            for job, result in store.execute("SELECT job, result FROM runs")}


def depth_16_jobs(
    records: dict[Job, DepthResult], *, names: Sequence[str], widths: Sequence[int], seeds: Sequence[int],
) -> list[Job]:
    regimes = [(name, "default") for name in names] + [("ReLU", "he"), ("Leaky ReLU", "he")]
    reliable = {name for name, init in regimes if all(
        sum(records[name, width, 10, init, seed]["val_accuracies"][-1] >= 0.5 for seed in seeds) >= 4
        for width in widths
    )}
    if len(reliable) < 3:
        return []
    return [(name, width, 16, "default", seed) for name in names for width in widths for seed in seeds]


def latest_complete_sweep(
    databases: Iterable[Path], required: list[Job],
    follow_up: Callable[[dict[Job, DepthResult]], list[Job]], epochs: int,
) -> tuple[Path, dict[Job, DepthResult], list[Job]]:
    """Pick one result snapshot, ordered by the last write to each sweep database."""
    for path in sorted(databases, key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True):
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as store:
            if not store.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='runs'").fetchone():
                continue
            records = read_sweep_records(store)
        complete = {job for job, run in records.items() if len(run["val_accuracies"]) == epochs}
        if complete.issuperset(required):
            extension = follow_up(records)
            if complete.issuperset(extension):
                return path, {job: records[job] for job in required + extension}, extension
    raise ValueError("No completed sweep matches this dataset, job list, and training budget.")


def depth_result(
    run: Run,
    activation: str,
    width: int,
    depth: int,
    initialization: str,
) -> DepthResult:
    if "probe_gradient_rms" not in run:
        raise ValueError("This run predates the labeled gradient probe.")
    outputs = run["activation_distributions"]
    probe_size = len(next(iter(outputs.values())))
    ranks = [run["rank_history"][epoch, probe_size] for epoch in (0, 1)]
    similarities = LinearCKA.layer_cka(outputs, probe_size)
    return {
        "activation": activation,
        "width": width,
        "depth": depth,
        "initialization": initialization,
        "seed": run["seed"],
        "train_losses": run["train_losses"],
        "train_accuracies": run["train_accuracies"],
        "val_accuracies": run["val_accuracies"],
        "gradient_rms": [run["probe_gradient_rms"][epoch] for epoch in (0, 1)],
        "variance": [
            [snapshot[layer]["mean_variance"] for layer in outputs]
            for snapshot in ranks
        ],
        "effective_rank": [
            [snapshot[layer]["effective_rank"] for layer in outputs]
            for snapshot in ranks
        ],
        "final_cka": [
            [float(x) if np.isfinite(x) else None for x in row] for row in similarities
        ],
        "dormancy": [
            [snapshot[layer] for layer in outputs]
            for snapshot in run["dormancy_history"]
        ],
        "saturation": [
            [snapshot[layer]["layer_ratio"] for layer in outputs]
            for snapshot in run["saturation_history"]
        ],
    }


type RunsByConfig = dict[tuple[str, int], list[Run]]
type NetworkRuns = dict[str, dict[str, list[Run]]]


class DeepFeedForwardNetwork(nn.Module):
    def __init__(
        self,
        width: int = 64,
        activation: Callable[[], nn.Module] = nn.ReLU,
        *,
        depth: int = 10,
    ) -> None:
        super().__init__()

        layers = []
        input_dim = 784

        for _ in range(depth):
            layers.extend([nn.Linear(input_dim, width), activation()])
            input_dim = width

        self.network = nn.Sequential(*layers, nn.Linear(width, 10))

    def forward(self, x: Tensor) -> Tensor:
        return self.network(x)


@torch.no_grad()
def apply_he_initialization(model: DeepFeedForwardNetwork) -> None:
    """Pair the He and default draws by changing only the hidden weight scale."""
    hidden = list(model.network.children())[:-1]
    for linear, activation in zip(hidden[::2], hidden[1::2], strict=True):
        if isinstance(activation, nn.LeakyReLU):
            gain = nn.init.calculate_gain("leaky_relu", activation.negative_slope)
        elif isinstance(activation, nn.ReLU):
            gain = nn.init.calculate_gain("relu")
        else:
            raise TypeError("The He comparison is defined for rectifiers.")
        assert isinstance(linear, nn.Linear)
        # Linear samples U(±1/sqrt(fan_in)). He uniform uses gain * sqrt(3/fan_in).
        linear.weight.mul_(sqrt(3) * gain)


@torch.enable_grad()
def probe_gradient_rms(
    model: DeepFeedForwardNetwork,
    images: Tensor,
    labels: Tensor,
) -> list[float]:
    """RMS of d(mean probe cross-entropy)/dz, over examples and units of each layer."""
    device = next(model.parameters()).device
    x = images.to(device)
    preactivations = []
    hidden = list(model.network.children())[:-1]
    for linear, activation in zip(hidden[::2], hidden[1::2], strict=True):
        z = linear(x)
        preactivations.append(z)
        x = activation(z)
    loss = nn.functional.cross_entropy(model.network[-1](x), labels.to(device))
    gradients = torch.autograd.grad(loss, preactivations)
    return [gradient.double().square().mean().sqrt().item() for gradient in gradients]


def saturation_mask(activation: nn.Module, z: Tensor) -> Tensor:
    """Flag pre-activations in tails bounded by abs(f'(z)) = 0.01."""
    match activation:
        case nn.ReLU():
            return torch.zeros_like(z, dtype=torch.bool)
        case nn.LeakyReLU(negative_slope=slope):
            return (z < 0) & (0 < abs(slope) < 0.01)
        case nn.Tanh():
            return z.abs() > 2.993222846126381
        case nn.GELU(approximate=mode):
            # The outer root selects the negative tail beyond the local minimum.
            boundary = {"none": -3.0674272039089, "tanh": -3.052854995144466}
            return z < boundary[mode]
        case nn.SiLU():
            return z < -6.261388848819966
        case nn.Sigmoid():
            return z.abs() > 4.584863339122355
        case _:
            raise TypeError(f"Unsupported activation {type(activation).__name__}")


@torch.no_grad()
def measure_saturation(
    model: DeepFeedForwardNetwork, images: Tensor, min_fraction: float = 0.95
) -> dict[str, SaturationLayer]:
    """Find neurons in a saturation tail for at least min_fraction of images."""
    x = images.to(next(model.parameters()).device)
    results: dict[str, SaturationLayer] = {}

    # The network alternates a linear layer and activation before the output layer.
    hidden = list(model.network.children())[:-1]
    for depth, (linear, activation) in enumerate(
        zip(hidden[::2], hidden[1::2], strict=True), 1
    ):
        z = linear(x)
        in_tail = saturation_mask(activation, z)
        scores = in_tail.sum(dim=0).cpu().double() / len(images)
        flagged = scores >= min_fraction

        results[f"Hidden {depth}"] = {
            "per_neuron": scores,
            "neuron_ids": torch.where(flagged)[0].tolist(),
            "layer_ratio": flagged.double().mean().item(),
        }

        x = activation(z)

    return results


def capture_activations(
    model: DeepFeedForwardNetwork, batches: Iterable[Tensor]
) -> dict[str, Tensor]:
    captured: dict[str, list[Tensor]] = {}
    hooks: list[RemovableHandle] = []

    def make_hook(name: str) -> Callable[[nn.Module, tuple[Tensor, ...], Tensor], None]:
        def hook(module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
            captured[name].append(output.detach().cpu())

        return hook

    # self.network alternates Linear, activation, Linear, activation...
    activation_layers = list(model.network.children())[1::2]

    for index, layer in enumerate(activation_layers, start=1):
        name = f"Hidden {index}"
        captured[name] = []
        hooks.append(layer.register_forward_hook(make_hook(name)))

    was_training = model.training

    try:
        model.eval()
        device = next(model.parameters()).device

        with torch.no_grad():
            for images in batches:
                model(images.to(device))
    finally:
        for hook in hooks:
            hook.remove()

        model.train(was_training)

    return {name: torch.cat(outputs, dim=0) for name, outputs in captured.items()}


def effective_rank(outputs: NDArray[np.float64]) -> RankMeasurement:
    sample_count, width = outputs.shape
    # Shift first so exactly constant columns also center to exact zero.
    centered = outputs - outputs[0]
    centered -= centered.mean(axis=0)
    spectrum = np.linalg.svd(centered, compute_uv=False)
    constant = not bool(spectrum.any())
    rank = 0.0
    if not constant:
        proportions = spectrum[spectrum > 0] / spectrum.sum()
        rank = float(np.exp(-np.sum(proportions * np.log(proportions))))
    return {
        "spectrum": spectrum,
        "effective_rank": rank,
        "utilization": rank / width,
        "mean_variance": float(np.sum(centered**2) / ((sample_count - 1) * width)),
        "constant": constant,
    }


def measure_layer_ranks(outputs: dict[str, Tensor]) -> dict[str, RankMeasurement]:
    return {
        layer: effective_rank(np.asarray(values, dtype=np.float64))
        for layer, values in outputs.items()
    }


def dormant_masks(
    activation_distributions: dict[str, Tensor], n_images: int, threshold: float = 0.01
) -> dict[str, Tensor]:
    masks = {}

    for layer, values in activation_distributions.items():
        outputs = values.reshape(n_images, -1)  # images × neurons
        spread = outputs.std(dim=0, unbiased=False)
        masks[layer] = spread <= threshold * spread.mean()

    return masks


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, loader: Iterable[tuple[Tensor, ...]]) -> float:
    model.eval()
    parameter = next(model.parameters(), None)
    device = parameter.device if parameter is not None else None
    correct = 0
    samples = 0
    for images, labels in loader:
        images, labels = images.to(device=device), labels.to(device=device)
        correct += (model(images).argmax(dim=1) == labels).sum().item()
        samples += labels.size(0)
    return correct / samples


def plot_mean_band(
    ax: Axes, curves: NDArray[np.float64], color: str, label: str, linestyle: str
) -> None:
    epochs = np.arange(1, curves.shape[1] + 1)
    mean = curves.mean(axis=0)
    std = curves.std(axis=0, ddof=1)

    ax.plot(epochs, mean, color=color, label=label, linestyle=linestyle)
    ax.fill_between(
        epochs,
        mean - std,
        mean + std,
        color=color,
        alpha=0.15,
    )


def flagged_shares(
    grouped_runs: NetworkRuns, *, saturation: bool = False
) -> dict[str, NDArray[np.float64]]:
    shares = {}
    for network, activation_runs in grouped_runs.items():
        blocks = []
        for runs in activation_runs.values():
            histories = [
                [
                    {layer: result["layer_ratio"] for layer, result in epoch.items()}
                    for epoch in run["saturation_history"]
                ]
                if saturation
                else run["dormancy_history"]
                for run in runs
            ]
            layers = list(histories[0][0])
            blocks.append(
                np.mean(
                    [
                        [[epoch[layer] for epoch in history] for layer in layers]
                        for history in histories
                    ],
                    axis=0,
                )
            )
        shares[network] = np.array(blocks)
    return shares


class RecoveryEvent(TypedDict):
    eligible: int
    recovered_ids: list[int]
    recovery_rate: float | None
    sustained_recovered_ids: list[int] | None
    sustained_recovery_rate: float | None


def recovery_events(
    flagged_ids_by_epoch: Iterable[Iterable[int]],
) -> dict[int, RecoveryEvent]:
    """Return recovery events keyed by one-based epoch number."""
    flagged = [set(ids) for ids in flagged_ids_by_epoch]
    events: dict[int, RecoveryEvent] = {}

    for index in range(1, len(flagged)):
        before = flagged[index - 1]
        recovered = before - flagged[index]
        sustained = (
            sorted(recovered - flagged[index + 1]) if index + 1 < len(flagged) else None
        )
        count = len(before)
        events[index + 1] = {
            "recovered_ids": sorted(recovered),
            "eligible": count,
            "recovery_rate": len(recovered) / count if count else None,
            "sustained_recovered_ids": sustained,
            "sustained_recovery_rate": (
                len(sustained) / count if count and sustained is not None else None
            ),
        }

    return events


def saturation_recoveries(run: Run, layer: str) -> dict[int, RecoveryEvent]:
    return recovery_events(
        snapshot[layer]["neuron_ids"] for snapshot in run["saturation_history"]
    )


def dormancy_recoveries(run: Run, layer: str) -> dict[int, RecoveryEvent]:
    if "dormant_neuron_history" not in run:
        raise ValueError("Rerun Training to record dormant neuron IDs for this run.")
    return recovery_events(
        snapshot[layer] for snapshot in run["dormant_neuron_history"]
    )


def recovery_counts(
    grouped_runs: NetworkRuns,
    recoveries: Callable[[Run, str], dict[int, RecoveryEvent]],
) -> dict[str, dict[str, NDArray[np.int_]]]:
    by_network = {}
    for network, activation_runs in grouped_runs.items():
        by_activation = {}
        for name, runs in activation_runs.items():
            reference = runs[0]["saturation_history"]
            # Immediate events and eligible counts, then sustained events and eligible counts.
            counts = np.zeros((4, len(reference)), dtype=int)
            for run in runs:
                for layer in reference[0]:
                    for epoch, event in recoveries(run, layer).items():
                        column = epoch - 1
                        counts[0, column] += len(event["recovered_ids"])
                        counts[1, column] += event["eligible"]
                        sustained_ids = event["sustained_recovered_ids"]
                        if sustained_ids is not None:
                            counts[2, column] += len(sustained_ids)
                            counts[3, column] += event["eligible"]
            by_activation[name] = counts
        by_network[network] = by_activation
    return by_network


def display_rank_table(table: Styler) -> None:
    table.set_sticky(axis="columns")
    display(
        HTML(
            '<div style="max-height:24rem;overflow:auto">' + table.to_html() + "</div>"
        )
    )
