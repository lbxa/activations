"""Plot prepared results for the activation and network-width comparisons."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.ticker import Formatter, MaxNLocator, PercentFormatter
from numpy.typing import NDArray

from theme import ACTIVATION_COLORS, BACKGROUND, COLORS, INK, MUTED

LAYER_COLORS = list(COLORS.values())
SHARE_COLORS = LinearSegmentedColormap.from_list(
    "neuron_share", [BACKGROUND, COLORS["teal"], INK]
).with_extremes(bad="#C5C4BF")


def plot_accuracy_gaps(
    gaps_by_network: dict[str, dict[str, tuple[NDArray[np.float64], float, float]]],
) -> Figure:
    fig, axes = plt.subplots(
        1, len(gaps_by_network), figsize=(12, 4.2), sharex=True, layout="constrained"
    )
    fig.suptitle("Train–test accuracy gap")
    for ax, (network, activation_gaps) in zip(
        axes, gaps_by_network.items(), strict=True
    ):
        labels = []
        ax.axvline(0, color=MUTED, linewidth=1, linestyle="--")
        for row, (name, (gaps, mean_gap, mean_test)) in enumerate(
            activation_gaps.items()
        ):
            offsets = np.linspace(-0.15, 0.15, len(gaps))
            color = ACTIVATION_COLORS[name]
            ax.scatter(gaps, row + offsets, s=21, facecolors="none", edgecolors=color)
            ax.scatter(mean_gap, row, s=40, color=color, marker="D", zorder=3)
            labels.append(f"{name} ({mean_test:.1%})")
        ax.set_yticks(range(len(labels)), labels=labels)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set(title=network, xlabel="Training − test accuracy (percentage points)")
        ax.grid(False, axis="y")
        ax.grid(True, axis="x")
    return fig


def plot_activation_distributions(
    bin_edges: dict[str, NDArray[np.float64]],
    shares: dict[str, dict[str, dict[str, NDArray[np.float64]]]],
) -> Figure:
    fig, axes = plt.subplots(
        len(bin_edges),
        len(shares),
        figsize=(11, 11),
        sharex="row",
        sharey="row",
        layout="constrained",
    )
    fig.suptitle("Final activation distributions")
    for row, (name, edges) in enumerate(bin_edges.items()):
        for column, (ax, by_activation) in enumerate(
            zip(axes[row], shares.values(), strict=True)
        ):
            for index, (layer, values) in enumerate(by_activation[name].items()):
                color = LAYER_COLORS[index % len(LAYER_COLORS)]
                linestyle = "--" if index // len(LAYER_COLORS) % 2 else "-"
                ax.stairs(values, edges, color=color, linestyle=linestyle, label=layer)
            ax.tick_params(labelbottom=True)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            if column == 0:
                ax.set_ylabel(name)
    for ax, network in zip(axes[0], shares, strict=True):
        ax.set_title(network)
    for ax in axes[-1]:
        ax.set_xlabel("Activation value")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=min(5, len(labels)))
    return fig


def plot_epoch_heatmaps(
    values_by_network: dict[str, NDArray[np.float64]],
    activation_names: Sequence[str],
    title: str,
    label: str,
    *,
    norm: Normalize,
    fmt: Formatter | None,
) -> Figure:
    """Plot activation blocks stacked in the same order in both networks."""
    fig, axes = plt.subplots(
        1, len(values_by_network), figsize=(12, 6.1), sharex=True, layout="constrained"
    )
    fig.suptitle(title)
    for ax, (network, blocks) in zip(axes, values_by_network.items(), strict=True):
        group_count, _, epochs = blocks.shape
        heatmap = ax.imshow(
            blocks.reshape(-1, epochs),
            aspect="auto",
            interpolation="nearest",
            cmap=SHARE_COLORS,
            norm=norm,
            extent=(0.5, epochs + 0.5, group_count, 0),
        )
        ax.hlines(
            np.arange(1, group_count),
            0.5,
            epochs + 0.5,
            colors=MUTED,
            linewidth=0.5,
        )
        ax.set_title(network)
        ax.set_yticks(np.arange(group_count) + 0.5, labels=activation_names)
        ax.set_xticks([1, *range(5, epochs + 1, 5)])
        ax.set_xlabel("Epoch")
        ax.grid(False)
    fig.colorbar(heatmap, ax=axes, label=label, format=fmt, pad=0.02)
    return fig


def plot_gradient_norms(
    values: dict[str, NDArray[np.float64]], activation_names: Sequence[str]
) -> Figure:
    norms = np.concatenate([blocks.ravel() for blocks in values.values()])
    positive = norms[norms > 0]
    norm = LogNorm(vmin=positive.min(), vmax=positive.max())
    return plot_epoch_heatmaps(
        values,
        activation_names,
        "Gradient propagation",
        "Mean batch gradient L2 norm",
        norm=norm,
        fmt=None,
    )


def plot_flagged_shares(
    values: dict[str, NDArray[np.float64]],
    activation_names: Sequence[str],
    title: str,
    label: str,
) -> Figure:
    peak = max(blocks.max() for blocks in values.values())
    ceiling = max(0.1, np.ceil(peak * 10) / 10)
    return plot_epoch_heatmaps(
        values,
        activation_names,
        title,
        label,
        norm=Normalize(0, ceiling),
        fmt=PercentFormatter(xmax=1, decimals=0),
    )


def plot_recovery(
    rates_by_network: dict[str, dict[str, NDArray[np.float64]]],
    epochs: Sequence[int],
    title: str,
) -> Figure:
    fig, axes = plt.subplots(
        2,
        len(rates_by_network),
        figsize=(11, 6.4),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    fig.suptitle(title)
    rate_peak = 0
    for column, (network, rates_by_activation) in enumerate(rates_by_network.items()):
        for name, activation_rates in rates_by_activation.items():
            for row, rates in enumerate(activation_rates):
                if np.isfinite(rates).any():
                    rate_peak = max(rate_peak, np.nanmax(rates))
                axes[row, column].plot(
                    epochs,
                    rates,
                    color=ACTIVATION_COLORS[name],
                    label=name,
                    marker="o",
                    markersize=2.8,
                    linestyle="--" if name == "Leaky ReLU" else "-",
                )
        axes[0, column].set_title(network)
        axes[1, column].set_xlabel("Epoch")
    ceiling = max(0.1, np.ceil(rate_peak * 10) / 10)
    axes[0, 0].set(ylabel="Immediate recovery", ylim=(-0.025, ceiling + 0.015))
    axes[1, 0].set(ylabel="Sustained recovery", xlim=(1, epochs[-1]))
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axes[1, 0].xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels))
    return fig


def plot_effective_rank(
    measurements: dict[str, dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]]],
    *,
    layers: Sequence[int],
    title: str,
    ylabel: str,
    percent: bool = False,
) -> Figure:
    fig, axes = plt.subplots(
        2, 3, figsize=(11, 6.5), sharex=True, sharey=True, layout="constrained"
    )
    fig.suptitle(title)
    layer_positions = np.asarray(layers)
    styles = [(COLORS["teal"], "o", -0.13), (COLORS["terracotta"], "s", 0.13)]
    for ax, (activation, by_width) in zip(axes.flat, measurements.items(), strict=True):
        for (label, (points, means)), (color, marker, offset) in zip(
            by_width.items(), styles, strict=True
        ):
            jitter = np.linspace(-0.085, 0.085, len(points))[:, None]
            ax.scatter(
                (layer_positions + offset + jitter).ravel(),
                points.ravel(),
                color=color,
                marker=marker,
                s=20,
                alpha=0.25,
                edgecolors="none",
            )
            ax.plot(
                layer_positions,
                means,
                label=label,
                color=color,
                marker=marker,
                linewidth=2.6,
                zorder=3,
            )
        ax.set_title(activation)
        ax.set_xticks(layers)
        ax.tick_params(labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    for ax in axes[-1]:
        ax.set_xlabel("Hidden layer")
    axes[0, 0].set_ylim(bottom=0)
    if percent:
        axes[0, 0].set_ylim(top=100)
        axes[0, 0].yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels))
    return fig


def plot_layer_cka(
    similarities: dict[str, dict[str, NDArray[np.float64]]],
    layers: Sequence[str],
) -> Figure:
    activation_names = list(next(iter(similarities.values())))
    network_count = len(similarities)
    row_count = (len(activation_names) + 1) // 2
    fig, axes = plt.subplots(
        row_count,
        2 * network_count,
        figsize=(11, 8.3),
        squeeze=False,
        layout="constrained",
    )
    fig.suptitle("Hidden-layer similarity")
    scores = np.concatenate(
        [
            values.ravel()
            for by_activation in similarities.values()
            for values in by_activation.values()
        ]
    )
    finite_scores = scores[np.isfinite(scores)]
    lower = (
        min(0.9, np.floor(10 * finite_scores.min()) / 10) if finite_scores.size else 0
    )
    norm = Normalize(vmin=lower, vmax=1)
    cmap = plt.get_cmap("viridis").with_extremes(bad="#DDDDDD")
    for index, name in enumerate(activation_names):
        row, group = divmod(index, 2)
        for column, (network, by_activation) in enumerate(similarities.items()):
            ax = axes[row, group * network_count + column]
            image = ax.imshow(
                by_activation[name], cmap=cmap, norm=norm, interpolation="nearest"
            )
            ax.set_xticks(range(len(layers)), labels=layers)
            ax.set_yticks(range(len(layers)), labels=layers)
            ax.tick_params(labelsize=8)
            ax.grid(False)
            ax.set_title(f"{name} · {network}", loc="center")
    fig.colorbar(image, ax=axes.ravel(), label="Linear CKA", shrink=0.85)
    return fig
