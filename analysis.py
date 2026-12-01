"""Plot prepared results for the activation and network-width comparisons."""

from collections.abc import Sequence
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import Formatter, MaxNLocator, PercentFormatter
from numpy.typing import NDArray

from theme import ACTIVATION_COLORS, BACKGROUND, COLORS, INK, MUTED, save_figure

LAYER_COLORS = list(COLORS.values())
DEPTH_MARKERS = ("o", "s", "^", "D", "v", "P")
SHARE_COLORS = LinearSegmentedColormap.from_list(
    "neuron_share", [BACKGROUND, COLORS["teal"], INK]
).with_extremes(bad="#C5C4BF")


def plot_depth_summary(
    accuracy: dict[tuple[int, str], NDArray[np.float64]],
    gradient_ratio: dict[tuple[int, str], NDArray[np.float64]],
    depths: Sequence[int],
    widths: dict[str, int],
) -> Figure:
    fig, axes = plt.subplots(
        2, 2, figsize=(11, 7), sharex=True, sharey="row", layout="constrained"
    )
    fig.suptitle("Validation accuracy and gradient propagation across depth")
    for col, (network, width) in enumerate(widths.items()):
        top, bottom = axes[:, col]
        top.set_title(f"{network} · {width} units")
        top.axhline(0.1, color=MUTED, linestyle=":", linewidth=1.3)
        for index, (name, color) in enumerate(ACTIVATION_COLORS.items()):
            values = accuracy[width, name]
            # Deterministic horizontal displacement separates coincident seed observations.
            offset = (index - 2.5) * 0.13
            x = (
                np.asarray(depths)[:, None]
                + offset
                + np.linspace(-0.045, 0.045, values.shape[1])
            )
            style = {
                "color": color,
                "marker": DEPTH_MARKERS[index],
                "linestyle": "--" if name == "Leaky ReLU" else "-",
                "label": name,
                "markersize": 4,
            }
            top.scatter(
                x.ravel(), values.ravel(), color=color, alpha=0.28, s=12, linewidths=0
            )
            top.plot(depths, values.mean(axis=1), **style)
            bottom.plot(depths, gradient_ratio[width, name].mean(axis=1), **style)
        bottom.set(xlabel="Hidden layers", xticks=depths, yscale="log")
        bottom.axhline(1, color=MUTED, linestyle=":", linewidth=1)
        top.set_ylim(0, 1)
    axes[0, 0].set_ylabel("Epoch-20 validation accuracy")
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 0].set_ylabel("Initial gradient RMS · first / last")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels))
    return fig


def plot_depth_learning(
    curves: dict[tuple[int, str], NDArray[np.float64]],
    depths: Sequence[int],
    widths: dict[str, int],
) -> Figure:
    fig, axes = plt.subplots(
        len(depths),
        2,
        figsize=(11, 2.2 * len(depths)),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    fig.suptitle("Training loss across depth")
    for col, (network, width) in enumerate(widths.items()):
        axes[0, col].set_title(f"{network} · {width} units")
        for row, depth in enumerate(depths):
            ax = axes[row, col]
            for index, (name, color) in enumerate(ACTIVATION_COLORS.items()):
                mean = curves[width, name][row].mean(axis=0)
                ax.plot(
                    np.arange(1, 1 + len(mean)),
                    mean,
                    color=color,
                    label=name,
                    linestyle="--" if name == "Leaky ReLU" else "-",
                    marker=DEPTH_MARKERS[index],
                    markevery=(index, 6),
                    markersize=3.5,
                )
            if col == 0:
                ax.set_ylabel(f"{depth} layers\nTraining loss (nats)")
        axes[-1, col].set(xlabel="Epoch", xticks=[1, 5, 10, 15, 20])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels))
    return fig


def plot_width_depth_gain(
    gains: NDArray[np.float64], names: Sequence[str], depths: Sequence[int]
) -> Figure:
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.set_title("How widening changes the depth penalty")
    limit = max(float(np.abs(gains).max()), 1)
    image = ax.imshow(gains, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    ax.set(
        xticks=range(len(depths)),
        xticklabels=depths,
        xlabel="Hidden layers",
        yticks=range(len(names)),
        yticklabels=names,
    )
    ax.grid(False)
    for (row, col), value in np.ndenumerate(gains):
        ax.text(
            col,
            row,
            f"{value:+.1f}",
            ha="center",
            va="center",
            color="white" if abs(value) > 0.62 * limit else INK,
        )
    fig.colorbar(image, ax=ax, label="Depth penalty avoided by widening (pp)")
    return fig


def depth_axes(
    depths: Sequence[int], widths: dict[str, int], title: str, *, sharey=False
):
    """Create one row per trained depth, keeping the two widths in the same order."""
    return _panel_axes([f"{d} layers" for d in depths], widths, title, sharey=sharey)


def _panel_axes(labels, widths, title, *, sharey=False):
    fig, axes = plt.subplots(
        len(labels),
        len(widths),
        squeeze=False,
        sharey=sharey,
        figsize=(10, 1.85 * len(labels) + 1),
        layout="constrained",
    )
    fig.suptitle(title)
    for ax, (network, width) in zip(axes[0], widths.items(), strict=True):
        ax.set_title(f"{network} · {width} units")
    for row, label in enumerate(labels):
        axes[row, 0].set_ylabel(label)
    return fig, axes


def plot_depth_curves(
    curves, depths, widths, title, *, xlabel="Epoch", percent=False, seed_points=False
):
    """Each series has shape (seeds, epochs or hidden layers)."""
    fig, axes = depth_axes(depths, widths, title, sharey=True)
    for row, depth in enumerate(depths):
        for col, width in enumerate(widths.values()):
            ax = axes[row, col]
            for i, (name, color) in enumerate(ACTIVATION_COLORS.items()):
                values = curves[depth, width, name]
                x = np.arange(1, values.shape[1] + 1)
                mean = values.mean(axis=0)
                ax.plot(
                    x,
                    mean,
                    label=name,
                    color=color,
                    marker=DEPTH_MARKERS[i],
                    markersize=3,
                    markevery=(i % 3, 5),
                    linestyle="--" if name == "Leaky ReLU" else "-",
                )
                if seed_points:
                    ax.scatter(
                        np.tile(x, len(values)),
                        values.ravel(),
                        s=6,
                        alpha=0.22,
                        color=color,
                        linewidths=0,
                    )
                elif len(values) > 1:
                    sd = values.std(axis=0, ddof=1)
                    ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.09)
            ax.set_xlim(0.8, x[-1] + 0.2)
            ax.set_xticks(
                [1, *range(2, len(x) + 1, 2)] if seed_points else [1, 5, 10, 15, 20]
            )
    if percent:
        axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1))
        axes[0, 0].set_ylim(0, 1)
    else:
        axes[0, 0].set_ylim(bottom=0)
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels))
    return fig


def plot_depth_generalization(test_accuracy, gaps, depths, widths):
    fig, axes = plt.subplots(
        2, 2, sharex=True, sharey="row", figsize=(10, 6), layout="constrained"
    )
    fig.suptitle("Generalization after epoch 20")
    for col, (network, width) in enumerate(widths.items()):
        axes[0, col].set_title(f"{network} · {width} units")
        for ax, observations in zip(axes[:, col], (test_accuracy, gaps), strict=True):
            for i, (name, color) in enumerate(ACTIVATION_COLORS.items()):
                values = observations[width, name]
                x = np.asarray(depths)[:, None] + np.linspace(
                    -0.12, 0.12, values.shape[1]
                )
                ax.scatter(x, values, s=8, alpha=0.28, color=color, linewidths=0)
                ax.plot(
                    depths,
                    values.mean(axis=1),
                    label=name,
                    color=color,
                    marker=DEPTH_MARKERS[i],
                    markersize=4,
                    linestyle="--" if name == "Leaky ReLU" else "-",
                )
        axes[0, col].axhline(0.1, linestyle=":", color=MUTED, linewidth=1)
        axes[1, col].axhline(0, linestyle=":", color=MUTED, linewidth=1)
        axes[1, col].set(xlabel="Hidden layers", xticks=depths)
    axes[0, 0].set(ylabel="Official test accuracy", ylim=(0, 1))
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 0].set_ylabel("Train − test (pp)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels))
    return fig


def plot_depth_maps(
    matrices,
    depths,
    widths,
    title,
    label,
    *,
    xlabel="Epoch",
    norm=None,
    bin_edges=None,
    output_layer=False,
    percent=False,
):
    """One matrix per architecture, with the native hidden-layer indices on y."""
    return plot_layer_maps(
        [(f"{d} layers", "", d) for d in depths],
        widths,
        title,
        values={("", d, w): m for (d, w), m in matrices.items()},
        label=label,
        xlabel=xlabel,
        norm=norm,
        edges={"": bin_edges} if bin_edges is not None else None,
        output_layer=output_layer,
        percent=percent,
    )


def plot_layer_maps(
    panels,
    widths,
    title,
    *,
    values,
    label,
    xlabel="Epoch",
    norm=None,
    edges=None,
    output_layer=False,
    percent=False,
):
    """Draw native layer indices for each (row label, activation, trained depth)."""
    fig, axes = _panel_axes([row_label for row_label, _, _ in panels], widths, title)
    for row, (_, name, depth) in enumerate(panels):
        bin_edges = edges[name] if edges is not None else None
        for col, width in enumerate(widths.values()):
            ax = axes[row, col]
            matrix = values[name, depth, width]
            rows, columns = matrix.shape
            left, right = (
                (bin_edges[0], bin_edges[-1])
                if bin_edges is not None
                else (0.5, columns + 0.5)
            )
            image = ax.imshow(
                matrix,
                origin="lower",
                interpolation="nearest",
                aspect="auto",
                extent=(left, right, 0.5, rows + 0.5),
                cmap=plt.get_cmap("viridis").with_extremes(bad="#C5C4BF"),
                norm=norm if norm is not None else Normalize(0, 1),
            )
            ticks = sorted({1, (depth + 1) // 2, depth})
            labels = [f"H{i}" for i in ticks]
            if output_layer:
                ticks.append(rows)
                labels.append("Out")
            ax.set_yticks(ticks, labels)
            if bin_edges is None:
                ax.set_xticks(ticks if xlabel == "Hidden layer" else [1, 5, 10, 15, 20])
    fig.supxlabel(xlabel)
    fig.colorbar(
        image,
        ax=axes.ravel().tolist(),
        label=label,
        shrink=0.75,
        format=PercentFormatter(1) if percent else None,
    )
    return fig


def plot_recovery_panels(panels, widths, title, *, rates):
    fig, axes = _panel_axes(
        [label for label, _, _ in panels], widths, title, sharey=True
    )
    for row, (_, name, depth) in enumerate(panels):
        for col, width in enumerate(widths.values()):
            ax = axes[row, col]
            immediate, sustained = rates[name, depth, width]
            epochs = np.arange(1, len(immediate) + 1)
            for values, label, style, marker in (
                (immediate, "Immediate", "-", "o"),
                (sustained, "Sustained", "--", "x"),
            ):
                ax.plot(
                    epochs,
                    values,
                    label=label,
                    linestyle=style,
                    marker=marker,
                    markersize=3,
                    color=ACTIVATION_COLORS[name],
                )
            if not np.isfinite(immediate).any():
                ax.text(
                    0.5,
                    0.5,
                    "No eligible neurons",
                    transform=ax.transAxes,
                    ha="center",
                    color=MUTED,
                )
            ax.set(xlim=(1, epochs[-1]), xticks=[1, *range(5, len(epochs) + 1, 5)])
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes[-1]:
        ax.set_xlabel("Epoch")
    # Neutral handles identify the two line styles across activation colors.
    handles = [
        Line2D([], [], color=INK, linestyle=style, marker=marker, markersize=3)
        for style, marker in (("-", "o"), ("--", "x"))
    ]
    fig.legend(handles, ["Immediate", "Sustained"], loc="outside lower center", ncols=2)
    return fig


def export_diagnostic_views(
    stem,
    title,
    render,
    *,
    names,
    depths,
    widths,
    preview_depth,
    preview_activation,
    compare=None,
):
    """Export both orientations, displaying just the requested notebook preview."""
    for name in names:
        panels = [(f"{d} layers", name, d) for d in depths]
        fig = render(panels, widths, f"{name} · {title}")
        save_figure(fig, f"{stem}-by-depth-{name.lower().replace(' ', '-')}")
        if preview_depth is None and name == preview_activation:
            plt.show()
        plt.close(fig)
    render_comparison = compare or render
    for d in depths:
        panels = [(name, name, d) for name in names]
        fig = render_comparison(panels, widths, f"{title} · {d} hidden layers")
        save_figure(fig, f"{stem}-depth-{d}-by-activation")
        if d == preview_depth:
            plt.show()
        plt.close(fig)


def plot_matched_layer_cka(means, valid_counts, model_index, names, widths, seed_count):
    """Compare networks at the same hidden-layer index on their common probe."""
    depth = means.shape[0]
    pairs = list(combinations(names, 2))
    fig, axes = plt.subplot_mosaic(
        [["left", "right"], ["paired", "paired"]],
        figsize=(11, 7.8),
        height_ratios=(len(pairs), len(names)),
        layout="constrained",
    )
    fig.suptitle(f"Same-layer similarity between networks · {depth} hidden layers")

    def draw(ax, indices, labels, title):
        left, right = zip(*indices, strict=True)
        values = means[:, left, right].T
        counts = valid_counts[:, left, right].T
        image = ax.imshow(
            values,
            aspect="auto",
            interpolation="nearest",
            vmin=0,
            vmax=1,
            cmap=plt.get_cmap("viridis").with_extremes(bad="#c5c4bf"),
        )
        row, col = np.where((counts > 0) & (counts < seed_count))
        ax.scatter(col, row, s=12, c="white", edgecolors=INK, linewidths=0.5)
        ax.set(
            title=title,
            yticks=range(len(labels)),
            yticklabels=labels,
            xlabel="Hidden layer",
            xticks=range(depth),
            xticklabels=range(1, depth + 1),
        )
        return image

    for side, (network, width) in zip(("left", "right"), widths.items(), strict=True):
        indices = [(model_index[a, width], model_index[b, width]) for a, b in pairs]
        draw(
            axes[side],
            indices,
            [f"{a} / {b}" for a, b in pairs],
            f"{network} · {width} units",
        )
    axes["right"].tick_params(labelleft=False)
    skinny, chubby = widths.values()
    indices = [(model_index[name, skinny], model_index[name, chubby]) for name in names]
    image = draw(axes["paired"], indices, names, "Skinny and Chubby · same activation")
    fig.colorbar(image, ax=list(axes.values()), label="Linear CKA", shrink=0.83)
    return fig


def plot_probe_profiles(
    profiles: dict[tuple[int, str, str], NDArray[np.float64]],
    widths: dict[str, int],
    depth: int,
    epoch: int,
) -> Figure:
    fig, axes = plt.subplots(
        3, 2, figsize=(11, 7.8), sharex=True, sharey="row", layout="constrained"
    )
    layers = np.arange(1, depth + 1)
    metrics = (
        ("gradient_rms", "Pre-activation gradient RMS"),
        ("variance", "Across-image variance"),
        ("effective_rank", "Effective rank"),
    )
    for col, (network, width) in enumerate(widths.items()):
        axes[0, col].set_title(f"{network} · {width} units")
        for row, (metric, label) in enumerate(metrics):
            ax = axes[row, col]
            for index, (name, color) in enumerate(ACTIVATION_COLORS.items()):
                ax.plot(
                    layers,
                    profiles[width, name, metric],
                    color=color,
                    label=name,
                    linestyle="--" if name == "Leaky ReLU" else "-",
                    marker=DEPTH_MARKERS[index],
                    markersize=3,
                )
            if row < 2:
                ax.set_yscale("log", nonpositive="mask")
            if col == 0:
                ax.set_ylabel(label)
        axes[-1, col].set(xlabel="Hidden layer", xticks=layers)
    fig.suptitle(f"{depth} hidden layers · probe at epoch {epoch}")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels))
    return fig


def plot_selected_layers(
    measurements: dict[tuple[int, str], NDArray[np.float64]],
    widths: dict[str, int],
    depth: int,
    activation: str,
) -> Figure:
    fig, axes = plt.subplots(
        3, 2, figsize=(10, 8.8), sharey="row", layout="constrained"
    )
    fig.suptitle(f"{activation} · {depth} hidden layers")
    for row, (metric, label) in enumerate(
        (
            ("final_cka", "Epoch-20 linear CKA"),
            ("dormancy", "Dormant share"),
            ("saturation", "Saturated share"),
        )
    ):
        for col, (network, width) in enumerate(widths.items()):
            ax = axes[row, col]
            data = measurements[width, metric]
            image = ax.imshow(
                data,
                aspect="auto",
                interpolation="nearest",
                origin="lower",
                extent=(0.5, data.shape[1] + 0.5, 0.5, depth + 0.5),
                cmap=plt.get_cmap("viridis").with_extremes(bad="#d9d9d9"),
                vmin=0,
                vmax=1,
            )
            ax.grid(False)
            ax.set(
                xlabel="Hidden layer" if row == 0 else "Epoch",
                yticks=range(1, depth + 1),
            )
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
            if row == 0:
                ax.set_title(f"{network} · {width} units")
            if col == 0:
                ax.set_ylabel("Hidden layer")
        fig.colorbar(image, ax=axes[row].tolist(), label=label, shrink=0.82)
    return fig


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
