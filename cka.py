"""Conventional linear centered kernel alignment for matched layer outputs."""

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray
from torch import Tensor

type LayerOutputs = Mapping[str, ArrayLike | Tensor]
type Matrix = NDArray[np.float64]


class LinearCKA:
    """Compute layer-by-layer CKA in the order of the supplied mapping."""

    @classmethod
    def layer_cka(cls, distributions: LayerOutputs, sample_count: int) -> Matrix:
        """Compute linear CKA in feature space, with NaN for constant layers."""
        centered_layers = [
            features - features.mean(axis=0)
            for features in cls._shifted_layers(distributions, sample_count)
        ]
        norms = [np.linalg.norm(features.T @ features) for features in centered_layers]
        layer_count = len(centered_layers)
        similarities = np.full((layer_count, layer_count), np.nan)
        for row, left in enumerate(centered_layers):
            if norms[row] == 0:
                continue
            similarities[row, row] = 1
            for column in range(row + 1, layer_count):
                denominator = norms[row] * norms[column]
                if denominator:
                    cross_norm = np.linalg.norm(left.T @ centered_layers[column])
                    score = min(1.0, cross_norm**2 / denominator)
                    similarities[row, column] = similarities[column, row] = score
        return similarities

    @classmethod
    def gram_cka_reference(cls, distributions: LayerOutputs) -> Matrix:
        """Compute the same statistic using explicitly centered sample-space Gram matrices."""
        grams = []
        for features in cls._shifted_layers(distributions):
            gram = features @ features.T
            grams.append(
                gram
                - gram.mean(axis=0)
                - gram.mean(axis=1, keepdims=True)
                + gram.mean()
            )
        if not grams:
            return np.empty((0, 0), dtype=np.float64)

        flattened = np.array(grams).reshape(len(grams), -1)
        norms = np.linalg.norm(flattened, axis=1)
        denominators = np.outer(norms, norms)
        return np.divide(
            flattened @ flattened.T,
            denominators,
            out=np.full(denominators.shape, np.nan),
            where=denominators > 0,
        )

    @staticmethod
    def _shifted_layers(
        distributions: LayerOutputs, sample_count: int | None = None
    ) -> list[Matrix]:
        layers = []
        for values in distributions.values():
            features = np.asarray(values, dtype=np.float64)
            if features.ndim != 2 or not features.shape[0]:
                raise ValueError(
                    "Each layer must have one row per image in the shared probe."
                )
            if sample_count is None:
                sample_count = features.shape[0]
            if features.shape[0] != sample_count:
                raise ValueError(
                    "Each layer must have one row per image in the shared probe."
                )
            # A common translation leaves centered features and Gram matrices unchanged.
            layers.append(features - features[0])
        return layers
