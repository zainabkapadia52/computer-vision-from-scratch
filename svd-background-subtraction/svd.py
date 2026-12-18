"""Singular value decomposition from scratch, and low-rank approximation."""

import numpy as np


def compute_svd(matrix):
    """Decompose ``matrix`` (m x n) into U, singular values and V^T.

    Uses the eigendecomposition of A^T A: its eigenvectors are the right
    singular vectors, the square roots of its eigenvalues are the singular
    values, and each left singular vector is u_i = A v_i / sigma_i.

    Returns ``(u, s, v_transpose)`` with singular values in descending order.
    """
    A = matrix.astype(float)
    m, n = A.shape

    evals, evecs = np.linalg.eigh(A.T @ A)

    # eigh returns ascending eigenvalues; SVD wants them largest first
    idx = np.argsort(evals)[::-1]
    evals = evals[idx]
    evecs = evecs[:, idx]

    s = np.sqrt(np.maximum(evals, 0))

    u = np.zeros((m, len(s)))
    for i, sigma in enumerate(s):
        if sigma > 1e-10:
            u[:, i] = (A @ evecs[:, i]) / sigma

    return u, s, evecs.T


def low_rank_approximation(matrix, k):
    """Rebuild ``matrix`` from its top ``k`` singular values and vectors."""
    u, s, v_transpose = compute_svd(matrix)
    approx = np.zeros(matrix.shape)
    for i in range(k):
        approx += s[i] * np.outer(u[:, i], v_transpose[i, :])
    return approx


def reconstruction_error(original, reconstructed):
    """Mean squared error between two matrices of the same shape."""
    return float(np.mean((original - reconstructed) ** 2))
