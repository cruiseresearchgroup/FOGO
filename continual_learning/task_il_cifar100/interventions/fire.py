"""
interventions/fire.py — FIRE weight orthogonalization for continual learning.

Original FIRE (Kumar et al.): orthogonalize + kaiming rescale.
    Designed for training from scratch. Destroys pretrained features.

FIRE v2 (norm-preserving): orthogonalize + restore original Frobenius norm.
    Safe for pretrained models. Refreshes orthogonality without changing
    the energy of each weight tensor.

Usage in train.py:
    fire(model, iteration=10, pretrained=True)   # v2: norm-preserving
    fire(model, iteration=10, pretrained=False)   # original: kaiming rescale
"""

import torch
from torch import nn
import numpy as np


def newton_schulz(matrix, num_iters=10):
    """Newton-Schulz iteration → nearest orthogonal matrix."""
    a, b = (1.5, -0.5)
    assert matrix.ndim == 2
    do_transpose = matrix.size(1) > matrix.size(0)

    X = matrix
    if do_transpose:
        X = X.T

    X = X / (X.norm() + 1e-7)
    for _ in range(num_iters):
        A = X.T @ X
        X = a * X + b * X @ A

    if do_transpose:
        X = X.T
    return X


@torch.no_grad()
def fire(model, iteration, is_vit=False, pretrained=True):
    """
    Orthogonalize weight matrices using Newton-Schulz iteration.

    Args:
        model:      The neural network.
        iteration:  Number of NS iterations (10 is usually enough).
        is_vit:     If True, only apply to q/k projections.
        pretrained: If True, preserve original Frobenius norm per layer (v2).
                    If False, use kaiming rescaling (original FIRE).
    """
    for name, m in model.named_modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            param = m.weight

            if is_vit:
                m_type = name.split(".")[-1]
                if m_type not in ["to_q", "to_k"]:
                    continue

            weight_matrix = param.data.detach().clone()

            # Save original norm before orthogonalization
            orig_norm = weight_matrix.norm().item()

            if weight_matrix.ndim == 4:
                ortho_weight_matrix = torch.zeros_like(weight_matrix)
                for i in range(weight_matrix.shape[2]):
                    for j in range(weight_matrix.shape[3]):
                        ortho_weight_matrix[:, :, i, j] = newton_schulz(
                            weight_matrix[:, :, i, j], num_iters=iteration)
            else:
                ortho_weight_matrix = newton_schulz(weight_matrix, num_iters=iteration)

            if pretrained:
                # v2: restore original Frobenius norm
                ortho_norm = ortho_weight_matrix.norm().item()
                if ortho_norm > 1e-8:
                    ortho_weight_matrix *= (orig_norm / ortho_norm)
            else:
                # Original FIRE: kaiming rescaling
                kernel_size = (weight_matrix.shape[2] * weight_matrix.shape[3]
                               if weight_matrix.ndim == 4 else 1.0)
                scale = np.sqrt(weight_matrix.shape[0] / weight_matrix.shape[1]) / kernel_size
                ortho_weight_matrix *= scale

            param.data = ortho_weight_matrix
            
# import torch
# from torch import nn
# import numpy as np

# @torch.no_grad()
# def fire(model, iteration, is_vit=False):
#     for name, m in model.named_modules():
#         if isinstance(m, (nn.Linear, nn.Conv2d)):
#             param = m.weight

#             if is_vit:
#                 m_type = name.split(".")[-1]
#                 if m_type not in ["to_q", "to_k"]: # only perform on mlp for q and k
#                     continue

#             weight_matrix = param.data.detach().clone()
#             if weight_matrix.ndim == 4:
#                 ortho_weight_matrix = torch.zeros_like(weight_matrix)
#                 for i in range(weight_matrix.shape[2]):
#                     for j in range(weight_matrix.shape[3]):
#                         ortho_weight_matrix[:,:,i,j] = newton_schulz(weight_matrix[:,:,i,j], num_iters=iteration)
#             else:
#                 ortho_weight_matrix = newton_schulz(weight_matrix, num_iters=iteration)

#             # scale = sqrt(d_out/d_in) / kernel_size
#             kernel_size = weight_matrix.shape[2]*weight_matrix.shape[3] if weight_matrix.ndim==4 else 1.0
#             scale = np.sqrt(weight_matrix.shape[0]/weight_matrix.shape[1]) / kernel_size
#             ortho_weight_matrix *= scale
#             param.data = ortho_weight_matrix

# def newton_schulz(matrix, num_iters=10):
#     a, b = (1.5, -0.5)
#     assert matrix.ndim == 2
#     do_transpose = matrix.size(1) > matrix.size(0)

#     X = matrix
#     if do_transpose:
#         X = X.T

#     X = X / X.norm()
#     for _ in range(num_iters):
#         A = X.T @ X
#         X = a * X + b * X @ A

#     if do_transpose:
#         X = X.T
#     return X
