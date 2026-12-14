"""Weighted velocity projection on the coarse Rayleigh--Benard grid.

The horizontal second-order backward difference acts at the stored periodic
locations. In y, divergence is a flux difference across control volumes with
faces at adjacent midpoints and at the physical walls y=0 and y=1. Interior
normal fluxes are linearly interpolated and wall fluxes linearly extrapolated
from the closest two stored rows. Those extrapolated wall fluxes and every
cell's divergence are constrained to zero. Tangential wall velocity is free.

The projection minimizes sum(dx * cell_height * |velocity_change|^2).
This defines a grid-specific Hodge projection for physical fields. No pressure,
buoyancy, or temperature boundary conditions are imposed.
"""

import numpy as np
import torch
from torch import nn


class SolenoidalProjector(nn.Module):
    """Input/output [...,channel,x,y], with (ux,uy) or (b,ux,uy,p) channels.

    Construct once from the stored coarse x and y vectors; call .to() with
    the evaluation device and real dtype (float32 or float64). All persistent
    buffers are real, including the two parts of the Fourier cross coefficient.
    """

    def __init__(self, x, y, *, y_walls=(0.0, 1.0)):
        super().__init__()
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if (x.ndim != 1 or y.ndim != 1 or min(x.size, y.size) < 4
                or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError("Provide finite one-dimensional coarse-grid coordinates.")
        dx = np.diff(x)
        if (np.min(dx) <= 0 or not np.allclose(dx, dx.mean(), rtol=1e-6, atol=1e-10)
                or np.min(np.diff(y)) <= 0):
            raise ValueError("x must be uniformly spaced and y strictly increasing.")
        lower, upper = y_walls
        if not (np.isfinite(lower) and np.isfinite(upper) and lower < y[0] < y[-1] < upper):
            raise ValueError("Use stored cell rows strictly inside both physical y walls.")
        self.nx, self.ny = x.size, y.size
        self.dx = float(dx.mean())

        faces = np.r_[lower, (y[:-1] + y[1:]) / 2, upper]
        heights = np.diff(faces)
        face_map = np.zeros((self.ny + 1, self.ny))
        rows = np.arange(1, self.ny)
        face_map[rows, rows - 1] = face_map[rows, rows] = 0.5
        low_offset = (y[0] - lower) / (y[1] - y[0])
        high_offset = (upper - y[-1]) / (y[-1] - y[-2])
        face_map[0, :2] = [1 + low_offset, -low_offset]
        face_map[-1, -2:] = [-high_offset, 1 + high_offset]
        walls = face_map[[0, -1]]
        dy = np.diff(face_map, axis=0) / heights[:, None]
        scale = np.sqrt(heights)

        # With vertical velocity measured in sqrt(cell_height) coordinates,
        # Z spans the nullspace of both wall-flux rows. Dy restricted to that
        # space has full column rank: Dy v=0 and zero wall flux imply zero
        # interior face fluxes; the extrapolated wall eliminates the remaining
        # alternating sequence of cell values.
        _, _, right = np.linalg.svd(walls / scale, full_matrices=True)
        z = right[2:].T
        restricted = (scale[:, None] * dy / scale[None, :]) @ z
        u_modes, singular, vt = np.linalg.svd(restricted, full_matrices=False)
        if singular[-1] <= np.finfo(float).eps * max(dy.shape) * singular[0]:
            raise ValueError("Vertical divergence on wall-admissible velocities lost rank.")
        v_modes = z @ vt.T

        # The backward derivative symbol has no blind checkerboard mode.
        # Unlike a real collocated spectral derivative, even-size Nyquist has
        # the real multiplier 4/dx. The horizontal mean is handled separately.
        theta = 2 * np.pi * np.fft.rfftfreq(self.nx)
        alpha_real = (1 - np.cos(theta)) ** 2 / self.dx
        alpha_imag = np.sin(theta) * (2 - np.cos(theta)) / self.dx
        if self.nx % 2 == 0:
            alpha_imag[-1] = 0
        alpha_sq = (alpha_real**2 + alpha_imag**2)[:, None]
        denominator = alpha_sq + singular[None, :] ** 2
        keep_u = singular[None, :] ** 2 / denominator
        keep_u[0] = 0
        # Per singular mode the constraint is alpha*u + singular*v = 0.
        # The orthogonal projector onto its null line has diagonal entries
        # singular^2/denominator and |alpha|^2/denominator.
        buffers = {
            "cell_heights": heights,
            "wall_matrix_t": walls.T,
            "dy_matrix_t": dy.T,
            "analyze_u": scale[:, None] * u_modes,
            "analyze_v": scale[:, None] * v_modes,
            "synthesize_u": u_modes.T / scale[None, :],
            "synthesize_v": v_modes.T / scale[None, :],
            "keep_u": keep_u,
            "keep_v": alpha_sq / denominator,
            "cross_real": -alpha_real[:, None] * singular[None, :] / denominator,
            "cross_imag": -alpha_imag[:, None] * singular[None, :] / denominator,
        }
        for name, array in buffers.items():
            self.register_buffer(name, torch.from_numpy(np.ascontiguousarray(array)))

    def _velocity(self, fields):
        if fields.ndim < 3 or fields.shape[-2:] != (self.nx, self.ny):
            raise ValueError(f"Input must end in (channels,{self.nx},{self.ny}).")
        if fields.dtype not in (torch.float32, torch.float64):
            raise TypeError("Use float32 or float64 physical fields.")
        if fields.dtype != self.keep_u.dtype or fields.device != self.keep_u.device:
            raise ValueError("Move the projector to the input dtype and device with .to().")
        if fields.shape[-3] == 4:
            return fields[..., 1, :, :], fields[..., 2, :, :]
        if fields.shape[-3] == 2:
            return fields[..., 0, :, :], fields[..., 1, :, :]
        raise ValueError("Use (ux,uy) or (b,ux,uy,p) channels.")

    def wall_normal(self, fields):
        """Extrapolated vertical velocities at bottom/top, [...,x,2]."""
        _, uy = self._velocity(fields)
        return uy @ self.wall_matrix_t

    def divergence(self, fields):
        """Cellwise divergence using the same operators as the projection."""
        ux, uy = self._velocity(fields)
        dx_ux = (3 * ux - 4 * torch.roll(ux, 1, -2) + torch.roll(ux, 2, -2)) / (2 * self.dx)
        return dx_ux + uy @ self.dy_matrix_t

    def forward(self, fields):
        ux, uy = self._velocity(fields)
        mean_u = ux.mean(dim=-2, keepdim=True)
        u_coeff = torch.fft.rfft((ux - mean_u) @ self.analyze_u, dim=-2)
        v_coeff = torch.fft.rfft(uy @ self.analyze_v, dim=-2)
        cross = torch.complex(self.cross_real, self.cross_imag)
        corrected_u = torch.fft.irfft(
            self.keep_u * u_coeff + cross.conj() * v_coeff, n=self.nx, dim=-2
        ) @ self.synthesize_u + mean_u
        corrected_v = torch.fft.irfft(
            cross * u_coeff + self.keep_v * v_coeff, n=self.nx, dim=-2
        ) @ self.synthesize_v
        if fields.shape[-3] == 2:
            return torch.stack((corrected_u, corrected_v), dim=-3)
        return torch.stack((fields[..., 0, :, :], corrected_u, corrected_v, fields[..., 3, :, :]), dim=-3)
