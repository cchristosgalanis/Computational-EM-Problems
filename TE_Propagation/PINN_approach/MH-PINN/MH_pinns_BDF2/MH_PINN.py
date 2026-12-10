import torch
torch.set_default_dtype(torch.float64)
import numpy as np
import torch.nn as nn
import Config as cfg
import pandas as pd
import os
import functions as fn
import matplotlib.pyplot as plt


"""
    main file for MH-PINN approach.
"""


# SIREN activation function
class Sine(nn.Module):
    def __init__(self, omega0: float = 5.0):
        super(Sine, self).__init__()
        self.omega0 = omega0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega0 * x)


# MH-PINN solver class
class MH_PINN(nn.Module):
    def __init__(
        self,
        hidden_layers=[128, 128, 128, 128],
        first_omega0=5.0,
        hidden_omega0=1.0,
        R_in=1e-4,
        L=0.5,
        center=(0.5, 0.3),
        gauss_pulse=(2.0, 0.5, 0.3, 0.1),  # (H0, mean_x, mean_y, sigma_g)
        t_start=0.0,
        dt_window=1.0
    ):
        super(MH_PINN, self).__init__()

        # geometry variables & Coordinate Mapping
        self.R_in = float(R_in)
        self.L = float(L)
        self.xc = float(center[0])
        self.yc = float(center[1])
        self.t_start = float(t_start)
        self.dt_window = float(dt_window)
        self.prev_model = None

        self.H0, self.mean_x, self.mean_y, self.sigma_g = gauss_pulse

        # Stream 1: FCNN Stream ((x_s, y_s, t_siren) -> 1 output N (Neural envelope))
        layer_sizes = [3] + hidden_layers + [1]
        self.network = nn.ModuleList()

        for i in range(len(layer_sizes) - 1):
            is_first = (i == 0)
            is_last = (i == len(layer_sizes) - 2)
            linear = nn.Linear(layer_sizes[i], layer_sizes[i + 1], dtype=torch.float64)
            omega = first_omega0 if is_first else hidden_omega0

            # initialize SIREN weights
            self._init_siren_weights(linear, is_first, omega)
            self.network.append(linear)

            if not is_last:
                self.network.append(Sine(omega0=omega))

    def _init_siren_weights(self, linear: nn.Linear, is_first: bool, omega0: float):
        with torch.no_grad():
            num_in = linear.weight.size(1)
            if is_first:
                bound = 1.0 / num_in
            else:
                bound = np.sqrt(6.0 / num_in) / omega0

            linear.weight.uniform_(-bound, bound)
            linear.bias.zero_()

    # Stream 2: Deterministic Coordinate Mapping
    def map_r(self, xi: torch.Tensor) -> torch.Tensor:
        return self.R_in + self.L * (1.0 + xi) / (1.0 - xi + 1e-8)

    def map_jacobian(self, xi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        J = (2.0 * self.L) / ((1.0 - xi + 1e-8) ** 2)
        J_der = (4.0 * self.L) / ((1.0 - xi + 1e-8) ** 3)
        return J, J_der

    def cart_to_xi_theta(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dx = x - self.xc
        dy = y - self.yc

        r = torch.sqrt(dx**2 + dy**2 + 1e-12)
        theta = torch.remainder(torch.atan2(dy, dx), 2.0 * np.pi)

        # reverse: xi = (r - Rin - L) / (r - Rin + L)
        xi = (r - self.R_in - self.L) / (r - self.R_in + self.L + 1e-8)
        xi = torch.clamp(xi, min=-1.0, max=0.999)
        return r, xi, theta

    # Hard constraints: Deterministic Functions Φ(r) & H0(r, theta)
    def radiation_factor(self, r: torch.Tensor) -> torch.Tensor:
        return 1.0 / torch.sqrt(r + 0.5)

    def gaussian_pulse(self, r: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        x = self.xc + r * torch.cos(theta)
        y = self.yc + r * torch.sin(theta)
        return self.H0 * torch.exp(-((x - self.mean_x) ** 2 + (y - self.mean_y) ** 2) / (2.0 * self.sigma_g**2))

    # function to compute U with normalized local time for SIREN
    def U_compute(self, xi: torch.Tensor, theta: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        tau_hat = (t - self.t_start) / self.dt_window   # in [0, 1]
        t_siren = 2.0 * tau_hat - 1.0                   # in [-1, 1] (matches spatial scale for SIREN)

        s_xi = (1.0 + xi) / 2.0
        x_s = s_xi * torch.cos(theta)
        y_s = s_xi * torch.sin(theta)

        inputs = torch.cat([x_s, y_s, t_siren], dim=1)

        # predict Neural envelope (Stream 1)
        h = inputs
        for layer in self.network:
            h = layer(h)
        N_envelope = h  # [N, 1]

        r = self.map_r(xi)
        Phi = self.radiation_factor(r)

        return Phi * (tau_hat**2) * N_envelope

    # Forward pass
    def forward(self, xi: torch.Tensor, theta: torch.Tensor, t: torch.Tensor, prev_model=None) -> torch.Tensor:
        t_norm = t - self.t_start
        r = self.map_r(xi)
        U = self.U_compute(xi, theta, t)

        # hard constraints module
        active_prev = prev_model if prev_model is not None else self.prev_model

        if active_prev is None:
            H0 = self.gaussian_pulse(r, theta)
            V0 = torch.zeros_like(H0, dtype=torch.float64)
        else:
            with torch.enable_grad():
                t_prev = torch.full_like(t, self.t_start, dtype=torch.float64).detach().requires_grad_(True)
                H0_prev = active_prev(xi.detach(), theta.detach(), t_prev)
                V0_prev = torch.autograd.grad(
                    H0_prev,
                    t_prev,
                    grad_outputs=torch.ones_like(H0_prev),
                    create_graph=False
                )[0]
                H0 = H0_prev.detach()
                V0 = V0_prev.detach()

        return H0 + V0 * t_norm + U


def predict_hz_at_time(trained_models, x_grid, y_grid, t_value, device):
    num_windows = len(trained_models)
    dt_window = (cfg.tau_end - cfg.tau_start) / num_windows

    window_idx = int((t_value - cfg.tau_start) / dt_window)
    window_idx = min(max(window_idx, 0), num_windows - 1)

    active_model = trained_models[window_idx]
    prev_model = trained_models[window_idx - 1] if window_idx > 0 else None
    active_model.eval()

    nx, ny = x_grid.shape
    x_flat = torch.tensor(x_grid.flatten(), dtype=torch.float64, device=device).unsqueeze(1)
    y_flat = torch.tensor(y_grid.flatten(), dtype=torch.float64, device=device).unsqueeze(1)
    t_flat = torch.full_like(x_flat, fill_value=t_value, dtype=torch.float64)

    with torch.no_grad():
        _, xi_flat, theta_flat = active_model.cart_to_xi_theta(x_flat, y_flat)
        Hz_pred = active_model(xi_flat, theta_flat, t_flat, prev_model=prev_model)

    return Hz_pred.cpu().numpy().reshape(nx, ny)


if __name__ == "__main__":
    NUM_CORES = 8
    os.environ["OMP_NUM_THREADS"] = str(NUM_CORES)
    os.environ["MKL_NUM_THREADS"] = str(NUM_CORES)
    torch.set_num_threads(NUM_CORES)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    num_windows = 15