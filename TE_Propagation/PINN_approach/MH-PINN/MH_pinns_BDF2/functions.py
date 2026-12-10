import torch
torch.set_default_dtype(torch.float64)
import numpy as np
import Config as cfg
import copy


# function to create collocation points for PDE
def collocation_points(N_pde: int, t_start: float, t_end: float, device: str = "cpu") -> torch.Tensor:
    xi_min = cfg.xi_min
    xi_max = cfg.xi_max

    pde_points = torch.rand(N_pde, 3, dtype=torch.float64, device=device)

    # xi sampling in [xi_min, xi_max]
    pde_points[:, 0] = xi_min + pde_points[:, 0] * (xi_max - xi_min)

    # theta sampling in [0, 2π]
    pde_points[:, 1] = pde_points[:, 1] * (2.0 * np.pi)

    # time sampling
    pde_points[:, 2] = t_start + pde_points[:, 2] * (t_end - t_start)

    pde_points.requires_grad_(True)

    return pde_points


# function to compute Laplacian operator
def compute_laplacian(field: torch.Tensor, xi: torch.Tensor, theta: torch.Tensor, model, create_graph: bool = True) -> torch.Tensor:
    ones = torch.ones_like(field)

    # partial derivatives with respect to xi
    df_dxi = torch.autograd.grad(
        field, xi, grad_outputs=ones, create_graph=True, retain_graph=True
    )[0]

    d2f_dxi2 = torch.autograd.grad(
        df_dxi, xi, grad_outputs=ones, create_graph=create_graph, retain_graph=True
    )[0]

    # partial derivatives with respect to theta
    df_dtheta = torch.autograd.grad(
        field, theta, grad_outputs=ones, create_graph=True, retain_graph=True
    )[0]

    d2f_dtheta2 = torch.autograd.grad(
        df_dtheta, theta, grad_outputs=ones, create_graph=create_graph, retain_graph=True
    )[0]

    r = model.map_r(xi)
    J, J_der = model.map_jacobian(xi)

    laplacian = (1.0 / J**2) * d2f_dxi2 + ((1.0 / (r * J)) - (J_der / J**3)) * df_dxi + (1.0 / r**2) * d2f_dtheta2

    # derivative with respect to x
    df_dx = ((torch.cos(theta) / J) * df_dxi) - ((torch.sin(theta) / r) * df_dtheta)

    # smooth dielectric surface
    x = model.xc + r * torch.cos(theta)
    tanh_val = torch.tanh((x - cfg.x_interface) / cfg.delta)
    eps_r = 1.0 + ((cfg.eps_r - 1.0) / 2.0) * (1.0 + tanh_val)
    eps_r_der = ((cfg.eps_r - 1.0) / (2.0 * cfg.delta)) * (1.0 - tanh_val**2)

    return (laplacian / eps_r) - (eps_r_der / (eps_r**2)) * df_dx


# function to compute residual function
def residual_function(model, xi, theta, t, lap_H0, lap_V0) -> torch.Tensor:
    """
        By using specific approach, there is need only for PDE residual function.
        Autograd with respect to t automatically applies the chain rule through tau_hat.
    """
    U = model.U_compute(xi, theta, t)
    ones = torch.ones_like(U)

    # get 2nd derivative of U with respect to time
    dU_dt = torch.autograd.grad(
        U, t, grad_outputs=ones, create_graph=True, retain_graph=True
    )[0]

    d2U_dt2 = torch.autograd.grad(
        dU_dt, t, grad_outputs=ones, create_graph=True, retain_graph=True
    )[0]

    # compute Laplacian for U
    lap_U = compute_laplacian(U, xi, theta, model, create_graph=True)

    # total Laplacian
    t_norm = t - model.t_start
    lap_Hz = lap_H0 + t_norm * lap_V0 + lap_U

    # PDE residual (no r_weight)
    R = d2U_dt2 - lap_Hz

    return torch.mean(R**2)


# training function (Time Marching)
def train_time_marching(
    model,
    num_windows: int = 15,
    adam_epochs: int = 2500,
    lbfgs_max_iter: int = 2000,
    lr_adam: float = 5e-4,
    lr_lbfgs: float = 1.0,
    device: str = "cpu"
):
    trained_models = []
    dt_window = (cfg.tau_end - cfg.tau_start) / num_windows
    prev_model = None
    current_model = model.to(device).double()

    # const spatial collocation points for all windows
    N_global = int(0.75 * cfg.N_pde)
    N_int = cfg.N_pde - N_global

    xi_global = cfg.xi_min + torch.rand(N_global, 1, dtype=torch.float64, device=device) * (cfg.xi_max - cfg.xi_min)
    theta_global = torch.rand(N_global, 1, dtype=torch.float64, device=device) * 2.0 * np.pi

    # cartesian sampling around dielectric interface
    band_half_width = 3.0 * cfg.delta
    x_int = (cfg.x_interface - band_half_width) + torch.rand(N_int, 1, dtype=torch.float64, device=device) * (2.0 * band_half_width)
    y_int = cfg.y_start + torch.rand(N_int, 1, dtype=torch.float64, device=device) * (cfg.y_end - cfg.y_start)
    _, xi_int, theta_int = current_model.cart_to_xi_theta(x_int, y_int)

    xi_const = torch.cat([xi_global, xi_int], dim=0).detach().requires_grad_(True)
    theta_const = torch.cat([theta_global, theta_int], dim=0).detach().requires_grad_(True)

    # initial Laplacian at t = 0
    r_const = current_model.map_r(xi_const)
    H0_init = current_model.gaussian_pulse(r_const, theta_const)
    lap_H0 = compute_laplacian(H0_init, xi_const, theta_const, current_model, create_graph=False).detach()
    lap_V0 = torch.zeros_like(lap_H0, dtype=torch.float64)

    for w in range(num_windows):
        t_w_start = cfg.tau_start + w * dt_window
        t_w_end = t_w_start + dt_window

        print(f"\nTime Window {w+1}/{num_windows}: tau in [{t_w_start:.3e}, {t_w_end:.3e}]")

        current_model.t_start = float(t_w_start)
        current_model.dt_window = float(dt_window)
        current_model.prev_model = prev_model

        # random time for current time window
        t_col = (t_w_start + torch.rand(cfg.N_pde, 1, dtype=torch.float64, device=device) * dt_window).requires_grad_(True)

        # Adam optimizer
        print("==== Adam Training ====")
        optim_adam = torch.optim.Adam(current_model.parameters(), lr=lr_adam)
        current_model.train()

        for epoch in range(1, adam_epochs + 1):
            optim_adam.zero_grad()
            loss = residual_function(current_model, xi_const, theta_const, t_col, lap_H0, lap_V0)
            loss.backward()
            optim_adam.step()

            if epoch == 1 or epoch % 500 == 0 or epoch == adam_epochs:
                print(f"Window [{w+1}/{num_windows}] | Adam Epoch: {epoch:04d}/{adam_epochs} | Loss: {loss.item():.6e}")

        # L-BFGS optimizer
        print("=== L-BFGS Optimizer ===")
        optimizer_lbfgs = torch.optim.LBFGS(
            current_model.parameters(),
            lr=lr_lbfgs,
            max_iter=lbfgs_max_iter,
            history_size=50,
            line_search_fn="strong_wolfe"
        )

        lbfgs_step = [0]

        def closure():
            optimizer_lbfgs.zero_grad()
            loss = residual_function(current_model, xi_const, theta_const, t_col, lap_H0, lap_V0)
            loss.backward()
            if lbfgs_step[0] % 100 == 0:
                print(f"Window [{w+1}/{num_windows}] | L-BFGS Step: {lbfgs_step[0]:04d} | Loss: {loss.item():.6e}")
            lbfgs_step[0] += 1
            return loss

        optimizer_lbfgs.step(closure)

        # update lap_H0 and lap_V0 for next window (BDF2 on 2nd-order spatial Laplacian)
        h_bdf = cfg.bdf2_alpha * dt_window

        t_0 = torch.full_like(xi_const, fill_value=t_w_end, dtype=torch.float64)
        t_1 = torch.full_like(xi_const, fill_value=t_w_end - h_bdf, dtype=torch.float64)
        t_2 = torch.full_like(xi_const, fill_value=t_w_end - 2.0 * h_bdf, dtype=torch.float64)

        U_0 = current_model.U_compute(xi_const, theta_const, t_0)
        g_0 = compute_laplacian(U_0, xi_const, theta_const, current_model, create_graph=False).detach()

        U_1 = current_model.U_compute(xi_const, theta_const, t_1)
        g_1 = compute_laplacian(U_1, xi_const, theta_const, current_model, create_graph=False).detach()

        U_2 = current_model.U_compute(xi_const, theta_const, t_2)
        g_2 = compute_laplacian(U_2, xi_const, theta_const, current_model, create_graph=False).detach()

        # 2nd-order backward finite difference (avoids 3rd-order mixed AD derivatives)
        lap_dU_dt_end = (3.0 * g_0 - 4.0 * g_1 + g_2) / (2.0 * h_bdf)

        lap_H0 = (lap_H0 + dt_window * lap_V0 + g_0).detach()
        lap_V0 = (lap_V0 + lap_dU_dt_end).detach()

        print(
            f"Window [{w+1}/{num_windows}] Diagnostics | "
            f"max|lap_H0|: {lap_H0.abs().max().item():.3e} | "
            f"max|lap_V0|: {lap_V0.abs().max().item():.3e}"
        )

        # save trained model
        finished_model = copy.deepcopy(current_model)
        finished_model.eval()
        for param in finished_model.parameters():
            param.requires_grad = False

        trained_models.append(finished_model)
        prev_model = finished_model

        current_model = copy.deepcopy(current_model).to(device).double()
        for param in current_model.parameters():
            param.requires_grad = True

    return trained_models


# training function (Full Domain)
def train_standard(
    model,
    adam_epochs: int = 8000,
    lbfgs_max_iter: int = 3000,
    lr_adam: float = 5e-4,
    lr_lbfgs: float = 1.0,
    N_pde: int = cfg.N_pde,
    device: str = "cpu"
):
    model = model.to(device).double()
    model.t_start = float(cfg.tau_start)
    model.dt_window = float(cfg.tau_end - cfg.tau_start)
    model.prev_model = None

    N_global = int(0.75 * N_pde)
    N_int = N_pde - N_global

    xi_global = cfg.xi_min + torch.rand(N_global, 1, dtype=torch.float64, device=device) * (cfg.xi_max - cfg.xi_min)
    theta_global = torch.rand(N_global, 1, dtype=torch.float64, device=device) * 2.0 * np.pi

    band_half_width = 3.0 * cfg.delta
    x_int = (cfg.x_interface - band_half_width) + torch.rand(N_int, 1, dtype=torch.float64, device=device) * (2.0 * band_half_width)
    y_int = cfg.y_start + torch.rand(N_int, 1, dtype=torch.float64, device=device) * (cfg.y_end - cfg.y_start)
    _, xi_int, theta_int = model.cart_to_xi_theta(x_int, y_int)

    xi_col = torch.cat([xi_global, xi_int], dim=0).detach().requires_grad_(True)
    theta_col = torch.cat([theta_global, theta_int], dim=0).detach().requires_grad_(True)

    t_col = (cfg.tau_start + torch.rand(N_pde, 1, dtype=torch.float64, device=device) * (cfg.tau_end - cfg.tau_start)).requires_grad_(True)

    r_col = model.map_r(xi_col)
    H0_init = model.gaussian_pulse(r_col, theta_col)
    lap_H0 = compute_laplacian(H0_init, xi_col, theta_col, model, create_graph=False).detach()
    lap_V0 = torch.zeros_like(lap_H0, dtype=torch.float64)

    print("==== Adam Training (Full Domain) ====")
    optim_adam = torch.optim.Adam(model.parameters(), lr=lr_adam)
    model.train()

    for epoch in range(1, adam_epochs + 1):
        optim_adam.zero_grad()
        loss = residual_function(model, xi_col, theta_col, t_col, lap_H0, lap_V0)
        loss.backward()
        optim_adam.step()

        if epoch == 1 or epoch % 500 == 0 or epoch == adam_epochs:
            print(f"Adam Epoch: {epoch:05d}/{adam_epochs} | Loss: {loss.item():.6e}")

    print("\n==== L-BFGS Optimizer (Full Domain) ====")
    optimizer_lbfgs = torch.optim.LBFGS(
        model.parameters(),
        lr=lr_lbfgs,
        max_iter=lbfgs_max_iter,
        history_size=50,
        line_search_fn="strong_wolfe"
    )

    lbfgs_step = [0]

    def closure():
        optimizer_lbfgs.zero_grad()
        loss = residual_function(model, xi_col, theta_col, t_col, lap_H0, lap_V0)
        loss.backward()
        if lbfgs_step[0] % 100 == 0:
            print(f"L-BFGS Step: {lbfgs_step[0]:04d} | Loss: {loss.item():.6e}")
        lbfgs_step[0] += 1
        return loss

    optimizer_lbfgs.step(closure)

    model.eval()
    return model