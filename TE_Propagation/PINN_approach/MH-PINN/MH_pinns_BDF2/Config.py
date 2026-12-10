import numpy as np

"""
    this file contains constant values for TEz mode problem 
"""

pi = np.pi

# geometry parameters
x_start = 0.0
x_end = 2.0
x_interface = 1.0  # dielectric interface (e_r=12)
y_start = 0.0
y_end = 1.0
t_start = 0.0
t_end = 5e-9  # total time of simulation

# problem variables
c0 = 2.998e8  # speed of light
eps_0 = 8.854e-12  # dielectric value of empty space
mu_0 = 4.0 * pi * 1.0e-7  # magnetic value of empty space
eps_r = 12.0  # dielectric value interface
sigma_max = 0.1

Nx_points = 1500
Ny_points = 1000
dx = (x_end - x_start) / (Nx_points - 1)
dy = (y_end - y_start) / (Ny_points - 1)

# number of points for every condition
N_pde = 10000  # points for PDE

# Mapping Coordinates parameters
xi_min = -0.96  # r_min ~ 0.01 m (avoids 1/r^2 singularity at r -> 1e-4)
xi_max = 0.68   # r_max ~ 2.62 m (covers domain + causal cone without wasting far-field points)

# normalized values
tau_start = c0 * t_start
tau_end = c0 * t_end
Z0 = np.sqrt(mu_0 / eps_0)

# parameters for smooth dielectric
delta = 0.025

# BDF2 step ratio for lap_V0 update (h = bdf2_alpha * dt_window)
bdf2_alpha = 0.03