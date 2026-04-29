import os
import yaml
from main import load_config
cfg = load_config('config.yaml')
from grid.grid_2d_radial import Grid2DRadial
from physics import FluidProperties, ReactionSystem, PetrophysicsUpdater, WormholeModel
from solvers.flow_solver import FlowSolver
from solvers.transport_solver import TransportSolver
from solvers.reaction_ode import ReactionODESolver
import numpy as np

grid = Grid2DRadial(cfg)
fluid = FluidProperties(cfg)
flow = FlowSolver(grid, cfg, fluid)
transport = TransportSolver(grid, cfg, fluid)

kx, kz = grid.generate_permeability_field()
phi = np.full((grid.Nr, grid.Nz), cfg['reservoir']['phi_0'])

flow_res = flow.solve(kx, kz, 1e-3)
D_eff_arr = fluid.D_eff('HF', flow_res['u_mag'], phi)
dt_calc = transport.compute_timestep(phi, flow_res['u_mag'], D_eff_arr)

print(f"Max ||u|| = {np.max(flow_res['u_mag'])}")
print(f"Max D_eff = {np.max(D_eff_arr)}")
print(f"Calculated dt = {dt_calc}")
