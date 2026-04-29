import os
import yaml
import numpy as np

os.chdir('d:/Numericle Codes/Acidizing Simulation/updated_sandstone_acidizing')

with open('config.yaml', 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)

from grid.grid_2d_radial import Grid2DRadial
from physics import FluidProperties
from solvers.flow_solver import FlowSolver
from output import Visualizer

grid = Grid2DRadial(cfg)
fluid = FluidProperties(cfg)
flow = FlowSolver(grid, cfg, fluid)
viz = Visualizer(cfg, grid, "output")

kx, kz = grid.generate_permeability_field()
phi = np.full((grid.Nr, grid.Nz), cfg['reservoir']['phi_0'])

V_mins = {
    'quartz': np.full((grid.Nr, grid.Nz), cfg['minerals']['V_quartz']),
    'feldspar': np.full((grid.Nr, grid.Nz), cfg['minerals']['V_feldspar']),
    'calcite': np.full((grid.Nr, grid.Nz), cfg['minerals']['V_calcite']),
    'kaolinite': np.full((grid.Nr, grid.Nz), cfg['minerals']['V_kaolinite']),
    'dolomite': np.full((grid.Nr, grid.Nz), cfg['minerals']['V_dolomite'])
}

C_spec = {
    'HF': np.zeros((grid.Nr, grid.Nz)),
    'HCl': np.zeros((grid.Nr, grid.Nz)),
    'Organic': np.zeros((grid.Nr, grid.Nz)),
    'H2SiF6': np.zeros((grid.Nr, grid.Nz)),
    'AlF': np.zeros((grid.Nr, grid.Nz)),
    'Ca': np.zeros((grid.Nr, grid.Nz))
}
wh_mask = np.zeros((grid.Nr, grid.Nz), dtype=bool)

# Fake penetration profiles
r_scale = np.exp(-grid.r_centers / 0.5)
for i in range(grid.Nr):
    C_spec['HF'][i, :] = cfg['acid']['C_HF_init'] * r_scale[i]
    phi[i, :] += 0.05 * r_scale[i]
    kx[i, :] *= (1.0 + 5.0 * r_scale[i])
    C_spec['AlF'][i, :] = 0.5 * r_scale[i]

viz.plot_fields_2d(600.0, phi, kx, C_spec, np.zeros_like(phi), wh_mask, V_minerals=V_mins, step_idx=9999)

history = {
    'time': [0, 100, 200, 300, 400, 500, 600],
    'P_w': [2e7, 1.9e7, 1.8e7, 1.75e7, 1.7e7, 1.6e7, 1.5e7],
    'PI': [1e-9, 1.2e-9, 1.5e-9, 2e-9, 2.8e-9, 4e-9, 6e-9],
    'dissolution': [0, 0.01, 0.03, 0.08, 0.15, 0.25, 0.4],
    'precipitation': [0, 0.005, 0.015, 0.03, 0.05, 0.08, 0.12]
}
metrics = {'PIR': 6.0, 'PI_before': 1e-9, 'PI_after': 6e-9, 'S_init': 5.0}

viz.plot_time_series(history, metrics)
viz.plot_radial_profiles(phi, kx, C_spec)
print("Produced fast mock verify charts successfully.")
