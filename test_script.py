import yaml, numpy as np
from grid.grid_2d_radial import Grid2DRadial
from physics import FluidProperties, PetrophysicsUpdater
from solvers.flow_solver import FlowSolver
from solvers.transport_solver import TransportSolver
from solvers.reaction_ode import ReactionODESolver

cfg = yaml.safe_load(open('config_mud_acid.yaml'))
grid = Grid2DRadial(cfg)
fluid = FluidProperties(cfg)
flow = FlowSolver(grid, cfg, fluid)
transport = TransportSolver(grid, cfg, fluid)
rxn_ode = ReactionODESolver(cfg)
petro = PetrophysicsUpdater(cfg)

phi = np.full((grid.Nr, grid.Nz), cfg['reservoir']['phi_0'])
kx = np.full((grid.Nr, grid.Nz), cfg['reservoir']['k_0'] * 1e-15)
kz = kx * cfg['reservoir']['k_anisotropy']
C_spec = {}
V_mins = {m: np.full((grid.Nr, grid.Nz), cfg['minerals'][f'V_{m}']) for m in ['quartz', 'feldspar', 'calcite', 'kaolinite', 'dolomite']}

flow_res = flow.solve(kx, kz, 1e-3)
print('Initial u_mag max:', np.max(flow_res['u_mag']))
print('Initial ux at i=0:', flow_res['ux'][0, grid.Nz//2])
print('Initial ux at i=1:', flow_res['ux'][1, grid.Nz//2])

dt = 0.05
for step in range(1, 15):
    flow_res = flow.solve(kx, kz, 1e-3)
    C_spec = transport.solve(C_spec, phi, flow_res, dt, inject=True)
    C_spec, V_mins = rxn_ode.solve_half_step(C_spec, V_mins, dt)
    V_tot = sum(V_mins.values())
    phi = np.clip(1.0 - V_tot - 0.0, 1e-10, 0.99)
    max_hf = np.max(C_spec.get('HF', 0))
    hf_i1 = np.max(C_spec.get('HF', np.zeros_like(phi))[1, :])
    max_dphi = np.max(phi - cfg['reservoir']['phi_0'])
    print(f'Step {step} | Max HF: {max_hf:.3f} | Max dPhi: {max_dphi:.3e} | HF at i=1: {hf_i1:.3e}')
