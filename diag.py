import yaml, numpy as np
from solvers.reaction_ode import ReactionODESolver

cfg = yaml.safe_load(open('config.yaml'))
rxn = ReactionODESolver(cfg)

print('Effective k_rates at T_res:')
for m, kr in zip(rxn.min_order, rxn.k_rates):
    print(f'  {m}: {kr:.4e}')

print()
print('V0 (initial volumes):')
for m, V0 in zip(rxn.min_order, rxn.V0):
    print(f'  {m}: {V0}')

# Single-cell test: HF=1.5M, HCl=3.5M, dt=1s
C = {'HF': np.array([[1.5]]), 'HCl': np.array([[3.5]]),
     'H2SiF6': np.array([[0.]]), 'AlF': np.array([[0.]]), 'Ca': np.array([[0.]])}
V_mins = {m: np.array([[rxn.V0[i]]]) for i, m in enumerate(rxn.min_order)}
C_out, V_out = rxn.solve_half_step(C, V_mins, 1.0)

print()
print('After 1 second reaction in a single cell (T=70C, HF=1.5M):')
print(f'  HF remaining:  {C_out["HF"][0,0]:.6f} mol/L')
print(f'  V_quartz change: {V_out["quartz"][0,0] - rxn.V0[0]:.6e}')
print(f'  V_feldspar change: {V_out["feldspar"][0,0] - rxn.V0[1]:.6e}')
print(f'  V_calcite change: {V_out["calcite"][0,0] - rxn.V0[2]:.6e}')
print(f'  V_kaolinite change: {V_out["kaolinite"][0,0] - rxn.V0[3]:.6e}')
phi_new = 1.0 - sum(v[0,0] for v in V_out.values()) - rxn.V_inert
print(f'  phi_new: {phi_new:.6f} (was {rxn.phi_0})')
print(f'  dPhi: {phi_new - rxn.phi_0:.6e}')
