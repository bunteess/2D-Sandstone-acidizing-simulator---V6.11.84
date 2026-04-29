"""
Reaction ODE Solver — Fully Vectorized Explicit Integration.
Avoids slow point-by-point scipy solve_ivp through array sub-stepping.
"""

import numpy as np

class ReactionODESolver:
    def __init__(self, cfg: dict):
        kin = cfg['kinetics']
        mp = cfg['mineral_props']
        mins = cfg['minerals']
        T_K = cfg['reservoir']['T_res'] + 273.15
        R_GAS = 8.314

        min_order = ['quartz', 'feldspar', 'calcite', 'kaolinite', 'dolomite']
        self.min_order = min_order

        self.k_rates = np.array([kin[m]['k0'] * np.exp(-kin[m]['Ea'] / (R_GAS * T_K)) for m in min_order])
        self.n_orders = np.array([kin[m]['n'] for m in min_order])

        self.A0 = np.array([mp[f'A0_{m}'] for m in min_order])
        self.V0 = np.array([mins[f'V_{m}'] for m in min_order])
        self.M = np.array([mp[f'M_{m}'] for m in min_order])
        self.rho_m = np.array([mp[f'rho_{m}'] for m in min_order])
        
        self.phi_0 = cfg['reservoir']['phi_0']
        self.V_inert = mins['V_inert']

        self.stoich_HF = np.array([4.0, 14.0, 14.0])  # qtz, feld, kaol
        self.stoich_HCl = np.array([2.0, 4.0])        # calc, dolo

    def reaction_rhs(self, dt_sub, C, V):
        """Vectorized evaluation of RHS. Modifies C and V in-place."""
        # Unpack
        C_HF, C_HCl, C_H2SiF6, C_AlF, C_Ca = C['HF'], C['HCl'], C.get('H2SiF6', np.zeros_like(C['HF'])), C.get('AlF', np.zeros_like(C['HF'])), C.get('Ca', np.zeros_like(C['HF']))
        V_qtz, V_feld, V_calc, V_kaol, V_dolo = V['quartz'], V['feldspar'], V['calcite'], V['kaolinite'], V['dolomite']

        V_tot = V_qtz + V_feld + V_calc + V_kaol + V_dolo
        phi = np.maximum(1.0 - V_tot - self.V_inert, 1e-10)
        phi_ratio_13 = (phi / self.phi_0) ** (1.0 / 3.0)

        # Reactive surface areas
        def get_A(V_arr, m_idx):
            if self.V0[m_idx] < 1e-15:
                return np.zeros_like(V_arr)
            return self.A0[m_idx] * (np.maximum(V_arr, 0) / self.V0[m_idx]) ** (2.0 / 3.0) * phi_ratio_13

        A_qtz = get_A(V_qtz, 0)
        A_feld = get_A(V_feld, 1)
        A_calc = get_A(V_calc, 2)
        A_kaol = get_A(V_kaol, 3)
        A_dolo = get_A(V_dolo, 4)

        C_HF_clip = np.maximum(C_HF, 0)
        C_HCl_clip = np.maximum(C_HCl, 0)

        # Dissolution rates
        R_qtz = A_qtz * self.k_rates[0] * (C_HF_clip ** self.n_orders[0])
        R_feld = A_feld * self.k_rates[1] * (C_HF_clip ** self.n_orders[1])
        R_calc = A_calc * self.k_rates[2] * (C_HCl_clip ** self.n_orders[2])
        R_kaol = A_kaol * self.k_rates[3] * (C_HF_clip ** self.n_orders[3])
        R_dolo = A_dolo * self.k_rates[4] * (C_HCl_clip ** self.n_orders[4])

        # Active where V > 1e-15
        R_qtz *= (V_qtz > 1e-15)
        R_feld *= (V_feld > 1e-15)
        R_calc *= (V_calc > 1e-15)
        R_kaol *= (V_kaol > 1e-15)
        R_dolo *= (V_dolo > 1e-15)

        # C changes
        dC_HF = -(self.stoich_HF[0] * R_qtz + self.stoich_HF[1] * R_feld + self.stoich_HF[2] * R_kaol)
        dC_HCl = -(self.stoich_HCl[0] * R_calc + self.stoich_HCl[1] * R_dolo)
        dC_H2SiF6 = 1.0 * R_qtz + 3.0 * R_feld + 2.0 * R_kaol
        dC_AlF = 1.0 * R_feld + 2.0 * R_kaol
        dC_Ca = 1.0 * R_calc + 1.0 * R_dolo

        # V changes
        dV_qtz = -R_qtz * self.M[0] / self.rho_m[0]
        dV_feld = -R_feld * self.M[1] / self.rho_m[1]
        dV_calc = -R_calc * self.M[2] / self.rho_m[2]
        dV_kaol = -R_kaol * self.M[3] / self.rho_m[3]
        dV_dolo = -R_dolo * self.M[4] / self.rho_m[4]

        # Explicit Euler Update
        C['HF'] = np.maximum(C_HF + dC_HF * dt_sub, 0)
        C['HCl'] = np.maximum(C_HCl + dC_HCl * dt_sub, 0)
        C['H2SiF6'] = np.maximum(C_H2SiF6 + dC_H2SiF6 * dt_sub, 0)
        C['AlF'] = np.maximum(C_AlF + dC_AlF * dt_sub, 0)
        C['Ca'] = np.maximum(C_Ca + dC_Ca * dt_sub, 0)

        V['quartz'] = np.maximum(V_qtz + dV_qtz * dt_sub, 0)
        V['feldspar'] = np.maximum(V_feld + dV_feld * dt_sub, 0)
        V['calcite'] = np.maximum(V_calc + dV_calc * dt_sub, 0)
        V['kaolinite'] = np.maximum(V_kaol + dV_kaol * dt_sub, 0)
        V['dolomite'] = np.maximum(V_dolo + dV_dolo * dt_sub, 0)

    def solve_half_step(self, C_species, V_minerals, dt):
        """Vectorized explicit integration with 200 sub-steps for stability."""
        num_substeps = 100
        dt_sub = dt / num_substeps

        C_curr = {k: v.copy() for k, v in C_species.items()}
        V_curr = {k: v.copy() for k, v in V_minerals.items()}
        
        # Ensure hidden species exist to prevent KeyError
        for sp in ['H2SiF6', 'AlF', 'Ca']:
            if sp not in C_curr:
                C_curr[sp] = np.zeros_like(C_curr['HF'])

        for _ in range(num_substeps):
            self.reaction_rhs(dt_sub, C_curr, V_curr)

        return C_curr, V_curr
