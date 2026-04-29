"""
Darcy Flow Solver — pressure field and velocity computation.
Fully vectorized sparse matrix assembly for 2D radial grids.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

class FlowSolver:
    """Solve Darcy (elliptic) pressure equation and compute velocities."""

    def __init__(self, grid, cfg: dict, fluid_props):
        self.grid = grid
        self.cfg = cfg
        self.fluid = fluid_props
        
        well = cfg['well']
        self.well_control = well['well_control']
        self.P_res = cfg['reservoir']['P_res'] * 1e5  # bar → Pa
        self.Q_inj = well.get('Q_injection', 0.0)   # m3/s — must be from well section!
        self.P_w_min = well.get('P_w_min', 100.0) * 1e5
        
        self.H = grid.H
        self._build_sparsity_pattern()

    def _build_sparsity_pattern(self):
        Nx = self.grid.Nr
        Nz = self.grid.Nz
        N = Nx * Nz
        
        i, j = np.meshgrid(np.arange(Nx), np.arange(Nz), indexing='ij')
        idx = i * Nz + j
        
        rows = [idx.ravel()]
        cols = [idx.ravel()]
        
        # Left neighbor (i-1)
        mask_L = i > 0
        rows.append(idx[mask_L])
        cols.append((idx - Nz)[mask_L])
        
        # Right neighbor (i+1)
        mask_R = i < Nx - 1
        rows.append(idx[mask_R])
        cols.append((idx + Nz)[mask_R])
        
        # Bottom neighbor (j-1)
        mask_B = j > 0
        rows.append(idx[mask_B])
        cols.append((idx - 1)[mask_B])
        
        # Top neighbor (j+1)
        mask_T = j < Nz - 1
        rows.append(idx[mask_T])
        cols.append((idx + 1)[mask_T])
        
        self._sp_rows = np.concatenate(rows)
        self._sp_cols = np.concatenate(cols)
        self._N = N
        self._Nx = Nx
        self._Nz = Nz

    def solve(self, kx_field, kz_field, mu):
        Nx = self._Nx
        Nz = self._Nz
        N = self._N
        
        kx = np.asarray(kx_field, dtype=float)
        kz = np.asarray(kz_field, dtype=float)
        
        dr_arr = self.grid.dr_arr
        dz = self.grid.dz
        r_f = self.grid.r_faces
        
        dr_2d = np.tile(dr_arr, (Nz, 1)).T
        r_f_2d = np.tile(r_f, (Nz, 1)).T

        def harm_mean(a, b):
            return 2.0 * a * b / np.maximum(a + b, 1e-30)

        # Vectorized coefficients
        # coeff_L[i] is connection to i-1
        k_lr = harm_mean(kx[1:, :], kx[:-1, :]) / mu
        area_lr = 2 * np.pi * r_f_2d[1:-1, :] * dz
        dist_lr = 0.5 * (dr_2d[:-1, :] + dr_2d[1:, :])
        trans_lr = k_lr * area_lr / dist_lr
        
        coeff_L = np.zeros((Nx, Nz))
        coeff_R = np.zeros((Nx, Nz))
        
        coeff_L[1:, :] = trans_lr
        coeff_R[:-1, :] = trans_lr
        
        # Top / Bottom
        k_tb = harm_mean(kz[:, 1:], kz[:, :-1]) / mu
        area_tb = np.pi * (r_f_2d[1:, :-1]**2 - r_f_2d[:-1, :-1]**2) 
        trans_tb = k_tb * area_tb / dz
        
        coeff_B = np.zeros((Nx, Nz))
        coeff_T = np.zeros((Nx, Nz))
        
        coeff_B[:, 1:] = trans_tb
        coeff_T[:, :-1] = trans_tb
        
        # Diagonals
        diag = -(coeff_L + coeff_R + coeff_B + coeff_T)
        rhs = np.zeros((Nx, Nz))
        
        # Boundary conditions
        # i = Nx-1 (Right boundary)
        k_bc = kx[-1, :] / mu
        area_bc = 2 * np.pi * r_f_2d[-1, :] * dz
        dist_bc = dr_2d[-1, :] / 2.0
        coeff_bc = k_bc * area_bc / dist_bc
        
        diag[-1, :] -= coeff_bc
        rhs[-1, :] -= coeff_bc * self.P_res
        
        # i = 0 (Left boundary - Wellbore)
        mid_z = Nz // 2
        if self.well_control == "rate":
            rhs[0, mid_z] -= self.Q_inj
        else:
            k_w = kx[0, :] / mu
            area_w = 2 * np.pi * r_f_2d[0, :] * dz
            dist_w = dr_2d[0, :] / 2.0
            coeff_w = k_w * area_w / dist_w
            diag[0, mid_z] -= coeff_w[mid_z]
            rhs[0, mid_z] -= coeff_w[mid_z] * self.P_w_min
            
        data_diag = diag.ravel()
        data_L = coeff_L[1:, :].ravel()
        data_R = coeff_R[:-1, :].ravel()
        data_B = coeff_B[:, 1:].ravel()
        data_T = coeff_T[:, :-1].ravel()
        
        data = np.concatenate([data_diag, data_L, data_R, data_B, data_T])
        A = sparse.csr_matrix((data, (self._sp_rows, self._sp_cols)), shape=(N, N))
        
        P_flat = spsolve(A, rhs.ravel())
        P_field = P_flat.reshape(Nx, Nz)
        
        ux = np.zeros((Nx, Nz))
        uz = np.zeros((Nx, Nz))
        
        ux[1:, :] = -trans_lr * (P_field[1:, :] - P_field[:-1, :]) / area_lr
        
        # Exact inlet velocity (no-flow everywhere except mid_z)
        ux[0, :] = 0.0
        mid_z = Nz // 2
        area_w_mid = 2 * np.pi * r_f_2d[0, mid_z] * dz
        if self.well_control == "rate":
            ux[0, mid_z] = self.Q_inj / area_w_mid
        else:
            k_w = kx[0, mid_z] / mu
            dist_w = dr_2d[0, mid_z] / 2.0
            ux[0, mid_z] = (k_w / dist_w) * (self.P_w_min - P_field[0, mid_z])
        
        uz[:, 1:] = -trans_tb * (P_field[:, 1:] - P_field[:, :-1]) / area_tb
        
        u_mag = np.sqrt(ux**2 + uz**2)
        P_w = float(np.mean(P_field[0, :]))
        Q_total = float(np.sum(np.abs(ux[1, :]) * area_lr[0, :]))
        
        return {
            'P': P_field,
            'ux': ux,
            'uz': uz,
            'u_mag': u_mag,
            'P_w': P_w,
            'Q': Q_total,
            'k_eff': float(np.mean(kx))
        }
