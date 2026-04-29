"""
Reactive Transport Solver — advection-diffusion for acid species (2D Radial).
Upwind advection (explicit) + Crank-Nicolson diffusion (implicit) via splitting.
"""

import numpy as np

class TransportSolver:
    def __init__(self, grid, cfg: dict, fluid_props):
        self.grid = grid
        self.cfg = cfg
        self.fluid = fluid_props
        self.cfl = cfg['transport']['CFL_number']
        self.dt_max = cfg['simulation']['dt_max']
        acid = cfg['acid']
        self.C_inlet = {
            'HF': acid['C_HF_init'],
            'HCl': acid['C_HCl_init'],
            'Organic': acid.get('C_Organic_init', 0.0),
            'H2SiF6': 0.0,
            'AlF': 0.0,
            'Ca': 0.0,
        }
        self.species_names = ['HF', 'HCl', 'Organic', 'H2SiF6', 'AlF', 'Ca']

    def compute_timestep(self, phi, u_mag, D_eff_arr):
        u_max = float(np.max(u_mag))
        D_max = float(np.max(D_eff_arr))
        dx_min = min(float(np.min(self.grid.dr_arr)), self.grid.dz)
        phi_min = float(np.min(np.maximum(phi, 0.01)))

        if u_max > 1e-15:
            dt_adv = self.cfl * phi_min * dx_min / u_max
        else:
            dt_adv = self.dt_max

        if D_max > 1e-20:
            dt_diff = 10.0 * phi_min * dx_min ** 2 / D_max
        else:
            dt_diff = self.dt_max

        dt = min(dt_adv, dt_diff, self.dt_max)
        return max(dt, 1e-6)

    def peclet_number(self, u_mag, phi):
        """Compute Péclet number: Pe = |u|·dr / D_eff."""
        D_eff = self.fluid.D_eff('HF', u_mag, phi)
        # using the averaged dr array for radial
        dr_2d = np.tile(self.grid.dr_arr, (self.grid.Nz, 1)).T
        return np.asarray(u_mag, dtype=float) * dr_2d / np.maximum(D_eff, 1e-20)

    def solve(self, C_species, phi, flow_result, dt, inject=True):
        C_new = {}
        u_mag = flow_result['u_mag']
        ux = flow_result['ux']
        uz = flow_result['uz']

        for sp in self.species_names:
            if np.max(C_species.get(sp, 0.0)) < 1e-10 and not (inject and self.C_inlet[sp] > 1e-10):
                C_new[sp] = np.zeros_like(phi)
                continue
                
            D_eff = self.fluid.D_eff(sp, u_mag, phi)
            D_eff_z = self.fluid.D_eff_transverse(sp, u_mag, phi)
            C_new[sp] = self.transport_step_2d(C_species.get(sp, np.zeros_like(phi)), 
                                               phi, ux, uz, D_eff, D_eff_z, dt, sp, inject)
        return C_new

    def transport_step_2d(self, C, phi, ux, uz, D_eff_x, D_eff_z, dt, species, inject=True):
        Nx = self.grid.Nr
        Nz = self.grid.Nz
        C = np.array(C, dtype=float)
        dx = self.grid.dr_arr
        dz = self.grid.dz

        # X-direction sweep (Radial)
        for j in range(Nz):
            c_line = C[:, j].copy()
            phi_line = np.maximum(phi[:, j], 1e-10)
            u_line = ux[:, j]
            D_line = D_eff_x[:, j]

            diag = np.ones(Nx, dtype=float)
            lower = np.zeros(Nx, dtype=float)
            upper = np.zeros(Nx, dtype=float)
            rhs_v = c_line.copy()

            for i in range(1, Nx - 1):
                # Upwind Advection
                if u_line[i] > 0:
                    adv = u_line[i] * dt / (phi_line[i] * dx[i])
                    diag[i] += adv
                    lower[i] = -adv
                else:
                    adv = -u_line[i] * dt / (phi_line[i] * dx[i])
                    diag[i] += adv
                    upper[i] = -adv

                # Diffusion
                D_ip = 0.5 * (D_line[i] + D_line[i + 1])
                D_im = 0.5 * (D_line[i] + D_line[i - 1])
                alpha_p = D_ip * dt / (phi_line[i] * dx[i] * dx[i])
                alpha_m = D_im * dt / (phi_line[i] * dx[i] * dx[i-1])
                diag[i] += alpha_p + alpha_m
                upper[i] -= alpha_p
                lower[i] -= alpha_m

            # Inlet BC
            mid_z = Nz // 2
            if inject and j == mid_z:
                diag[0] = 1.0
                upper[0] = 0.0
                lower[0] = 0.0
                rhs_v[0] = self.C_inlet[species]
            else:
                if u_line[0] > 0:
                    adv = u_line[0] * dt / (phi_line[0] * dx[0])
                    diag[0] += adv
                D_ip = 0.5 * (D_line[0] + D_line[1])
                alpha_p = D_ip * dt / (phi_line[0] * dx[0] ** 2)
                diag[0] += alpha_p
                upper[0] -= alpha_p

            # Outlet BC (zero gradient)
            if u_line[-1] > 0:
                adv = u_line[-1] * dt / (phi_line[-1] * dx[-1])
                diag[-1] += adv
                lower[-1] = -adv
            D_im = 0.5 * (D_line[-1] + D_line[-2])
            alpha_m = D_im * dt / (phi_line[-1] * dx[-1] ** 2)
            diag[-1] += alpha_m
            lower[-1] -= alpha_m

            C[:, j] = np.maximum(_solve_tridiag(lower, diag, upper, rhs_v), 0.0)

        # Z-direction sweep (Vertical)
        for i in range(Nx):
            c_line = C[i, :].copy()
            phi_line = np.maximum(phi[i, :], 1e-10)
            u_line = uz[i, :]
            D_line = D_eff_z[i, :]

            diag = np.ones(Nz, dtype=float)
            lower = np.zeros(Nz, dtype=float)
            upper = np.zeros(Nz, dtype=float)
            rhs_v = c_line.copy()

            for j_idx in range(1, Nz - 1):
                if u_line[j_idx] > 0:
                    adv = u_line[j_idx] * dt / (phi_line[j_idx] * dz)
                    diag[j_idx] += adv
                    lower[j_idx] = -adv
                else:
                    adv = -u_line[j_idx] * dt / (phi_line[j_idx] * dz)
                    diag[j_idx] += adv
                    upper[j_idx] = -adv

                D_jp = 0.5 * (D_line[j_idx] + D_line[j_idx + 1])
                D_jm = 0.5 * (D_line[j_idx] + D_line[j_idx - 1])
                alpha_p = D_jp * dt / (phi_line[j_idx] * dz ** 2)
                alpha_m = D_jm * dt / (phi_line[j_idx] * dz ** 2)
                diag[j_idx] += alpha_p + alpha_m
                upper[j_idx] -= alpha_p
                lower[j_idx] -= alpha_m

            # Top BC
            alpha_p = 0.5 * (D_line[0] + D_line[1]) * dt / (phi_line[0] * dz ** 2)
            diag[0] += alpha_p
            upper[0] -= alpha_p

            # Bottom BC
            alpha_m = 0.5 * (D_line[-1] + D_line[-2]) * dt / (phi_line[-1] * dz ** 2)
            diag[-1] += alpha_m
            lower[-1] -= alpha_m

            C[i, :] = np.maximum(_solve_tridiag(lower, diag, upper, rhs_v), 0.0)

        return C


def _solve_tridiag(lower, diag, upper, rhs):
    N = len(diag)
    c = np.zeros(N, dtype=float)
    d = np.zeros(N, dtype=float)
    c[0] = upper[0] / diag[0]
    d[0] = rhs[0] / diag[0]
    for i in range(1, N):
        denom = diag[i] - lower[i] * c[i - 1]
        if abs(denom) < 1e-30: denom = 1e-30
        c[i] = upper[i] / denom if i < N - 1 else 0.0
        d[i] = (rhs[i] - lower[i] * d[i - 1]) / denom

    x = np.zeros(N, dtype=float)
    x[-1] = d[-1]
    for i in range(N - 2, -1, -1):
        x[i] = d[i] - c[i] * x[i + 1]
    return x
