"""
2D Radial (r-z) Grid — Cylindrical coordinates.

Log-spaced radial + uniform vertical. Accounts for cylindrical Jacobian r·dr·dz.
Also handles heterogeneous permeability field generation.
"""

import numpy as np

class Grid2DRadial:
    """2D radial (r-z) finite-difference grid in cylindrical coordinates."""

    def __init__(self, cfg: dict):
        g = cfg['grid']
        self.cfg = cfg
        self.Nr = g['Nr']
        self.Nz = g['Nz']
        self.r_w = g['r_w']
        self.r_e = g['r_e']
        self.H = g['H']
        self.ndim = 2
        self.mode = "2D_radial"
        self.ncells = self.Nr * self.Nz
        self.Nx = self.Nr  # alias

        log_r = np.linspace(np.log(self.r_w), np.log(self.r_e), self.Nr + 1)
        self.r_faces = np.exp(log_r)
        self.r_centers = np.sqrt(self.r_faces[:-1] * self.r_faces[1:])
        self.dr_arr = self.r_faces[1:] - self.r_faces[:-1]

        self.dz = self.H / self.Nz
        self.z_centers = np.linspace(self.dz / 2, self.H - self.dz / 2, self.Nz)
        self.z_faces = np.linspace(0, self.H, self.Nz + 1)

        self.R, self.Z = np.meshgrid(self.r_centers, self.z_centers, indexing='ij')
        self.DR, _ = np.meshgrid(self.dr_arr, self.z_centers, indexing='ij')

        r_f_hi = self.r_faces[1:].reshape(-1, 1)
        r_f_lo = self.r_faces[:-1].reshape(-1, 1)
        self.cell_volumes = np.pi * (r_f_hi**2 - r_f_lo**2) * self.dz * np.ones((self.Nr, self.Nz))
        self.total_volume = float(np.sum(self.cell_volumes))

    def cell_index(self, i, j):
        return i * self.Nz + j

    def generate_permeability_field(self):
        """Generate initial permeability field kx, kz using correlated logic."""
        res = self.cfg['reservoir']
        k_0 = res['k_0'] * 1e-15  # mD to m2
        kz_ratio = res['k_anisotropy']
        
        if not res.get('heterogeneous', False):
            return np.full((self.Nr, self.Nz), k_0), np.full((self.Nr, self.Nz), k_0 * kz_ratio)
            
        seed = res.get('random_seed', None)
        if seed is not None:
            np.random.seed(seed)
            
        # Correlated heterogeneous field
        std_log = res.get('k_std_log', 1.0)
        corr_r = res.get('k_corr_r', 0.1)
        corr_z = res.get('k_corr_z', 0.5)
        
        # Extremely simple correlation via gaussian filter (mock representation)
        from scipy.ndimage import gaussian_filter
        raw_noise = np.random.randn(self.Nr, self.Nz)
        
        # Sigma for filter based on correlation length vs grid spacing
        sig_r = max(corr_r / np.mean(self.dr_arr), 0.5)
        sig_z = max(corr_z / self.dz, 0.5)
        
        smooth_noise = gaussian_filter(raw_noise, sigma=[sig_r, sig_z])
        # Rescale noise to match std
        smooth_noise = smooth_noise / np.std(smooth_noise) * std_log
        
        k_field = k_0 * np.exp(smooth_noise)
        kz_field = k_field * kz_ratio
        
        return k_field, kz_field

    def __repr__(self):
        return (f"Grid2DRadial(Nr={self.Nr}, Nz={self.Nz}, "
                f"r_w={self.r_w:.4f}, r_e={self.r_e:.2f}, H={self.H:.1f})")
