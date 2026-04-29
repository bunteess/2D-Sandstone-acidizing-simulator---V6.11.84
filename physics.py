import numpy as np

class FluidProperties:
    def __init__(self, cfg):
        self.cfg = cfg
        self.T_res = cfg['reservoir']['T_res']
        t = cfg['transport']
        self.D_mol = {
            'HF': t['D_mol_HF'], 'HCl': t['D_mol_HCl'], 'Organic': t.get('D_mol_Organic', 1e-9),
            'H2SiF6': t['D_mol_H2SiF6'], 'AlF': t['D_mol_AlF'], 'Ca': t['D_mol_Ca']
        }
        
    def viscosity(self, min_var):
        # Simply return 1 cP for now for water
        return 1.0e-3
        
    def D_eff(self, species, u_mag, phi):
        tau = phi ** 1.5
        D_m = self.D_mol.get(species, 1e-9)
        alpha_L = 0.01  # longitudinal dispersivity
        return tau * D_m + alpha_L * u_mag

    def D_eff_transverse(self, species, u_mag, phi):
        tau = phi ** 1.5
        D_m = self.D_mol.get(species, 1e-9)
        alpha_T = 0.001  # transverse
        return tau * D_m + alpha_T * u_mag

class PetrophysicsUpdater:
    def __init__(self, cfg):
        self.model = cfg['petrophysics']['perm_model']
        self.n = cfg['petrophysics']['power_n']
        self.w = cfg['petrophysics']['combined_weight']
        self.phi_0 = cfg['reservoir']['phi_0']
        
    def update_ks(self, phi, k_init):
        phi_clean = np.clip(phi, self.phi_0, 0.99)
        ratio = phi_clean / self.phi_0
        
        if self.model == "power":
            mult = ratio ** self.n
        elif self.model == "kozeny_carman":
            mult = (ratio ** 3) * ((1.0 - self.phi_0) / (1.0 - phi_clean)) ** 2
        else:
            kc = (ratio ** 3) * ((1.0 - self.phi_0) / (1.0 - phi_clean)) ** 2
            powL = ratio ** self.n
            mult = self.w * kc + (1 - self.w) * powL
            
        return k_init * mult

class ReactionSystem:
    def __init__(self, cfg):
        pass
    def get_damkohler(self, C_HF_inlet, u_mean, L):
        # proxy
        k_rxn = 1e-3
        return (k_rxn * L) / max(u_mean, 1e-10)

class WormholeModel:
    def __init__(self, cfg):
        wh = cfg['wormhole']
        self.Pe_th = wh['Pe_threshold']
        self.WI_th = wh['WI_threshold']
        self.k_max = wh['k_max_factor']
        
    def update(self, phi, Pe, dr_arr, wh_mask):
        # Activation requires high Pe and dissolution
        new_mask = (Pe > self.Pe_th) & (phi > 0.3)
        return new_mask | wh_mask
