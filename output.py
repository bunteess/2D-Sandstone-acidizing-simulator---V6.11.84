import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm
import csv

plt.rcParams.update({
    'figure.facecolor': 'white', 'figure.dpi': 150, 'savefig.bbox': 'tight'
})

class Writer:
    def __init__(self, cfg, output_dir):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.cfg = cfg
        
    def save_fields(self, t, phi, kx, C_spec, P, wh_mask):
        pass # Optional to save large arrays

    def export_history_csv(self, history, filename="time_series_history.csv"):
        filepath = os.path.join(self.output_dir, filename)
        keys = list(history.keys())
        length = len(history['time'])
        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(keys)
            for i in range(length):
                row = [history[k][i] for k in keys]
                writer.writerow(row)
        print(f"  [Output] Exported time-series history to {filepath}")
        
    def export_summary_csv(self, metrics, delta_phi, wall_time, filename="simulation_summary.csv"):
        filepath = os.path.join(self.output_dir, filename)
        file_exists = os.path.isfile(filepath)
        
        headers = [
            "Acid_Type", "Injection_Rate_m3_s", "Init_HF_M", "Init_HCl_M",
            "Init_Skin", "Final_PIR", "Init_PI", "Final_PI",
            "Max_Porosity_Change", "Wall_Time_s"
        ]
        
        row = [
            self.cfg['acid']['acid_type'],
            self.cfg.get('well', self.cfg.get('acid', {})).get('Q_injection', 0.0),
            self.cfg['acid']['C_HF_init'],
            self.cfg['acid']['C_HCl_init'],
            metrics.get('S_init', 0.0),
            metrics.get('PIR', 0.0),
            metrics.get('PI_before', 0.0),
            metrics.get('PI_after', 0.0),
            delta_phi,
            wall_time
        ]
        
        with open(filepath, 'a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(headers)
            writer.writerow(row)
        print(f"  [Output] Appended simulation summary to {filepath}")

class FlowComparison:
    def __init__(self, grid, cfg, flow):
        self.grid = grid
        self.cfg = cfg
        self.flow = flow
        self.r_e = grid.r_e
        self.r_w = grid.r_w
        self.H = grid.H
        
    def get_PI(self, kx_field):
        flow_res = self.flow.solve(kx_field, kx_field * self.cfg['reservoir']['k_anisotropy'], 1e-3)
        dP = flow_res['P_w'] - self.cfg['reservoir']['P_res']*1e5
        Q = flow_res['Q']
        if abs(dP) < 1e-5: return 1e-10
        return abs(Q / dP)
        
    def compare(self, kx_init, kx_final):
        PI_before = self.get_PI(kx_init)
        PI_after  = self.get_PI(kx_final)
        
        # Skin calculation approx
        term = np.log(self.r_e / self.r_w)
        S_init = self.cfg['well']['skin_initial']
        
        PIR = PI_after / PI_before
        
        return {'PI_before': PI_before, 'PI_after': PI_after, 'PIR': PIR, 'S_init': S_init}

class Visualizer:
    def __init__(self, cfg, grid, output_dir="output"):
        self.grid = grid
        self.figures_dir = os.path.join(output_dir, "figures")
        os.makedirs(self.figures_dir, exist_ok=True)
        self.phi_0 = cfg['reservoir']['phi_0']
        self.k_0 = cfg['reservoir']['k_0'] * 1e-15  # scalar baseline in m2
        self.kx_init = None  # will be set on first store_frame call
        self._cfg_mins = cfg.get('minerals', {})
        
        self.phi_frames = []
        self.k_frames = []
        self.hf_frames = []
        self.wh_frames = []
        self.precip_frames = []
        self.diss_frames = []
        self.times = []
        
    def store_frame(self, t, phi, kx, C_species, wh_mask, V_minerals=None, kx_init=None):
        self.times.append(t)
        self.phi_frames.append(phi.copy())

        # Permeability ratio: use the actual initial kx field for accuracy
        if kx_init is not None and self.kx_init is None:
            self.kx_init = kx_init.copy()
        if self.kx_init is not None:
            k_ratio = kx / np.maximum(self.kx_init, 1e-30)
        else:
            k_ratio = kx / max(self.k_0, 1e-30)
        self.k_frames.append(k_ratio.copy())

        if 'HF' in C_species:
            self.hf_frames.append(C_species['HF'].copy())
        else:
            self.hf_frames.append(np.zeros_like(phi))

        self.wh_frames.append(wh_mask.copy())
        precip = C_species.get('AlF', np.zeros_like(phi)) + C_species.get('Ca', np.zeros_like(phi))
        self.precip_frames.append(precip.copy())

        if V_minerals is not None:
            # Correct dissolution: sum of (initial - current) volume fraction per mineral
            V_init = {'quartz': self.phi_0 * 0 + 0.0,
                      'feldspar': 0.0, 'calcite': 0.0,
                      'kaolinite': 0.0, 'dolomite': 0.0}
            # Pull actual initial volumes from config stored on self
            cfg_mins = getattr(self, '_cfg_mins', None)
            if cfg_mins is not None:
                diss = sum(
                    np.maximum(cfg_mins.get(f'V_{m}', 0.0) - V_minerals[m], 0.0)
                    for m in V_minerals
                )
            else:
                # Fallback: use phi increase as proxy
                diss = np.maximum(phi - self.phi_0, 0.0)
            self.diss_frames.append(np.array(diss).copy())
        else:
            self.diss_frames.append(np.zeros_like(phi))
        
    def generate_animation(self):
        import PIL.Image
        if not self.times: return
        
        max_delta_phi = max(1e-4, np.max([np.max(phi - self.phi_0) for phi in self.phi_frames]))
        max_k_ratio = max(1.0001, np.max([np.max(k) for k in self.k_frames]))
        max_diss = max(1e-4, np.max([np.max(d) for d in self.diss_frames]))
        max_hf = max(1e-4, np.max([np.max(hf) for hf in self.hf_frames]))
        max_precip = max(1e-4, np.max([np.max(p) for p in self.precip_frames]))
        
        r = self.grid.r_centers * 100
        z = self.grid.z_centers * 100
        R, Z = np.meshgrid(r, z, indexing='ij')
        
        image_files = []
        
        for i, t in enumerate(self.times):
            fig, axes = plt.subplots(2, 3, figsize=(18, 10))
            fig.suptitle(f"Matrix Acidizing 2D Radial Grid Maps | t = {t:.0f} s", fontsize=16, fontweight='bold')
            
            delta_phi = np.maximum(self.phi_frames[i] - self.phi_0, 0.0)
            im1 = axes[0,0].pcolormesh(R, Z, delta_phi, cmap='plasma', shading='gouraud', vmin=0, vmax=max_delta_phi)
            axes[0,0].set_title(r'Delta Porosity ($\Delta\phi$)')
            plt.colorbar(im1, ax=axes[0,0])
            
            k_ratio = self.k_frames[i]
            im2 = axes[0,1].pcolormesh(R, Z, k_ratio, norm=LogNorm(vmin=1.0, vmax=max_k_ratio), cmap='turbo', shading='gouraud')
            axes[0,1].set_title('Permeability Factor ($k/k_0$)')
            plt.colorbar(im2, ax=axes[0,1])
            
            im3 = axes[0,2].pcolormesh(R, Z, self.diss_frames[i], cmap='Blues', shading='gouraud', vmin=0, vmax=max_diss)
            axes[0,2].set_title('Mineral Dissolved Vol. Frac. [-]')
            plt.colorbar(im3, ax=axes[0,2])
            
            im4 = axes[1,0].pcolormesh(R, Z, self.hf_frames[i], cmap='Spectral_r', shading='gouraud', vmin=0, vmax=max_hf)
            axes[1,0].set_title('HF Acid Concentration [mol/L]')
            plt.colorbar(im4, ax=axes[1,0])
            
            im5 = axes[1,1].pcolormesh(R, Z, self.precip_frames[i], cmap='YlOrRd', shading='gouraud', vmin=0, vmax=max_precip)
            axes[1,1].set_title('Precipitation Concentration [mol/L]')
            plt.colorbar(im5, ax=axes[1,1])
            
            im6 = axes[1,2].pcolormesh(R, Z, self.wh_frames[i].astype(float), cmap='Reds', shading='nearest', vmin=0, vmax=1)
            axes[1,2].set_title('Wormhole Mask')
            plt.colorbar(im6, ax=axes[1,2])
            
            for ax in axes.flat:
                ax.set_xlabel('Radius [cm]')
                ax.set_ylabel('Depth [cm]')
                ax.invert_yaxis()
                
            plt.tight_layout()
            fname = os.path.join(self.figures_dir, f"frame_{i:04d}.png")
            fig.savefig(fname)
            image_files.append(fname)
            plt.close(fig)
            
        if image_files:
            images = [PIL.Image.open(f) for f in image_files]
            gif_path = os.path.join(self.figures_dir, "animation_2d_maps.gif")
            images[0].save(gif_path, save_all=True, append_images=images[1:], duration=200, loop=0)
            print(f"  [Output] Generated animation at {gif_path}")
            
            for f in image_files: 
                try: os.remove(f)
                except: pass

    def plot_time_series(self, history, metrics):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f"Treatment Analytical Dashboard (PIR: {metrics['PIR']:.2f})", fontweight='bold', fontsize=16)
        
        t = np.array(history['time']) / 60.0
        
        ax = axes[0,0]
        ax.plot(t, np.array(history['P_w']) / 1e5, color='blue', lw=2)
        ax.set_title('Wellbore Flowing Pressure vs Time')
        ax.set_xlabel('Time [min]')
        ax.set_ylabel('P_w [bar]')
        ax.grid(True, linestyle='--', alpha=0.6)
        
        ax = axes[0,1]
        ax.plot(t, np.array(history['PI']) * 1e9, color='green', lw=2)
        ax.set_title('Productivity Index vs Time')
        ax.set_xlabel('Time [min]')
        ax.set_ylabel('PI Factor (scaled)')
        ax.grid(True, linestyle='--', alpha=0.6)
        
        ax = axes[1,0]
        ax.plot(t, np.array(history['dissolution']), color='darkred', lw=2)
        ax.set_title('Total Mineral Dissolution')
        ax.set_xlabel('Time [min]')
        ax.set_ylabel('Volume Fraction [-]')
        ax.grid(True, linestyle='--', alpha=0.6)
        
        ax = axes[1,1]
        ax.plot(t, np.array(history['precipitation']), color='orange', lw=2)
        ax.set_title('Total Precipitation Generated')
        ax.set_xlabel('Time [min]')
        ax.set_ylabel('Volume Fraction [-]')
        ax.grid(True, linestyle='--', alpha=0.6)
        
        plt.tight_layout()
        fname = os.path.join(self.figures_dir, "treatment_time_series.png")
        fig.savefig(fname)
        plt.close(fig)

    def plot_physics_diagnostics(self, flow_result, phi, C_species, kx, kx_init):
        """Plot pressure field, velocity field, and radial reaction rate — for physics verification."""
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle("Physics Diagnostics — Flow, Velocity & Reaction Verification",
                     fontweight='bold', fontsize=15)

        r = self.grid.r_centers * 100  # cm
        z = self.grid.z_centers * 100  # cm
        R, Z = np.meshgrid(r, z, indexing='ij')
        mid_z = self.grid.Nz // 2

        # 1. Pressure field
        P_bar = flow_result['P'] / 1e5
        im1 = axes[0, 0].pcolormesh(R, Z, P_bar, cmap='coolwarm', shading='gouraud')
        axes[0, 0].set_title('Pressure Field [bar]')
        axes[0, 0].set_xlabel('Radius [cm]'); axes[0, 0].set_ylabel('Depth [cm]')
        axes[0, 0].invert_yaxis()
        plt.colorbar(im1, ax=axes[0, 0], label='Pressure [bar]')

        # 2. Radial pressure profile at mid-depth
        axes[0, 1].plot(r, P_bar[:, mid_z], color='navy', lw=2)
        axes[0, 1].set_title(f'Radial Pressure Profile (at mid-depth z={z[mid_z]:.1f} cm)')
        axes[0, 1].set_xlabel('Radius [cm]')
        axes[0, 1].set_ylabel('Pressure [bar]')
        axes[0, 1].grid(True, alpha=0.5)

        # 3. Velocity magnitude
        u_cms = flow_result['u_mag'] * 100  # m/s -> cm/s
        im3 = axes[0, 2].pcolormesh(R, Z, u_cms, cmap='plasma', shading='gouraud')
        axes[0, 2].set_title('Velocity Magnitude [cm/s]')
        axes[0, 2].set_xlabel('Radius [cm]'); axes[0, 2].set_ylabel('Depth [cm]')
        axes[0, 2].invert_yaxis()
        plt.colorbar(im3, ax=axes[0, 2], label='|u| [cm/s]')

        # 4. Radial Darcy velocity vs radius (at mid-depth)
        ux_cms = flow_result['ux'][:, mid_z] * 100
        axes[1, 0].plot(r, ux_cms, color='darkred', lw=2)
        axes[1, 0].set_title(f'Radial Darcy Velocity vs Radius (at mid-depth)')
        axes[1, 0].set_xlabel('Radius [cm]')
        axes[1, 0].set_ylabel('u_r [cm/s]')
        axes[1, 0].grid(True, alpha=0.5)

        # 5. HF concentration profile
        hf = C_species.get('HF', np.zeros_like(phi))
        im5 = axes[1, 1].pcolormesh(R, Z, hf, cmap='Spectral_r', shading='gouraud')
        axes[1, 1].set_title('HF Acid Concentration [mol/L]')
        axes[1, 1].set_xlabel('Radius [cm]'); axes[1, 1].set_ylabel('Depth [cm]')
        axes[1, 1].invert_yaxis()
        plt.colorbar(im5, ax=axes[1, 1], label='C_HF [mol/L]')

        # 6. Porosity change map
        delta_phi = np.maximum(phi - self.phi_0, 0.0)
        im6 = axes[1, 2].pcolormesh(R, Z, delta_phi * 100, cmap='plasma', shading='gouraud')
        axes[1, 2].set_title(r'Porosity Increase $\Delta\phi$ [%]')
        axes[1, 2].set_xlabel('Radius [cm]'); axes[1, 2].set_ylabel('Depth [cm]')
        axes[1, 2].invert_yaxis()
        plt.colorbar(im6, ax=axes[1, 2], label=r'$\Delta\phi$ [%]')

        plt.tight_layout()
        fname = os.path.join(self.figures_dir, "physics_diagnostics.png")
        fig.savefig(fname, dpi=150)
        plt.close(fig)
        print(f"  [Output] Saved physics diagnostics to {fname}")

    def plot_radial_profiles(self, phi, kx, C_species):
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        fig.suptitle("Radial Penetration Profiles (Depth Averaged)", fontweight='bold', fontsize=14)
        
        r = self.grid.r_centers * 100
        
        # Depth average
        phi_avg = np.mean(phi, axis=1)
        kx_avg = np.mean(kx, axis=1) / self.k_0
        HF_avg = np.mean(C_species['HF'], axis=1)
        
        ax = axes[0]
        ax.plot(r, HF_avg, color='navy', lw=2)
        ax.set_title('Live Acid (HF) Penetration')
        ax.set_xlabel('Radius [cm]')
        ax.set_ylabel('Concentration [mol/L]')
        ax.grid(True, alpha=0.5)
        
        ax = axes[1]
        ax.plot(r, phi_avg, color='purple', lw=2)
        ax.set_title('Porosity Penetration')
        ax.set_xlabel('Radius [cm]')
        ax.set_ylabel('Porosity [-]')
        ax.grid(True, alpha=0.5)
        
        ax = axes[2]
        ax.plot(r, kx_avg, color='darkgreen', lw=2)
        ax.set_title('Permeability Factor')
        ax.set_xlabel('Radius [cm]')
        ax.set_ylabel('k/k_init')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.5)
        
        plt.tight_layout()
        fname = os.path.join(self.figures_dir, "radial_profiles.png")
        fig.savefig(fname)
        plt.close(fig)

    def plot_spatiotemporal_evolution(self):
        if not self.times:
            return
            
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle("Spatiotemporal Evolution of Treatment Profiles", fontweight='bold', fontsize=16)
        
        r = self.grid.r_centers * 100 # cm
        
        cmap = matplotlib.cm.get_cmap('viridis')
        n_frames = len(self.times)
        
        for i, t in enumerate(self.times):
            color = cmap(i / max(1, n_frames - 1))
            label = f"t={t/60:.1f} min" if (i == 0 or i == n_frames-1 or i == n_frames//2) else ""
            
            phi_avg = np.mean(self.phi_frames[i], axis=1)
            kx_avg = np.mean(self.k_frames[i], axis=1)
            hf_avg = np.mean(self.hf_frames[i], axis=1)
            
            axes[0].plot(r, hf_avg, color=color, lw=1.5, label=label)
            axes[1].plot(r, phi_avg, color=color, lw=1.5, label=label)
            axes[2].plot(r, kx_avg, color=color, lw=1.5, label=label)
            
        axes[0].set_title('Live Acid (HF) Concentration')
        axes[0].set_ylabel('Concentration [mol/L]')
        axes[0].set_xlabel('Radius [cm]')
        axes[0].grid(True, alpha=0.5)
        if n_frames > 1: axes[0].legend()
        
        axes[1].set_title('Porosity Evolution')
        axes[1].set_ylabel('Porosity [-]')
        axes[1].set_xlabel('Radius [cm]')
        axes[1].grid(True, alpha=0.5)
        
        axes[2].set_title('Permeability Factor Evolution')
        axes[2].set_ylabel('k/k_init')
        axes[2].set_xlabel('Radius [cm]')
        axes[2].set_yscale('log')
        axes[2].grid(True, alpha=0.5)
        
        plt.tight_layout()
        fname = os.path.join(self.figures_dir, "spatiotemporal_evolution.png")
        fig.savefig(fname)
        plt.close(fig)
