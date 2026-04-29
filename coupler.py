import numpy as np
import time

class Coupler:
    def __init__(self, grid, cfg, flow, transport, rxn_ode, petro, wormhole, writer, viz):
        self.grid = grid
        self.cfg = cfg
        self.flow = flow
        self.transport = transport
        self.rxn_ode = rxn_ode
        self.petro = petro
        self.wormhole = wormhole
        self.writer = writer
        self.viz = viz
        
        self.t_total = cfg['simulation']['t_total']
        self.dt_init = cfg['simulation']['dt_initial']
        self.out_inv = cfg['simulation']['output_interval']
        
        self.phi_0 = cfg['reservoir']['phi_0']
        
        # Initial fields
        self.phi = np.full((grid.Nr, grid.Nz), self.phi_0)
        self.kx_init, self.kz_init = grid.generate_permeability_field()
        self.kx = self.kx_init.copy()
        self.kz = self.kz_init.copy()
        self.wh_mask = np.zeros((grid.Nr, grid.Nz), dtype=bool)
        
        mins = cfg['minerals']
        self.V_mins = {
            'quartz': np.full((grid.Nr, grid.Nz), mins['V_quartz']),
            'feldspar': np.full((grid.Nr, grid.Nz), mins['V_feldspar']),
            'calcite': np.full((grid.Nr, grid.Nz), mins['V_calcite']),
            'kaolinite': np.full((grid.Nr, grid.Nz), mins['V_kaolinite']),
            'dolomite': np.full((grid.Nr, grid.Nz), mins['V_dolomite'])
        }
        
        self.C_spec = {
            'HF': np.zeros((grid.Nr, grid.Nz)),
            'HCl': np.zeros((grid.Nr, grid.Nz)),
            'Organic': np.zeros((grid.Nr, grid.Nz)),
            'H2SiF6': np.zeros((grid.Nr, grid.Nz)),
            'AlF': np.zeros((grid.Nr, grid.Nz)),
            'Ca': np.zeros((grid.Nr, grid.Nz))
        }

    def run(self):
        t = 0.0
        dt = self.dt_init
        next_out = self.out_inv
        
        history = {'time': [], 'P_w': [], 'skin': [], 'wh_len': [], 'PI': [], 'dissolution': [], 'precipitation': []}
        
        print("Starting Operator-Split Time Marching...")
        start_time = time.time()
        
        # Initial snapshot
        flow_res = self.flow.solve(self.kx, self.kz, 1e-3)
        self.viz.store_frame(0.0, self.phi, self.kx, self.C_spec, self.wh_mask, self.V_mins, kx_init=self.kx_init)
        if self.writer: self.writer.save_fields(0.0, self.phi, self.kx, self.C_spec, flow_res['P'], self.wh_mask)
        
        # Determine PV manually
        PV = self.grid.total_volume * self.phi_0
        
        step = 0
        while t < self.t_total:
            # 1. Flow
            flow_res = self.flow.solve(self.kx, self.kz, 1e-3)
            
            # Adaptive Timestep
            D_eff_arr = self.transport.fluid.D_eff('HF', flow_res['u_mag'], self.phi)
            dt_calc = self.transport.compute_timestep(self.phi, flow_res['u_mag'], D_eff_arr)
            dt = min(dt_calc, next_out - t, self.t_total - t)
            
            # 2. Transport
            self.C_spec = self.transport.solve(self.C_spec, self.phi, flow_res, dt, inject=True)
            
            # 3. Reactions
            self.C_spec, self.V_mins = self.rxn_ode.solve_half_step(self.C_spec, self.V_mins, dt)
            
            # 4. Petrophysics
            V_tot = sum(self.V_mins.values())
            self.phi = np.clip(1.0 - V_tot - self.rxn_ode.V_inert, 1e-10, 0.99)
            
            self.kx = self.petro.update_ks(self.phi, self.kx_init)
            self.kz = self.petro.update_ks(self.phi, self.kz_init)
            
            # 5. Wormhole tracking
            Pe = self.transport.peclet_number(flow_res['u_mag'], self.phi)
            self.wh_mask = self.wormhole.update(self.phi, Pe, self.grid.dr_arr, self.wh_mask)
            wh_mult = self.wormhole.k_max
            self.kx[self.wh_mask] *= wh_mult
            self.kz[self.wh_mask] *= wh_mult
            
            t += dt
            step += 1
            
            history['time'].append(t)
            history['P_w'].append(flow_res['P_w'])
            
            dP = flow_res['P_w'] - self.cfg['reservoir']['P_res']*1e5
            PI = abs(flow_res['Q'] / dP) if abs(dP) > 1e-5 else 1e-10
            history['PI'].append(PI)
            
            # Correct dissolution: actual volume dissolved = (initial - current) summed over all minerals
            V_init_total = sum(self.grid.cfg['minerals'].get(f'V_{m}', 0.0) for m in self.V_mins)
            V_curr_total = float(np.sum(sum(self.V_mins.values())))
            V_init_total_sum = float(self.grid.Nr * self.grid.Nz) * sum(
                self.cfg['minerals'].get(f'V_{m}', 0.0) for m in self.V_mins
            )
            diss = V_init_total_sum - V_curr_total
            history['dissolution'].append(diss)
            
            precip = self.C_spec['AlF'] + self.C_spec['Ca']
            history['precipitation'].append(float(np.sum(precip)))
            
            wh_indices = np.where(self.wh_mask)[0]
            current_wh_len = float(self.grid.r_centers[np.max(wh_indices)]) if len(wh_indices) > 0 else 0.0
            history['wh_len'].append(current_wh_len)
            history['skin'].append(0.0)
            
            # Output reporting
            if step % 20 == 0:
                max_hf = float(np.max(self.C_spec.get('HF', np.zeros(1))))
                max_phi_delta = float(np.max(self.phi - self.phi_0))
                max_u = float(np.max(flow_res['u_mag']))
                print(f"  [Progress] Step {step:4d} | t = {t:6.1f} s | dt = {dt:6.4f} | "
                      f"u_max = {max_u:.4f} m/s | max_HF = {max_hf:.3f} M | d_phi_max = {max_phi_delta:.3e}")
                
            if t >= next_out or t >= self.t_total:
                print(f"  Step {step:4d} | t = {t:6.1f} s | dt = {dt:4.2f} | P_w = {flow_res['P_w']/1e5:5.1f} bar")
                self.viz.store_frame(t, self.phi, self.kx, self.C_spec, self.wh_mask, self.V_mins, kx_init=self.kx_init)
                if self.writer: self.writer.save_fields(t, self.phi, self.kx, self.C_spec, flow_res['P'], self.wh_mask)
                next_out += self.out_inv
                
        end_time = time.time()
        print(f"Simulation completed in {end_time - start_time:.2f} seconds.")
        
        sim_result = {
            'phi': self.phi,
            'kx': self.kx,
            'kz': self.kz,
            'C_species': self.C_spec,
            'wormhole_mask': self.wh_mask,
            'kx_init': self.kx_init,
            'history': history,
            'wall_time': end_time - start_time,
            'u_mag': flow_res['u_mag']
        }
        return sim_result
