import os
import yaml
import time
import sys

def load_config(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    return cfg

def run_simulation(cfg, output_dir="output"):
    print("=" * 60)
    print("  FAST 2D RADIAL VECTORIZED MATRIX ACIDIZING SIMULATOR")
    print("=" * 60)
    
    # Imports
    from grid.grid_2d_radial import Grid2DRadial
    from physics import FluidProperties, ReactionSystem, PetrophysicsUpdater, WormholeModel
    from solvers.flow_solver import FlowSolver
    from solvers.transport_solver import TransportSolver
    from solvers.reaction_ode import ReactionODESolver
    from coupler import Coupler
    from output import FlowComparison, Visualizer, Writer
    
    # Initialize
    grid = Grid2DRadial(cfg)
    fluid = FluidProperties(cfg)
    rxn_sys = ReactionSystem(cfg)
    petro = PetrophysicsUpdater(cfg)
    wormhole = WormholeModel(cfg)
    
    flow = FlowSolver(grid, cfg, fluid)
    transport = TransportSolver(grid, cfg, fluid)
    rxn_ode = ReactionODESolver(cfg)
    
    writer = Writer(cfg, output_dir)
    viz = Visualizer(cfg, grid, output_dir)
    
    coupler = Coupler(grid, cfg, flow, transport, rxn_ode, petro, wormhole, writer, viz)
    
    # Run
    sim_result = coupler.run()
    
    # Compare
    comparison = FlowComparison(grid, cfg, flow)
    metrics = comparison.compare(sim_result['kx_init'], sim_result['kx'])
    print(f"\n  Final Produce Index Ratio (PIR): {metrics['PIR']:.3f}")
    print(f"  Skin Factor: Initial = {metrics['S_init']:.1f} | PI after = {metrics['PI_after']:.3e}")
    
    # Plot analysis
    viz.plot_time_series(sim_result['history'], metrics)
    viz.plot_radial_profiles(sim_result['phi'], sim_result['kx'], sim_result['C_species'])
    viz.plot_spatiotemporal_evolution()
    viz.generate_animation()
    # Physics verification plot (pressure, velocity, HF, porosity change)
    final_flow = coupler.flow.solve(sim_result['kx'], sim_result['kz'], 1e-3)
    viz.plot_physics_diagnostics(final_flow, sim_result['phi'], sim_result['C_species'],
                                 sim_result['kx'], sim_result['kx_init'])
    
    # Zero porosity change check
    delta_phi = np.max(sim_result['phi'] - grid.cfg['reservoir']['phi_0'])
    if delta_phi <= 1e-4:
        print("\n  [WARNING]: Near-zero porosity change detected! Check if kinetics parameters are reacting!")
    else:
        print(f"\n  [SUCCESS]: Max Porosity increment detected = {delta_phi*100:.2f} %")
        
    # Export CSV results
    writer.export_history_csv(sim_result['history'])
    writer.export_summary_csv(metrics, float(delta_phi), sim_result['wall_time'])
        
    print(f"  Visualizations saved in: {os.path.join(output_dir, 'figures')}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yaml')
    args = parser.parse_args()
    
    cfg = load_config(args.config)
    
    # Required for np.max inside zero porosity check
    import numpy as np
    
    if len(sys.argv) > 1 and not sys.argv[1].startswith('-'):
        run_simulation(cfg, output_dir=sys.argv[1])
    else:
        run_simulation(cfg)
