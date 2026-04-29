import os
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'figure.facecolor': 'white', 'figure.dpi': 150, 'savefig.bbox': 'tight'
})

def find_case_folders(base_dir):
    """Scan base_dir for folders containing both CSV files."""
    cases = {}
    for item in os.listdir(base_dir):
        path = os.path.join(base_dir, item)
        if os.path.isdir(path) and item != "comparisons":
            ts_file = os.path.join(path, 'time_series_history.csv')
            sum_file = os.path.join(path, 'simulation_summary.csv')
            if os.path.exists(ts_file) and os.path.exists(sum_file):
                cases[item] = {'ts_path': ts_file, 'sum_path': sum_file}
    return cases

def read_csv_columns(filepath):
    """Read CSV into a dictionary of lists."""
    data = {}
    with open(filepath, 'r') as f:
        reader = csv.reader(f)
        headers = next(reader)
        for h in headers:
            data[h] = []
        for row in reader:
            for i, val in enumerate(row):
                try:
                    data[headers[i]].append(float(val))
                except ValueError:
                    data[headers[i]].append(val)
    return data

def plot_time_series_comparisons(cases, output_dir):
    """Generate multi-panel time-series overlay plots."""
    if not cases:
        return
        
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Sensitivity Analysis: Time-Series Overlay", fontweight='bold', fontsize=16)
    
    cmap = matplotlib.cm.get_cmap('tab10')
    
    for idx, (case_name, paths) in enumerate(cases.items()):
        data = read_csv_columns(paths['ts_path'])
        color = cmap(idx % 10)
        
        # We need 'time' array, converted to minutes
        if 'time' not in data: continue
        t = np.array(data['time']) / 60.0
        
        if 'P_w' in data:
            axes[0,0].plot(t, np.array(data['P_w']) / 1e5, lw=2, color=color, label=case_name)
        if 'PI' in data:
            axes[0,1].plot(t, np.array(data['PI']) * 1e9, lw=2, color=color, label=case_name)
        if 'dissolution' in data:
            axes[1,0].plot(t, data['dissolution'], lw=2, color=color, label=case_name)
        if 'precipitation' in data:
            axes[1,1].plot(t, data['precipitation'], lw=2, color=color, label=case_name)
            
    axes[0,0].set_title('Wellbore Flowing Pressure vs Time')
    axes[0,0].set_xlabel('Time [min]')
    axes[0,0].set_ylabel('P_w [bar]')
    axes[0,0].grid(True, linestyle='--', alpha=0.6)
    axes[0,0].legend()
    
    axes[0,1].set_title('Productivity Index vs Time')
    axes[0,1].set_xlabel('Time [min]')
    axes[0,1].set_ylabel('PI Factor (scaled)')
    axes[0,1].grid(True, linestyle='--', alpha=0.6)
    axes[0,1].legend()
    
    axes[1,0].set_title('Total Mineral Dissolution')
    axes[1,0].set_xlabel('Time [min]')
    axes[1,0].set_ylabel('Volume Fraction [-]')
    axes[1,0].grid(True, linestyle='--', alpha=0.6)
    axes[1,0].legend()
    
    axes[1,1].set_title('Total Precipitation Generated')
    axes[1,1].set_xlabel('Time [min]')
    axes[1,1].set_ylabel('Volume Fraction [-]')
    axes[1,1].grid(True, linestyle='--', alpha=0.6)
    axes[1,1].legend()
    
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "time_series_comparison.png"))
    plt.close(fig)

def plot_summary_comparisons(cases, output_dir):
    """Generate comparative bar charts for final metrics."""
    if not cases:
        return
        
    case_names = list(cases.keys())
    pir_vals = []
    poro_vals = []
    time_vals = []
    
    for case_name in case_names:
        paths = cases[case_name]
        data = read_csv_columns(paths['sum_path'])
        
        # summary csv usually has one row per run. 
        # If there are multiple rows, take the last one.
        if 'Final_PIR' in data and len(data['Final_PIR']) > 0:
            pir_vals.append(data['Final_PIR'][-1])
        else:
            pir_vals.append(0.0)
            
        if 'Max_Porosity_Change' in data and len(data['Max_Porosity_Change']) > 0:
            poro_vals.append(data['Max_Porosity_Change'][-1])
        else:
            poro_vals.append(0.0)
            
        if 'Wall_Time_s' in data and len(data['Wall_Time_s']) > 0:
            time_vals.append(data['Wall_Time_s'][-1])
        else:
            time_vals.append(0.0)
            
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Sensitivity Analysis: Final Metric Comparisons", fontweight='bold', fontsize=16)
    
    x_pos = np.arange(len(case_names))
    cmap = matplotlib.cm.get_cmap('tab10')
    colors = [cmap(i % 10) for i in range(len(case_names))]
    
    axes[0].bar(x_pos, pir_vals, color=colors, alpha=0.8)
    axes[0].set_title('Final Produce Index Ratio (PIR)')
    axes[0].set_ylabel('PIR')
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(case_names, rotation=45, ha='right')
    axes[0].grid(axis='y', linestyle='--', alpha=0.6)
    
    axes[1].bar(x_pos, poro_vals, color=colors, alpha=0.8)
    axes[1].set_title('Maximum Porosity Change')
    axes[1].set_ylabel('Delta Porosity [-]')
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(case_names, rotation=45, ha='right')
    axes[1].grid(axis='y', linestyle='--', alpha=0.6)
    
    axes[2].bar(x_pos, time_vals, color=colors, alpha=0.8)
    axes[2].set_title('Simulation Wall Time')
    axes[2].set_ylabel('Time [s]')
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(case_names, rotation=45, ha='right')
    axes[2].grid(axis='y', linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "summary_comparison.png"))
    plt.close(fig)

if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.dirname(__file__))
    output_dir = os.path.join(base_dir, "comparisons")
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Scanning for sensitivity cases in: {base_dir}")
    cases = find_case_folders(base_dir)
    
    if not cases:
        print("No cases found! Ensure output folders with CSVs are placed in this directory.")
    else:
        print(f"Found {len(cases)} cases: {list(cases.keys())}")
        
        print("Generating time-series overlays...")
        plot_time_series_comparisons(cases, output_dir)
        
        print("Generating summary bar charts...")
        plot_summary_comparisons(cases, output_dir)
        
        print(f"Comparison plots saved successfully in: {output_dir}")
