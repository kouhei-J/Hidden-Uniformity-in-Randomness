import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import os

# 自作モジュールパスの追加
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.genz import evaluate_genz_performance
from sequences.generators import generate_random_points, generate_sobol_points

def run_genz_benchmark_from_csv():
    # --- 実験設定 ---
    dims = [3,10]
    sizes = [32, 64, 128, 256, 512]
    bases = ["Anchored_Sob", "Unanchored_Sob"]
    #bases = ["Anchored_Sob"]
    #methods = ["Greedy_Add", "Oscillating"]
    methods = ["Oscillating"]
    input_base_dir = Path("./point_generation/generated_data")
    output_dir = Path("./exp_result/genz_test")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Genz関数のシフトパラメータ(u)固定用シード
    COMPARISON_SEED = 42 

    for d in dims:
        print(f"Analyzing Dimension {d}...")
        all_errors = []

        for n in sizes:
            # --- 1. Baseline: Sobol ---
            sobol_trial_errors = {"Oscillatory": [], "Corner Peak": [], "Discontinuous": [], "Gaussian Peak": []}
            for i in range(30):
                p_sobol = generate_sobol_points(m=n, s=d, seed=i)
                df_sobol = evaluate_genz_performance(p_sobol, d, seed=2*i)
                for _, row in df_sobol.iterrows():
                    sobol_trial_errors[row["Function"]].append(row["Error"])
            
            for func, errs in sobol_trial_errors.items():
                all_errors.append({"N": n, "Method": "Sobol", "Function": func, "Error": np.mean(errs)})

            # --- 2. Baseline: Random (30試行平均) ---
            rand_trial_errors = {"Oscillatory": [], "Corner Peak": [], "Discontinuous": [], "Gaussian Peak": []}
            for i in range(30):
                p_rand = generate_random_points(m=n, s=d, seed=i)
                df_rand = evaluate_genz_performance(p_rand, d, seed=2*i)
                for _, row in df_rand.iterrows():
                    rand_trial_errors[row["Function"]].append(row["Error"])
            
            for func, errs in rand_trial_errors.items():
                all_errors.append({"N": n, "Method": "Random", "Function": func, "Error": np.mean(errs)})

            # --- 3. Subsampled Data (CSVから読み込み) ---
            for b in bases:
                for m in methods:
                    file_path = input_base_dir / b / m / f"dim_{d}" / f"n_{n}.csv"
                    if not file_path.exists():
                        continue
                    
                    df_points = pd.read_csv(file_path)
                    trial_errors = {"Oscillatory": [], "Corner Peak": [], "Discontinuous": [], "Gaussian Peak": []}
                    
                    # trial_idごとに分離して積分評価
                    for trial_id, group in df_points.groupby("trial_id"):
                        coords = group.filter(like="coord_").values
                        df_res = evaluate_genz_performance(coords, d, seed=trial_id)
                        for _, row in df_res.iterrows():
                            trial_errors[row["Function"]].append(row["Error"])
                    
                    for func, errs in trial_errors.items():
                        all_errors.append({
                            "N": n, 
                            "Method": f"{b}_{m}", 
                            "Function": func, 
                            "Error": np.mean(errs)
                        })
        
            # --- 3. Subsampled Data by Thinning(CSVから読み込み) ---
                file_path = input_base_dir / "Thinning" / f"dim_{d}" / f"n_{n}.csv"
                if not file_path.exists():
                    continue
                
                df_points = pd.read_csv(file_path)
                trial_errors = {"Oscillatory": [], "Corner Peak": [], "Discontinuous": [], "Gaussian Peak": []}
                
                # trial_idごとに分離して積分評価
                for trial_id, group in df_points.groupby("trial_id"):
                    coords = group.filter(like="coord_").values
                    df_res = evaluate_genz_performance(coords, d, seed=trial_id)
                    for _, row in df_res.iterrows():
                        trial_errors[row["Function"]].append(row["Error"])
                
                for func, errs in trial_errors.items():
                    all_errors.append({
                        "N": n, 
                        "Method": "Thinning", 
                        "Function": func, 
                        "Error": np.mean(errs)
                    })

            # --- 4. Subsampled Data by Thinning_16(CSVから読み込み) ---
                file_path = input_base_dir / "Thinning_16" / f"dim_{d}" / f"n_{n}.csv"
                if not file_path.exists():
                    continue
                
                df_points = pd.read_csv(file_path)
                trial_errors = {"Oscillatory": [], "Corner Peak": [], "Discontinuous": [], "Gaussian Peak": []}
                
                # trial_idごとに分離して積分評価
                for trial_id, group in df_points.groupby("trial_id"):
                    coords = group.filter(like="coord_").values
                    df_res = evaluate_genz_performance(coords, d, seed=trial_id)
                    for _, row in df_res.iterrows():
                        trial_errors[row["Function"]].append(row["Error"])
                
                for func, errs in trial_errors.items():
                    all_errors.append({
                        "N": n, 
                        "Method": "Thinning_16", 
                        "Function": func, 
                        "Error": np.mean(errs)
                    })
            # --- 5. Subsampled Data by Thinning_32(CSVから読み込み) ---
                file_path = input_base_dir / "Thinning_32" / f"dim_{d}" / f"n_{n}.csv"
                if not file_path.exists():
                    continue
                
                df_points = pd.read_csv(file_path)
                trial_errors = {"Oscillatory": [], "Corner Peak": [], "Discontinuous": [], "Gaussian Peak": []}
                
                # trial_idごとに分離して積分評価
                for trial_id, group in df_points.groupby("trial_id"):
                    coords = group.filter(like="coord_").values
                    df_res = evaluate_genz_performance(coords, d, seed=trial_id)
                    for _, row in df_res.iterrows():
                        trial_errors[row["Function"]].append(row["Error"])
                
                for func, errs in trial_errors.items():
                    all_errors.append({
                        "N": n, 
                        "Method": "Thinning_32", 
                        "Function": func, 
                        "Error": np.mean(errs)
                    })



# --- グラフ描画 (Function ごとにループ) ---
        df_plot = pd.DataFrame(all_errors)
        unique_functions = df_plot["Function"].unique()

        for func_name in unique_functions:
            plt.figure(figsize=(10, 7))
            df_f = df_plot[df_plot["Function"] == func_name]
            
            # 各手法（Method）を同じグラフにプロット
            for m_label, group in df_f.groupby("Method"):
                # プロットのスタイル設定（SobolやRandomを強調するなど）
                linestyle = '--' if m_label in ["Sobol", "Random"] else '-'
                marker = 'x' if m_label in ["Sobol", "Random"] else 'o'
                
                plt.plot(group["N"], group["Error"], marker=marker, linestyle=linestyle, label=m_label)

            plt.xscale('log', base=2)
            plt.yscale('log')
            plt.title(f"Comparison of Methods for {func_name} (Dim: {d})")
            plt.xlabel("Number of points ($N$)")
            plt.ylabel("Average Absolute Error")
            plt.xticks(sizes, labels=sizes)
            plt.grid(True, which="both", ls="-", alpha=0.3)
            plt.legend()
            
            save_path = output_dir / "thinning" /f"genz_d{d}_{func_name.replace(' ', '_')}_comparison_with_thinning.pdf"
            #save_path = output_dir / "unanchored" / f"genz_d{d}_{func_name.replace(' ', '_')}_comparison.pdf"
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path)
            plt.close()
            print(f"  Saved plot: {save_path}")

if __name__ == "__main__":
    run_genz_benchmark_from_csv()