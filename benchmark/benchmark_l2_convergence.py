import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import os

# モジュールパスの追加
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metrics.l2_discrepancy import calculate_l2_discrepancy_squared
from sequences.generators import generate_random_points, generate_sobol_points

def run_evaluation():
    # 実験設定
    bases = ["Anchored_Sob", "Unanchored_Sob"]
    #bases = ["Anchored_Sob"]
    #methods = ["Greedy_Add", "Oscillating"]
    methods = ["Oscillating"]

    sizes = [32, 64, 128, 256, 512]
    dims = [3,10]
    num_trials = 30
    input_base_dir = Path("./code/point_generation/generated_data")
    output_dir = Path("./code/exp_result/l2_convergence")
    
    all_results = []

    print("Starting L2 Discrepancy Evaluation...")

    for dim in dims:
        print(f"  Dimension: {dim}")
        for n in sizes:
            # --- 1. Baseline: Sobol (決定論的) ---
            sobol_trials = [calculate_l2_discrepancy_squared(generate_sobol_points(m=n, s=dim, seed=i)) for i in range(num_trials)]
            l2_sobol = np.mean(sobol_trials)
            
            # --- 2. Baseline: Random (30試行平均) ---
            rand_trials = [calculate_l2_discrepancy_squared(generate_random_points(m=n, s=dim, seed=i)) for i in range(num_trials)]
            l2_random_avg = np.mean(rand_trials)

            # ベースラインを記録
            all_results.append({
                "Dimension": dim, "N": n, "Basis": "Baseline", "Method": "Sobol", "L2_sq_mean": l2_sobol
            })
            all_results.append({
                "Dimension": dim, "N": n, "Basis": "Baseline", "Method": "Random", "L2_sq_mean": l2_random_avg
            })

            # --- 3. Subsampled Points (CSVから読み込み) ---
            for b in bases:
                for m in methods:
                    file_path = input_base_dir / b / m / f"dim_{dim}" / f"n_{n}.csv"
                    
                    if not file_path.exists():
                        continue
                    
                    # CSVの読み込み (trial_id でグループ化)
                    df = pd.read_csv(file_path)
                    trial_l2_values = []
                    
                    for trial_id, group in df.groupby("trial_id"):
                        # 座標列 (coord_1, coord_2, ...) を取得
                        coords = group.filter(like="coord_").values
                        l2_val = calculate_l2_discrepancy_squared(coords)
                        trial_l2_values.append(l2_val)
                    
                    all_results.append({
                        "Dimension": dim,
                        "N": n,
                        "Basis": b,
                        "Method": m,
                        "L2_sq_mean": np.mean(trial_l2_values),
                        "L2_sq_std": np.std(trial_l2_values) # ばらつきも記録
                    })
            
            # --- 4. Thinning ---
            file_path = input_base_dir / "thinning" / f"dim_{dim}" / f"n_{n}.csv"

            if not file_path.exists():
                continue

            # CSVの読み込み (trial_id でグループ化)
            df = pd.read_csv(file_path)
            trial_l2_values = []
            
            for trial_id, group in df.groupby("trial_id"):
                # 座標列 (coord_1, coord_2, ...) を取得
                coords = group.filter(like="coord_").values
                l2_val = calculate_l2_discrepancy_squared(coords)
                trial_l2_values.append(l2_val)
            
            all_results.append({
                "Dimension": dim,
                "N": n,
                "Basis": "Baseline",
                "Method": "Thinning",
                "L2_sq_mean": np.mean(trial_l2_values),
                "L2_sq_std": np.std(trial_l2_values) # ばらつきも記録
            })
                    
            if not file_path.exists():
                continue



    # データフレーム化
    df_results = pd.DataFrame(all_results)

    # --- Markdown テーブルの出力 ---
    print("\n### L2 Discrepancy Squared ($L_2^2$) Mean Comparison")
    # ピボット表示で見やすくする
    for dim in dims:
        print(f"\n#### Dimension: {dim}")
        summary_table = df_results[df_results["Dimension"] == dim].pivot(
            index="N", columns=["Basis", "Method"], values="L2_sq_mean"
        )
        print(summary_table.to_markdown())

    # --- グラフの出力 (Log-Log Plot) ---
    for dim in dims:
        plt.figure(figsize=(10, 6))
        df_dim = df_results[df_results["Dimension"] == dim]
        
        for (basis, method), group in df_dim.groupby(["Basis", "Method"]):
            label = f"{basis}-{method}" if basis != "Baseline" else method
            plt.plot(group["N"], group["L2_sq_mean"], marker='o', label=label)

        plt.xscale('log', base=2)
        plt.yscale('log')
        plt.title(f"$L_2$ Discrepancy Convergence (Dimension: {dim})")
        plt.xlabel("Number of points ($N$)")
        plt.ylabel("Squared $L_2$ Discrepancy ($L_2^2$)")
        plt.xticks(sizes, labels=sizes)
        plt.grid(True, which="both", ls="-", alpha=0.3)
        plt.legend()
        plt.tight_layout()
        save_path = output_dir / f"d{dim}_comparison.pdf"
        plt.savefig(save_path)
            
        print(f"  Saved plot: {save_path}")
        plt.close()

    print("\nEvaluation complete. Plots saved as l2_convergence_d3.png and l2_convergence_d10.png.")

if __name__ == "__main__":
    run_evaluation()