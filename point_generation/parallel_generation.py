import numpy as np
import pandas as pd
import sys
import os
import time
from pathlib import Path
import multiprocessing as mp
from functools import partial

# モジュールパスの追加
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sequences.generators import generate_random_points
from selectors_l2.greedy_oscillating import select_greedy_oscillating
from selectors_l2.greedy import select_greedy_add
from selectors_l2.greedy_kernel import select_greedy_add_kernel
from selectors_l2.greedy_oscillating_kernel import select_greedy_oscillating_kernel

# --- 1試行分の処理を行うワーカー関数 ---
def run_single_trial(i, dim, b, m, n, K):
    """
    i: trial_id
    他の引数は実験パラメータ
    """
    # 候補点の生成 (seed=i で手法間共通化)
    candidates = generate_random_points(m=n*K, s=dim, seed=i)
    
    # 各アルゴリズムの実行
    # 定理 6.20 に基づく二乗最悪誤差の最小化
    if b == "Anchored Sob":
        if m == "Greedy Add":
            points = select_greedy_add(candidates, n=n)
        else: # Oscillating
            # ユーザー提案の alpha=0.3 を採用
            points = select_greedy_oscillating(candidates, n=n, alpha=0.25, max_iter=10)
    else: # Unanchored Sob
        # 定義 6.22 のベルヌーイ多項式を用いた再生核
        if m == "Greedy Add":
            points = select_greedy_add_kernel(candidates, n=n)
        else: # Oscillating
            points = select_greedy_oscillating_kernel(
                candidates, n=n, alpha=0.25, max_iter=10, kernel_alpha=1
            )
    
    # 結果の整形
    df_trial = pd.DataFrame(points, columns=[f"coord_{j+1}" for j in range(dim)])
    df_trial.insert(0, "point_id", range(n))
    df_trial.insert(0, "trial_id", i)
    return df_trial

def main():
    #bases = {"Anchored Sob", "Unanchored Sob"}
    bases = {"Anchored Sob"}
    methods = {"Greedy Add", "Oscillating"}
    
    size = [2**i for i in range(9, 10)]
    dims = [10]
    K = 8
    num_trials = 20
    output_base_dir = Path("./code/point_generation/generated_data")

    # 利用可能なCPUコア数を確認 (MacBookの全パワーを使用)
    num_cores = max(1, mp.cpu_count() - 1)
    print(f"Starting parallel execution using {num_cores} cores.")

    for dim in dims:
        for n in size:
            for b in bases:
                for m in methods:       
                    save_dir = output_base_dir / b.replace(" ", "_") / m.replace(" ", "_") / f"dim_{dim}"
                    save_dir.mkdir(parents=True, exist_ok=True)
                    save_path = save_dir / f"n_{n}.csv"

                    if save_path.exists():
                        print(f"Skipping: {save_path}")
                        continue

                    print(f"Processing: {b}/{m}, dim={dim}, n={n} ...")
                    start_time = time.time()

                    # --- 並列処理の実行部分 ---
                    # 引数のリストを作成
                    args_list = [(i, dim, b, m, n, K) for i in range(num_trials)]
                    
                    with mp.Pool(processes=num_cores) as pool:
                        # starmapにより、複数の引数を持つ関数を並列実行
                        results = pool.starmap(run_single_trial, args_list)

                    # 全試行の結果を連結
                    df_final = pd.concat(results, ignore_index=True)
                    df_final.to_csv(save_path, index=False)

                    elapsed = time.time() - start_time
                    print(f"  [Done] {save_path} (Time: {elapsed:.2f}s)")

if __name__ == "__main__":
    # Windows/Macでのマルチプロセス動作に必須
    main()