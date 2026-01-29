import numpy as np
import sys
import os
from tqdm import tqdm
import math

# プロジェクトのルートディレクトリをPythonのパスに追加
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from metrics.l2_discrepancy import L2DiscrepancyCalculator
from sequences.generators import generate_random_points
from selectors_l2.greedy_remove import select_greedy_remove
from selectors_l2.greedy import select_greedy_add

def select_greedy_oscillating(
    candidate_points: np.ndarray, 
    n: int, 
    alpha: float, 
    max_iter: int = 1000
    ) -> np.ndarray:
    """
    振動法（追加と削減の繰り返し）を用いてn個の点を選択します。

    Args:
        candidate_points (np.ndarray): 候補となる点群 (m, s)。
        n (int): 最終的に選択する点の数。
        alpha (float): 振動の振れ幅を決定する係数 (0 < alpha < 1)。
        max_iter (int): 振動の繰り返し回数。

    Returns:
        np.ndarray: 選択されたn個の点群 (n, s)。
    """
    m, s = candidate_points.shape
    if not (0 < alpha < 1):
        raise ValueError("alphaは 0 と 1 の間の値でなければなりません。")
    if n >= m:
        raise ValueError("選択数 n は候補点の数 m より小さくなければなりません。")

    print("\n--- 振動法を開始 ---")
    print(f"パラメータ: n={n}, alpha={alpha}, max_iter={max_iter}")

    # 現在選択されている点のインデックスと、まだ利用可能な点のインデックス
    selected_indices = []
    available_indices = list(range(m))
    
    # 最初のn個は単純な追加型Greedyで決定
    # （0から始めるよりも良い初期値を与えるため）
    print("ステップ0: 初期集合をGreedy Addで決定中...")
    # この部分はselect_greedy_addのロジックを簡易的に実装
    temp_calc = L2DiscrepancyCalculator(s)
    # 最初の点をランダムに選ぶ
    initial_idx = available_indices.pop(0)
    selected_indices.append(initial_idx)
    temp_calc.add_point(candidate_points[initial_idx])
    
    for _ in tqdm(range(n - 1), desc="Initial Add"):
        best_next_idx = -1
        min_discrepancy = float('inf')
        for idx in available_indices:
            calc_copy = temp_calc.copy()
            calc_copy.add_point(candidate_points[idx])
            d_sq = calc_copy.get_discrepancy_squared()
            if d_sq < min_discrepancy:
                min_discrepancy = d_sq
                best_next_idx = idx
        temp_calc.add_point(candidate_points[best_next_idx])
        selected_indices.append(best_next_idx)
        available_indices.remove(best_next_idx)

    # 振動ループ
    for i in range(1, max_iter + 1):
        power = i
        term = ((-1)**(power + 1)) * (alpha**power)
        target_n = int(round(n * (1 + term)))
        
        # ターゲット数が候補数を超えたり0以下になったりしないように丸める
        target_n = max(1, min(m, target_n))

        current_n = len(selected_indices)
        
        print(f"\n振動ステップ {i}/{max_iter}: {current_n} -> {target_n} 個へ")

        if target_n > current_n:
            # --- ADDフェーズ ---
            num_to_add = target_n - current_n
            calculator = L2DiscrepancyCalculator.from_points(candidate_points[selected_indices])
            for _ in tqdm(range(num_to_add), desc=f"Add Phase {i}"):
                best_next_idx = -1
                min_discrepancy = float('inf')
                for idx in available_indices:
                    calc_copy = calculator.copy()
                    calc_copy.add_point(candidate_points[idx])
                    d_sq = calc_copy.get_discrepancy_squared()
                    if d_sq < min_discrepancy:
                        min_discrepancy = d_sq
                        best_next_idx = idx
                
                calculator.add_point(candidate_points[best_next_idx])
                selected_indices.append(best_next_idx)
                available_indices.remove(best_next_idx)

        elif target_n < current_n:
            # --- REMOVEフェーズ ---
            num_to_remove = current_n - target_n
            for _ in tqdm(range(num_to_remove), desc=f"Remove Phase {i}"):
                calculator = L2DiscrepancyCalculator.from_points(candidate_points[selected_indices])
                best_idx_to_remove = -1
                min_discrepancy = float('inf')
                
                for j, idx in enumerate(selected_indices):
                    calc_copy = calculator.copy()
                    calc_copy.remove_point(j)
                    d_sq = calc_copy.get_discrepancy_squared()
                    if d_sq < min_discrepancy:
                        min_discrepancy = d_sq
                        best_idx_to_remove = idx
                
                selected_indices.remove(best_idx_to_remove)
                available_indices.append(best_idx_to_remove)
    
    # --- 最終調整 ---
    # 最後にぴったりn個になるように調整
    current_n = len(selected_indices)
    print(f"\n最終調整: {current_n} -> {n} 個へ")
    if current_n > n:
        final_points = select_greedy_remove(candidate_points[selected_indices], n=n)
    elif current_n < n:
        # このケースは複雑なので、単純に追加する
        # （厳密には残りのavailable_indicesから選ぶべきだが、通常は発生しにくい）
        final_points = select_greedy_add(candidate_points[available_indices], n=(n - current_n))
        final_points = np.vstack([candidate_points[selected_indices], final_points])
    else:
        final_points = candidate_points[selected_indices]

    print("--- 振動法が完了 ---")
    return final_points
