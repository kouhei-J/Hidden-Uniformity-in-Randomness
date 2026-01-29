
import numpy as np
import sys
import os
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from metrics.kernel import KernelDiscrepancyCalculator
from sequences.generators import generate_random_points

def select_greedy_oscillating_kernel(
    candidate_points: np.ndarray, 
    n: int, 
    alpha: float, 
    max_iter: int,
    kernel_alpha: float
    ) -> np.ndarray:
    """
    振動法（追加と削減の繰り返し）を用いてn個の点を選択します。 (最終効率化版)
    O(N^2)のfrom_points呼び出しを排除。
    """
    m, s = candidate_points.shape
    if not (0 < alpha < 1):
        raise ValueError("alphaは 0 と 1 の間の値でなければなりません。")
    if n >= m:
        raise ValueError("選択数 n は候補点の数 m より小さくなければなりません。")

    print("\n--- 振動法 (最終効率化版) を開始 ---")
    print(f"パラメータ: n={n}, alpha={alpha}, max_iter={max_iter}")

    selected_indices = []
    available_indices = list(range(m))
    
    # --- ステップ0: 初期集合を「カーネル」Greedy Addで決定 ---
    print("ステップ0: 初期集合をGreedy Add (Kernel)で決定中...")
    
    # 唯一のCalculatorインスタンスをここで生成
    calculator = KernelDiscrepancyCalculator(s, kernel_alpha)
    
    initial_idx = available_indices.pop(0)
    selected_indices.append(initial_idx)
    calculator.add_point(candidate_points[initial_idx])
    
    for _ in tqdm(range(n - 1), desc="Initial Add (Kernel)"):
        best_next_idx = -1
        min_discrepancy = float('inf')
        for idx in available_indices:
            calc_copy = calculator.copy()
            calc_copy.add_point(candidate_points[idx])
            d_sq = calc_copy.get_discrepancy_squared()
            if d_sq < min_discrepancy:
                min_discrepancy = d_sq
                best_next_idx = idx
        
        # 永続的にcalculatorの状態を更新
        calculator.add_point(candidate_points[best_next_idx])
        selected_indices.append(best_next_idx)
        available_indices.remove(best_next_idx)

    # --- 振動ループ ---
    for i in range(1, max_iter + 1):
        power = i
        term = ((-1)**(power + 1)) * (alpha**power)
        target_n = int(round(n * (1 + term)))
        target_n = max(1, min(m, target_n))
        
        current_n = calculator.N # calculatorから現在のNを取得
        
        print(f"\n振動ステップ {i}/{max_iter}: {current_n} -> {target_n} 個へ")

        if target_n > current_n:
            # --- ADDフェーズ ---
            num_to_add = target_n - current_n
            
            # --- 修正点: from_points を呼び出さない ---
            # calculator は既に正しい状態
            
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
                
                # 永続的にcalculatorの状態を更新
                calculator.add_point(candidate_points[best_next_idx])
                selected_indices.append(best_next_idx)
                available_indices.remove(best_next_idx)

        elif target_n < current_n:
            # --- REMOVEフェーズ ---
            num_to_remove = current_n - target_n
            
            # --- 修正点: from_points を呼び出さない ---
            # calculator は既に正しい状態
            
            # calculator.points と selected_indices のローカルインデックスを一致させるため
            # selected_indices をコピーして使用する
            current_selected_indices_list = list(selected_indices)

            for _ in tqdm(range(num_to_remove), desc=f"Remove Phase {i}"):
                best_local_idx_to_remove = -1 # calculator内のローカルインデックス
                min_discrepancy = float('inf')
                
                for j in range(calculator.N): # calculator.N (現在の点の数) でループ
                    calc_copy = calculator.copy()
                    calc_copy.remove_point(j) # ローカルインデックスjを仮削除
                    d_sq = calc_copy.get_discrepancy_squared()
                    if d_sq < min_discrepancy:
                        min_discrepancy = d_sq
                        best_local_idx_to_remove = j
                
                # 永続的にcalculatorの状態を更新
                global_idx_to_remove = current_selected_indices_list.pop(best_local_idx_to_remove)
                calculator.remove_point(best_local_idx_to_remove)
                
                # メインのリストを更新
                selected_indices.remove(global_idx_to_remove)
                available_indices.append(global_idx_to_remove)
    
    # --- 最終調整 ---
    current_n = calculator.N
    print(f"\n最終調整: {current_n} -> {n} 個へ")
    
    if current_n > n:
        # --- 削減型 (Kernel版) ---
        print("  (削減型Greedyで最終調整)")
        current_selected_indices_list = list(selected_indices)
        num_to_remove = current_n - n
        
        for _ in range(num_to_remove):
            best_local_idx_to_remove = -1
            min_discrepancy = float('inf')
            for j in range(calculator.N):
                calc_copy = calculator.copy()
                calc_copy.remove_point(j)
                d_sq = calc_copy.get_discrepancy_squared()
                if d_sq < min_discrepancy:
                    min_discrepancy = d_sq
                    best_local_idx_to_remove = j
            
            global_idx_to_remove = current_selected_indices_list.pop(best_local_idx_to_remove)
            calculator.remove_point(best_local_idx_to_remove)
            selected_indices.remove(global_idx_to_remove)
            
    elif current_n < n:
        # --- 追加型 (Kernel版) ---
        print("  (追加型Greedyで最終調整)")
        num_to_add = n - current_n
        
        for _ in range(num_to_add):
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

    # 最終的な点群は calculator.points に格納されている
    print("--- 振動法が完了 ---")
    return calculator.points