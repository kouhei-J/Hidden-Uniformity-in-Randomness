import numpy as np
import sys
import os
import random
from tqdm import tqdm
import math

# プロジェクトのルートディレクトリをPythonのパスに追加
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from metrics.l2_discrepancy import L2DiscrepancyCalculator
from sequences.generators import generate_random_points

def select_simulated_annealing(
    candidate_points: np.ndarray,
    n: int,
    initial_temperature: float,
    cooling_rate: float,
    iterations_per_temp: int,
    max_cooling_steps: int,
    seed: int | None = None
) -> np.ndarray:
    """
    焼きなまし法（Simulated Annealing）を用いてn個の点を選択します。

    Args:
        candidate_points (np.ndarray): 候補となる点群 (m, s)。
        n (int): 最終的に選択する点の数。
        initial_temperature (float): 初期温度。
        cooling_rate (float): 冷却率 (0 < cooling_rate < 1)。
        iterations_per_temp (int): 各温度での繰り返し回数。
        max_cooling_steps (int): 温度を下げる最大ステップ数。
        seed (int | None, optional): 乱数シード。

    Returns:
        np.ndarray: 選択されたn個の点群 (n, s)。
    """
    m, s = candidate_points.shape
    if n >= m:
        raise ValueError("選択数 n は候補点の数 m より小さくなければなりません。")
    if not (0 < cooling_rate < 1):
        raise ValueError("cooling_rateは 0 と 1 の間の値でなければなりません。")

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    print("\n--- 焼きなまし法を開始 ---")
    print(f"パラメータ: n={n}, Temp={initial_temperature}, Cooling={cooling_rate}, Iter/Temp={iterations_per_temp}, MaxSteps={max_cooling_steps}")

    # --- ステップ1: 初期解の生成 ---
    # まずランダムにn個の点を選んで初期解とする
    print("ステップ1: 初期解をランダムに生成中...")
    current_selected_indices = np_rng.choice(m, n, replace=False).tolist()
    
    # 選択されていない点のインデックス
    current_available_indices = [idx for idx in range(m) if idx not in current_selected_indices]

    current_calculator = L2DiscrepancyCalculator.from_points(
        candidate_points[current_selected_indices]
    )
    current_discrepancy_sq = current_calculator.get_discrepancy_squared()

    best_selected_indices = list(current_selected_indices)
    best_discrepancy_sq = current_discrepancy_sq

    print(f"初期解 L2_d^2: {current_discrepancy_sq:.8f}")

    # --- ステップ2: 焼きなましループ ---
    current_temperature = initial_temperature
    
    for cooling_step in tqdm(range(max_cooling_steps), desc="Cooling Down"):
        for _ in range(iterations_per_temp):
            # --- 近傍解の生成 (1点交換) ---
            # 現在の点集合からランダムに1点削除
            idx_to_remove_from_selected = rng.randrange(n) # selected_indices内のインデックス
            point_idx_to_remove = current_selected_indices[idx_to_remove_from_selected]

            # 選択されていない点からランダムに1点追加
            point_idx_to_add = rng.choice(current_available_indices)
            
            # --- 新しい解候補の構築 ---
            # 状態をコピーして変更を試みる
            next_calculator = current_calculator.copy()
            next_calculator.remove_point(idx_to_remove_from_selected) # Calculatorは内部インデックスで削除
            next_calculator.add_point(candidate_points[point_idx_to_add])

            next_discrepancy_sq = next_calculator.get_discrepancy_squared()

            # --- 遷移の評価 ---
            delta_E = next_discrepancy_sq - current_discrepancy_sq

            if delta_E < 0: # より良い解 (discrepancyが小さい)
                accept_move = True
            else: # 悪い解
                acceptance_probability = math.exp(-delta_E / current_temperature)
                if rng.random() < acceptance_probability:
                    accept_move = True
                else:
                    accept_move = False

            # --- 解の更新 ---
            if accept_move:
                current_discrepancy_sq = next_discrepancy_sq
                current_calculator = next_calculator # オブジェクトを置き換え

                # current_selected_indicesとcurrent_available_indicesも更新
                current_selected_indices[idx_to_remove_from_selected] = point_idx_to_add
                current_available_indices.remove(point_idx_to_add)
                current_available_indices.append(point_idx_to_remove)
                
                # 最良解の更新
                if current_discrepancy_sq < best_discrepancy_sq:
                    best_discrepancy_sq = current_discrepancy_sq
                    best_selected_indices = list(current_selected_indices)
        
        # --- 温度の冷却 ---
        current_temperature *= cooling_rate
        
        # ログ出力 (オプション)
        # if (cooling_step + 1) % (max_cooling_steps // 10) == 0:
        #     print(f"  Temp: {current_temperature:.4f}, Current L2_d^2: {current_discrepancy_sq:.8f}, Best L2_d^2: {best_discrepancy_sq:.8f}")

    print("--- 焼きなまし法が完了 ---")
    print(f"最終 L2_d^2: {best_discrepancy_sq:.8f}")
    
    return candidate_points[best_selected_indices]

if __name__ == '__main__':
    # --- このファイルが直接実行された場合のテストコード ---
    m_candidates = 100
    s_dim = 2
    n_select = 15
    
    # 焼きなまし法のパラメータ
    initial_temp = 10.0
    cooling_rate = 0.95
    iter_per_temp = 50
    max_cooling_steps = 20
    
    print(f"{m_candidates}点の候補から{n_select}点を焼きなまし法で選択")
    
    candidates = generate_random_points(m=m_candidates, s=s_dim, seed=2026)
    
    selected_points = select_simulated_annealing(
        candidates, n=n_select, 
        initial_temperature=initial_temp,
        cooling_rate=cooling_rate,
        iterations_per_temp=iter_per_temp,
        max_cooling_steps=max_cooling_steps,
        seed=2026
    )
    
    print("\n選択が完了しました。")
    print("選択された点の形状:", selected_points.shape)
    
    assert selected_points.shape == (n_select, s_dim)