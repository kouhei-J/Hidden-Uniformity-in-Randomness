import numpy as np
import sys
import os
from tqdm import tqdm

# プロジェクトのルートディレクトリをPythonのパスに追加
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from metrics.kernel import KernelDiscrepancyCalculator
from sequences.generators import generate_random_points

def select_greedy_remove_kernel(candidate_points: np.ndarray, n: int, alpha: int = 1) -> np.ndarray:
    """
    候補点から、L2-discrepancyを最小化するように点を1つずつGreedyに削減し、
    最終的にn個の点を選択します。

    Args:
        candidate_points (np.ndarray): 候補となる点群 (m, s)。
        n (int): 最終的に残す点の数。

    Returns:
        np.ndarray: 選択されたn個の点群 (n, s)。
    """
    m, s = candidate_points.shape
    if n > m:
        raise ValueError("残す点の数 n は候補点の数 m 以下でなければなりません。")
    if n <= 0:
        raise ValueError("残す点の数 n は正の整数でなければなりません。")

    # 1. 全ての候補点から計算機を初期化
    calculator = KernelDiscrepancyCalculator.from_points(candidate_points, alpha)
    
    num_to_remove = m - n
    print(f"Greedy削減を開始 (m={m} -> n={n}, {num_to_remove}個削減)...")
    
    # tqdmを使って進捗バーを表示
    for _ in tqdm(range(num_to_remove), desc="Greedy Remove"):
        best_idx_to_remove = -1
        min_discrepancy = float('inf')

        # 2. 現在残っている各点を「もし削除したら」のdiscrepancyを計算
        num_current_points = calculator.N
        for i in range(num_current_points):
            # 現在の計算機の状態をコピーして試す
            temp_calculator = calculator.copy()
            temp_calculator.remove_point(i)
            
            discrepancy_sq = temp_calculator.get_discrepancy_squared()

            if discrepancy_sq < min_discrepancy:
                min_discrepancy = discrepancy_sq
                best_idx_to_remove = i
        
        # 3. 最もdiscrepancyが小さくなった点を正式に削除
        calculator.remove_point(best_idx_to_remove)
        
    return calculator.points


if __name__ == '__main__':
    # --- このファイルが直接実行された場合のテストコード ---
    m_candidates = 50
    s_dim = 2
    n_select = 10
    
    print(f"{m_candidates}点の候補から{n_select}点になるまでGreedyに削減 (次元={s_dim})")
    
    # 候補点を生成
    candidates = generate_random_points(m=m_candidates, s=s_dim, seed=2024)
    
    # Greedy削減を実行
    selected_points = select_greedy_remove_kernel(candidates, n=n_select)
    
    print("\n削減が完了しました。")
    print("選択された点の形状:", selected_points.shape)
    
    assert selected_points.shape == (n_select, s_dim)