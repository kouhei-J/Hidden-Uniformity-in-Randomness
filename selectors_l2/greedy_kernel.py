import numpy as np
import sys
import os
from tqdm import tqdm

# プロジェクトのルートディレクトリをPythonのパスに追加
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from metrics.kernel import KernelDiscrepancyCalculator
from sequences.generators import generate_random_points

def select_greedy_add_kernel(candidate_points: np.ndarray, n: int, initial_point_index: int = 0, alpha: int = 1) -> np.ndarray:
    """
    候補点の中から、kernel-discrepancyを最小化するようにn個の点をGreedyに追加選択します。

    Args:
        candidate_points (np.ndarray): 候補となる点群 (m, s)。
        n (int): 選択する点の数。
        initial_point_index (int): 最初に選択する点のインデックス。
        alpha (int): カーネル関数のパラメータ

    Returns:
        np.ndarray: 選択されたn個の点群 (n, s)。
    """
    m, s = candidate_points.shape
    if n > m:
        raise ValueError("選択数 n は候補点の数 m 以下でなければなりません。")

    # 候補点のインデックスを管理するリスト
    remaining_indices = list(range(m))
    selected_indices = []
    
    # 計算機を初期化
    calculator = KernelDiscrepancyCalculator(s, alpha)
    
    # 1. 最初の点を追加
    first_point_idx = remaining_indices.pop(initial_point_index)
    selected_indices.append(first_point_idx)
    calculator.add_point(candidate_points[first_point_idx])
    
    print(f"Greedy選択を開始 (n={n})...")
    # tqdmを使って進捗バーを表示
    for _ in tqdm(range(n - 1), desc="Greedy Add"):
        best_next_idx = -1
        min_discrepancy = float('inf')

        # 2. 残りの各候補点を「もし追加したら」のdiscrepancyを計算
        for idx in remaining_indices:
            # 現在の計算機の状態をコピーして試す
            temp_calculator = calculator.copy()
            temp_calculator.add_point(candidate_points[idx])
            
            discrepancy_sq = temp_calculator.get_discrepancy_squared()
            
            if discrepancy_sq < min_discrepancy:
                min_discrepancy = discrepancy_sq
                best_next_idx = idx

        # 3. 最もdiscrepancyが小さくなった点を正式に採用
        calculator.add_point(candidate_points[best_next_idx])
        selected_indices.append(best_next_idx)
        remaining_indices.remove(best_next_idx)
        
    return candidate_points[selected_indices]


if __name__ == '__main__':
    # --- このファイルが直接実行された場合のテストコード ---
    m_candidates = 100
    s_dim = 2
    n_select = 10
    
    print(f"{m_candidates}点の候補から{n_select}点をGreedyに選択 (次元={s_dim})")
    
    # 候補点を生成
    candidates = generate_random_points(m=m_candidates, s=s_dim, seed=2023)
    
    # Greedy選択を実行
    selected_points = select_greedy_add_kernel(candidates, n=n_select)
    
    print("\n選択が完了しました。")
    print("選択された点の形状:", selected_points)
    
    assert selected_points.shape == (n_select, s_dim)