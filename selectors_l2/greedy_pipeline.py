import numpy as np
import sys
import os

# プロジェクトのルートディレクトリをPythonのパスに追加
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sequences.generators import generate_random_points
from selectors_l2.greedy import select_greedy_add
from selectors_l2.greedy_remove import select_greedy_remove

def select_greedy_pipeline(candidate_points: np.ndarray, n: int, k: int) -> np.ndarray:
    """
    パイプライン法（追加→削減）を用いてn個の点を選択します。

    1. まず n+k 個の点を「追加型」Greedyアルゴリズムで大まかに選択 (Overshooting)。
    2. 次に n+k 個の点群から k 個の点を「削減型」Greedyアルゴリズムで削り落とす (Refining)。

    Args:
        candidate_points (np.ndarray): 候補となる点群 (m, s)。
        n (int): 最終的に選択する点の数。
        k (int): 追加で選択/削減する点の数 (オーバーシュート数)。

    Returns:
        np.ndarray: 選択されたn個の点群 (n, s)。
    """
    m, s = candidate_points.shape
    n_intermediate = n + k

    if n_intermediate > m:
        raise ValueError(f"中間選択数 n+k ({n_intermediate}) が候補点の数 m ({m}) を超えています。")
    if k <= 0:
        raise ValueError("オーバーシュート数 k は正の整数でなければなりません。")

    print("\n--- パイプライン法を開始 ---")
    
    # ステップ1: n+k 個まで「追加型」で選択
    print(f"ステップ1: {n_intermediate}個の点をGreedyに追加選択 (Overshooting)...")
    intermediate_points = select_greedy_add(candidate_points, n=n_intermediate)
    
    # ステップ2: n個になるまで「削減型」で選択
    print(f"\nステップ2: {n_intermediate}個から{n}個へGreedyに削減 (Refining)...")
    final_points = select_greedy_remove(intermediate_points, n=n)
    
    print("--- パイプライン法が完了 ---")
    return final_points


if __name__ == '__main__':
    # --- このファイルが直接実行された場合のテストコード ---
    m_candidates = 100
    s_dim = 2
    n_select = 15
    k_overshoot = 5  # 20個選んでから15個に削る
    
    print(f"{m_candidates}点の候補から{n_select}点をパイプライン法で選択 (k={k_overshoot})")
    
    candidates = generate_random_points(m=m_candidates, s=s_dim, seed=2025)
    
    selected_points = select_greedy_pipeline(candidates, n=n_select, k=k_overshoot)
    
    print("\n選択が完了しました。")
    print("選択された点の形状:", selected_points.shape)
    
    assert selected_points.shape == (n_select, s_dim)