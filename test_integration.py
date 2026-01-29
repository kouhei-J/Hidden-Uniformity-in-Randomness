import numpy as np
import matplotlib.pyplot as plt
import sys
from tqdm import tqdm

from sequences.generators import generate_random_points, generate_sobol_points
from metrics.kernel import KernelDiscrepancyCalculator
from metrics.l2_discrepancy import calculate_l2_discrepancy_squared
from selectors_l2.greedy_kernel import select_greedy_add_kernel
from selectors_l2.greedy_oscillating import select_greedy_oscillating
from utils.plotting import plot_point_sets
from selectors_l2.greedy_oscillating_kernel import select_greedy_oscillating_kernel

# --- 1. テスト関数の定義 ---

def test_function_additive(points: np.ndarray) -> np.ndarray:
    """
    テスト関数: f(x) = Σ[i=1 to s] 4 * (x_i - 0.5)^2
    これは滑らかで加法的な関数（低次元構造）です。
    各次元 x_i の積分は ∫[0,1] 4(x-0.5)^2 dx = 1/3 です。
    """
    # (points - 0.5)^2 は (N, s) の配列
    # np.sum(..., axis=1) で各点(行)ごとに次元方向の和を取り (N,) の配列にする
    return np.sum((points - 0.5)**2, axis=1)

def get_true_integral(s: int) -> float:
    """
    上記テスト関数の [0,1]^s における真の積分値。
    ∫ f(x) dx = ∫ Σ 4(x_i-0.5)^2 dx = Σ ∫ 4(x_i-0.5)^2 dx_i = Σ (1/3) = s / 3
    """
    return s / 12

# --- 3. メインのテスト実行 ---

def main_test():
    # --- パラメータ設定 ---
    S_DIM = 200          # 次元 (あえて高めの5次元で)
    M_CANDIDATES = 128  # 候補点の数
    N_SELECT = 64     # 最終的に選択する点の数
    ALPHA = 1          # カーネルのパラメータα 
    SEED = 2025

    print("="*60)
    print("カーネル最適化点群 vs ランダム点群 積分誤差テスト")
    print(f"パラメータ: dim={S_DIM}, m={M_CANDIDATES}, n={N_SELECT}, alpha={ALPHA}")
    print(f"テスト関数: f(x) = Σ 4(x_i - 0.5)^2")
    print(f"真の積分値: {get_true_integral(S_DIM):.4f}")
    print("="*60)

    # 1. 候補点を生成
    print(f"\nステップ1: {M_CANDIDATES}個の候補点を生成中...")
    candidate_points = generate_random_points(m=M_CANDIDATES, s=S_DIM, seed=SEED)

    # 2. 方法A: 新カーネルで振動法選択
    print(f"\nステップ2: 方法A (カーネルGreedy) で {N_SELECT} 点を選択中...")
    kernel_greedy_points = select_greedy_oscillating_kernel(
        candidate_points, n=N_SELECT, alpha=0.3, max_iter=10, kernel_alpha=ALPHA
    )

    # 3. 方法B: ランダム選択
    print(f"\nステップ3: 方法B (ランダム) で {N_SELECT} 点を選択中...")
    rng = np.random.default_rng(SEED)
    random_indices = rng.choice(M_CANDIDATES, N_SELECT, replace=False)
    random_selected_points = candidate_points[random_indices]

    # 4.  方法C: sobol法で選択
    print(f"\nステップ4: 方法C (sobol) で {N_SELECT} 点を選択中...")

    sobol_points = generate_sobol_points(m=M_CANDIDATES, s=S_DIM)
    

    # 4. 積分誤差の計算
    print(f"\nステップ4: 積分誤差を計算中...")
    true_integral = get_true_integral(S_DIM)

    # 方法Aの積分近似値と誤差
    integral_A = np.mean(test_function_additive(kernel_greedy_points))
    error_A = abs(integral_A - true_integral)
    
    # 方法Bの積分近似値と誤差
    integral_B = np.mean(test_function_additive(random_selected_points))
    error_B = abs(integral_B - true_integral)

    # 方法Cの積分近似値と誤差
    integral_C = np.mean(test_function_additive(sobol_points))
    error_C = abs(integral_C - true_integral)

    # 5. 結果の表示
    print("\n--- 積分誤差の比較結果 ---")
    print(f"方法A (カーネルGreedy): 近似値={integral_A:.6f}, 誤差={error_A:.16f}")
    print(f"方法B (ランダム選択)  : 近似値={integral_B:.6f}, 誤差={error_B:.16f}")
    print(f"方法C (sobol法)       : 近似値={integral_C:.6f}, 誤差={error_C:.16f}")
    print("---------------------------------")
    
    if error_A < error_B:
        print(f"✅ 成功: カーネルGreedyの誤差はランダムの {error_A / error_B:.2f} 倍に抑えられました。")
    else:
        print(f"⚠️ 失敗: カーネルGreedyの誤差がランダム選択を上回りました。")
        
    # 参考: 各点群のDiscrepancyも計算

    l2_disc_A = calculate_l2_discrepancy_squared(kernel_greedy_points)
    l2_disc_B = calculate_l2_discrepancy_squared(random_selected_points)
    l2_disc_C = calculate_l2_discrepancy_squared(sobol_points)
    print(f"\n  L2-Discrepancy (L_2^2):")
    print(f"    方法A (カーネルGreedy): {l2_disc_A:.8f}")
    print(f"    方法B (ランダム選択)  : {l2_disc_B:.8f} (←視覚的な均一性はこちらが低いかも)")
    print(f"    方法C (sobol法): {l2_disc_C:.8f} (←視覚的な均一性はこちらが低いかも)")

"""
    # 6. 可視化 (2次元の場合のみ)
    if S_DIM == 2:
        print("\nステップ5: 2次元プロットを生成中...")
        plot_point_sets(
            [kernel_greedy_points, random_selected_points, l2_selected_points],
            [
                f'Kernel Greedy (n={N_SELECT})\nIntegration Error = {error_A:.6f}',
                f'Random Selection (n={N_SELECT})\nIntegration Error = {error_B:.6f}'
                f'l2最適化 (n={N_SELECT})\nIntegration Error = {error_C:.6f}'
            ],
            suptitle=f'Integration Test (s={S_DIM}, alpha={ALPHA})'
        )
    else:
        print(f"\n(次元 {S_DIM} のため、プロットはスキップします)")
"""

if __name__ == '__main__':
    main_test()