from sequences.generators import generate_random_points, generate_sobol_points
from metrics.kernel import KernelDiscrepancyCalculator
from metrics.l2_discrepancy import calculate_l2_discrepancy_squared
from selectors_l2.greedy import select_greedy_add
from selectors_l2.greedy_remove import select_greedy_remove
from selectors_l2.greedy_pipeline import select_greedy_pipeline
from selectors_l2.greedy_oscillating import select_greedy_oscillating
from selectors_l2.simulated_annealing import select_simulated_annealing
from selectors_l2.greedy_kernel import select_greedy_add_kernel
from selectors_l2.greedy_oscillating_kernel import select_greedy_oscillating_kernel
from utils.plotting import plot_point_sets
import numpy as np

def main():
    """
    メインの実行関数。
    """
    # --- 実験のパラメータ設定 ---
    S_DIM = 2           # 次元 (2次元で可視化)
    M_CANDIDATES = 1024   # 候補点の数
    N_SELECT = 128        # 最終的に選択する点の数
    K_OVERSHOOT = 32   # パイプライン法のオーバーシュート数
    SEED = 2025          # 乱数シード
    ALPHA = 2            # カーネル関数のα
    MAX_ITER = 20

    print("="*50)
    print("Greedy Low-Discrepancy Sequence Selection")
    print(f"パラメータ: 次元={S_DIM}, 候補点={M_CANDIDATES}, 選択数={N_SELECT} 乱数シード={SEED}, α={ALPHA}")
    print("="*50)

    # 1. 候補となる点群を生成
    print(f"\nステップ1: {M_CANDIDATES}個の候補点をランダムに生成中...")
    candidate_points = generate_random_points(m=M_CANDIDATES, s=S_DIM, seed=SEED)

    # 2. Greedyアルゴリズムで点を選択
    print(f"\nステップ2: Greedyアルゴリズムで{N_SELECT}個の点を選択中...")
    greedy_selected_points = select_greedy_add_kernel(candidate_points, n=N_SELECT, alpha = ALPHA)

    # 3. 比較対象の点群を準備
    print("\nステップ3: 比較対象の点群を準備中...")

    # 比較対象1: 削減法で選んだもの (Greedy Remove)
    #greedy_removed_points = select_greedy_remove(candidate_points, n=N_SELECT)
    
    # 比較対象2: 候補点から単純にランダムにn個選んだもの
    rng = np.random.default_rng(SEED)
    random_indices = rng.choice(M_CANDIDATES, N_SELECT, replace=False)
    random_selected_points = candidate_points[random_indices]

    # 比較対象3: パイプライン法で選んだもの
    #pipeline_selected_points = select_greedy_pipeline(candidate_points, n=N_SELECT, k=K_OVERSHOOT)
    
    
    # 比較対象3: sobol点列からn個選んだもの
    sobol_points = generate_sobol_points(m=N_SELECT, s=S_DIM)

    oscillating_points = select_greedy_oscillating_kernel(
        candidate_points, n=N_SELECT, alpha=0.5, max_iter=MAX_ITER, kernel_alpha=ALPHA
    )

    #candidate_points_by_sobol = generate_sobol_points(m=M_CANDIDATES, s=S_DIM)

    #oscillating_points_by_sobol = select_greedy_oscillating(candidate_points_by_sobol, n=N_SELECT, alpha=ALPHA, max_iter=MAX_ITER)

    #sa_points = select_simulated_annealing(candidate_points, n=N_SELECT, initial_temperature=10.0, cooling_rate=0.95, iterations_per_temp=50, max_cooling_steps=20)

    """
    # 比較対象4: sobol点列からm個生成し，その中からGreedyに選択したもの
    sobol_candidates = generate_sobol_points(m=M_CANDIDATES, s=S_DIM)
    greedy_sobol_selected_points = select_greedy_add(sobol_candidates, n=N_SELECT)

    # 比較対象5: sobol点列からm個生成し，その中からGreedy(Remove)に削減したもの
    greedy_sobol_removed_points = select_greedy_remove(sobol_candidates, n=N_SELECT)
    """

    
    # 4. 各点群のL2-discrepancyを計算して評価
    print("\nステップ4: 各点群のL2-Discrepancyを計算中...")
    
    discrepancy_greedy = calculate_l2_discrepancy_squared(greedy_selected_points)
    #discrepancy_greedy_removed = calculate_l2_discrepancy_squared(greedy_removed_points)
    discrepancy_random = calculate_l2_discrepancy_squared(random_selected_points)
    #discrepancy_pipeline = calculate_l2_discrepancy_squared(pipeline_selected_points)
    discrepancy_oscillating = calculate_l2_discrepancy_squared(oscillating_points)
    discrepancy_sobol = calculate_l2_discrepancy_squared(sobol_points)
    #discrepancy_oscillating_by_sobol = calculate_l2_discrepancy_squared(oscillating_points_by_sobol)
    #discrepancy_sa = calculate_l2_discrepancy_squared(sa_points)

    """
    
    discrepancy_greedy_sobol = calculate_l2_discrepancy_squared(greedy_sobol_selected_points)
    discrepancy_greedy_sobol_removed = calculate_l2_discrepancy_squared(greedy_sobol_removed_points)
    """

    print("\n--- 結果 ---")
    print(f"Greedy選択(新しいカーネルでの計算)     : L2_d^2 = {discrepancy_greedy:.16f}")
    #print(f"Greedy削減     : L2_d^2 = {discrepancy_greedy_removed:.16f}")
    print(f"ランダム選択   : L2_d^2 = {discrepancy_random:.16f}")
    #print(f"パイプライン法 : L2_d^2 = {discrepancy_pipeline:.16f}")
    print(f"振動法(新しいカーネルでの計算)          : L2_d^2 = {discrepancy_oscillating:.16f}")
    print(f"sobol点列      : L2_d^2 = {discrepancy_sobol:.16f}")
    #print(f"振動法(sobol)  : L2_d^2 = {discrepancy_oscillating_by_sobol:.16f}")
    #print(f"焼きなまし法   : L2_d^2 = {discrepancy_sa:.16f}")

    """
    
    print(f"Greedy(sobol)選択 : L2_d^2 = {discrepancy_greedy_sobol:.8f}")
    print(f"Greedy(sobol)削減 : L2_d^2 = {discrepancy_greedy_sobol_removed:.8f}")
    """


    # 5. 結果を可視化
    print("\nステップ5: 結果をプロット中...")
    if S_DIM == 2:
        plot_point_sets(
            point_sets=[random_selected_points, greedy_selected_points, oscillating_points ,sobol_points],
            titles=[
                f'Random random\n$L_2^2$={discrepancy_random:.8f}',
                f'Greedy Selection \n with kernel={discrepancy_greedy:.8f}',
                #f'Greedy (Remove) Selection\n$L_2^2$={discrepancy_greedy_removed:.8f}',
                #f'Greedy (Pipeline) Selection\n$L_2^2$={discrepancy_pipeline:.8f}',
                f'Greedy (Oscillating) Selection \n with kernel={discrepancy_oscillating:.8f}',
                f'Sobol Points\n$L_2^2$={discrepancy_sobol:.8f}'
                #f'Greedy (Oscillating by Sobol) Selection\n$L_2^2$={discrepancy_oscillating_by_sobol:.8f}'
                #f'Simulated Annealing\n$L_2^2$={discrepancy_sa:.8f}'
            ],
            suptitle=f'Point Set Selection (m={M_CANDIDATES}, n={N_SELECT})'
        )
    else:
        print(f"\n可視化は2次元の場合のみサポートされています (現在の次元: {S_DIM})。")

if __name__ == '__main__':
    main()