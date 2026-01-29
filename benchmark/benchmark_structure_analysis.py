import matplotlib.pyplot as plt

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sequences.generators import generate_random_points, generate_sobol_points
from selectors_l2.greedy_oscillating import select_greedy_oscillating
from selectors_l2.greedy import select_greedy_add
from selectors_l2.greedy_remove import select_greedy_remove
from selectors_l2.greedy_oscillating_kernel import select_greedy_oscillating_kernel
from selectors_l2.greedy_kernel import select_greedy_add_kernel
from selectors_l2.greedy_remove_kernel import select_greedy_remove_kernel
from utils.plotting import plot_point_sets

import numpy as np
import matplotlib.pyplot as plt
import os

def plot_point_sets_5(point_sets: list[np.ndarray], 
                       titles: list[str], 
                       suptitle: str,
                       output_folder: str = 'results'):
    
    num_plots = len(point_sets)
    if num_plots != 5:
        print("この関数は5枚専用です。汎用版は前述のコードを修正してncolsを指定してください。")
        # 5枚以外でも動くようにする場合は、ここで別のロジックに飛ばす
    
    # 全体のサイズ設定 (横に3つ分、縦に2つ分のスペースを確保)
    fig = plt.figure(figsize=(15, 10), dpi=120)
    
    # GridSpecで6列のグリッドを作る（2と3の最小公倍数に近い形）
    # 1段目：3列ずつ使って2枚配置 (0:3, 3:6)
    # 2段目：2列ずつ使って3枚配置 (0:2, 2:4, 4:6)
    gs = fig.add_gridspec(2, 6)
    
    axes = []
    # 1段目の2枚
    axes.append(fig.add_subplot(gs[0, 1:3])) # 1行目の中央寄り
    axes.append(fig.add_subplot(gs[0, 3:5]))
    
    # 2段目の3枚
    axes.append(fig.add_subplot(gs[1, 0:2]))
    axes.append(fig.add_subplot(gs[1, 2:4]))
    axes.append(fig.add_subplot(gs[1, 4:6]))

    for i, ax in enumerate(axes):
        if i < len(point_sets):
            points = point_sets[i]
            
            # 散布図のプロット
            ax.scatter(points[:, 0], points[:, 1], s=15, alpha=0.7, edgecolors='none')
            
            ax.set_title(titles[i], fontsize=13, fontweight='bold')
            ax.set_aspect('equal', adjustable='box')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.set_xlabel("x")
            ax.set_ylabel("y")

    fig.suptitle(suptitle, fontsize=18, y=0.98)
    
    # レイアウト調整（suptitleとの重なり防止）
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # 保存処理
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    safe_suptitle = suptitle.replace(' ', '_').replace('=', '').replace(',', '')
    output_path = os.path.join(output_folder, f'{safe_suptitle}.pdf')
    
    # 論文品質のためのフォント設定
    plt.rcParams['pdf.fonttype'] = 42
    
    plt.savefig(output_path, bbox_inches='tight')
    print(f"PDFを保存しました: {output_path}")
    plt.show()

# --- テストデータでの実行例 ---
# data = [np.random.rand(100, 2) for _ in range(5)]
# labels = ["Sobol", "Halton", "LHS", "Random", "Faure"]
# plot_point_sets_5(data, labels, "Comparison of Point Sets")

def run_structure_benchmark():
    d = 2
    n, m = 32, 32*4
    kernel_alpha = int(10)

    random_point_set = generate_random_points(m=n, s=d)
    candidates = generate_random_points(m=m, s=d)
    selected_greedy_add = select_greedy_add_kernel(candidates, n=n, alpha=kernel_alpha)
    selected_greedy_remove = select_greedy_remove_kernel(candidates, n=n, alpha=kernel_alpha)
    selected_greedy_oscillating = select_greedy_oscillating_kernel(candidates, n=n, alpha=0.5, max_iter=1000, kernel_alpha=kernel_alpha)

    sobol_point_set = generate_sobol_points(m=n, s=d)

    plot_point_sets_5((random_point_set, sobol_point_set, selected_greedy_add, selected_greedy_remove, selected_greedy_oscillating),
                    titles=("Random", "Sobol", "Greedy Add", "Greedy Remove", "Greedy Oscillating"),
                    suptitle=f"Structure Analysis based on another kernel (N={n}, d={d}) alpha={kernel_alpha}")

if __name__ == "__main__":
    run_structure_benchmark()