import numpy as np
import math
import pandas as pd
from scipy.stats import qmc
from scipy.special import erf
import sys
from scipy.spatial import KDTree
import os
from pathlib import Path
# 自作モジュールパスの追加
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#from utils.genz import evaluate_genz_performance
from sequences.generators import generate_random_points, generate_sobol_points


def graph_classification_task(m, k, s, r=14, seed=None):
    """
    r-近傍グラフを作成し、グラフ彩色（貪欲法）を用いてk種類に分類する。
    """
    # 1. ランダム点集合の生成
    points = generate_random_points(m=m, s=s, seed=seed)
    
    # 2. k-d tree を用いて各点の r-近傍（自分自身を除く）を探索
    # k+1 としているのは、自分自身が距離0で含まれるため
    tree = KDTree(points)
    _, neighbors = tree.query(points, k=r+1)
    
    # 隣接リストの作成（自分自身のインデックスを除外）
    adj = [neighbors[i][1:] for i in range(m)]
    
    # 3. 貪欲彩色アルゴリズム (均衡を考慮)
    labels = np.full(m, -1, dtype=int)
    
    # 各グループ（色）が現在保持している点数
    group_counts = np.zeros(k, dtype=int)
    
    for i in range(m):
        # 隣接ノードが既に使用している色を取得
        neighbor_colors = {labels[n] for n in adj[i] if labels[n] != -1}
        
        # 候補となる色（ neighbor_colors に含まれない色 ）
        candidate_colors = [c for c in range(k) if c not in neighbor_colors]
        
        if candidate_colors:
            # 候補がある場合、その中で最も「現在割り当て数が少ない色」を選択してサイズを均衡させる
            best_color = candidate_colors[np.argmin(group_counts[candidate_colors])]
        else:
            # 候補がない（隣接ノードで全色が埋まっている）場合、
            # 仕方ないので「隣接ノードとの重複が最も少なく、かつサイズが小さい色」を選択
            color_clash_counts = np.array([np.sum(labels[adj[i]] == c) for c in range(k)])
            # 重複が最小のものの中から、さらにサイズが最小のものを選択
            min_clash = np.min(color_clash_counts)
            possible_colors = np.where(color_clash_counts == min_clash)[0]
            best_color = possible_colors[np.argmin(group_counts[possible_colors])]
            
        labels[i] = best_color
        group_counts[best_color] += 1

    # 4. 出力形式：グループごとにタプルでまとめた nparray
    groups = tuple(points[labels == c] for c in range(k))
    
    return groups




def main():
    s = [3, 10]
    
    sizes = [2**i for i in range(5, 10)]
    

    K = 32
    num_trials = 30
    output_base_dir = Path("./point_generation/generated_data")

    for dim in s:
        for size in sizes:
            save_dir = output_base_dir / "thinning_32" / f"dim_{dim}"
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / f"n_{size}.csv"

            #num_edge = math.ceil(dim * math.log2(size) / 90 * 15) + 10
            num_edge = 40*2 if dim == 3 else 80*2

            for trial in range(num_trials):
                groups = graph_classification_task(size*K, K, dim, r=num_edge, seed=trial)
                selected_points = groups[trial % K][:size]

                # 結果の整形
                df_trial = pd.DataFrame(selected_points, columns=[f"coord_{j+1}" for j in range(dim)])
                df_trial.insert(0, "point_id", range(len(selected_points)))
                df_trial.insert(0, "trial_id", trial)

                # CSVに追記保存
                if trial == 0:
                    df_trial.to_csv(save_path, index=False, mode='w')
                else:
                    df_trial.to_csv(save_path, index=False, mode='a', header=False)

if __name__ == "__main__":
    # Windows/Macでのマルチプロセス動作に必須
    main()