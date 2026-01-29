import numpy as np
import pandas as pd
from scipy.stats import qmc
from scipy.spatial import KDTree
import matplotlib.pyplot as plt

def graph_classification_task(points, k, r):
    """
    与えられた点集合 points に対して r-NN グラフ彩色を行い k 分割する
    (点生成を外に出すことで、同じ点集合に対して異なる r の影響を純粋に比較可能にする)
    """
    m, s = points.shape
    tree = KDTree(points)
    _, neighbors = tree.query(points, k=r+1)
    adj = [neighbors[i][1:] for i in range(m)]
    
    labels = np.full(m, -1, dtype=int)
    group_counts = np.zeros(k, dtype=int)
    
    for i in range(m):
        neighbor_colors = {labels[n] for n in adj[i] if labels[n] != -1}
        candidate_colors = [c for c in range(k) if c not in neighbor_colors]
        
        if candidate_colors:
            best_color = candidate_colors[np.argmin(group_counts[candidate_colors])]
        else:
            color_clash_counts = np.array([np.sum(labels[adj[i]] == c) for c in range(k)])
            min_clash = np.min(color_clash_counts)
            possible_colors = np.where(color_clash_counts == min_clash)[0]
            best_color = possible_colors[np.argmin(group_counts[possible_colors])]
            
        labels[i] = best_color
        group_counts[best_color] += 1

    groups = [points[labels == c] for c in range(k)]
    return groups

def find_best_r():
    K = 8
    dims = [3, 10]
    exponents = [5, 6, 7, 8, 9]  # x = 5...9
    # 探索する r のリスト (K=8 に対して 0.5倍〜5倍程度をカバー)
    r_candidates = [12, 16, 20, 24, 28, 32, 40, 44, 48, 52]
    num_trials = 20
    
    results = []

    for s in dims:
        for x in exponents:
            m = K * (2**x)
            print(f"\nSearching for Dim={s}, m={m} (2^{x} per group)...")
            
            # 各 r についての平均ディスクレパンシを格納
            r_scores = {r: [] for r in r_candidates}
            
            
            for r in r_candidates:
                # 同一試行内では同じベース点集合を使用
                
                
                for trial in range(num_trials):
                    base_points = np.random.rand(m, s)
                    groups = graph_classification_task(base_points, K, r)
                    
                    # 各グループの L2-star discrepancy を計算し平均を取る
                    # (Star Discrepancy Dn* の代用として L2-star を使用)
                    d_vals = [qmc.discrepancy(g, method='MD') for g in groups if len(g) > 0]
                r_scores[r].append(np.mean(d_vals))
            
            # 平均値が最小の r を特定
            mean_scores = {r: np.mean(scores) for r, scores in r_scores.items()}
            best_r = min(mean_scores, key=mean_scores.get)
            
            results.append({
                "dim": s,
                "x": x,
                "m": m,
                "best_r": best_r,
                "min_l2_star": mean_scores[best_r]
            })
            print(f"  Best r: {best_r}, Min L2-star: {mean_scores[best_r]:.6f}")

    return pd.DataFrame(results)

if __name__ == "__main__":
    best_r_df = find_best_r()
    print("\n--- Final Results ---")
    print(best_r_df)