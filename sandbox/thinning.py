import numpy as np
import math
import pandas as pd
from scipy.stats import qmc
from scipy.special import erf
import sys
from scipy.spatial import KDTree
import os
# 自作モジュールパスの追加
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.genz import evaluate_genz_performance
from sequences.generators import generate_random_points, generate_sobol_points
"""
# --- [1] Farthest Point Sampling (FPS) による順序付け ---
def get_fps_order(points):

    n, s = points.shape
    order = []
    min_distances = np.full(n, np.inf)
    
    # 最初の一点は原点から最も遠い点（または固定一点）
    current_idx = 0
    order.append(current_idx)
    
    for _ in range(1, n):
        last_point = points[current_idx]
        dist_to_last = np.linalg.norm(points - last_point, axis=1)
        min_distances = np.minimum(min_distances, dist_to_last)
        min_distances[order] = -1.0 # 選択済みを除外
        current_idx = np.argmax(min_distances)
        order.append(current_idx)
    
    return np.array(order)

# --- [2] メイン：FPS分類タスク ---
def fps_classification_task(m, k, s):
    # 1. ランダム点集合の生成
    points = np.random.rand(m, s)
    
    # 2. FPSの実行
    order = get_fps_order(points)
    
    # 3. k種類に分類 (循環的に割り振る)
    groups = []
    for i in range(k):
        # order[i], order[i+k], order[i+2k]... のインデックスを取得
        group_indices = order[i::k]
        groups.append(points[group_indices])
    
    # 4. 出力形式：タプルでまとめたnparray
    return tuple(groups)
"""



def graph_classification_task(m, k, s, r=20):
    """
    r-近傍グラフを作成し、グラフ彩色（貪欲法）を用いてk種類に分類する。
    """
    # 1. ランダム点集合の生成
    points = np.random.rand(m, s)
    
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

# --- [3] ディスクレパンシ計算 ---
def calc_mean_l2_discrepancy(point_list):
    """
    L2星様ディスクレパンシの平均を計算
    """
    d_vals = [qmc.discrepancy(p, method='L2-star') for p in point_list]
    return np.mean(d_vals)

# --- [GenzIntegrandsクラスなどは提供されたものを使用] ---
# (ここに提示いただいた GenzIntegrands クラスと evaluate_genz_performance を配置します)

# --- 実行セクション ---
n_sub=2**8
k, s = 32, 10
m = n_sub*k
R =80

print(f"--- 実行パラメータ: m={m}, k={k}, dim={s} ---")

# FPS分類の実行
fps_groups = graph_classification_task(m, k, s, r= R)

# ディスクレパンシ比較
fps_l2_avg = calc_mean_l2_discrepancy(fps_groups)

random_sets = [np.random.rand(n_sub, s) for _ in range(k*6)]
random_l2_avg = calc_mean_l2_discrepancy(random_sets)

print(f"\n[L2 Discrepancy (Lower is better)]")
print(f"FPS-subsampled average: {fps_l2_avg**2:.6f}")
print(f"Random set average:     {random_l2_avg**2:.6f}")
print(f"Improvement:            {(1 - fps_l2_avg/random_l2_avg)*100:.2f}%")

# 数値積分ベンチマーク (最初のグループで評価)
print(f"\n[Genz Function Benchmark (Group 0 evaluation)]")
df_res = evaluate_genz_performance(fps_groups[0], s, seed=42)
print(df_res.to_string(index=False))

graph_groups = graph_classification_task(m, k, s, r=7)

print(f"--- グラフ彩色分類結果 () ---")
for i, g in enumerate(graph_groups):
    print(f"Group {i} size: {len(g)}")