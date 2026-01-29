import numpy as np
from abc import ABC, abstractmethod
from typing import Callable
from functools import partial

# --- STEP 1: 評価基準の「設計図」(Abstract Base Class) を定義 ---

class IncrementalMetric(ABC):
    """
    点の追加に対して「増分(Incremental)」で評価値を計算できる
    すべての評価基準（Metric）の設計図となる抽象クラス。
    """
    def __init__(self, d: int):
        """
        Args:
            d (int): 点の次元数
        """
        self.d = d
        self.points = np.empty((0, d))
        self.n = 0

    @abstractmethod
    def evaluate_add_point(self, p: np.ndarray) -> float:
        """
        現在の点の集合 (self.points) に、新しい点 `p` を
        「仮に」追加した場合の評価値を計算して返す。
        
        ※このメソッドは内部状態 (self.points) を変更してはいけない。
        """
        pass

    @abstractmethod
    def add_point(self, p: np.ndarray):
        """
        新しい点 `p` を正式に点の集合に追加し、
        内部状態（合計値など）を効率的に更新する。
        """
        pass
        
    @property
    def current_points(self) -> np.ndarray:
        return self.points


# --- STEP 2: 汎用的な「貪欲法セレクタ」を定義 ---

class GreedySelector:
    """
    任意の「IncrementalMetric」に基づいて、
    貪欲法で点を逐次選択するクラス。
    """
    def __init__(self, candidate_points: np.ndarray, metric: IncrementalMetric):
        """
        Args:
            candidate_points (np.ndarray): 候補点の集合 (M x d)
            metric (IncrementalMetric): 採用する評価基準のインスタンス
        """
        self.candidates = candidate_points
        self.metric = metric
        # まだ選択されていない候補点のインデックス
        self.remaining_indices = list(range(candidate_points.shape[0]))

    def select(self, num_to_select: int) -> np.ndarray:
        """
        指定された数の点を貪欲に選択する。

        Args:
            num_to_select (int): 選択する点の数 (N)

        Returns:
            np.ndarray: 選択された点の集合 (N x d)
        """
        for i in range(num_to_select):
            if not self.remaining_indices:
                print("Warning: 候補点がなくなりました。")
                break
            
            print(f"\n--- Selecting point {self.n + 1}/{num_to_select} ---")
            
            best_p_idx = -1
            min_metric_value = np.inf
            
            # すべての「残っている」候補点を試す
            for cand_idx in self.remaining_indices:
                candidate_point = self.candidates[cand_idx]
                
                # 「もしこの点を追加したら、評価値はいくらになるか？」
                # metricがL2Dかカーネルか、Selectorは気にする必要がない。
                metric_value = self.metric.evaluate_add_point(candidate_point)
                
                if metric_value < min_metric_value:
                    min_metric_value = metric_value
                    best_p_idx = cand_idx
            
            # 最も評価値が良かった点を選択
            best_point = self.candidates[best_p_idx]
            
            # metricの状態を更新 (「正式に」点を追加)
            self.metric.add_point(best_point)
            
            # 選択された点は候補から除外
            self.remaining_indices.remove(best_p_idx)
            
            print(f"Selected point (index {best_p_idx}). New metric value: {min_metric_value:.6f}")
        
        return self.metric.current_points
    
    @property
    def n(self) -> int:
        return self.metric.n


# --- STEP 3: 具体的な「評価基準」クラスを実装 ---

class L2DiscrepancyMetric(IncrementalMetric):
    """
    【スケルトン】L2 Discrepancy を計算するクラス。
    """
    def __init__(self, d: int):
        super().__init__(d)
        # TODO: L2Dの増分計算に必要な内部状態を初期化する
        # 例: self.sum_term1 = ...
        # 例: self.cross_term_sum = ... (点同士のペアワイズ項の合計)
        print("L2DiscrepancyMetric initialized.")

    def evaluate_add_point(self, p: np.ndarray) -> float:
        """ L2D の増分計算（仮追加） """
        n = self.n
        new_n = n + 1
        
        # --- ここに実装 ---
        # 以前のプロジェクトで実装したL2Dの計算ロジックを、
        # (self.points, self.n) の状態から p (n+1番目の点) を
        # 追加した場合の評価値 (L2D(P_n+1)) を計算するように組み込む。
        
        # O(N^2)の再計算を避けるため、既存の合計値(self.cross_term_sumなど)を使い、
        # O(N) で計算できるのが理想。
        
        # (例: L2D^2(P_N+1) の計算)
        # new_cross_term = self.cross_term_sum + 2 * sum(f(xi, p) for xi in self.points) + f(p,p)
        # new_linear_term = self.linear_term_sum + g(p)
        # result = (1/new_n^2) * new_cross_term - (2/new_n) * new_linear_term + C
        # return result
        
        # --- (以下はダミーの計算) ---
        # L2Dの代わりに「点の平均座標のL2ノルム」を最小化するダミーロジック
        if n == 0:
            return np.linalg.norm(p)
        new_mean = (np.sum(self.points, axis=0) + p) / new_n
        return np.linalg.norm(new_mean)

    def add_point(self, p: np.ndarray):
        """ L2D の増分計算（本追加） """
        
        # --- ここに実装 ---
        # evaluate_add_point で計算した中間結果を利用して、
        # 内部状態 (self.cross_term_sum など) を O(N) で更新する。
        
        # --- (ダミーの計算用) ---
        self.points = np.vstack([self.points, p])
        self.n += 1


class KernelMMDMetric(IncrementalMetric):
    """
    【実装例】カーネルMMD (Maximum Mean Discrepancy) を計算するクラス。
    
    目的: MMD^2(P_N, U) を最小化する点 P_N を選ぶ。
    MMD^2 = E[k(x,x')] - 2*E[k(x,y)] + E[k(y,y')]
          = (1/N^2) * sum_i,j k(xi, xj) - (2/N) * sum_i mu_k(xi) + C
    
    ここで、
    k: カーネル関数
    mu_k(x) = E_y[k(x,y)] (一様分布Uに対するカーネルの期待値)
    C = E_y,y'[k(y,y')] (定数項)
    """
    def __init__(self, d: int, kernel_func: Callable, kernel_mean_func: Callable):
        super().__init__(d)
        self.kernel = kernel_func
        self.kernel_mean = kernel_mean_func # mu_k(x)
        
        # 増分計算のための内部状態
        self.kernel_sum = 0.0 # sum_i,j k(xi, xj)
        self.mean_sum = 0.0   # sum_i mu_k(xi)
        print("KernelMMDMetric initialized.")

    def _calculate_mmd2(self, n, kernel_sum, mean_sum):
        """ MMD^2 を計算する（定数項Cは無視）"""
        if n == 0:
            return 0.0 # もしくは np.inf
        
        term1 = kernel_sum / (n**2)
        term2 = (2.0 / n) * mean_sum
        return term1 - term2

    def evaluate_add_point(self, p: np.ndarray) -> float:
        """ MMD の増分計算（仮追加） """
        n = self.n
        new_n = n + 1
        
        # 1. 新しい点pと既存の点Sとの相互作用を計算 O(N)
        # new_cross_term = k(p,p) + 2 * sum_{i=1 to n} k(xi, p)
        k_p_p = self.kernel(p, p)
        k_cross_sum = 0.0
        for i in range(n):
            k_cross_sum += self.kernel(self.points[i], p)
        
        new_cross_term = k_p_p + 2.0 * k_cross_sum

        # 2. 新しいカーネル合計と平均合計を（仮に）計算
        new_kernel_sum = self.kernel_sum + new_cross_term
        new_mean_sum = self.mean_sum + self.kernel_mean(p)
        
        # 3. 新しい N+1 点での MMD^2 を返す
        return self._calculate_mmd2(new_n, new_kernel_sum, new_mean_sum)

    def add_point(self, p: np.ndarray):
        """ MMD の増分計算（本追加） """
        n = self.n
        
        # 1. evaluate_add_point と同じ計算 O(N)
        k_p_p = self.kernel(p, p)
        k_cross_sum = 0.0
        for i in range(n):
            k_cross_sum += self.kernel(self.points[i], p)
        
        new_cross_term = k_p_p + 2.0 * k_cross_sum
        
        # 2. 内部状態を「正式に」更新
        self.kernel_sum += new_cross_term
        self.mean_sum += self.kernel_mean(p)
        
        self.points = np.vstack([self.points, p])
        self.n += 1


# --- STEP 4: 実行 (main) ---

if __name__ == "__main__":
    
    # --- 共通設定 ---
    D = 2  # 次元
    M = 500 # 候補点の数
    N = 20  # 選択する点の数
    
    # 候補点を作成 (例: SOBOL_ENGINE などを使うのが望ましい)
    np.random.seed(42)
    candidate_points = np.random.rand(M, D)

    # ==========================================================
    print("====== RUN 1: L2 Discrepancy (Dummy Metric) ======")
    # ==========================================================
    
    # 1. L2Dメトリックのインスタンスを作成
    l2_metric = L2DiscrepancyMetric(d=D)
    
    # 2. セレクタに「L2Dメトリック」を渡して初期化
    selector_l2 = GreedySelector(candidate_points.copy(), l2_metric)
    
    # 3. 実行
    selected_l2 = selector_l2.select(N)
    
    # print(f"\nFinal L2D selected points (N={N}):\n{selected_l2}")

