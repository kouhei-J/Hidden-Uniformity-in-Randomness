import numpy as np
import math
import sys
import os
from scipy.special import bernoulli, comb
from tqdm import tqdm

# プロジェクトのルートディレクトリをPythonのパスに追加
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.eval_bernoulli import eval_bernoulli

# --- 1. カーネル関数の実装 (ベクトル化対応) ---

def _kernel_1d(x: np.ndarray, y: np.ndarray, alpha: int) -> np.ndarray:
    """
    1次元のベルヌーイカーネルを計算します。（ベクトル化対応版）
    xとyは同じ形状のNumPy配列を想定します。
    """
    # alphaのループは小さいのでPythonループのままで許容
    sum_term = np.zeros_like(x)
    for tau in range(1, alpha + 1):
        fact_tau = math.factorial(tau)
        sum_term += (eval_bernoulli(tau, x) * eval_bernoulli(tau, y)) / (fact_tau**2)
        
    fact_2alpha = math.factorial(2 * alpha)
    abs_diff_term = ((-1)**alpha) * eval_bernoulli(2 * alpha, np.abs(x - y)) / fact_2alpha
    
    return sum_term - abs_diff_term
    #return  - abs_diff_term * ((2* np.pi)**(2 * alpha))

def kernel_K(x: np.ndarray, y: np.ndarray, alpha: int) -> float | np.ndarray:
    """
    s次元のANOVAカーネル K_{s,α,γ}(x, y) を計算します。
    K(x, y) = Π_{i=1 to s} (1 + k_1(x_i, y_i))

    入力形状に応じて動作を変更 (高速化):
    - x: (s,), y: (s,) -> float (スカラー計算)
    - x: (N, s), y: (s,) -> (N,) (ベクトル化計算)
    """
    if x.ndim == 1:
        # スカラー計算: x=(s,), y=(s,)
        if x.shape != y.shape:
            raise ValueError("入力ベクトル x と y の次元が異なります。")
        s = len(x)
        product = 1.0
        # sのループはPythonのまま (スカラー入力時のみ)
        for i in range(s):
            # スカラー版の_kernel_1dを呼び出す (NumPy配列化して)
            #product *= (1.0 + (1/(i+1)**(alpha+1)) * _kernel_1d(np.array(x[i]), np.array(y[i]), alpha))
            product *= (1.0 + _kernel_1d(np.array(x[i]), np.array(y[i]), alpha))
        return product
        
    elif x.ndim == 2:
        # ベクトル化計算: x=(N, s), y=(s,)
        N, s = x.shape
        if y.ndim != 1 or y.shape[0] != s:
            raise ValueError(f"入力形状が不正です: x({x.shape}), y({y.shape})")
        
        # yを (N, s) にブロードキャスト (NumPyが自動で行う)
        # y_broadcasted = np.broadcast_to(y, (N, s))
        
        # _kernel_1d (ベクトル版) で (N, s) のk1値を一括計算
        # x と y (ブロードキャスト後) の各要素(i, j)について k1(x[i,j], y[j]) を計算
        k1_values = _kernel_1d(x, y, alpha) # (N, s)
        
        # (1.0 + k1_values) の (N, s) 行列を作成し、
        # 各点(行)ごとに次元方向(列)の積を計算
        product = np.prod(1.0 + k1_values, axis=1) # (N,)
        return product
        
    else:
        raise ValueError("サポートされていない入力形状です。")


# --- 2. Discrepancy の一括計算関数 (変更なし) ---

def calculate_kernel_discrepancy_squared(points: np.ndarray, alpha: int) -> float:
    """
    カーネルDiscrepancyの2乗 e^2 を計算します。 (式 15.6)
    e^2 = -1 + (1/N^2) * Σ[n,n'=0 to N-1] K(x_n, x_n')
    """
    N, s = points.shape
    if N == 0:
        return 0.0

    kernel_matrix = np.zeros((N, N))
    for n in range(N):
        for n_prime in range(n, N):
            # スカラー版のkernel_K (x=(s,), y=(s,)) が呼ばれる
            K_val = kernel_K(points[n], points[n_prime], alpha)
            kernel_matrix[n, n_prime] = K_val
            kernel_matrix[n_prime, n] = K_val
            
    sum_K = np.sum(kernel_matrix)
    e_sq = -1.0 + (1.0 / N**2) * sum_K
    return e_sq

# --- 3. Greedyアルゴリズム用の差分計算クラス (高速化) ---

class KernelDiscrepancyCalculator:
    """
    カーネルDiscrepancy e^2 の差分計算を効率的に行うためのクラス。
    """
    def __init__(self, s: int, alpha: int):
        self.s = s
        self.alpha = alpha
        self.points = np.empty((0, s))
        self.N = 0
        self._sum_K = 0.0  # カーネル行列の総和 Σ K(x_n, x_n')

    @classmethod
    def from_points(cls, initial_points: np.ndarray, alpha: int):
        # (このメソッドは変更なし)
        N, s = initial_points.shape
        calculator = cls(s, alpha)
        kernel_matrix = np.zeros((N, N))
        print("初期カーネル行列を計算中...")
        for n in tqdm(range(N), desc="Init Kernel Matrix"):
            for n_prime in range(n, N):
                K_val = kernel_K(initial_points[n], initial_points[n_prime], alpha)
                kernel_matrix[n, n_prime] = K_val
                kernel_matrix[n_prime, n] = K_val
        
        calculator._sum_K = np.sum(kernel_matrix)
        calculator.points = initial_points.copy()
        calculator.N = N
        return calculator

    def add_point(self, new_point: np.ndarray):
        """
        点集合に新しい点を1つ追加し、内部状態をO(N)で更新します。(高速化)
        """
        interaction_term = 0.0
        if self.N > 0:
            # --- 高速化ポイント ---
            # Pythonループの代わりに、ベクトル化されたkernel_Kを呼び出す
            # x=(N, s), y=(s,) -> (N,)
            interaction_vector = kernel_K(self.points, new_point, self.alpha)
            interaction_term = np.sum(interaction_vector)
            # --------------------
        
        # 新しい点自身との相互作用 (スカラー計算)
        self_term = kernel_K(new_point, new_point, self.alpha)
        
        self._sum_K += self_term + 2 * interaction_term
        self.points = np.vstack([self.points, new_point])
        self.N += 1

    def remove_point(self, index_to_remove: int):
        """
        指定されたインデックスの点を1つ削除し、内部状態をO(N)で更新します。(高速化)
        """
        point_to_remove = self.points[index_to_remove]
        remaining_points = np.delete(self.points, index_to_remove, axis=0)
        
        interaction_term = 0.0
        if self.N > 1:
            # --- 高速化ポイント ---
            # Pythonループの代わりに、ベクトル化されたkernel_Kを呼び出す
            # x=(N-1, s), y=(s,) -> (N-1,)
            interaction_vector = kernel_K(remaining_points, point_to_remove, self.alpha)
            interaction_term = np.sum(interaction_vector)
            # --------------------
                
        self_term = kernel_K(point_to_remove, point_to_remove, self.alpha)
        self._sum_K -= (self_term + 2 * interaction_term)
        
        self.points = remaining_points
        self.N -= 1

    def get_discrepancy_squared(self) -> float:
        # (このメソッドは変更なし)
        if self.N == 0:
            return 0.0
        return -1.0 + (1.0 / self.N**2) * self._sum_K

    def copy(self):
        # (このメソッドは変更なし)
        new_calc = KernelDiscrepancyCalculator(self.s, self.alpha)
        new_calc.points = self.points.copy()
        new_calc.N = self.N
        new_calc._sum_K = self._sum_K
        return new_calc

# --- 4. テストコード (変更なし) ---
if __name__ == '__main__':
    # (既存のテストコードは変更なしで動作するはずです)
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from sequences.generators import generate_random_points

    print("カーネルDiscrepancy計算モジュールのテスト (高速化版)")
    
    test_points = generate_random_points(m=10, s=2, seed=42)
    alpha_param = 2

    print("\n1. 一括計算のテスト")
    e_sq_batch = calculate_kernel_discrepancy_squared(test_points, alpha=alpha_param)
    print(f"  e^2 (一括): {e_sq_batch:.8f}")

    print("\n2. 差分計算(追加)のテスト")
    calc_add = KernelDiscrepancyCalculator(s=2, alpha=alpha_param)
    for i in range(len(test_points)):
        calc_add.add_point(test_points[i])
        e_sq_inc = calc_add.get_discrepancy_squared()
        e_sq_batch_check = calculate_kernel_discrepancy_squared(test_points[:i+1], alpha=alpha_param)
        assert np.isclose(e_sq_inc, e_sq_batch_check)
    print("  差分追加(Add)テスト完了: 正常に動作しました。")

    print("\n3. 差分計算(削除)のテスト")
    calc_remove = KernelDiscrepancyCalculator.from_points(test_points, alpha=alpha_param)
    for i in range(len(test_points) - 1):
        calc_remove.remove_point(len(calc_remove.points) - 1)
        e_sq_inc = calc_remove.get_discrepancy_squared()
        e_sq_batch_check = calculate_kernel_discrepancy_squared(test_points[:len(calc_remove.points)], alpha=alpha_param)
        assert np.isclose(e_sq_inc, e_sq_batch_check)
    print("差分削減(Remove)テスト完了: NumbaやCythonなどの外部ライブラリを追加することなく、NumPyの標準的な機能だけで高速化を図っています。")