import numpy as np
import math
import pandas as pd
from scipy.stats import qmc
from scipy.special import erf

class GenzIntegrands:
    """
    Genz (1984) のテスト関数ファミリー
    各メソッドは (N, d) の numpy 配列を受け取り、(N,) の値を返します。
    """
    def __init__(self, d, a=None, u=None):
        self.d = d
        # a: 難易度（大きいほど急峻）、u: シフト（ピークの位置など）
        self.a = a if a is not None else np.full(d, 5.0)
        self.u = u if u is not None else np.random.rand(d)

    # 1. Oscillatory
    def oscillatory(self, x):
        return np.cos(2 * np.pi * self.u[0] + np.sum(self.a * x, axis=1))

    def analytic_oscillatory(self):
        term = np.exp(2j * np.pi * self.u[0])
        for aj in self.a:
            term *= (np.exp(1j * aj) - 1) / (1j * aj)
        return np.real(term)
    
    # 2. Corner Peak

    def corner_peak(self, x):
        return (1 + np.sum(self.a * x, axis=1))**(-(self.d + 1))

    def analytic_corner_peak(self):
        # この積分は再帰的または包除原理で計算可能
        # dが小さい場合や特殊なaの設定で簡略化されることが多い
        from itertools import combinations
        val = 0
        for k in range(self.d + 1):
            for subset in combinations(range(self.d), k):
                a_sum = np.sum([self.a[i] for i in subset])
                val += ((-1)**k) / (1 + a_sum)
        return val / (np.prod(self.a) * math.factorial(self.d))
    
    # 3. Discontinuous
    def discontinuous(self, x):
        # 全ての次元で x_i <= u_i の場合のみ値を持ち、それ以外は0
        mask = np.all(x <= self.u, axis=1)
        val = np.exp(np.sum(self.a * x, axis=1))
        return np.where(mask, val, 0.0)

    def analytic_discontinuous(self):
        return np.prod((np.exp(self.a * self.u) - 1) / self.a)
    
    # 4. Gaussian Peak
    def gaussian_peak(self, x):
        exp_term = -np.sum(self.a**2 * (x - self.u)**2, axis=1)
        return np.exp(exp_term)
    
    def analytic_gaussian_peak(self):
        """
        各次元 j についての積分:
        int_0^1 exp(-a_j^2 * (x_j - u_j)^2) dx_j
        = (sqrt(pi) / (2 * a_j)) * (erf(a_j * (1 - u_j)) + erf(a_j * u_j))
        """
        # 各次元の積分値を計算
        term = (np.sqrt(np.pi) / (2 * self.a)) * (
            erf(self.a * (1 - self.u)) + erf(self.a * self.u)
        )
        # 全次元の積を返す
        return np.prod(term)
    
def evaluate_genz_performance(points, d, a_val=5.0, seed=None):
    """
    与えられた点列に対して、3種類のGenz関数で積分誤差を評価する。
    
    Args:
        points (np.ndarray): 評価対象の点列 (N, d)
        d (int): 次元
        a_val (float): 難易度パラメータ a_j の値
        seed (int): シフトパラメータ u 用の乱数シード（比較の公平性のため固定を推奨）
    
    Returns:
        pd.DataFrame: 各関数の真値、推定値、誤差をまとめたデータ
    """
    N = len(points)
    
    # 評価用のパラメータを固定（a_j = 5.0, u_j = random）
    a_vec = np.full(d, a_val)
    if seed is not None:
        np.random.seed(seed)
    u_vec = np.random.rand(d)
    
    # Genz関数のインスタンス化
    genz = GenzIntegrands(d, a=a_vec, u=u_vec)

    # 評価対象のリスト
    tests = [
        ("Oscillatory", genz.oscillatory, genz.analytic_oscillatory),
        ("Corner Peak", genz.corner_peak, genz.analytic_corner_peak),
        ("Discontinuous", genz.discontinuous, genz.analytic_discontinuous),
        ("Gaussian Peak", genz.gaussian_peak, genz.analytic_gaussian_peak)
    ]

    results_list = []

    for name, func, analytic in tests:
        true_val = analytic()
        estimate = np.mean(func(points))
        error = np.abs(true_val - estimate)
        
        results_list.append({
            "Function": name,
            "Exact": true_val,
            "Estimate": estimate,
            "Error": error
        })

    return pd.DataFrame(results_list)
    

if __name__ == "__main__":

    def run_multi_benchmark(points, d):
        # パラメータ設定 (aを大きくするとQMCとMCの差が顕著になります)
        genz = GenzIntegrands(d)

        # 評価したい関数のリスト
        tests = [
            ("Oscillatory", genz.oscillatory, genz.analytic_oscillatory),
            ("Corner Peak   ", genz.corner_peak, genz.analytic_corner_peak),
            ("Discontinuous", genz.discontinuous, genz.analytic_discontinuous),
            ("Gaussian Peak ", genz.gaussian_peak, genz.analytic_gaussian_peak)
        ]

        print(f"{'Function':<15} | {'Exact':<12} | {'Estimate':<12} | {'Error':<12}")
        print("-" * 60)

        for name, func, analytic in tests:
            true_val = analytic()
            estimate = np.mean(func(points))
            error = np.abs(true_val - estimate)
            print(f"{name:<15} | {true_val:12.8f} | {estimate:12.8f} | {error:12.8e}")
    
    # 2. 実際に実行する処理を追加
    S_DIM = 10      # 次元
    N_POINTS = 12000000 # 点の数
    
    # 簡易的に numpy でランダムな点集合を生成
    # (本来は自作の generators から QMC 点を呼ぶのがベストです)
    test_points = np.random.rand(N_POINTS, S_DIM)
    test_sobol_points = qmc.Sobol(d=S_DIM, scramble=True).random(N_POINTS)  # ここは Sobol 点に置き換えるべき

    # 3. 関数を呼び出す
    run_multi_benchmark(test_sobol_points, S_DIM)