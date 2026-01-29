import numpy as np
from scipy.special import bernoulli, comb
from numpy.polynomial import Polynomial

def eval_bernoulli(tau: int, x: float) -> float:
    """
    tau番目のベルヌーイ多項式 B_tau(x) の値を計算します。

    定義:
    B_tau(x) = sum_{k=0}^{tau} [ comb(tau, k) * B_k * x^(tau-k) ]
    ここで B_k はk番目のベルヌーイ数です。

    Args:
        tau (int): ベルヌーイ多項式の次数 (非負の整数)
        x (Union[float, np.ndarray]): 評価する値 (スカラーまたはNumpy配列)

    Returns:
        Union[float, np.ndarray]: B_tau(x) の計算結果
    """
    if not isinstance(tau, int) or tau < 0:
        raise ValueError("tau (次数) は非負の整数である必要があります")
    if not isinstance(tau, int) or tau < 0:
        raise ValueError("tau (次数) は非負の整数である必要があります")
        
    # tau=0 の場合 (B_0(x) = 1) も、
    # 以下の polyval でcoeffs=[1.] となり正しく処理されるため、
    # 特別扱いの if tau == 0: ブロックは不要です。

    if tau == 0:
        return np.ones_like(x)
    elif tau == 1:
        # B_1(x) = x - 1/2
        return x - 0.5
    elif tau == 2:
        # B_2(x) = x^2 - x + 1/6
        return x*x - x + 1.0/6.0
    elif tau == 4:
        # alpha=2 の場合に B_{2*alpha} として必要になる
        # B_4(x) = x^4 - 2x^3 + x^2 - 1/30
        x2 = x * x
        return x2 * x2 - 2.0 * x2 * x + x2 - 1.0/30.0
    
    else:
        # 1. ベルヌーイ数 [B_0, B_1, ..., B_tau]
        bernoulli_nums = bernoulli(tau)
        
        # 2. k = [0, 1, ..., tau]
        k = np.arange(tau + 1)
        
        # 3. 降順 (x^tau, x^(tau-1), ...) の係数列を計算
        # B_tau(x) = sum_{k=0}^{tau} [ comb(tau, k) * B_k * x^(tau-k) ]
        # x^(tau-k) の係数が comb(tau, k) * B_k となる
        coeffs_descending = comb(tau, k) * bernoulli_nums
        
        # 4. np.polyval で評価
        # np.polyval は係数列 (降順) と x を受け取る
        return np.polyval(coeffs_descending, x)

if __name__ == "__main__":
    # --- B_0(x) ---
    print(f"B_0(0.5) = {eval_bernoulli(0, 0.5)}")
    # 出力: B_0(0.5) = 1.0

    # --- B_1(x) ---
    # B_1(0) = -0.5
    print(f"B_1(0) = {eval_bernoulli(1, 0)}")
    # B_1(0.5) = 0.5 - 0.5 = 0
    print(f"B_1(0.5) = {eval_bernoulli(1, 0.5)}")
    # B_1(1) = 1 - 0.5 = 0.5
    print(f"B_1(1) = {eval_bernoulli(1, 1.0)}")

    # --- B_2(x) ---
    # B_2(0) = 1/6
    print(f"B_2(0) = {eval_bernoulli(2, 0)}  (1/6 = {1/6:.6f})")
    # B_2(0.5) = 0.25 - 0.5 + 1/6 = -0.25 + 0.166... = -0.0833...
    print(f"B_2(0.5) = {eval_bernoulli(2, 0.5)} (-1/12 = {-1/12:.6f})")

    # NumPy配列を渡す
    x_vals = np.array([0, 0.5, 1.0])
    print(f"\nB_2({x_vals}) = {eval_bernoulli(2, x_vals)}")