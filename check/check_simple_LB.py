import math

def a(m,s):
    A = (1.0 - math.e**(-1.0))**(-2**m) - 1.0
    B = 2 ** (-m * (s-2))
    C = 1.0 - (2**m - 1.0) * 2.0 ** (m * (s-2) - 2 ** (m-1) * m * (s-1))
    return A * B * C

s = 6
for m in range(2, 10):
    print(f"m={m}, s={s}, a={a(m,s)}")