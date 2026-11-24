import numpy as np
q = 3329

def brv7(x):
    r = 0
    for _ in range(7):
        r = (r << 1) | (x & 1)
        x >>= 1
    return r

def gauss_solve_mod(A, b, p):
    """Solve A x = b mod p via Gaussian elimination. A: list of lists, b: list. Returns x list."""
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if M[r][col] % p != 0:
                piv = r; break
        if piv is None:
            raise ValueError("singular matrix")
        M[col], M[piv] = M[piv], M[col]
        inv = pow(M[col][col], -1, p)
        M[col] = [(x * inv) % p for x in M[col]]
        for r in range(n):
            if r != col and M[r][col] % p != 0:
                factor = M[r][col]
                M[r] = [(M[r][k] - factor * M[col][k]) % p for k in range(n + 1)]
    return [M[i][n] for i in range(n)]

# zetas: the 128 primitive 256th roots used for the quadratic factors
zeta = [pow(17, 2 * brv7(i) + 1, q) for i in range(128)]

def ntt_pair_transform(f_half):
    """f_half: 128 coefficients (either all-even or all-odd indexed coeffs of f).
       Returns fhat_half[i] = sum_k f_half[k] * zeta[i]^k mod q, for i=0..127."""
    out = [0]*128
    for i in range(128):
        z = zeta[i]
        acc = 0
        p = 1
        for k in range(128):
            acc = (acc + f_half[k]*p) % q
            p = (p*z) % q
        out[i] = acc
    return out

def build_vandermonde():
    V = [[pow(zeta[i], k, q) for k in range(128)] for i in range(128)]
    return V

def inv_ntt_pair_transform(fhat_half, Vinv_rows=None, V=None):
    """Invert: given fhat_half[i] (i=0..127), solve for f_half[k] (k=0..127)."""
    if V is None:
        V = build_vandermonde()
    return gauss_solve_mod(V, fhat_half, q)

if __name__ == "__main__":
    # round-trip sanity test on a random small-degree poly
    import random
    random.seed(1)
    f = [random.randint(0,q-1) for _ in range(128)]
    fhat = ntt_pair_transform(f)
    V = build_vandermonde()
    f_rec = inv_ntt_pair_transform(fhat, V=V)
    print("round-trip OK:", f_rec == f)
