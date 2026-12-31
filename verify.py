#!/usr/bin/env python3
"""Finite regression tests for quantum split-state coding. Run with Python 3
and NumPy, with assertions enabled. The first suite uses fixed pseudorandom
inputs and numerical tolerances. The second uses integer and rational matrices.
Neither suite computes a worst-case diamond norm or proves an asymptotic claim.

Real and Hermitian Pauli representatives can differ by scalar phases. These
cancel in conjugations. On coherent off-diagonal blocks the change can instead
conjugate the word register by a diagonal unitary, preserving norms but not
necessarily entries.
"""
from fractions import Fraction as F
from itertools import product
from collections import Counter
import itertools
import math
import numpy as np

rng = np.random.default_rng(658377)
TOL = 2.0e-10
I = np.eye
dag = lambda a: a.conj().T
kron = np.kron
op = lambda a: np.linalg.norm(a, 2)
tn = lambda a: np.linalg.svd(a, compute_uv=False).sum()
vec = lambda x: x.reshape(-1)
herm = lambda a: (a + dag(a)) / 2
pauli = (I(2), np.array([[0, 1], [1, 0]]), np.diag([1, -1]),
         np.array([[0, -1j], [1j, 0]]))


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def near(a, b, label="identity"):
    a, b = np.asarray(a), np.asarray(b)
    if not np.allclose(a, b, atol=TOL, rtol=TOL):
        raise AssertionError(f"{label}, max error {np.max(np.abs(a-b)):.4g}")


def psd(a, label="PSD"):
    near(a, dag(a), label + " Hermiticity")
    minimum = np.linalg.eigvalsh(a)[0]
    check(minimum >= -TOL, f"{label}, minimum {minimum}")


def spectral(a, f):
    e, u = np.linalg.eigh(herm(a))
    return (u * f(e)) @ dag(u)


def root(a):
    psd(a)
    return spectral(a, lambda x: np.sqrt(np.maximum(x, 0)))


def proj(a, cutoff):
    return spectral(a, lambda x: x > cutoff)


def random_array(*shape):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def iso(m, n):
    return np.linalg.qr(random_array(m, n))[0]


def density(n):
    a = random_array(n, n)
    a = a @ dag(a)
    return a / np.trace(a).real


def channel_block(d):
    # V[t,r,output lab,i,input lab] gives the entire Heisenberg block.
    v = iso(4*d, 2*d).reshape(2, 2, d, 2, d)
    return np.einsum("traix,tsajy->risjxy", v.conj(), v).reshape(4, 4, d, d)


def choi_check(c):
    d = c.shape[-1]
    full = c.transpose(0, 2, 1, 3).reshape(4*d, 4*d)
    psd(full, "local Choi matrix")
    near(c[:2, :2] + c[2:, 2:], np.einsum("ij,xy->ijxy", I(2), I(d)),
         "local trace preservation")
    # Factor after the UCP step. This represents a fresh dilation.
    v = root(full).reshape(4*d, 2, 2, d)
    near(np.einsum("trix,tsjy->risjxy", v.conj(), v).reshape(c.shape), c)
    near(dag(v.reshape(8*d, 2*d)) @ v.reshape(8*d, 2*d), I(2*d))


def joint(a, b, psi):
    # psi has coordinates (Bob, Alice). Outputs are in Choi order
    # (out Alice, out Bob, in Alice, in Bob), followed by the same bra indices.
    c = np.einsum("xy,ijyv,klxu,uv->ikjl", psi.conj(), a, b, psi,
                  optimize=True)
    c = c.reshape((2,)*8).transpose(0, 2, 1, 3, 4, 6, 5, 7).reshape(16, 16)
    psd(c, "joint Choi block")
    near(np.einsum("riri->", c.reshape(4, 4, 4, 4)), 4)
    near(np.trace(c.reshape(4, 4, 4, 4), axis1=0, axis2=2), I(4))
    return c


def test_blocks():
    d = 3
    a, b = channel_block(d), channel_block(d)
    u, w = iso(d, d), iso(d, d)
    spectrum = np.diag(np.sqrt([0.69, 0.31, 0.0]))
    psi = u @ spectrum @ w.T
    t = u @ spectrum @ dag(u)
    # Two independent finite periodic averages, each on its own algebra.
    # The convergence theorem for modular clocks is analytic.
    def average(c, ranks):
        f = iso(d, d)
        z = f @ np.diag(np.exp(2j*np.pi*np.array(ranks)/3)) @ dag(f)
        def step(x):
            return sum(np.linalg.matrix_power(z, k) @ x @
                       np.linalg.matrix_power(z, -k) for k in range(3))/3
        result = step(c)
        near(step(result), result, "conditional expectation idempotence")
        check(np.linalg.norm(c-result) > 0.01, "trivial clock test")
        return result

    aa, bb = average(a, [0, 0, 1]), average(b, [1, 2, 2])
    for c in a, b, aa, bb:
        choi_check(c)
    original, averaged = joint(a, b, psi), joint(aa, bb, psi)
    e = w[:, :2]
    compressed = dag(e) @ aa @ e
    choi_check(compressed)
    near(joint(compressed, bb, psi @ e.conj()), averaged, "cyclic corner")
    # This gap must be nonzero even though every cross-side pairing agrees.
    x = aa[0, 1]
    gap = op(dag(e) @ x @ dag(x) @ e - compressed[0, 1] @ compressed[1, 0])
    check(gap > 1.e-5, "compression accidentally multiplicative")
    f = u[:, :2].conj()
    # Complement carries the channel that always returns the zero state.
    ext = f @ compressed @ dag(f)
    ext[:2, :2] += np.einsum("ij,xy->ijxy", I(2), I(d)-f@dag(f))
    choi_check(ext)
    near(joint(ext, bb, t), averaged, "standard-form extension")
    for i, j, k, l in itertools.product(range(4), repeat=4):
        x, y = ext[i, j].T, bb[k, l]
        left, right = kron(y, I(d)), kron(I(d), x.T)
        near(left @ right, right @ left, "cross commutation")
        near(np.trace(dag(t) @ y @ t @ x),
             np.vdot(vec(psi), kron(y, aa[i, j]) @ vec(psi)), "Tomita pairing")
    print(f"PASS Choi, clocks, corner, new dilation, joint channel   gap={gap:.6f}")
    return original, averaged


def test_standard_form():
    d = 3
    def J(v):
        return vec(dag(v.reshape(d, d)))
    def left(a):
        return kron(a, I(d))
    def right(a):
        return kron(I(d), a.T)
    a, b, t = (random_array(d, d) for _ in range(3))
    v = vec(t)
    near(J(J(v)), v, "Tomita involution")
    near(J(left(dag(a)) @ J(v)), right(a) @ v, "right representation")
    near(right(a) @ right(b), right(b @ a), "opposite product")
    near(np.linalg.norm(left(b) @ right(a) @ v)**2,
         np.trace(dag(a) @ dag(t) @ dag(b) @ b @ t @ a))
    # Solve the finite commutant equations on every matrix unit.
    equations = []
    for x in I(d*d).reshape(d*d, d, d):
        l = left(x)
        equations.append(kron(l, I(d*d))-kron(I(d*d), l.T))
    check(d**4 - np.linalg.matrix_rank(np.vstack(equations)) == d*d,
          "wrong commutant dimension")
    # Rectangular polar unitary with a nontrivial kernel on both sides.
    p = iso(4, 2)
    q = iso(5, 2)
    v = p @ dag(q)
    y = p @ np.diag([1.0, 0.45]) @ dag(p)
    unitary = np.block([[v, I(4)-v@dag(v)], [I(5)-dag(v)@v, -dag(v)]])
    near(unitary @ dag(unitary), I(9))
    near(np.c_[y, np.zeros((4, 5))] @ unitary, np.c_[y@v, np.zeros((4, 4))])
    print("PASS Tomita commutant, reversed products, rectangular polar padding")


def diamond_interval(c, d):
    # For a Hermiticity-preserving map, normalized Bell input gives a
    # lower bound. The two CP majorants from |C| +/- C give the upper bound.
    # C uses Heisenberg coefficients, i.e. transpose of Schrodinger Choi.
    a = spectral(c, np.abs)
    psd(a+c)
    psd(a-c)
    o = c.shape[0]//d
    return tn(c)/d, op(np.trace(a.reshape(o, d, o, d), axis1=0, axis2=2))


def test_diamond(c1, c2):
    difference = c1-c2
    lb, ub = diamond_interval(difference, 4)
    check(0.01 < lb <= ub+TOL <= 2+TOL, "channel norm witnesses")
    # Discard an output qubit, add noise and isometrically encode a qubit.
    embed = iso(4, 2)
    kraus = [kron(I(2), r.reshape(1, 2)) for r in I(2)]
    kk = [kron(k.conj(), dag(embed)) for k in kraus]
    reduced = sum(k @ difference @ dag(k) for k in kk)
    # Completely depolarizing postprocessing contributes zero on a TP difference.
    near(np.trace(reduced.reshape(2, 2, 2, 2), axis1=0, axis2=2), np.zeros((2, 2)))
    lo, hi = diamond_interval(0.5*reduced, 2)
    check(0 < lo <= hi+TOL and hi < lb, "diamond contraction sandwich")
    # For a Pauli difference the lower and upper SDP witnesses agree exactly.
    def pauli_choi(weights):
        return sum(w*np.outer(vec(p).conj(), vec(p)) for w, p in zip(weights, pauli))
    weights = np.array([0.5, -0.25, -0.125, -0.125])
    pre = pauli_choi(weights)
    post = sum(kron(p.conj(), I(2)) @ pre @ dag(kron(p.conj(), I(2)))
               for p in pauli[:2])/2
    near(diamond_interval(pre, 2), [1, 1], "exact input diamond norm")
    near(diamond_interval(post, 2), [0.5, 0.5], "exact output diamond norm")
    print(f"PASS diamond contraction   upper(after)={hi:.6f} < lower(before)={lb:.6f}")
    print("PASS exact Pauli diamond norms   1 -> 0.5")


def gf(a, b, degree=4, modulus=0b10011):
    x = 0
    while b:
        if b & 1:
            x ^= a
        a <<= 1
        if a >> degree:
            a ^= modulus
        b >>= 1
    return x


def test_binary_circuit():
    # GF(4) has a nontrivial trace dual in the chosen polynomial basis.
    def mul(a, b):
        return gf(a, b, 2, 0b111)
    def tr(a):
        return a ^ mul(a, a)
    def bits(x):
        return np.array([x & 1, x >> 1])
    def binary(f):
        return np.stack([bits(f(1)), bits(f(2))], axis=1)
    dual = [next(x for x in range(4) if all(tr(mul(x, 1 << j)) == (j == i)
                                              for j in range(2))) for i in range(2)]
    def to_dual(a):
        return tr(a) + 2*tr(mul(2, a))
    def from_dual(x):
        return (dual[0] if x & 1 else 0) ^ (dual[1] if x & 2 else 0)
    az = [binary(lambda x: mul(j, x)) for j in range(4)]
    bx = [binary(lambda x: to_dual(mul(j, from_dual(x)))) for j in range(4)]
    for u, v, a, b in itertools.product(range(4), repeat=4):
        first = np.c_[az[u], az[v]]
        second = np.c_[bx[a], bx[b]]
        near((first @ second.T) % 2, az[mul(u, a) ^ mul(v, b)], "short AB^T")
    for e in [bits(x) for x in (1, 2, 3)]:
        check(len({tuple((m.T @ e) % 2) for m in az}) == 4, "transpose pad")
    # Test both syndrome offsets of the binary circuit on every input basis label.
    A = np.c_[az[2], az[3]]
    B = np.c_[bx[3], bx[1]]
    C = az[2]
    circuit = I(8, dtype=int)
    circuit[:4, 6:] = B.T
    circuit[4:6, :4] = A
    circuit[4:6, 6:] = C
    for label in itertools.product(range(2), repeat=8):
        inp = np.array(label)
        out = circuit @ inp % 2
        near((out[4:6]+A@out[:4]+(A@B.T+C)@out[6:]) % 2, inp[4:6])
        phase_in = circuit.T @ inp % 2
        near((inp[6:]+B@inp[:4]+C.T@inp[4:6]) % 2, phase_in[6:])
    print("PASS dual field rows, 256 cross blocks, both syndrome bases")


def test_nonsymmetric_field():
    # Little-endian polynomial coordinates modulo x^4+x+1.
    def tr(x):
        y = x
        for _ in range(3):
            x = gf(x, x)
            y ^= x
        return y

    basis = [1, 2, 4, 8]
    dual = [next(x for x in range(16) if
                 all(tr(gf(x, b)) == (i == j) for j, b in enumerate(basis)))
            for i in range(4)]
    check(dual == [9, 4, 2, 1], 'trace dual')
    az = np.array([[[(gf(a, b) >> i) & 1 for b in basis]
                    for i in range(4)] for a in range(16)])
    bx = np.array([[[tr(gf(e, gf(a, b))) for b in dual]
                    for e in basis] for a in range(16)])
    check(np.any(az != bx), 'nonsymmetric multiplication')
    a, b, c, e = np.indices((16,)*4).reshape(4, -1)
    mult = np.array([[gf(i, j) for j in range(16)] for i in range(16)])
    want = az[mult[a, c] ^ mult[b, e]]
    def failures(second):
        cross = (az[a] @ second[c].transpose(0, 2, 1)
                 + az[b] @ second[e].transpose(0, 2, 1)) % 2
        return np.count_nonzero(np.any(cross != want, axis=(1, 2)))
    check(failures(bx) == 0, 'dual cross products')
    check(failures(az) == 63000, 'primal negative control')
    print('PASS GF(16) dual coordinates, 65536 cases, 63000 primal mismatches')


def pad_index(row):
    return row & 3


def test_constant_pauli(table):
    # The same lookup as the rectangular test, on a constant X observable.
    def average(index):
        action = np.array([dag(p) @ pauli[1] @ p for p in pauli])
        pulls = action[index].mean(axis=1)
        return (pulls.conj().transpose(0, 2, 1) @ pulls).mean(axis=0)
    near(average(pad_index(table)), I(2)/16, "two-character pad")
    near(average(table & 1), I(2), "missing-character negative control")
    print("PASS constant Pauli witness, second moments I/16 and I")


def test_labelled_bins():
    # For the four inputs of F_2^2, enumerate the possible collision
    # kernels of a uniformly random linear map to F_2^12, with multiplicity.
    gen = np.random.default_rng(862)
    ps = []
    for rank0 in (1, 2, 3, 2):
        a = gen.standard_normal((5, rank0))+1j*gen.standard_normal((5, rank0))
        q = np.linalg.qr(a)[0]
        ps.append(q @ dag(q))
    check(op(ps[0] @ ps[1]-ps[1] @ ps[0]) > .01, "commuting fixture")
    size, tau = 4096, 1/8
    c = 16/size
    err = 4*(tau+c+c/tau)
    for j in range(4):
        kernels = [([j], (size-1)*(size-2)), (list(range(4)), 1)]
        kernels += [([j, j ^ h], size-1) for h in (1, 2, 3)]
        check(sum(n for _, n in kernels) == size**2, "hash multiplicities")
        lab = np.zeros((5, 5), complex)
        eff = np.zeros_like(lab)
        for indices, count in kernels:
            s = sum(ps[i] for i in indices)
            inv = spectral(s+tau*I(5), lambda t: 1/np.sqrt(t))
            fs = [p @ inv if i in indices else 0*p for i, p in enumerate(ps)]
            m = sum(dag(f) @ f for f in fs)
            near(m, s @ np.linalg.inv(s+tau*I(5)), 'bin effect')
            for i, f in enumerate(fs):
                diff0 = f-(i == j)*ps[j]
                lab += (count/size**2)*dag(diff0) @ diff0
            eff += (count/size**2)*dag(m-ps[j]) @ (m-ps[j])
        for square in (lab, eff):
            check(op(square) > 1.e-5, "degenerate hash error")
            psd(err*I(5)-square, "averaged hash inequality")
    print("PASS labelled and unlabelled bin errors, four noncommuting projections")


def test_second_moment():
    # A qubit, a four-bit nonce, a one-bit tag and a 3-by-2 lab stack.
    # Enumerate the entire key law of this small cipher. Use a fixed shift
    # on the tag and a complete uniform data Pauli before the nonce pad.
    n, bdim, cdim = 16, 2, 3
    a = random_array(n, 2, cdim*2, bdim*2)
    a /= max(op(block) for pair in a for block in pair)
    abar = np.einsum("rnciai->ca", a.reshape(n, 2, cdim, 2, bdim, 2))/(4*n)
    dep = kron(abar, I(2))
    table = np.array([[gf(u, r) for r in range(n)] for u in range(n)])
    check(all(len(set(row)) == n for row in table[1:]), "field permutation")
    test_constant_pauli(table)
    tag = np.array([[(bin(r).count("1") & 1) ^ c ^ (gf(u, r) & 1)
                     for r in range(n)] for c in (0, 1) for u in range(n)])
    for r, t in itertools.combinations(range(n), 2):
        near(np.bincount(2*tag[:, r]+tag[:, t], minlength=4), np.full(4, 8))
    for f in (1, 2, 3):
        signs = 1-2*np.array([[bin(int(x) & f).count("1") % 2 for x in row]
                              for row in table])
        near(signs.T @ signs, n*I(n), "nonce sign orthogonality")
    by_pad = np.array([kron(I(cdim), dag(p)) @ a @ kron(I(bdim), p)
                       for p in pauli])
    # Binary Pauli indices add under multiplication up to a global phase.
    def square(x):
        return x.conj().swapaxes(-1, -2) @ x
    moment = np.zeros((4, 4), dtype=complex)
    centered = np.zeros_like(moment)
    diagonal = np.zeros_like(moment)
    cross = np.zeros_like(moment)
    mean = np.zeros_like(dep)
    for u, x in itertools.product(range(n), range(4)):
        blocks = by_pad[pad_index(table[u]) ^ x, np.arange(n)]
        pulled = blocks[np.arange(n)[None, :], tag].mean(axis=1)
        z = blocks.mean(axis=(0, 1)) - dep
        rest = pulled - dep - z
        moment += square(pulled - dep).mean(axis=0)
        centered += square(rest).mean(axis=0)
        diagonal += square(z)
        cross += dag(rest.mean(axis=0)) @ z
        mean += pulled.mean(axis=0)
    scale = n*4
    near(mean/scale, dep, "full average of pullbacks")
    near(cross/scale, 0, "centering cross term")
    near(moment, centered+diagonal, "moment decomposition")
    # Here the off-diagonal bias is zero and each conditional variance
    # is bounded by I, giving the sharper 1/n bounds for this test.
    for part in centered, diagonal:
        psd(I(4)/n-part/scale)
    moment /= scale
    psd(2**(-4/2)*I(4)-moment, "rectangular moment")
    check(op(moment) > 1.e-4, "zero moment test")
    # Same evaluation against products, the scope required in mode C.
    for _ in range(8):
        rho = kron(density(2), density(2))
        check(np.trace(rho @ moment).real <= 2**(-4/2)+TOL, "product moment")
    print(f"PASS rectangular moment, 2048 keys   norm={op(moment):.6f} <= 0.25")


def effect(w, b):
    f = w.reshape(-1, b)
    return dag(f) @ f


def unfold(w):
    # w[o,e,i,b] is the vectorization of v[o,e,b,i].
    return math.sqrt(w.shape[2])*w.transpose(0, 1, 3, 2)


def test_split():
    # Two nonces, two tags, four computational outcomes. The thresholds
    # here exercise all four amplitudes, without asymptotic scale separation.
    n, t, q, b, d, f = 2, 2, 4, 4, 2, 2
    e, o = n*t*f, n*t*q
    v = np.zeros((n*t, q, e, b, d), dtype=complex)
    rows = iso(o*f, b*d).reshape(n*t, q, f, b, d)
    for l in range(n*t):
        v[l, :, l*f:(l+1)*f] = rows[l]
    v = v.reshape(o, e, b, d)
    w = v.transpose(0, 1, 3, 2).reshape(n, t, q, e*d, b)/math.sqrt(d)
    near(effect(w, b), I(b))
    wc, wz, wh = (np.zeros_like(w) for _ in range(3))
    p_nonce = []
    for r in range(n):
        p = proj(effect(w[r], b), 0.5)
        p_nonce.append(p)
        wc[r] = w[r] @ (I(b)-p)
        psd(0.5*I(b)-effect(wc[r], b))
        for x in range(q):
            part = w[r, :, x] @ p
            px = proj(effect(part, b), 1/8)
            near(px @ p, px)
            wh[r, :, x] = part @ px
            wz[r, :, x] = part @ (I(b)-px)
            psd(p/8-effect(wz[r, :, x], b))
    psd(2*I(b)-sum(p_nonce))
    m = np.einsum("lxab,lxcb->ac", wh.reshape(n*t, q, e*d, b),
                  wh.reshape(n*t, q, e*d, b).conj())
    r2 = 6
    cut = proj(m, q*2.0**(-r2))
    wl = cut @ wh
    wx = wh-wl
    near(wc+wz+wx+wl, w, "amplitude partition")
    for part in wc, wz, wx, wl:
        psd(I(b)-effect(part, b))
        check(np.linalg.norm(part) > 1.e-6, "empty amplitude")
    had = np.array([[(-1)**(bin(x & y).count("1")) for y in range(q)]
                    for x in range(q)])/math.sqrt(q)
    fourier = np.einsum("px,rtxab->rtpab", had, wx)
    for r, p in itertools.product(range(n), range(q)):
        psd((t*8*2.0**(-r2))*p_nonce[r]-effect(fourier[r, :, p], b), "Fourier row bound")
    vh = unfold(wh.reshape(o, e, d, b))
    partial = lambda a: np.trace(a.reshape(e, d, e, d), axis1=1, axis2=3)
    near(d*partial(m), np.einsum("oebi,ofbi->ef", vh, vh.conj()), "environment trace")
    vh_norm = op(vh.reshape(o*e, b*d))
    psd(q*vh_norm**2*I(e)-d*partial(m), "NQ bound")
    # Padded C0 is the whole e*d. No basis choice inside the spectral subspace.
    U = math.sqrt(d)*cut.reshape(e, d, e*d).transpose(0, 2, 1)
    uflat = U.reshape(e, -1)
    near(uflat @ dag(uflat), d*partial(cut), "unfold U")
    psd(2.0**r2*vh_norm**2*I(e)-uflat @ dag(uflat), "environment unfolding")
    bar = wl.reshape(o, e*d, b)
    vl = unfold(wl.reshape(o, e, d, b))
    near(vl, np.einsum("eci,ocb->oebi", U, bar), "factor order")
    # A separate instance attains the factor NQ exactly for every q.
    for size in (2, 4, 8):
        ident = I(size*d).reshape(size, d, size, d)
        pure = ident.transpose(0, 1, 3, 2).reshape(size, d*d, size)/math.sqrt(d)
        m_id = np.einsum("oib,ojb->ij", pure, pure.conj())
        near(d*np.trace(m_id.reshape(d, d, d, d), axis1=1, axis2=3), size*I(d))
        near(op(m_id), size)
    print("PASS four nonzero amplitudes, Fourier cut, NQ cancellation and saturation")
    return v, vl, U, bar


def test_signed(v, vl, u, bar):
    # Actual and fully mixed ciphers use different environment sizes.
    o, e, b, d = v.shape
    m, r = 2, 3
    psi = random_array(b, m, r)
    psi /= np.linalg.norm(psi)
    k = iso(d*3, m).reshape(d, 3, m)
    dep = I(d*m).reshape(d*m, d, m).transpose(1, 0, 2)/math.sqrt(d)
    p = iso(o*r, 17)
    h = (p @ dag(p)).reshape(o, r, o, r)
    def apply_h(x):
        return np.einsum("prou,ocmu->pcmr", h, x)
    def out(raw, cipher):
        return np.einsum("oebi,ilm,bmr->oelr", raw, cipher, psi, optimize=True)
    def pairing(left, right, cipher):
        return np.vdot(out(left, cipher), apply_h(out(right, cipher)))
    signed = []
    for v2 in (v, vl):
        direct = pairing(vl, v2, k)-pairing(vl, v2, dep)
        a = np.einsum("eci,oebj->ocibj", u.conj(), v2)
        actual = np.einsum("ilm,ocibj,jln->ocmbn", k.conj(), a, k)
        mixed = np.einsum("ocibi,mn->ocmbn", a, I(m)/d)
        first = apply_h(np.einsum("ocb,bmr->ocmr", bar, psi))
        second = np.einsum("ocmbn,bnr->ocmr", actual-mixed, psi)
        near(np.vdot(first, second), direct, "signed rectangular pullback")
        check(abs(direct) <= np.linalg.norm(second)+TOL, "Cauchy-Schwarz")
        signed.append(direct)
    def cost(cipher):
        return pairing(v, v, cipher) - pairing(v-vl, v-vl, cipher)
    delta = cost(k)-cost(dep)
    near(delta, 2*signed[0].real-signed[1], "signed difference")
    check(abs(signed[0].imag) > 1.e-7, "cross term real by accident")
    check(abs(delta-signed[1]) > 1.e-7, "interference untested")
    print(f"PASS signed difference with reference   interference={abs(delta-signed[1]):.6g}")


def test_bands():
    # A normalized trace can put spectral mass above 1.
    d = 10
    idx = np.array([-2, -2, -1, 0, 1, 3, 4, 6, 9, 12])
    weights = 0.62 * 2.0**(-idx)
    central = iso(d, d)
    r = (central*weights) @ dag(central)
    check(np.trace(r).real/d <= 1, "substate")
    amp = root(r)
    token = iso(d, 6)
    a = amp @ token @ dag(token) @ amp
    psd(r-a)
    bands = []
    for i in sorted(set(idx)):
        ui = proj(r, 2.0**(-i-1))-proj(r, 2.0**(-i))
        mass = np.trace(ui@r).real/d
        bands.append((i, ui, mass))
    near(sum(u for _, u, _ in bands), I(d))
    for (i, ui, mass), (j, uj, _) in itertools.combinations(bands, 2):
        check(tn(ui@a@uj)/d <= 2*mass*2.0**(-(j-i)/2)+TOL, "band tail")
    # Noncommuting retained projections on each side of the spectral comparison.
    cut1, cut2 = iso(d, 5), iso(d, 4)
    p, q = cut1@dag(cut1), cut2@dag(cut2)
    check(op(p@q-q@p) > .01, "commuting prefix")
    near((I(d)-p) + (I(d)-q)@p + q@p, I(d), "ordered prefix")
    r0 = spectral(p+q+0.25*I(d), lambda x: 1/np.sqrt(x))
    f = np.vstack([p@r0, q@r0])
    near(dag(f)@f, (p+q)@np.linalg.inv(p+q+.25*I(d)), "bin contraction")
    psd(I(d)-dag(f)@f)
    # A typical scalar test of the dummy-column polar estimate.
    jump = random_array(8, d)/4
    w = iso(12, d)*0.7
    raw = np.vstack([jump, root(I(d)-dag(w)@w)])
    x, _, y = np.linalg.svd(raw, full_matrices=False)
    polar = x @ y
    near(dag(polar) @ polar, I(d))
    error = dag(jump)@jump-dag(w)@w
    psd(error@error-dag(raw-polar)@(raw-polar), "polar bound")
    print("PASS dyadic bands including negative indices, ordered prefix and polar bound")


def test_pad_completion():
    # Exhaust all 2-by-2 binary shift matrices and all 4-point graphs of
    # arbitrary functions to two bits. Check the exact transformation law
    # in the shifted pad, including the deficient rank cases, at a toy parameter size.
    values = range(4)
    def parity(x):
        return bin(x).count("1") % 2
    def apply(rows, x):
        return sum(parity(mask & x) << i for i, mask in enumerate(rows))
    count = 0
    for rows in itertools.product(values, repeat=2):
        indices = [i for i in range(2) if rows[i] and rows[i] not in rows[:i]]
        full = [rows[i] for i in indices]
        for unit in [1, 2]:
            if len(full) < 2 and unit not in full:
                full.append(unit)
        inverse = {apply(full, v): v for v in values}
        check(len(inverse) == 4, "binary completion")
        rank = len(indices)
        for g in itertools.product(values, repeat=4):
            counts = [0]*4
            first = [0]*(1 << rank)
            for x in values:
                proj_x = apply([1 << i for i in indices], x)
                projected = apply([1 << i for i in indices], x ^ apply(rows, g[x]))
                first[projected] += 1
                for coin in range(1 << (2-rank)):
                    output = inverse[proj_x | (coin << rank)] ^ g[x]
                    counts[apply(full, output)] += 1
            check(counts == first*(1 << (2-rank)), "graph shift law")
            count += 1
    # Check injectivity of monomial exponents under the substitution.
    for base, length in ((2, 6), (4, 3), (8, 4)):
        mapping = {sum(t*base**i for i, t in enumerate(key))
                   for key in itertools.product(range(base), repeat=length)}
        check(mapping == set(range(base**length)), "digit substitution")
    print(f"PASS rank completion for {count} binary graph tests, digit substitution")


def test_recovery():
    # Two one-bit checks per layer. Compare every composed Kraus matrix
    # to a scalar times identity, including a mixed and discarded ancilla.
    def layer(width, z, f, a, b, c):
        out = np.zeros((4 << width, 1 << width), complex)
        for x, last in itertools.product(range(1 << width), (0, 1)):
            u = x ^ (b * last)
            mid = z ^ (bin(a & x).count("1") % 2) ^ (c*last)
            out[4*u+2*mid+last, x] = (-1)**(f*last)/math.sqrt(2)
        return out
    def decode(width, z, f, a, b, c):
        # Fill the inverse on received labels, independently of layer().
        out = np.zeros((1 << width, 4 << width), complex)
        ab = bin(a & b).count("1") % 2
        for label in range(4 << width):
            u, v, w = label >> 2, (label >> 1) & 1, label & 1
            syndrome = v ^ (bin(a & u).count("1") % 2) ^ ((ab ^ c)*w)
            if syndrome == z:
                out[u ^ (b*w), label] = (-1)**(f*w)/math.sqrt(2)
        return out

    cases = 0
    for r in (1, 2):
        # r=1 uses a Pauli, r=2 a fixed table entry on data and ancilla.
        unitary = pauli[3] if r == 1 else iso(4, 4)
        rank = 1 << (r-1)
        slices = [kron(I(2), col[:, None]) for col in I(rank)]
        for z, f, zz, ff in itertools.product(range(2), repeat=4):
            inner = layer(r, z, f, (1 << r)-1, 1, 0)
            outer = layer(r+2, zz, ff, 5, 3, 1)
            pad = I(1)
            for i in range(r+4):
                pad = kron(pad, pauli[(i+f+2*zz) % 4])
            isometry = pad @ outer @ inner @ unitary
            encoders = [isometry @ s/math.sqrt(rank) for s in slices]
            first = decode(r, z, f, (1 << r)-1, 1, 0)
            last = decode(r+2, zz, ff, 5, 3, 1)
            decoders = [dag(s) @ dag(unitary) @ first @ last @ dag(pad)
                        for s in slices]
            for i, decoder in enumerate(decoders):
                for j, encoder in enumerate(encoders):
                    near(decoder @ encoder, (i == j)*I(2)/math.sqrt(rank),
                         "exact two-layer recovery")
                    cases += 1
    check(cases == 80, "two-layer Kraus pair count")
    print(f"PASS two-layer recovery including mixed ancilla   Kraus pairs={cases}")


def test_rescaling():
    b, d = 3, 4
    # Two header outcomes. With probability 1/2 replace by uniform header
    # and fixed ciphertext while moving the original wires to the environment.
    branches = iso(2*d*b, b*d).reshape(2, d, b, b*d)
    constant = np.zeros((d, b*d, b*d), complex)
    constant[0] = I(b*d)
    effects = []
    for branch in branches:
        base = np.concatenate((branch/math.sqrt(2), constant/2), axis=1)
        v0 = base.reshape(-1, b*d)
        g = np.trace((dag(v0)@v0).reshape(b, d, b, d), axis1=1, axis2=3)/d
        psd(g-0.25*I(b), "first stage lower bound")
        effects.append(g)
        v = v0 @ kron(np.linalg.inv(root(g)), I(d))
        near(v @ kron(root(g), I(d)), v0, "independent first stage")
        check(op(v) <= 2+TOL, "raw continuation norm")
        w = v.reshape(-1, b, d).transpose(0, 2, 1).reshape(-1, b)/math.sqrt(d)
        near(dag(w)@w, I(b), "vectorization isometry")
        coeff = np.einsum("oebo->eb", base.reshape(d, -1, b, d))/d
        psd(g-dag(coeff)@coeff, "identity coefficient weight")
    near(sum(effects), I(b), "first stage normalization")
    print("PASS independent first stage, identity coefficient domination")


def numerical_tests():
    a, b = test_blocks()
    test_standard_form()
    test_diamond(a, b)
    test_binary_circuit()
    test_second_moment()
    test_signed(*test_split())
    test_bands()
    test_pad_completion()
    test_recovery()
    test_rescaling()
    test_nonsymmetric_field()
    test_labelled_bins()


# Exact arithmetic

def matrix(m, n, f):
    return tuple(tuple(f(i, j) for j in range(n)) for i in range(m))


def trp(a):
    return tuple(zip(*a))


def mul(a, b):
    assert len(a[0]) == len(b)
    bt = trp(b)
    return tuple(tuple(sum(x*y for x, y in zip(row, col))
                       for col in bt) for row in a)


def compose(a, *others):
    for b in others:
        a = mul(a, b)
    return a


def scale(c, a):
    return tuple(tuple(c*x for x in row) for row in a)


def plus(*terms):
    return tuple(tuple(sum(col) for col in zip(*rows)) for rows in zip(*terms))


def diff(a, b):
    return plus(a, scale(-1, b))


def eye(n):
    return matrix(n, n, lambda i, j: int(i == j))


def zero(m, n):
    return matrix(m, n, lambda i, j: 0)


def column(xs):
    return tuple((x,) for x in xs)


def trace(a):
    return sum(a[i][i] for i in range(len(a)))


def exact_kron(a, b):
    m, n = len(b), len(b[0])
    return matrix(len(a)*m, len(a[0])*n,
                  lambda i, j: a[i//m][j//n]*b[i % m][j % n])


def outer(x):
    return mul(x, trp(x))


def gram(a):
    return mul(trp(a), a)


def sandwich(a, rho):
    return compose(a, rho, trp(a))


def unit(d, i, j):
    return matrix(d, d, lambda x, y: int(x == i and y == j))


def partial_last(a, d):
    assert len(a) % d == len(a[0]) % d == 0
    return matrix(len(a)//d, len(a[0])//d,
                  lambda i, j: sum(a[d*i+x][d*j+x] for x in range(d)))


def psd2(a):
    return (a == trp(a) and a[0][0] >= 0 and a[1][1] >= 0
            and a[0][0]*a[1][1] >= a[0][1]**2)


def dot(x, z):
    return bin(x & z).count("1") & 1


def exact_pauli(d, x, z):
    return matrix(d, d, lambda i, j: (-1)**dot(z, j) if i == j ^ x else 0)


def bell(d):
    return scale(F(1, d), outer(column(int(i == j)
                                     for i in range(d) for j in range(d))))


def gm(x, y):
    # GF(4) with z^2=z+1.
    return ((x if (y & 1) else 0)
            ^ (((x << 1) ^ (7 if x & 2 else 0)) if y & 2 else 0))


def partial_first(a, d):
    return matrix(len(a)//d, len(a[0])//d,
                  lambda i, j: sum(a[i+h*(len(a)//d)][j+h*(len(a[0])//d)]
                                     for h in range(d)))


def alpha(y):
    return gm(2, y)


def qss_index(x, y):
    return 4*(x ^ y) + (x ^ alpha(y))


Q = matrix(16, 16, lambda i, j: int(i == qss_index(j//4, j % 4)))


def share(rho):
    return sandwich(Q, exact_kron(rho, scale(F(1, 4), eye(4))))


def undo(rho):
    return partial_last(sandwich(trp(Q), rho), 4)


def phase_split(z):
    # Derive dual phases directly by evaluating the inverse permutation.
    idx = {qss_index(x, y): x for x, y in product(range(4), repeat=2)}
    return tuple(sum(dot(idx[1 << (i+offset)], z) << i for i in range(2))
                 for offset in (2, 0))


def qss_matrix_units():
    assert gram(Q) == eye(16)
    for i, j in product(range(4), repeat=2):
        m = unit(4, i, j)
        rho = share(m)
        assert undo(rho) == m
        expected = scale(F(int(i == j), 4), eye(4))
        assert partial_first(rho, 4) == partial_last(rho, 4) == expected
    left, right = set(), set()
    for x, z in product(range(4), repeat=2):
        za, zb = phase_split(z)
        a, b = exact_pauli(4, x, za), exact_pauli(4, x, zb)
        assert scale(4, share(exact_pauli(4, x, z))) == exact_kron(a, b)
        left.add(a)
        right.add(b)
    assert len(left) == len(right) == 16


def transversal_completion():
    # Exhaust every nondegenerate plane in eight bits whose two local
    # projections are injective. Complete by the equations in Appendix B.2.
    planes = {tuple(sorted((x, y, x ^ y))) for x in range(1, 256)
              for y in range(x+1, 256)
              if sym(x, y) and all(z & 15 and z >> 4 for z in (x, y, x ^ y))}
    assert len(planes) > 1000
    for plane in planes:
        a, b = plane[:2]
        left = {0} | {i & 15 for i in plane}
        right = {0} | {i >> 4 for i in plane}
        h = [x for x in range(256) if not sym(a, x) and not sym(b, x)]
        assert len(h) == 64
        u = next(x for x in h if x & 15 not in left and x >> 4 not in right)
        fa = next(v for v in range(1, 16) if not any(dot(v, x) for x in (a, b, u)))
        fb = next(v << 4 for v in range(1, 16)
                  if not any(dot(v << 4, x) for x in (a, b, u)))
        possible = [x for x in h if dot(fa, x) and dot(fb, x)]
        if not any(sym(u, x) for x in possible):
            assert all(sym(u, x) == dot(fa ^ fb, x) for x in h)
            u ^= next(x for x in h if x and x & 15 in left and x >> 4 in right)
        v = next(x for x in possible if sym(u, x))
        space = span((a, b, u, v))
        assert len(space) == 16 and radical((a, b, u, v)) == 0
        assert {x & 15 for x in space} == {x >> 4 for x in space} == set(range(16))
    # Force the exceptional linear system with a two-qubit sharing
    # subspace plus one unused qubit at each lab. Low eight coordinates
    # describe the original space, the top four are the two new qubits.
    plane4 = []
    for x, z in ((1, 0), (2, 0), (0, 1), (0, 2)):
        za, zb = phase_split(z)
        plane4.append((x | (za << 2)) | ((x | (zb << 2)) << 4))
    assert rank(plane4) == 4 and radical(plane4) == 0
    h = [v for v in range(256) if not any(sym(v, y) for y in plane4)]
    assert len(h) == 16
    # Coordinates on the two added qubits are x1,x2,z1,z2.
    # u has x1=x2=1, hence [u,v]=z1+z2 and cannot equal 1 when
    # f(v)=z1=g(v)=z2=1. A kernel vector changes this pairing.
    u = 3 << 8
    def pair12(a, b):
        return sym(a & 255, b & 255) ^ dot(dual8(a >> 8), b >> 8)
    possible = [v | (bits << 8) for v in h for bits in (12, 13, 14, 15)]
    assert not any(pair12(u, v) for v in possible)
    u ^= next(v for v in h if v != 0)
    v = next(v for v in possible if pair12(u, v))
    assert rank(plane4+[u, v]) == 6
    for shift in (0, 4):
        assert rank([((z >> shift) & 15) | ((((z >> 8) >> (shift//4)) & 5) << 4)
                     for z in plane4+[u, v]]) == 6



def return_operators(s):
    # Toy right operation on a lab qubit and a four-level ciphertext.
    # Squared amplitudes for s=0 at (lab, low ciphertext bit) are
    # (1,17,15,17)/25. For s=1 they are the complements.
    nums = ((1, 17), (15, 17))
    parts = {1: (1, 0, 0, 0), 17: (4, 1, 0, 0), 15: (3, 2, 1, 1),
             24: (4, 2, 2, 0), 8: (2, 2, 0, 0), 10: (3, 1, 0, 0)}
    assert all(sum(z*z for z in v) == n for n, v in parts.items())
    out = []
    for t, sign in product(range(4), range(2)):
        def row(i, a):
            c, b = divmod(a, 4)
            mass = nums[c][b % 2]
            w = parts[25-mass if s else mass][t]
            # Apply a controlled shift, measure the lab in the
            # Hadamard basis and use its outcome on the high bit.
            return F(w*(-1)**(sign*c), 5) if i == b ^ c ^ (2*sign) else 0
        out.append(matrix(4, 8, row))
    # Each Kraus matrix still has the common 1/sqrt(2) to be applied.
    return tuple(out)


def correlated_cq_returns():
    # Exact first-stage factorization and depolarizing average only.
    # This test does not exercise the polar correction.
    # Balanced toy: three classical bits versus one bit and two qubits.
    # Alice measures her Bell half in an X-dependent basis, Bob acts
    # jointly on his half and the ciphertext. Both headers can change.
    cx = matrix(4, 4, lambda i, j: int(i == j ^ (j >> 1)))
    table = [mul(cx, exact_kron(exact_pauli(2, a, b), eye(2)))
             for a, b in product(range(2), repeat=2)]
    vs = [return_operators(t) for t in (0, 1)]
    gs = []
    norms = []
    for t, branch in enumerate(vs):
        norm = scale(F(1, 2), plus(*(gram(v) for v in branch)))
        norms.append(norm)
        g = scale(F(1, 4), partial_last(norm, 4))
        sq = ((F(3+t, 5), 0), (0, F(4-t, 5)))
        assert gram(sq) == g and g[0][0] != g[1][1]
        gs.append(sq)
        inv = exact_kron(((1/sq[0][0], 0), (0, 1/sq[1][1])), eye(4))
        continued = [mul(v, inv) for v in branch]
        wnorm = scale(F(1, 8), partial_last(plus(*(gram(v) for v in continued)), 4))
        assert wnorm == eye(2)
        assert all(mul(w, exact_kron(sq, eye(4))) == v
                   for w, v in zip(continued, branch))
    assert plus(*norms) == eye(8)
    assert diff(norms[0], exact_kron(gram(gs[0]), eye(4))) != zero(8, 8)
    rotation = ((F(3, 5), F(4, 5)), (F(-4, 5), F(3, 5)))

    def key(x, y):
        return (x & 3) ^ (3*y if x & 4 else y)

    def encode(a, rho):
        return sandwich(table[a], exact_kron(rho, scale(F(1, 2), eye(2))))

    def decode(a, rho):
        return partial_last(sandwich(trp(table[a]), rho), 2)

    def act(vs0, tau, sigma):
        inp = exact_kron(tau, sigma)
        return scale(F(1, 2), plus(*(sandwich(v, inp) for v in vs0)))

    # First-stage correlations with a fully mixed ciphertext.
    cond = [trace(sandwich(gs[0], outer(column(v)))) for v in rotation]
    assert cond[0] != cond[1] and sum(cond) == 1
    cases = ((0, 0, 0), (1, 1, 1), (4, 1, 0), (7, 0, 1))
    flags = set()
    for x, y, side in cases:
        basis = rotation if x % 2 else eye(2)
        # Unnormalized remote lab from the actual joint Bell state.
        e = outer(column(basis[side]))
        tau = partial_first(sandwich(exact_kron(e, eye(2)), bell(2)), 2)
        assert tau == scale(F(1, 2), e)
        xp = x ^ (3*side)
        for yp in (0, 1):
            flags.add((x == xp and y == yp, side, yp))
            a, j = key(x, y), key(xp, yp)
            inv = exact_kron(((1/gs[yp][0][0], 0), (0, 1/gs[yp][1][1])), eye(4))
            continuation = tuple(mul(v, inv) for v in vs[yp])
            lab = sandwich(gs[yp], tau)
            for i, l in product(range(2), repeat=2):
                rho = unit(2, i, l)
                cipher = encode(a, rho)
                assert decode(a, cipher) == rho
                direct = decode(j, act(vs[yp], tau, cipher))
                staged = decode(j, act(continuation, lab, cipher))
                assert direct == staged
                # The restored independent-key sum factors through the
                # accepting output j even with a coherent lab block.
                avg = scale(F(1, 4), plus(*(encode(u, rho) for u in range(4))))
                dep = scale(F(int(i == l), 4), eye(4))
                assert avg == dep
                assert decode(j, act(continuation, lab, avg)) == decode(
                    j, act(vs[yp], tau, dep))
    assert {v[0] for v in flags} == {True, False}


def nonce_mixing():
    # In this test r is a field word, and the binary pad is (u*r,u*r*v).
    # Verify two-point character bias for all 15 nonzero frequencies.
    words = range(4)
    for r, s in product(words, repeat=2):
        if r == s:
            continue
        tags = Counter((c ^ gm(u, r) ^ (r & 1), c ^ gm(u, s) ^ (s & 1))
                       for c, u in product(words, repeat=2))
        assert len(tags) == 16 and set(tags.values()) == {1}
        for z in range(1, 16):
            total = 0
            for u, v in product(words, repeat=2):
                x = gm(u, r ^ s)
                total += (-1)**dot(z, 4*x+gm(x, v))
            assert abs(total) <= 4
    # Check the operator variance calculation before the pre-nonce
    # pullback, using rectangular 8 by 4 matrices.
    blocks = [matrix(8, 4, lambda i, j: ((7*i+2*j+i*j+r*i+r*r) % 11)-5)
              for r in words]
    avg = scale(F(1, 16), partial_last(plus(*blocks), 4))
    centered = [diff(a, exact_kron(avg, eye(4))) for a in blocks]
    var = []
    for u, v in product(words, repeat=2):
        sh = []
        for r in words:
            x = gm(u, r)
            p = exact_pauli(4, x, gm(x, v))
            sh.append(compose(exact_kron(eye(2), trp(p)), centered[r], p))
        var.append(gram(scale(F(1, 4), plus(*sh))))
    lhs = F(1, 64)*trace(plus(*var))
    rhs = F(1, 16)*sum(trace(gram(a)) for a in centered)
    assert 0 < lhs <= (F(1, 4)+F(3, 4)*F(1, 4))*rhs


def exact_unfold(w):
    # O=2, E=2, I=4, B=2. I* is last and sqrt(dim I)=2.
    return matrix(4, 8, lambda oe, bi: 2*w[4*oe+bi % 4][bi//4])


def joint_test(h, n):
    # H on the outside qubits and identity on the intervening register.
    return matrix(4*n, 4*n, lambda i, j:
                  h[2*(i//(2*n))+i % 2][2*(j//(2*n))+j % 2]
                  if (i//2) % n == (j//2) % n else 0)


def signed_channel():
    # Two orthogonal rational environment directions. V has both pieces.
    u = column([F(1, 2), 0, F(1, 2), 0, 0, F(1, 2), 0, F(1, 2)])
    v = column([F(1, 2), 0, -F(1, 2), 0, 0, F(1, 2), 0, -F(1, 2)])
    assert gram(u) == gram(v) == ((1,),) and mul(trp(u), v) == ((0,),)
    wb = scale(F(4, 5), exact_pauli(2, 1, 1))
    wl, wx = exact_kron(wb, v), exact_kron(scale(F(3, 5), eye(2)), u)
    w = plus(wl, wx)
    assert gram(w) == eye(2)
    m0 = plus(outer(w[:8]), outer(w[8:]))
    assert m0 == plus(scale(F(18, 25), outer(u)), scale(F(32, 25), outer(v)))
    p0 = outer(v)
    assert mul(exact_kron(eye(2), p0), w) == wl
    assert psd2(diff(partial_last(m0, 4), partial_last(p0, 4)))
    big_u = matrix(2, 4, lambda e, i: 2*v[4*e+i][0])
    assert outer(big_u) == scale(4, partial_last(p0, 4))
    vl = exact_unfold(wl)
    assert vl == mul(exact_kron(eye(2), big_u), exact_kron(wb, eye(4)))
    assert partial_last(gram(exact_unfold(w)), 4) == scale(4, eye(2))
    # Compare the signed difference on every entry of the joint B,M,R operator, with
    # coherent and diagonal H, and a nonconstant channel M -> I.
    enc = matrix(4, 2, lambda i, j: int(i == j))
    tests = (bell(2), unit(4, 1, 1), eye(4))
    nonzero = False
    for h, w2 in product(tests, (w, wl, wx)):
        v2 = exact_unfold(w2)
        left = mul(vl, exact_kron(eye(2), enc))
        right = mul(v2, exact_kron(eye(2), enc))
        real = compose(exact_kron(trp(left), eye(2)), joint_test(h, 2),
                       exact_kron(right, eye(2)))
        unweighted = compose(exact_kron(trp(wl), eye(2)), joint_test(h, 8),
                             exact_kron(w2, eye(2)))
        ideal = matrix(8, 8, lambda i, j:
                       unweighted[(i//4)*2+i % 2][(j//4)*2+j % 2]
                       if (i//2) % 2 == (j//2) % 2 else 0)
        a = mul(exact_kron(eye(2), trp(big_u)), v2)
        ky = exact_kron(eye(2), enc)
        dk = diff(compose(trp(ky), a, ky),
                  exact_kron(scale(F(1, 4), partial_last(a, 4)), eye(2)))
        rhs = compose(exact_kron(trp(wb), eye(4)), joint_test(h, 2), exact_kron(dk, eye(2)))
        assert diff(real, ideal) == rhs
        if w2 == wx and h == bell(2):
            nonzero = trace(gram(rhs)) > 0
    assert nonzero


def noncommuting_hash():
    # Effect M in two cases. The separate numerical test also constructs F.
    p = unit(2, 0, 0)
    r = outer(column([F(3, 5), F(4, 5)]))
    assert mul(p, r) != mul(r, p)
    tau = F(1, 8)
    for collide in (False, True):
        s = plus(p, r) if collide else p
        ((a, b), (c, d)) = plus(s, scale(tau, eye(2)))
        inv = scale(1/(a*d-b*c), ((d, -b), (-c, a)))
        m = mul(s, inv)
        assert m == diff(eye(2), scale(tau, inv))
        assert psd2(m) and psd2(diff(eye(2), m))
        assert psd2(diff(m, scale(1/(1+tau), p)))
        if collide:
            assert mul(m, p) != mul(p, m)
            assert psd2(diff(scale(1/tau, s), m))
    # The mixed-band estimate can be sharp up to its dyadic factor.
    for gap in (2, 6, 24, 80):
        x = F(1, 2**(gap//2))
        a = scale(F(1, 2), outer(column([1, x])))
        assert psd2(diff(((1, 0), (0, x*x)), a))
        assert abs(a[0][1]) == x/2



def span(rows):
    result = {0}
    for r in rows:
        result.update([a ^ r for a in result])
    return result


def rank(rows):
    pivots = {}
    for r in rows:
        while r:
            i = r.bit_length()
            if i not in pivots:
                pivots[i] = r
                break
            r ^= pivots[i]
    return len(pivots)


def dual8(x):
    return ((x & 51) << 2) | ((x & 204) >> 2)


def sym(x, y):
    return dot(dual8(x), y)


def radical(rows):
    rows = tuple(rows)
    a = [sum(sym(x, y) << i for i, y in enumerate(rows)) for x in rows]
    return rank(rows)-rank(a)


def batch_rank():
    # Two sides of two qubits each. Test the radical update for dependent
    # and independent batches, including a sequence with repeated rows.
    groups = [(1, 2, 4, 8), (1, 2, 16, 32), (15, 3, 19, 4), (0, 1, 1, 2)]
    for old in groups:
        z = [a for a in span(old) if all(not sym(a, x) for x in old)]
        v = rank(z)
        assert v == radical(old)
        for a, b in product(range(0, 256, 7), range(0, 256, 9)):
            extra = (a, b)
            r = rank([sum(sym(x, y) << i for i, y in enumerate(z))
                      for x in extra])
            assert radical(old+extra) <= v+2-2*r
            assert radical(old+extra) == radical(
                x for x in range(256) if all(not sym(x, y) for y in old+extra))
    for k in range(2, 257, 2):
        n = 2*k
        previous = None
        steps = 0
        while n:
            batch = (n+1)//2
            if previous is not None:
                assert previous <= 2*batch+1
            previous = batch
            n -= batch
            steps += 1
        assert previous == 1 and steps == (2*k).bit_length()


def solve_system(a, rhs):
    mat = [list(map(F, row)) + [F(v)] for row, v in zip(a, rhs)]
    for i in range(len(mat)):
        j = next(j for j in range(i, len(mat)) if mat[j][i])
        mat[i], mat[j] = mat[j], mat[i]
        divisor = mat[i][i]
        mat[i] = [x / divisor for x in mat[i]]
        for j in range(len(mat)):
            if j != i:
                w = mat[j][i]
                mat[j] = [x-w*y for x, y in zip(mat[j], mat[i])]
    return [row[-1] for row in mat]


def resolvent(r, s, t):
    # In matrix coordinates w=Y sqrt(R), solve S Y + t Y R = R.
    d = len(r)
    a = matrix(d*d, d*d, lambda u, v:
               s[u//d][v//d]*(u % d == v % d) +
               t*r[v % d][u % d]*(u//d == v//d))
    y = solve_system(a, [x for row in r for x in row])
    y = matrix(d, d, lambda i, j: y[i*d+j])
    assert plus(mul(s, y), scale(t, mul(y, r))) == r
    return y


def noncommuting_resolvent():
    # A classical bit with a qubit side register and a classical flag.
    # Each full bit/flag block is strictly positive.
    r = [[((5, 2), (2, 1)), ((2, -1), (-1, 3))],
         [((1, 1), (1, 4)), ((4, 1), (1, 2))]]
    s = [plus(r[0][i], r[1][i]) for i in range(2)]
    assert mul(s[0], r[0][0]) != mul(r[0][0], s[0])
    for t, bit in product((F(1, 11), F(1), F(17, 3)), range(2)):
        joint = r[bit]
        r0, s0 = plus(*joint), plus(*s)
        coarse = resolvent(r0, s0, t)
        fine = [resolvent(x, y, t) for x, y in zip(joint, s)]
        gap = sum(trace(mul(x, w)) for x, w in zip(joint, fine))
        gap -= trace(mul(r0, coarse))
        delta = [diff(w, coarse) for w in fine]
        square = sum(trace(mul(x, gram(z))) for x, z in zip(joint, delta))
        energy = sum(trace(mul(y, outer(z))) for y, z in zip(s, delta))
        assert gap == energy + t*square and gap > t*square > 0


def cyclic_comparison():
    # The averaging operator for four nonzero shifts on five blocks
    # is -I/4 on the zero-mean subspace. Test the stated variance cost.
    for x in product((0, 1), repeat=5):
        for y in product((-1, 0, 1), repeat=5):
            total = sum(x)+sum(y)
            var = sum(a*a for a in x+y) - F(total*total, 10)
            edges = sum((x[i]-y[(i+s) % 5])**2
                        for s in range(1, 5) for i in range(5))
            assert var <= 2*F(edges, 4)
    # Each mixed pair of prefix and suffix children is invertible.
    for cut in range(6):
        mask = (1 << cut)-1
        pairs = {((x & mask) | (y & ~mask), (x & ~mask) | (y & mask))
                 for x, y in product(range(32), repeat=2)}
        assert len(pairs) == 1024


def pauli_fourier():
    # Z has two classical blocks, a qubit and a noncommuting side.
    blocks = [gram(matrix(5, 4, lambda i, j:
                          (i*i + 3*j + i*j + a*j*j + 3*a*i) % 9 - 4))
              for a in (0, 1)]
    side = eye(2)
    values = {}
    for u, x, z in product(range(2), repeat=3):
        p = exact_kron(exact_pauli(2, x, z), side)
        y = partial_first(mul(p, plus(blocks[0], scale((-1)**u, blocks[1]))), 2)
        values[u, x, z] = trace(gram(y))
    assert sum(values.values()) == 4*sum(trace(gram(z)) for z in blocks)
    for c, i, j in product(range(2), repeat=3):
        p = exact_kron(exact_pauli(2, i, j), side)
        lhs = sum((-1)**(u*c+x*j+z*i)*v for (u, x, z), v in values.items())
        rhs = 4*sum(trace(mul(blocks[a], sandwich(p, blocks[a ^ c])))
                    for a in (0, 1))
        assert lhs == rhs >= 0
    mu = F(sum(values.values()), 8)
    for w in values:
        # Uniform on seven labels is 1/7-biased.
        assert F(sum(values.values())-values[w], 7) <= mu+F(values[0, 0, 0], 7)


def coherent_alternatives():
    # Track diagonal rephasing on coherent word blocks, including signs.
    rows = [exact_pauli(2, x, z) for x, z in ((1, 0), (0, 1), (1, 1), (1, 0))]
    state = gram(((1, 3, 5, -2), (2, -1, 0, 2), (3, 2, 1, 4)))
    def word(idx):
        op = eye(2)
        for j, v in enumerate(rows):
            if idx >> j & 1:
                op = mul(v, op)
        return op
    ops = [word(i) for i in range(16)]
    for new in rows[:3]:
        def corner(x, y):
            return partial_first(compose(exact_kron(mul(new, ops[x]), eye(2)),
                                         state, exact_kron(trp(ops[y]), eye(2))), 2)
        for mask in (3, 5, 10, 12):
            selected = [x for x in range(16) if x & mask == x]
            for fixed in range(16):
                if fixed & mask:
                    continue
                phases = {}
                u = ops[fixed]
                sign = 1 if sandwich(trp(u), new) == new else -1
                for x in selected:
                    z = mul(u, ops[x])
                    phases[x] = 1 if ops[x ^ fixed] == z else -1
                    assert ops[x ^ fixed] == scale(phases[x], z)
                for x, y in product(selected, repeat=2):
                    assert corner(x ^ fixed, y ^ fixed) == scale(
                        sign*phases[x]*phases[y], corner(x, y))


def matrix_algebra_copy():
    # The coherent control register with the full unitary error basis
    # becomes a mixed qubit times Z after a matrix-unit basis change.
    for i, j in product(range(4), repeat=2):
        z = unit(4, i, j)
        basis = [exact_pauli(2, x, p) for x, p in product(range(2), repeat=2)]
        def block(a, b):
            return partial_first(compose(exact_kron(a, eye(2)), z,
                                         exact_kron(trp(b), eye(2))), 2)
        blocks = [[block(a, b) for b in basis] for a in basis]
        jmat = matrix(8, 8, lambda x, y:
                      blocks[x//2][y//2][x % 2][y % 2]*F(1, 4))
        t = matrix(4, 4, lambda x, y: basis[y][x//2][x % 2])
        assert gram(t) == scale(2, eye(4))
        assert scale(F(1, 2), sandwich(exact_kron(t, eye(2)), jmat)) == exact_kron(
            scale(F(1, 2), eye(2)), z)


def shifted_projection():
    # Two physical qubits. Both the mask and the checks use the same
    # two-bit word. Compare direct conjugation and the kernel projection.
    def checkrow(a):
        return sum((gm(a, 1 << j) & 1) << j for j in range(2))
    for a, b in product(range(4), repeat=2):
        assert checkrow(a ^ b) == checkrow(a) ^ checkrow(b)
        if a != b:
            assert Counter(gm(c, a ^ b) & 1 for c in range(4)) == {0: 2, 1: 2}
    dims = set()
    for l in range(4):
        pads = [(a ^ ((l & 1)*checkrow(a)),
                 gm(2, a) ^ ((l >> 1)*checkrow(a))) for a in range(4)]
        survivors = []
        for x, z in product(range(4), repeat=2):
            ok = all(dot(u, z) == dot(v, x) for u, v in pads)
            if ok:
                survivors.append((x, z))
            p = exact_pauli(4, x, z)
            twirl = plus(*(sandwich(exact_pauli(4, u, v), p) for u, v in pads))
            assert twirl == scale(4*int(ok), p)
        assert len(survivors) == 2**(4-rank([4*u+v for u, v in pads]))
        dims.add(len(survivors))
        for i, j in product(range(4), repeat=2):
            m = unit(4, i, j)
            direct = plus(*(sandwich(exact_pauli(4, u, v), m) for u, v in pads))
            proj = plus(*(scale(trace(mul(trp(exact_pauli(4, x, z)), m)),
                                exact_pauli(4, x, z)) for x, z in survivors))
            assert direct == proj
    assert dims == {4}


def prefix_bands():
    # The band multiplicity bounds and two noncommuting prefix cuts.
    p = unit(2, 0, 0)
    q = outer(column([F(3, 5), F(4, 5)]))
    assert mul(p, q) != mul(q, p)
    for first in (p, diff(eye(2), p)):
        for second in (q, diff(eye(2), q)):
            mass = scale(F(1, 8), eye(2))
            # Explicit order matters in the prefix telescoping formula.
            left = diff(eye(2), first)
            mid = mul(first, diff(eye(2), second))
            last = mul(first, second)
            assert plus(left, mid, last) == eye(2)
            assert sandwich(first, second) != sandwich(second, first)
            assert psd2(diff(scale(F(1, 8), first), sandwich(last, mass)))
            assert trace(sandwich(last, mass)) <= F(1, 8)*trace(second)
    # Prefix order bounds with Q0=2, tau=1, and spectral cuts 1/4,1/8.
    # Child weights start at 3/16 and become 7/32 before the child cut.
    flip = ((1, 0), (0, -1))
    q2 = sandwich(flip, q)
    data = {0: scale(F(3, 16), q), 1: scale(F(3, 16), q2)}
    parent = plus(*data.values())
    assert parent[0][1] == 0
    # Scale so that the parent has one eigenvalue on each side of 1/4.
    data = {a: scale(F(7, 6), b) for a, b in data.items()}
    parent = plus(*data.values())
    assert parent[0][0] < F(1, 4) < parent[1][1]
    d1 = unit(2, 1, 1)
    assert trace(parent) < F(1, 2)
    for bit, d2 in enumerate((q, q2)):
        # Preserve the spectrum while rotating the first basis for bit 1.
        u = exact_pauli(2, bit, 0)
        dx = sandwich(u, d1)
        assert psd2(diff(scale(F(1, 4), eye(2)),
                         sandwich(diff(eye(2), dx), sandwich(u, parent))))
        assert trace(data[bit]) > F(1, 8)
        assert sandwich(diff(eye(2), d2), data[bit]) == zero(2, 2)
        assert gram(dx) == dx
    # A projection compressed to one direction can have arbitrarily
    # small positive spectrum. The band factor compensates the rank.
    for a in range(0, 80, 2):
        v = F(1, 2**a)
        assert 2**a*v == 1 and 2**(a+1)*v == 2
        for b0 in range(6):
            q0 = 3
            bound = q0 * 2**(a+1+b0)
            assert F(2**(1+b0), bound) == v/q0


def transpose_cipher():
    # Exact evaluation of the two routes to a normalized channel state.
    # A nonsymmetric orthogonal rotation ensures transpose order matters.
    rot = ((F(3, 5), F(-4, 5)), (F(4, 5), F(3, 5)))
    cx = matrix(4, 4, lambda i, j: int(i == (j ^ (j >> 1))))
    u = mul(exact_kron(rot, eye(2)), cx)
    c = mul(cx, exact_kron(eye(2), rot))
    mixed = scale(F(1, 2), eye(2))
    base = partial_last(sandwich(exact_kron(eye(4), c), bell(4)), 2)
    assert partial_last(base, 2) == scale(F(1, 4), eye(4))
    assert trace(gram(base)) == F(1, 2)
    for a in range(4):
        enc = mul(exact_pauli(4, gm(2, a), a), u)
        forward = partial_last(sandwich(exact_kron(eye(2), mul(c, enc)),
                                        exact_kron(bell(2), mixed)), 2)
        copy = sandwich(exact_kron(trp(enc), eye(2)), base)
        # The auxiliary qubit in the copy is the middle qubit.
        reverse = matrix(4, 4, lambda x, y:
                         sum(copy[4*(x//2)+2*j+x%2][4*(y//2)+2*j+y%2]
                             for j in (0, 1)))
        assert forward == reverse and trace(reverse) == 1


def tracial_extension():
    # The dephasing algebra on the first qubit with multiplicity two.
    # The corrected reference state depends on its classical sector.
    r = [column([F(3, 5), F(4, 5)]), column([F(5, 13), F(-12, 13)])]
    mixed = scale(F(1, 2), eye(2))
    blocks = [exact_kron(unit(2, j, j), mixed) for j in (0, 1)]
    def project_copy(z):
        return scale(F(1, 8), plus(*(sandwich(exact_kron(exact_pauli(4, x, p), eye(4)), z)
                                     for x in (0, 1) for p in range(4))))
    projected = project_copy(bell(4))
    assert projected == scale(F(1, 2), plus(*(exact_kron(v, v) for v in blocks)))
    kraus = [mul(r[j//2], matrix(1, 4, lambda a, b: int(b == j))) for j in range(4)]
    assert plus(*(gram(v) for v in kraus)) == eye(4)
    extended = plus(*(sandwich(exact_kron(eye(4), k), projected) for k in kraus))
    assert extended == scale(F(1, 2), plus(*(exact_kron(blocks[i], outer(r[i]))
                                               for i in (0, 1))))
    assert partial_last(extended, 2) == scale(F(1, 4), eye(4))


def lengths_and_exponents():
    # Arithmetic with asymptotically separated scales, not a minimum
    # blocklength claim. Polylog constants and the fixed depth are
    # intentionally excluded from this exponent check.
    for i in (8, 11, 19, 37):
        p = 1 << i
        n = p**1000
        for divisor in (128, 1000, 50000):
            x = F(1, divisor)
            r = int((1-4*x)*n)
            k = int((F(3, 4)-x)*r)
            j = 1 << ((int(x*n/64)-1).bit_length())
            if j < x*n/64:
                j *= 2
            e = int(x*n/16)
            lam = x/4096
            r1 = int(lam*n/1024)
            gamma = lam/(2**22)
            f = p**300*n.bit_length()
            h = p**32
            m = p**100
            assert r+e+f+3*j+3*h+6*m+m*m <= (1-3*x)*n
            assert r+j+3*h+2*m+p**36 <= n
            assert e+f+3*j+3*h+6*m+m*m+4*x*n/100 < x*n
            assert 4*k-3*r+p**120 < -x*n and 2*h < p**100//5
            assert 2*k-r+p**120+n.bit_length()*p**100 < k-x*n
            assert F(k, 2*n) > F(3, 8)-10*x
            assert e > 2*lam*n and 10*r1 < lam*n/4
            assert 8*gamma*(r+n//p**12) <= r1//2
            assert 2*p**36 < p**100//10
    for r in range(1, 100):
        for k in range(1, r+1):
            assert (2*k-r <= 2*(r-k)) == (4*k <= 3*r)


def rational_tests():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    checks = (noncommuting_resolvent, cyclic_comparison, pauli_fourier,
              coherent_alternatives, matrix_algebra_copy, shifted_projection,
              batch_rank, prefix_bands, nonce_mixing, signed_channel,
              transpose_cipher, tracial_extension, qss_matrix_units,
              transversal_completion,
              noncommuting_hash, correlated_cq_returns, lengths_and_exponents)
    for test in checks:
        test()
        print("PASS", test.__name__)
    print("PASS %d/%d finite checks" % (len(checks), len(checks)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    numerical_tests()
    rational_tests()
    print("All finite checks passed.")
