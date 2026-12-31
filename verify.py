#!/usr/bin/env python3
"""Finite regression tests for split-state capacities, interactive codes and the six-query construction.

Run python3 -I -B -W error verify.py. Python 3.9+, standard library only.
No file, network, or environment inputs. Checks of individual identities and
small examples do not certify the asymptotic or operator-algebraic theorems.
"""
import cmath
import itertools
import math
import operator
import random
from collections import Counter
from fractions import Fraction, Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import ceil, comb, isqrt, log2, sqrt


def check(ok, message):
    if not ok:
        raise AssertionError(message)


# Small dense tensors for the numerical fixtures. Row-major order throughout.
def indices(shape):
    return product(*(range(n) for n in shape))


def strides(shape):
    return tuple(math.prod(shape[i+1:]) for i in range(len(shape)))


def broadcast(*shapes):
    dims = []
    for lengths in itertools.zip_longest(*(s[::-1] for s in shapes), fillvalue=1):
        n = max(lengths)
        check(all(x in (1, n) for x in lengths), "broadcast dimensions")
        dims.append(n)
    return tuple(reversed(dims))


def offsets(shape, target):
    if shape == target:
        return range(math.prod(shape))
    steps = [s if n != 1 else 0 for s, n in zip(strides(shape), shape)]
    return (
        sum(map(operator.mul, pos[len(target)-len(shape):], steps))
        for pos in indices(target))


class Tensor:
    def __init__(self, flat, shape):
        self.data = list(flat)
        self.shape = tuple(shape)
        check(len(self.data) == math.prod(shape), "tensor shape")

    def reshape(self, *shape):
        if isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        if -1 in shape:
            shape = tuple(-len(self.data)//math.prod(shape) if n == -1 else n
                          for n in shape)
        return Tensor(self.data, shape)

    def __len__(self):
        return self.shape[0]

    def __iter__(self):
        if len(self.shape) == 1:
            yield from self.data
        else:
            step = math.prod(self.shape[1:])
            for i in range(0, len(self.data), step):
                yield Tensor(self.data[i:i+step], self.shape[1:])

    def selection(self, key):
        key = key if isinstance(key, tuple) else (key,)
        dims, axes = [], []
        count = 0
        for k in key + (slice(None),)*(len(self.shape)-sum(x is not None for x in key)):
            if k is None:
                dims.append(1)
                axes.append((0,))
                continue
            n, s = self.shape[count], strides(self.shape)[count]
            count += 1
            if isinstance(k, int):
                check(-n <= k < n, "index range")
                axes.append(((k % n)*s,))
            else:
                if isinstance(k, slice):
                    vals = range(n)[k]
                else:
                    check(k.shape == (n,), "mask dimension")
                    vals = [j for j, bit in enumerate(k) if bit]
                dims.append(len(vals))
                axes.append(tuple(i*s for i in vals))
        return tuple(dims), map(sum, product(*axes))

    def __getitem__(self, key):
        dims, spots = self.selection(key)
        if not dims:
            return self.data[next(spots)]
        return Tensor((self.data[i] for i in spots), dims)

    def __setitem__(self, key, x):
        dims, spots = self.selection(key)
        v = array(x)
        check(v.shape == dims, "assignment dimensions")
        for i, z in zip(spots, v.data):
            self.data[i] = z

    def transpose(self, *perm):
        if not perm:
            perm = tuple(reversed(range(len(self.shape))))
        axes = [range(0, s*n, s) for s, n in zip(strides(self.shape), self.shape)]
        return Tensor((self.data[sum(p)] for p in product(*(axes[i] for i in perm))),
                      tuple(self.shape[i] for i in perm))

    T = property(transpose)

    def swapaxes(self, i, j):
        perm = list(range(len(self.shape)))
        perm[i], perm[j] = perm[j], perm[i]
        return self.transpose(*perm)

    def conj(self):
        return self.map(lambda a: a.conjugate())

    def sum(self):
        return sum(self.data)

    def mean(self, axis=None):
        if axis is None:
            return self.sum()/len(self.data)
        if isinstance(axis, tuple):
            x = self
            for i in sorted(axis, reverse=True):
                x = x.mean(i)
            return x
        y = self.transpose(axis, *(i for i in range(len(self.shape)) if i != axis))
        return sum(y)/len(y)

    def map(self, fun):
        return Tensor(map(fun, self.data), self.shape)

    def apply(self, b, fun):
        if not isinstance(b, Tensor):
            return self.map(lambda x: fun(x, b))
        if self.shape == b.shape:
            return Tensor(map(fun, self.data, b.data), self.shape)
        shape = broadcast(self.shape, b.shape)
        return Tensor((fun(self.data[i], b.data[j]) for i, j in zip(
            offsets(self.shape, shape), offsets(b.shape, shape))), shape)

    def __add__(self, b): return self.apply(b, operator.add)
    def __neg__(self): return self.map(operator.neg)
    def __sub__(self, b): return self.apply(b, operator.sub)
    def __rsub__(self, b): return -self + b
    def __mul__(self, b): return self.apply(b, operator.mul)
    def __truediv__(self, b): return self.apply(b, operator.truediv)
    def __rtruediv__(self, b): return self.map(lambda a: b/a)
    def __pow__(self, b): return self.apply(b, operator.pow)
    def __gt__(self, b): return self.apply(b, operator.gt)
    def __le__(self, b): return self.apply(b, operator.le)
    def __mod__(self, b): return self.apply(b, operator.mod)
    def __abs__(self): return self.map(abs)
    __radd__ = __add__
    __rmul__ = __mul__

    def __matmul__(self, other):
        a, b = self, other
        if len(a.shape) == 1:
            return (a.reshape(1, -1) @ b).reshape(b.shape[:-2]+(b.shape[-1],))
        if len(b.shape) == 1:
            return (a @ b.reshape(-1, 1)).reshape(a.shape[:-1])
        m, k = a.shape[-2:]
        h, n = b.shape[-2:]
        check(k == h, "matrix product")
        batch = broadcast(a.shape[:-2], b.shape[:-2])
        y = b.swapaxes(-1, -2).data
        vals = []
        for i, j in zip(offsets(a.shape[:-2], batch), offsets(b.shape[:-2], batch)):
            cols = [y[t:t+k] for t in range(j*h*n, (j+1)*h*n, k)]
            for s in range(i*m*k, (i+1)*m*k, k):
                row = a.data[s:s+k]
                vals.extend(sum(map(operator.mul, row, col)) for col in cols)
        return Tensor(vals, batch+(m, n))


def array(x):
    if isinstance(x, Tensor):
        return x
    if not isinstance(x, (list, tuple, range)):
        return Tensor([x], ())
    items = list(map(array, x))
    check(all(a.shape == items[0].shape for a in items), "ragged array")
    return Tensor(itertools.chain.from_iterable(a.data for a in items),
                  (len(items),)+items[0].shape)


def zeros(shape):
    return Tensor([0]*math.prod(shape), shape)


def eye(n):
    return Tensor((int(i == j) for i in range(n) for j in range(n)), (n, n))


def diag(xs):
    return eye(len(xs))*array(xs)


def join(seq, axis=0):
    if axis:
        return join([a.swapaxes(0, axis) for a in seq]).swapaxes(0, axis)
    check(all(a.shape[1:] == seq[0].shape[1:] for a in seq), "stack shape")
    return Tensor(itertools.chain.from_iterable(a.data for a in seq),
                  (sum(map(len, seq)),)+seq[0].shape[1:])


def block(rows):
    return join([join(row, 1) for row in rows])


def kron(a, b):
    m, n = a.shape
    r, s = b.shape
    return Tensor((u*v for row in a for line in b for u in row for v in line),
                  (m*r, n*s))


def contract(pattern, *args):
    """Explicit Einstein contraction. Repeated labels share one index."""
    src, out = pattern.split("->")
    names = src.split(",")
    check(len(names) == len(args), "operand count")
    sizes = {}
    for labels, arg in zip(names, args):
        check(len(labels) == len(arg.shape), "operand axes "+pattern)
        for l, n in zip(labels, arg.shape):
            check(sizes.setdefault(l, n) == n, "index dimensions "+pattern)
    summed = ''.join(l for l in sizes if l not in out)
    dims = tuple(sizes[l] for l in out)
    steps = [dict.fromkeys(sizes, 0) for _ in args]
    for d, labels, arg in zip(steps, names, args):
        for l, step in zip(labels, strides(arg.shape)):
            d[l] += step
    def spots(labels):
        for ix in indices(tuple(sizes[l] for l in labels)):
            yield tuple(sum(d[l]*j for l, j in zip(labels, ix)) for d in steps)
    inner = list(spots(summed))
    raw = [a.data for a in args]
    data = []
    for off in spots(out):
        if len(raw) == 2:
            x, y = raw
            a, b = off
            val = sum(x[a+i]*y[b+j] for i, j in inner)
        elif len(raw) == 1:
            val = sum(raw[0][off[0]+i] for i, in inner)
        else:
            val = sum(math.prod(t[u+v] for t, u, v in zip(raw, off, row))
                      for row in inner)
        data.append(val)
    return Tensor(data, dims) if dims else data[0]


def trace(x, axis1=0, axis2=1):
    letters = list("abcdefghijk"[:len(x.shape)])
    letters[axis2] = letters[axis1]
    return contract("".join(letters)+"->"+"".join(l for i, l in enumerate(letters)
                                                   if i not in (axis1, axis2)), x)


def dag(x):
    return x.conj().T


def vdot(a, b):
    check(a.shape == b.shape, "inner product shape")
    return sum(x.conjugate()*y for x, y in zip(a.data, b.data))


def frob(x):
    return sqrt(sum(abs(z)**2 for z in x.data))


def gauss(rng, *shape):
    return Tensor((complex(rng.gauss(0, 1), rng.gauss(0, 1))
                   for _ in range(math.prod(shape))), shape)


def orthogonalize(a, tol=1e-11):
    """Twice reorthogonalized Gram-Schmidt, with dependent columns dropped."""
    cols = []
    for v in a.T:
        for _ in range(2):
            for u in cols:
                v = v - u*vdot(u, v)
        s = frob(v)
        if s > tol:
            cols.append(v/s)
    return array(cols).T


def eigh(mat):
    """Cyclic complex Jacobi for the small Hermitian test matrices."""
    n = len(mat)
    check(mat.shape == (n, n), "eigensystem dimensions")
    check(frob(mat-dag(mat)) <= 1e-9*max(1, frob(mat)), "non-Hermitian input")
    a = [row.data for row in mat]
    u = [row.data for row in eye(n)]
    threshold = 2e-15*max(1, frob(mat))
    for _ in range(80):
        changed = False
        for i, j in combinations(range(n), 2):
            z = a[i][j]
            if abs(z) <= threshold:
                continue
            changed = True
            p, q = a[i][i].real, a[j][j].real
            tau = (q-p)/(2*abs(z))
            t = math.copysign(1, tau)/(abs(tau)+math.hypot(tau, 1))
            c = 1/sqrt(1+t*t)
            s = c*t*z/abs(z)
            for l in range(n):
                x, y = u[l][i], u[l][j]
                u[l][i], u[l][j] = c*x-s.conjugate()*y, s*x+c*y
                if l == i or l == j:
                    continue
                x, y = a[l][i], a[l][j]
                a[l][i], a[l][j] = c*x-s.conjugate()*y, s*x+c*y
                a[i][l], a[j][l] = a[l][i].conjugate(), a[l][j].conjugate()
            a[i][i], a[j][j] = p-t*abs(z), q+t*abs(z)
            a[i][j] = a[j][i] = 0
        if not changed:
            break
    else:
        raise ArithmeticError("Jacobi iteration did not converge")
    order = sorted(range(n), key=lambda i: a[i][i].real)
    vals = array([a[i][i].real for i in order])
    vecs = array([[row[j] for j in order] for row in u])
    check(frob(mat@vecs-vecs*vals) < 2e-11*max(1, frob(mat)), "eigen residual")
    return vals, vecs


def eigenvalues(x):
    return eigh(x)[0]


def spectral_function(a, f):
    e, u = eigh((a+dag(a))/2)
    return (u*e.map(f))@dag(u)


def inverse(a):
    return spectral_function(a, lambda x: 1/x)


def singular(a):
    # Use Hermitian dilation for rank-deficient trace norms. Gram squaring
    # could turn a null singular value into a spurious term of size 1e-8.
    if a.shape[0] == a.shape[1] and frob(a-dag(a)) < 1e-12:
        return abs(eigenvalues(a))
    m, n = a.shape
    vals = eigenvalues(block([[zeros((m, m)), a], [dag(a), zeros((n, n))]]))
    return vals[-min(m, n):]


def op(a):
    gram = dag(a)@a if a.shape[0] >= a.shape[1] else a@dag(a)
    return sqrt(max(0, max(eigenvalues(gram))))


def tn(a):
    return singular(a).sum()


def close(a, b, label="identity", tol=2e-10):
    err = max(abs(z) for z in (array(a)-array(b)).data)
    check(err <= tol, f"{label}, max residual {err:.5g}")


def channel_tests():
    rng = random.Random(658377)
    TOL = 2e-10
    I = eye
    near = close
    vec = lambda x: x.reshape(-1)
    herm = lambda a: (a + dag(a)) / 2
    pauli = (I(2), array([[0, 1], [1, 0]]), diag([1, -1]),
             array([[0, -1j], [1j, 0]]))
    def psd(a, label="PSD"):
        near(a, dag(a), label + " Hermiticity")
        minimum = eigenvalues(a)[0]
        check(minimum >= -TOL, f"{label}, minimum {minimum}")

    def spectral(a, f):
        return spectral_function(a, f)

    def root(a):
        psd(a)
        return spectral(a, lambda x: sqrt(max(x, 0)))

    def proj(a, cutoff):
        return spectral(a, lambda x: x > cutoff)

    def random_array(*shape):
        return gauss(rng, *shape)

    def iso(m, n):
        return orthogonalize(random_array(m, n))

    def density(n):
        a = random_array(n, n)
        a = a @ dag(a)
        return a / trace(a).real

    def channel_block(d):
        # V[t,r,output lab,i,input lab] gives the entire Heisenberg block.
        v = iso(4*d, 2*d).reshape(2, 2, d, 2, d)
        return contract("traix,tsajy->risjxy", v.conj(), v).reshape(4, 4, d, d)

    def choi_check(c):
        d = c.shape[-1]
        full = c.transpose(0, 2, 1, 3).reshape(4*d, 4*d)
        psd(full, "local Choi matrix")
        near(c[:2, :2] + c[2:, 2:], contract("ij,xy->ijxy", I(2), I(d)),
             "local trace preservation")
        # Factor after the UCP step. This represents a fresh dilation.
        v = root(full).reshape(4*d, 2, 2, d)
        near(contract("trix,tsjy->risjxy", v.conj(), v).reshape(c.shape), c)
        near(dag(v.reshape(8*d, 2*d)) @ v.reshape(8*d, 2*d), I(2*d))

    def joint(a, b, psi):
        # psi has coordinates (Bob, Alice). Outputs are in Choi order
        # (out Alice, out Bob, in Alice, in Bob), followed by the same bra indices.
        c = contract("xy,ijyv,klxu,uv->ikjl", psi.conj(), a, b, psi)
        c = c.reshape((2,)*8).transpose(0, 2, 1, 3, 4, 6, 5, 7).reshape(16, 16)
        psd(c, "joint Choi block")
        near(contract("riri->", c.reshape(4, 4, 4, 4)), 4)
        near(trace(c.reshape(4, 4, 4, 4), axis1=0, axis2=2), I(4))
        return c

    def test_blocks():
        d = 3
        a, b = channel_block(d), channel_block(d)
        u, w = iso(d, d), iso(d, d)
        spectrum = diag([sqrt(x) for x in (0.69, 0.31, 0.0)])
        psi = u @ spectrum @ w.T
        t = u @ spectrum @ dag(u)
        # Two independent finite periodic averages, each on its own algebra.
        # The convergence theorem for modular clocks is analytic.
        def average(c, ranks):
            f = iso(d, d)
            z = f @ diag([cmath.exp(2j*math.pi*r/3) for r in ranks]) @ dag(f)
            def step(x):
                return sum(([I(d), z, z@z][k]) @ x @
                           dag([I(d), z, z@z][k]) for k in range(3))/3
            result = step(c)
            near(step(result), result, "conditional expectation idempotence")
            check(frob(c-result) > 0.01, "trivial clock test")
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
        ext[:2, :2] += contract("ij,xy->ijxy", I(2), I(d)-f@dag(f))
        choi_check(ext)
        near(joint(ext, bb, t), averaged, "standard-form extension")
        for i, j, k, l in itertools.product(range(4), repeat=4):
            x, y = ext[i, j].T, bb[k, l]
            left, right = kron(y, I(d)), kron(I(d), x.T)
            near(left @ right, right @ left, "cross commutation")
            near(trace(dag(t) @ y @ t @ x),
                 vdot(vec(psi), kron(y, aa[i, j]) @ vec(psi)), "Tomita pairing")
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
        near(frob(left(b) @ right(a) @ v)**2,
             trace(dag(a) @ dag(t) @ dag(b) @ b @ t @ a))
        # Solve the finite commutant equations on every matrix unit.
        equations = []
        for x in I(d*d).reshape(d*d, d, d):
            l = left(x)
            equations.append(kron(l, I(d*d))-kron(I(d*d), l.T))
        check(d**4 - orthogonalize(join(equations)).shape[1] == d*d,
              "wrong commutant dimension")
        # Rectangular polar unitary with a nontrivial kernel on both sides.
        p = iso(4, 2)
        q = iso(5, 2)
        v = p @ dag(q)
        y = p @ diag([1.0, 0.45]) @ dag(p)
        unitary = block([[v, I(4)-v@dag(v)], [I(5)-dag(v)@v, -dag(v)]])
        near(unitary @ dag(unitary), I(9))
        near(join([y, zeros((4, 5))], 1) @ unitary, join([y@v, zeros((4, 4))], 1))
        print("PASS Tomita commutant, reversed products, rectangular polar padding")

    def diamond_interval(c, d):
        # For a Hermiticity-preserving map, normalized Bell input gives a
        # lower bound. The two CP majorants from |C| +/- C give the upper bound.
        # C uses Heisenberg coefficients, i.e. transpose of Schrodinger Choi.
        a = spectral(c, abs)
        psd(a+c)
        psd(a-c)
        o = c.shape[0]//d
        return tn(c)/d, op(trace(a.reshape(o, d, o, d), axis1=0, axis2=2))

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
        near(trace(reduced.reshape(2, 2, 2, 2), axis1=0, axis2=2), zeros((2, 2)))
        lo, hi = diamond_interval(0.5*reduced, 2)
        check(0 < lo <= hi+TOL and hi < lb, "diamond contraction sandwich")
        # For a Pauli difference the lower and upper SDP witnesses agree exactly.
        def pauli_choi(weights):
            return sum(w*vec(p).conj().reshape(-1, 1) @ vec(p).reshape(1, -1) for w, p in zip(weights, pauli))
        weights = array([0.5, -0.25, -0.125, -0.125])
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
            return array([x & 1, x >> 1])
        def binary(f):
            return array([bits(f(1)), bits(f(2))]).T
        dual = [next(x for x in range(4) if all(tr(mul(x, 1 << j)) == (j == i)
                                                  for j in range(2))) for i in range(2)]
        def to_dual(a):
            return tr(a) + 2*tr(mul(2, a))
        def from_dual(x):
            return (dual[0] if x & 1 else 0) ^ (dual[1] if x & 2 else 0)
        az = [binary(lambda x: mul(j, x)) for j in range(4)]
        bx = [binary(lambda x: to_dual(mul(j, from_dual(x)))) for j in range(4)]
        for u, v, a, b in itertools.product(range(4), repeat=4):
            first = join([az[u], az[v]], 1)
            second = join([bx[a], bx[b]], 1)
            near((first @ second.T) % 2, az[mul(u, a) ^ mul(v, b)], "short AB^T")
        for e in [bits(x) for x in (1, 2, 3)]:
            check(len({tuple((m.T @ e) % 2) for m in az}) == 4, "transpose pad")
        # Test both syndrome offsets of the binary circuit on every input basis label.
        A = join([az[2], az[3]], 1)
        B = join([bx[3], bx[1]], 1)
        C = az[2]
        circuit = I(8)
        circuit[:4, 6:] = B.T
        circuit[4:6, :4] = A
        circuit[4:6, 6:] = C
        for label in itertools.product(range(2), repeat=8):
            inp = array(label)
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

        az = [array([[(gf(a, b) >> i) & 1 for b in basis]
                     for i in range(4)]) for a in range(16)]
        bx = [array([[tr(gf(e, gf(a, b))) for b in dual]
                     for e in basis]) for a in range(16)]
        check(any(a.data != b.data for a, b in zip(az, bx)), 'nonsymmetric multiplication')
        def failures(second):
            table = [[(a @ b.T) % 2 for b in second] for a in az]
            return sum(any((i ^ j) != h for i, j, h in zip(
                           table[a][c].data, table[b][e].data,
                           az[gf(a,c) ^ gf(b,e)].data))
                       for a,b,c,e in product(range(16), repeat=4))
        check(failures(bx) == 0, 'dual cross products')
        check(failures(az) == 63000, 'primal negative control')
        print('PASS GF(16) dual coordinates, 65536 cases, 63000 primal mismatches')

    def pad_index(row):
        return row.map(lambda v: v & 3)

    def test_constant_pauli(table):
        # The same lookup as the rectangular test, on a constant X observable.
        def average(index):
            action = array([dag(p) @ pauli[1] @ p for p in pauli])
            pulls = array([[action[i] for i in row] for row in index]).mean(axis=1)
            return (pulls.conj().transpose(0, 2, 1) @ pulls).mean(axis=0)
        near(average(pad_index(table)), I(2)/16, "two-character pad")
        near(average(table.map(lambda v: v & 1)), I(2), "missing-character negative control")
        print("PASS constant Pauli witness, second moments I/16 and I")

    def test_labelled_bins():
        # For the four inputs of F_2^2, enumerate the possible collision
        # kernels of a uniformly random linear map to F_2^12, with multiplicity.
        gen = random.Random(862)
        ps = []
        for rank0 in (1, 2, 3, 2):
            a = gauss(gen, 5, rank0)
            q = orthogonalize(a)
            ps.append(q @ dag(q))
        check(op(ps[0] @ ps[1]-ps[1] @ ps[0]) > .01, "commuting fixture")
        size, tau = 4096, 1/8
        c = 16/size
        err = 4*(tau+c+c/tau)
        for j in range(4):
            kernels = [([j], (size-1)*(size-2)), (list(range(4)), 1)]
            kernels += [([j, j ^ h], size-1) for h in (1, 2, 3)]
            check(sum(n for _, n in kernels) == size**2, "hash multiplicities")
            lab = zeros((5, 5))
            eff = zeros(lab.shape)
            for indices, count in kernels:
                s = sum(ps[i] for i in indices)
                inv = spectral(s+tau*I(5), lambda t: 1/sqrt(t))
                fs = [p @ inv if i in indices else 0*p for i, p in enumerate(ps)]
                m = sum(dag(f) @ f for f in fs)
                near(m, s @ inverse(s+tau*I(5)), 'bin effect')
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
        abar = contract("rnciai->ca", a.reshape(n, 2, cdim, 2, bdim, 2))/(4*n)
        dep = kron(abar, I(2))
        table = array([[gf(u, r) for r in range(n)] for u in range(n)])
        check(all(len(set(row)) == n for row in table[1:]), "field permutation")
        test_constant_pauli(table)
        tag = array([[(bin(r).count("1") & 1) ^ c ^ (gf(u, r) & 1)
                         for r in range(n)] for c in (0, 1) for u in range(n)])
        for r, t in itertools.combinations(range(n), 2):
            near([list(2*tag[:, r]+tag[:, t]).count(i) for i in range(4)], [8]*4)
        for f in (1, 2, 3):
            signs = 1-2*array([[bin(int(x) & f).count("1") % 2 for x in row]
                                  for row in table])
            near(signs.T @ signs, n*I(n), "nonce sign orthogonality")
        by_pad = array([kron(I(cdim), dag(p)) @ a @ kron(I(bdim), p)
                           for p in pauli])
        # Binary Pauli indices add under multiplication up to a global phase.
        def square(x):
            return x.conj().swapaxes(-1, -2) @ x
        moment = zeros((4, 4))
        centered = zeros(moment.shape)
        diagonal = zeros(moment.shape)
        cross = zeros(moment.shape)
        mean = zeros(dep.shape)
        for u, x in itertools.product(range(n), range(4)):
            blocks = array([by_pad[v ^ x, j] for j, v in enumerate(pad_index(table[u]))])
            pulled = array([sum(blocks[j, bit] for j, bit in enumerate(row))/n for row in tag])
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
        # Same evaluation against products, the scope required for a product input.
        for _ in range(8):
            rho = kron(density(2), density(2))
            check(trace(rho @ moment).real <= 2**(-4/2)+TOL, "product moment")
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
        v = zeros((n*t, q, e, b, d))
        rows = iso(o*f, b*d).reshape(n*t, q, f, b, d)
        for l in range(n*t):
            v[l, :, l*f:(l+1)*f] = rows[l]
        v = v.reshape(o, e, b, d)
        w = v.transpose(0, 1, 3, 2).reshape(n, t, q, e*d, b)/math.sqrt(d)
        near(effect(w, b), I(b))
        wc, wz, wh = (zeros(w.shape) for _ in range(3))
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
        m = contract("lxab,lxcb->ac", wh.reshape(n*t, q, e*d, b),
                      wh.reshape(n*t, q, e*d, b).conj())
        r2 = 6
        cut = proj(m, q*2.0**(-r2))
        wl = cut @ wh
        wx = wh-wl
        near(wc+wz+wx+wl, w, "amplitude partition")
        for part in wc, wz, wx, wl:
            psd(I(b)-effect(part, b))
            check(frob(part) > 1.e-6, "empty amplitude")
        had = array([[(-1)**(bin(x & y).count("1")) for y in range(q)]
                        for x in range(q)])/math.sqrt(q)
        fourier = contract("px,rtxab->rtpab", had, wx)
        for r, p in itertools.product(range(n), range(q)):
            psd((t*8*2.0**(-r2))*p_nonce[r]-effect(fourier[r, :, p], b), "Fourier row bound")
        vh = unfold(wh.reshape(o, e, d, b))
        partial = lambda a: trace(a.reshape(e, d, e, d), axis1=1, axis2=3)
        near(d*partial(m), contract("oebi,ofbi->ef", vh, vh.conj()), "environment trace")
        vh_norm = op(vh.reshape(o*e, b*d))
        psd(q*vh_norm**2*I(e)-d*partial(m), "NQ bound")
        # Padded C0 is the whole e*d. No basis choice inside the spectral subspace.
        U = math.sqrt(d)*cut.reshape(e, d, e*d).transpose(0, 2, 1)
        uflat = U.reshape(e, -1)
        near(uflat @ dag(uflat), d*partial(cut), "unfold U")
        psd(2.0**r2*vh_norm**2*I(e)-uflat @ dag(uflat), "environment unfolding")
        bar = wl.reshape(o, e*d, b)
        vl = unfold(wl.reshape(o, e, d, b))
        near(vl, contract("eci,ocb->oebi", U, bar), "factor order")
        # A separate instance attains the factor NQ exactly for every q.
        for size in (2, 4, 8):
            ident = I(size*d).reshape(size, d, size, d)
            pure = ident.transpose(0, 1, 3, 2).reshape(size, d*d, size)/math.sqrt(d)
            m_id = contract("oib,ojb->ij", pure, pure.conj())
            near(d*trace(m_id.reshape(d, d, d, d), axis1=1, axis2=3), size*I(d))
            near(op(m_id), size)
        print("PASS four nonzero amplitudes, Fourier cut, NQ cancellation and saturation")
        return v, vl, U, bar

    def test_signed(v, vl, u, bar):
        # Actual and fully mixed ciphers use different environment sizes.
        o, e, b, d = v.shape
        m, r = 2, 3
        psi = random_array(b, m, r)
        psi /= frob(psi)
        k = iso(d*3, m).reshape(d, 3, m)
        dep = I(d*m).reshape(d*m, d, m).transpose(1, 0, 2)/math.sqrt(d)
        p = iso(o*r, 17)
        h = (p @ dag(p)).reshape(o, r, o, r)
        def apply_h(x):
            return contract("prou,ocmu->pcmr", h, x)
        def out(raw, cipher):
            return contract("oebi,ilm,bmr->oelr", raw, cipher, psi)
        def pairing(left, right, cipher):
            return vdot(out(left, cipher), apply_h(out(right, cipher)))
        signed = []
        for v2 in (v, vl):
            direct = pairing(vl, v2, k)-pairing(vl, v2, dep)
            a = contract("eci,oebj->ocibj", u.conj(), v2)
            actual = contract("ilm,ocibj,jln->ocmbn", k.conj(), a, k)
            mixed = contract("ocibi,mn->ocmbn", a, I(m)/d)
            first = apply_h(contract("ocb,bmr->ocmr", bar, psi))
            second = contract("ocmbn,bnr->ocmr", actual-mixed, psi)
            near(vdot(first, second), direct, "signed rectangular pullback")
            check(abs(direct) <= frob(second)+TOL, "Cauchy-Schwarz")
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
        idx = array([-2, -2, -1, 0, 1, 3, 4, 6, 9, 12])
        weights = 0.62 * idx.map(lambda x: 2.0**(-x))
        central = iso(d, d)
        r = (central*weights) @ dag(central)
        check(trace(r).real/d <= 1, "substate")
        amp = root(r)
        token = iso(d, 6)
        a = amp @ token @ dag(token) @ amp
        psd(r-a)
        bands = []
        for i in sorted(set(idx)):
            ui = proj(r, 2.0**(-i-1))-proj(r, 2.0**(-i))
            mass = trace(ui@r).real/d
            bands.append((i, ui, mass))
        near(sum(u for _, u, _ in bands), I(d))
        for (i, ui, mass), (j, uj, _) in itertools.combinations(bands, 2):
            check(tn(ui@a@uj)/d <= 2*mass*2.0**(-(j-i)/2)+TOL, "band tail")
        # Noncommuting retained projections on each side of the spectral comparison.
        cut1, cut2 = iso(d, 5), iso(d, 4)
        p, q = cut1@dag(cut1), cut2@dag(cut2)
        check(op(p@q-q@p) > .01, "commuting prefix")
        near((I(d)-p) + (I(d)-q)@p + q@p, I(d), "ordered prefix")
        r0 = spectral(p+q+0.25*I(d), lambda x: 1/sqrt(x))
        f = join([p@r0, q@r0])
        near(dag(f)@f, (p+q)@inverse(p+q+.25*I(d)), "bin contraction")
        psd(I(d)-dag(f)@f)
        # A typical scalar test of the dummy-column polar estimate.
        jump = random_array(8, d)/4
        w = iso(12, d)*0.7
        raw = join([jump, root(I(d)-dag(w)@w)])
        polar = raw @ spectral(dag(raw) @ raw, lambda x: 1/sqrt(x))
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
            out = zeros((4 << width, 1 << width))
            for x, last in itertools.product(range(1 << width), (0, 1)):
                u = x ^ (b * last)
                mid = z ^ (bin(a & x).count("1") % 2) ^ (c*last)
                out[4*u+2*mid+last, x] = (-1)**(f*last)/math.sqrt(2)
            return out
        def decode(width, z, f, a, b, c):
            # Fill the inverse on received labels, independently of layer().
            out = zeros((1 << width, 4 << width))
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
        constant = zeros((d, b*d, b*d))
        constant[0] = I(b*d)
        effects = []
        for branch in branches:
            base = join((branch/math.sqrt(2), constant/2), axis=1)
            v0 = base.reshape(-1, b*d)
            g = trace((dag(v0)@v0).reshape(b, d, b, d), axis1=1, axis2=3)/d
            psd(g-0.25*I(b), "first stage lower bound")
            effects.append(g)
            v = v0 @ kron(inverse(root(g)), I(d))
            near(v @ kron(root(g), I(d)), v0, "independent first stage")
            check(op(v) <= 2+TOL, "raw continuation norm")
            w = v.reshape(-1, b, d).transpose(0, 2, 1).reshape(-1, b)/math.sqrt(d)
            near(dag(w)@w, I(b), "vectorization isometry")
            coeff = contract("oebo->eb", base.reshape(d, -1, b, d))/d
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


    numerical_tests()


def rational_checks():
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
        # projections are injective. Complete by the equations for the earlier symplectic frame.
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
        # Version 1.0.0 arithmetic with asymptotically separated scales, not a minimum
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


    rational_tests()


def quantum_pair_tests():
    def parity(x):
        return bin(x).count("1") & 1

    def weight(x):
        return bin(x).count("1")

    def sign(b):
        return 1 - 2 * (b & 1)


    # Pauli labels have x,z in the even and odd positions, respectively.
    EVEN = sum(1 << (2 * j) for j in range(64))

    def sp(a, b):
        return parity(((a & (b >> 1)) ^ (b & (a >> 1))) & EVEN)

    def n_y(a):
        return weight(a & (a >> 1) & EVEN)

    def phase(a, b):
        """P_a P_b = phase(a,b) P_(a xor b), Hermitian convention."""
        return (1j ** ((n_y(a) + n_y(b) - n_y(a ^ b)) % 4)
                * sign(parity((a >> 1) & b & EVEN)))

    def span(rows):
        s = {0}
        for r in rows:
            s |= {r ^ v for v in s}
        return s

    def rank(rows):
        pivots = {}
        for x in rows:
            while x:
                j = x.bit_length() - 1
                if j not in pivots:
                    pivots[j] = x
                    break
                x ^= pivots[j]
        return len(pivots)

    def dim(space):
        size = len(space)
        assert size > 0 and size & (size - 1) == 0
        return size.bit_length() - 1

    def pairing_rank(words, queries):
        return rank(sum(sp(x, q) << i for i, q in enumerate(queries))
                    for x in words)

    def perp(space, full):
        return {x for x in full if all(sp(x, t) == 0 for t in space)}

    def kernel(left, right, space):
        return {(p, q) for p in left for q in right if p ^ q in space
                and all(sp(q, x) == 0 for x in space)}

    def check_augmentation():
        # All symplectic planes A' in F_2^4, left plane fixed by symmetry.
        full = set(range(16))
        left = span([1, 2])
        planes = {frozenset(span([x, y])) for x in full for y in full if sp(x, y)}
        seen, transitions = set(), 0
        for right in planes:
            ap, bp = perp(left, full), perp(right, full)
            for rows in [[]] + [[x] for x in range(1, 16)]:
                old = span(rows)
                if len(old & left) > 1 or len(old & bp) > 1:
                    continue
                ker = kernel(left, right, old)
                k = dim(ker)
                dual = {(y, c) for y in ap & perp(old, full) for c in old
                        if y ^ c in bp}
                qs, ys = {q for p, q in ker}, {y for y, c in dual}
                assert dim(qs) == dim(ys) == dim(dual) == k
                oldrad = old & perp(old, full)
                for b in range(1, 3 - len(rows)):
                    for batch in product(range(1, 16), repeat=b):
                        new = span(rows + list(batch))
                        if dim(new) != len(rows) + b:
                            continue
                        # Conditions on old rows suffice for this single step.
                        newker = kernel(left, right, new)
                        r, rdual = pairing_rank(qs, batch), pairing_rank(ys, batch)
                        assert dim(newker) <= k - r + b - rdual
                        assert k <= dim(newker) + b
                        newrad = new & perp(new, full)
                        assert dim(newrad) <= dim(oldrad) + b - 2 * pairing_rank(oldrad, batch)
                        if r == rdual == min(b, k):
                            assert dim(newker) <= abs(k - b)
                        seen.add((r, rdual))
                        transitions += 1
        assert len(planes) == 20 and (0, 1) in seen and (1, 0) in seen
        # Adversarial radical paths within the recurrence, for all small schedules.
        for total in range(1, 51):
            for t in range(4):
                for start in range(0, total + 6):
                    upper, remaining, batches = start, total, 0
                    while remaining:
                        b = (remaining + 1) // 2
                        remaining -= b
                        batches += 1
                        upper = max(b, abs(upper - b)) + 2 * t
                        assert upper <= max(start - total, 0) + remaining + (2*t + 1)*batches
        return "%d extensions of binary systems, both projected nullspaces" % transitions

    def gf(a, b, n, modulus):
        out = 0
        while b:
            if b & 1:
                out ^= a
            a <<= 1
            if a >> n:
                a ^= modulus
            b >>= 1
        return out

    def walsh(values):
        h = 1
        while h < len(values):
            for j in range(0, len(values), 2*h):
                for l in range(j, j+h):
                    x, y = values[l], values[l+h]
                    values[l], values[l+h] = x+y, x-y
            h *= 2
        return values

    def coefficients(k, b):
        # Field degrees used by the toy circuits are 1 and 2.
        poly = {1: 3, 2: 7}[b]
        num = 1 << (2*b)
        m = 1 << (2*k)
        mask = []
        for a in range(num):
            r, t = a % (1 << b), a >> b
            word = 0
            for l in range(0, 2*k, b):
                t = gf(t, r, b, poly)
                word |= t << l
            mask.append(word % m)
        coeff = [0] * (m * num)
        for x in range(m):
            f = [sign(sp(x, v)) for v in mask]
            for l, v in enumerate(walsh(f)):
                coeff[x + m*l] = v
                if x:
                    assert abs(v) * (1 << b) <= num * ((2*k+b-1)//b)
                else:
                    assert v == num * (l == 0)
        return mask, coeff

    def check_fourier():
        k, b = 2, 2
        mask, coeff = coefficients(k, b)
        n, m = len(mask), 1 << (2*k)
        assert max(abs(x) for x in coeff[1:]) < n
        for delta in range(n*m):
            # Independent Walsh transform of the signed correlations.
            f = walsh([c * coeff[i ^ delta] for i, c in enumerate(coeff)])
            for y in range(m):
                ydual = ((y & EVEN) << 1) | ((y >> 1) & EVEN)
                for t in range(n):
                    choices = [a for a in range(n) if mask[a] ^ mask[a ^ t] == y]
                    rhs = sum(sign(sp(delta % m, mask[a ^ t]) ^
                                   parity((delta // m) & (a ^ t))) for a in choices)
                    assert f[t*m+ydual] == n*m*rhs
        # A nonvacuous transport example with w=9, k=1, s_g=4.
        # T projects injectively on each side. Its right projection is
        # symplectic, so for a full swap the projected kernel is zero.
        w = 9
        left_parts = (1, 4, 16, 32, 64, 128)
        right_parts = tuple(1 << i for i in range(6))
        trows = [x | (z << (2*w)) for x, z in zip(left_parts, right_parts)]
        assert rank(left_parts) == rank(right_parts) == 6
        assert pairing_rank(trows, trows) == 2
        assert pairing_rank(right_parts, right_parts) == 6
        assert all(sp(x, y) == sp((1 << i) & 3, (1 << j) & 3)
                   for i, x in enumerate(trows) for j, y in enumerate(trows))
        mask, coeff = coefficients(1, 2)
        labels = [0]
        for row in trows:
            labels += [x ^ row for x in labels]
        summed = 0
        for delta, label in enumerate(labels):
            q = (label >> (2*w)) << (2*w)
            summed += abs(sum(c * coeff[i ^ delta] * sign(sp(q, labels[i]))
                              for i, c in enumerate(coeff)))
        bound = F(1, 1 << (2*w-2-4))
        actual = F(summed, len(mask)**2 * (1 << (2*w)))
        assert 0 < actual <= bound < 1
        return "65536 signed correlations, swap Gram coefficient sum %s <= %s" % (actual, bound)

    def eye(n):
        return [[int(i == j) for j in range(n)] for i in range(n)]

    def adj(a):
        return [[z.conjugate() for z in row] for row in zip(*a)]

    def mm(a, b):
        assert len(a[0]) == len(b)
        columns = list(zip(*b))
        out = []
        for row in a:
            nz = [(i, x) for i, x in enumerate(row) if x]
            out.append([sum(x * col[i] for i, x in nz) for col in columns])
        return out

    def scale(a, z):
        return [[z * x for x in row] for row in a]

    def plus(a, b):
        return [[x+y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]

    def kron(a, b):
        return [[x*y for x in ra for y in rb] for ra in a for rb in b]

    def trace(a):
        return sum(row[i] for i, row in enumerate(a))

    def pauli_data(label, n):
        shift = sum(((label >> (2*i)) & 1) << i for i in range(n))
        z = sum(((label >> (2*i+1)) & 1) << i for i in range(n))
        return [(j ^ shift, (1j ** (weight(z & shift) % 4)) * sign(parity(j & z)))
                for j in range(1 << n)]

    def pauli(label, n):
        data = pauli_data(label, n)
        return [[v if i == r else 0 for r, v in data] for i in range(1 << n)]

    def expand(mat, basis):
        size = len(mat)
        return {a: c for a, coords in enumerate(basis)
                for c in [sum(mat[r][j]*v.conjugate()
                              for j, (r, v) in enumerate(coords))/size] if c}

    def one_pauli(mat, basis):
        terms = expand(mat, basis)
        assert len(terms) == 1
        (label, c), = terms.items()
        assert c in (1, -1)
        return label, c

    def cliff(n, gates):
        a = eye(1 << n)
        h = 0
        for g in gates:
            name, x = g[:2]
            if name == 'H':
                for j in range(len(a)):
                    if not j & (1 << x):
                        k = j ^ (1 << x)
                        a[j], a[k] = ([p + q for p, q in zip(a[j], a[k])],
                                      [p - q for p, q in zip(a[j], a[k])])
                h += 1
            elif name == 'S':
                a = [[v * (1j if j & (1 << x) else 1) for v in row]
                     for j, row in enumerate(a)]
            elif name == 'CZ':
                a = [[v * sign((j >> x) & (j >> g[2])) for v in row]
                     for j, row in enumerate(a)]
            else:
                assert name == 'CX'
                a = [a[j ^ (((j >> x) & 1) << g[2])] for j in range(len(a))]
        assert h % 2 == 0
        a = scale(a, 2 ** (-(h // 2)))
        assert mm(adj(a), a) == eye(len(a))
        return a

    def check_gram_circuit():
        # Check recovery, Gram coefficients and the entry conversion for the rectangular estimate.
        # The rectangular norm inequality itself is analytic.
        # w=2, k=1. Scale separations are deliberately absent. Use 2 control
        # bits and one unused gauge bit, including non-real Clifford phases.
        n, half, full = 4, 16, 16
        mask, coeff = coefficients(1, 1)
        basis = [pauli_data(i, n) for i in range(256)]
        paulis = [pauli(i, n) for i in range(256)]
        logp = [pauli(i, 1) for i in range(4)]
        u0 = cliff(n, [('H', 0), ('H', 3), ('CX', 0, 2), ('S', 1),
                       ('CX', 3, 0), ('CZ', 2, 1), ('CX', 2, 3),
                       ('H', 2), ('H', 1), ('CX', 1, 0), ('CZ', 0, 3)])
        frames = [eye(full)]
        # Four choices of data bases on qubits 0 and 2, plus higher ranks.
        for x, y in product(range(2), repeat=2):
            changes = [('H', 0)] * x + [('H', 2)] * y
            frames.append(cliff(n, changes + [('CZ', 0, 2)] + changes[::-1]))
        frames += [cliff(n, [('CX', 0, 2), ('CX', 2, 0), ('CX', 0, 2),
                             ('CZ', 1, 3), ('S', 1)]),
                   cliff(n, [('CX', a, b) for x, y in [(0, 2), (1, 3)]
                             for a, b in [(x, y), (y, x), (x, y)]])]
        bs, bsigned = [], []
        for i in range(16):
            loc = (i & 3) | ((i & 4) << 1) | ((i & 8) << 2)
            bi = mm(mm(u0, paulis[loc]), adj(u0))
            bs.append(bi)
            bsigned.append(one_pauli(bi, basis))
        labels = [v[0] for v in bsigned]
        assert len(set(labels)) == 16
        for i, j in product(range(16), repeat=2):
            assert mm(bs[i], bs[j]) == scale(bs[i ^ j], phase(i & 3, j & 3))

        # Construct the forward circuit independently, column by column.
        pad = [[0]*full for _ in range(full)]
        for g in range(8):
            for i, j in product(range(2), repeat=2):
                pad[2*g+i][2*g+j] = logp[mask[g & 3]][i][j]
        u = mm(u0, pad)
        assert mm(adj(u), u) == eye(full)
        output = {}
        for i, j in product(range(2), repeat=2):
            real = [[sum(u[a][i+2*g] * u[b][j+2*g].conjugate()
                         for g in range(8))/8 for b in range(full)] for a in range(full)]
            pred = scale(eye(full), 0)
            for l in range(16):
                pred = plus(pred, scale(bs[l], coeff[l]*logp[l & 3][j][i]/(4*full)))
            assert real == pred
            recovered = mm(mm(adj(u), real), u)
            for x, y in product(range(2), repeat=2):
                assert sum(recovered[x+2*g][y+2*g] for g in range(8)) == int((x, y) == (i, j))
            output[i, j] = plus(real, scale(eye(full), -int(i == j)/full))
        assert plus(output[0, 0], output[1, 1]) == scale(eye(full), 0)
        pulled = [[one_pauli(mm(mm(adj(c), paulis[a]), c), basis)
                   for a in range(half)] for c in frames]
        seen_ranks, checks, nonreal = set(), 0, 0
        for l, r in product(range(len(frames)), repeat=2):
            c, cp = frames[l], frames[r]
            lab_a = {a for a, s in pulled[l]}
            lab_b = {a for a, s in pulled[r]}
            v = 4 - dim(lab_a & lab_b)
            seen_ranks.add(v)
            # Independently assemble N in normalized Pauli coordinates.
            amp = [[0] * 32 for _ in range(32)]
            centered = [[0] * 32 for _ in range(32)]
            for i, bi in enumerate(bs):
                z = expand(mm(mm(c, bi), adj(cp)), basis)
                for ab, value in z.items():
                    a, b = ab % half, ab // half
                    for x, y in product(range(2), repeat=2):
                        entry = value * coeff[i] * logp[i & 3][x][y] / 4
                        amp[b*2+x][a*2+y] += entry
                        if i:
                            centered[b*2+x][a*2+y] += entry
            gram = mm(adj(amp), amp)
            for i, j in product(range(2), repeat=2):
                z = expand(mm(mm(c, output[i, j]), adj(cp)), basis)
                for a, b in product(range(half), repeat=2):
                    # Entry conversion only, including the transpose and scale.
                    assert 4*z.get(a + half*b, 0) == centered[b*2+j][a*2+i]/4
            total = 0
            for a1, a2 in product(range(half), repeat=2):
                p, ps = pulled[l][a1]
                q, qs = pulled[r][a2]
                got = [[0, 0], [0, 0]]
                for aa in range(half):
                    a = a1 ^ aa ^ a2
                    qentry = phase(a1, aa)*phase(a1 ^ aa, a2)
                    for x, y in product(range(2), repeat=2):
                        got[x][y] += qentry * gram[2*a+x][2*aa+y]/half
                scalar = 0
                if p ^ q in labels:
                    delta = labels.index(p ^ q)
                    corr = sum(coeff[i] * coeff[i ^ delta] * sign(sp(q, labels[i]))
                               for i in range(16))
                    factor = qs * ps * bsigned[delta][1] * phase(q, p)
                    scalar = factor*corr/(half*16)
                    assert got == scale(logp[delta & 3], scalar)
                    nonreal += int(got[0][1].imag != 0)
                else:
                    assert got == [[0, 0], [0, 0]]
                total += abs(scalar)
                checks += 1
            ker = kernel(lab_a, lab_b, set(labels))
            # Separate bound on the sum of absolute Gram coefficients.
            assert total <= (4/half) * 4 * len(ker)
        assert seen_ranks == set(range(5)) and nonreal, (seen_ranks, nonreal)
        return "%d Gram blocks, ranks 0 through 4, complex phases, exact recovery" % checks

    def solve(a, rhs):
        # Gaussian elimination over the rationals, for a uniquely solvable system.
        n = len(rhs)
        rows = [list(map(F, row)) + [F(b)] for row, b in zip(a, rhs)]
        for j in range(n):
            k = next(k for k in range(j, n) if rows[k][j])
            rows[j], rows[k] = rows[k], rows[j]
            rows[j] = [v/rows[j][j] for v in rows[j]]
            for k in range(n):
                if k != j:
                    rows[k] = [x - rows[k][j]*y for x, y in zip(rows[k], rows[j])]
        return [row[-1] for row in rows]

    def check_resolvent():
        # Singular word blocks vv*, each side marginal is positive definite.
        vecs = [[[3, 0], [0, 4]], [[1, 1], [2, 2]]]
        d = [[scale([[x*x, x*y], [x*y, y*y]], F(1, 35)) for x, y in pair]
             for pair in vecs]
        ds = [plus(d[0][j], d[1][j]) for j in range(2)]
        coarse = [plus(*row) for row in d]
        total = plus(*coarse)
        assert trace(total) == 1
        assert mm(coarse[0], total) != mm(total, coarse[0])
        assert coarse[1][0][0]*coarse[1][1][1] == coarse[1][0][1]**2

        def res(block, marginal, a):
            # (L_F R_D^(-1)+a)^(-1) sqrt(D) = X sqrt(D).
            # F X + a X D = D has X zero on ker D when F is invertible.
            eq = []
            rhs = []
            for x, y in product(range(2), repeat=2):
                eq.append([marginal[x][i]*(j == y) + a*(i == x)*block[j][y]
                           for i, j in product(range(2), repeat=2)])
                rhs.append(block[x][y])
            sol = solve(eq, rhs)
            z = [sol[:2], sol[2:]]
            assert plus(mm(marginal, z), scale(mm(z, block), a)) == block
            return z

        for a in (F(1, 16), F(1, 2), F(1), F(7, 3), F(32)):
            gap, distance = 0, 0
            for w in range(2):
                x = res(coarse[w], total, a)
                gap -= trace(mm(coarse[w], x))
                for j in range(2):
                    y = res(d[w][j], ds[j], a)
                    gap += trace(mm(d[w][j], y))
                    diff = plus(y, scale(x, -1))
                    distance += trace(mm(mm(adj(diff), diff), d[w][j]))
            assert gap > a*distance > 0
        return "singular noncommuting blocks at 5 positive resolvent parameters"

    def check_choi():
        # Bob acts on the first coordinate of a four-dimensional Hilbert
        # space. A nonunitary compression on Alice's side preserves block positivity,
        # normalization and cross-side pairings, even though multiplying compressed entries
        # gives a different answer.
        one = eye(2)
        st = [[F(3, 5), 0], [0, F(4, 5)]]
        proj = [[1, 0], [0, 0]]
        flip = [[0, 1], [1, 0]]
        # A column of isometric Kraus blocks, indexed by output, input.
        u = [[scale(one, F(3, 5)), scale(flip, F(-4, 5))],
             [scale(flip, F(4, 5)), scale(one, F(3, 5))]]
        blocks = {(r, i, s, j): mm(adj(u[r][i]), u[s][j])
                  for r, i, s, j in product(range(2), repeat=4)}
        for i, j in product(range(2), repeat=2):
            assert plus(*(blocks[r, i, r, j] for r in range(2))) == scale(one, int(i == j))
        assert mm(mm(proj, flip), proj) == scale(one, 0)
        assert mm(mm(proj, mm(flip, flip)), proj) == proj
        # Row vectorization: left B, right A correspond to B tensor A^T.
        # On an extra two-dimensional multiplicity the cyclic corner uses
        # only coordinate zero. Test entries of an actual unitary dilation.
        psi = [[st[i][j] * (t == 0)] for i, j, t in product(range(2), repeat=3)]
        y = [[0, -1], [1, 0]]
        for a in blocks.values():
            for c in (one, proj, flip, y):
                col_act = kron(c, a)
                compressed = scale(c, a[0][0])
                for b in (one, proj, flip, y):
                    both = kron(b, list(map(list, zip(*col_act))))
                    scalar = mm(mm(adj(psi), both), psi)[0][0]
                    assert scalar == trace(mm(mm(mm(adj(st), b), st), compressed))
        # Row vectorization of R_y R_flip T = T flip y, with a negative control.
        def right(a):
            return kron(one, [list(row) for row in zip(*a)])
        def vector(a):
            return [[z] for row in a for z in row]
        ordered = mm(mm(right(y), right(flip)), vector(st))
        assert ordered == vector(mm(st, mm(flip, y)))
        assert ordered != vector(mm(st, mm(y, flip)))
        return "whole Choi diagonal sums, cyclic compression and opposite action"

    def check_polar():
        # A noncommutative example of the high right rows. All amplitudes
        # are unnormalized by the same scalar. Keep rational coefficients.
        one = eye(2)
        q0 = [[1, 0], [0, 0]]
        q1 = scale([[9, 12], [12, 16]], F(1, 25))
        assert mm(q0, q1) != mm(q1, q0)
        phi = scale(one, F(1, 2))
        a = [scale(one, F(3, 5)), scale([[0, 1], [1, 0]], F(4, 5))]
        assert plus(*(mm(z, adj(z)) for z in a)) == one
        vs = [q0, q1]
        gs = [scale(z, F(3, 5)) for z in vs]
        b = [plus(gs[j], scale(plus(one, scale(vs[j], -1)), F(1, 5)))
             for j in range(2)]
        for j in range(2):
            assert mm(b[j], vs[j]) == mm(vs[j], gs[j])
            assert mm(mm(b[j], b[j]), vs[j]) == mm(gs[j], gs[j])
        for j in range(2):
            assert mm(gs[j], gs[j]) == scale(vs[j], F(9, 25))
        # D_y is a coherent shift on the left data. Rows of Psi carry y.
        psi = [[mm(mm(gs[y], phi), a[x ^ y]) for x in range(2)] for y in range(2)]
        direct = [[mm(mm(mm(b[y], vs[y]), phi), a[x ^ y]) for x in range(2)]
                  for y in range(2)]
        new = [[mm(vs[y], psi[y][x]) for x in range(2)] for y in range(2)]
        assert new == direct

        def sq(z):
            return trace(mm(adj(z), z))

        assert sum(sq(z) for row in psi for z in row) <= sq(phi)
        coherent = sum(sq(plus(new[0][x], new[1][x])) for x in range(2))/2
        dephased = sum(sq(z) for row in new for z in row)/2
        assert coherent != dephased
        for s in (0, 1):
            assert sum(sq(plus(new[0][x], scale(new[1][x], sign(s)))) for x in range(2))/2 == (
                dephased + sign(s)*(coherent - dephased))
        # Equal support traces and the two spectral cuts for a rectangular
        # array with explicit orthogonal factors.
        l = [[F(3, 5), F(4, 5)], [F(-4, 5), F(3, 5)], [0, 0]]
        r = [[F(5, 13), F(12, 13)], [F(-12, 13), F(5, 13)]]
        z = mm(mm(l, [[F(1, 2), 0], [0, F(1, 8)]]), adj(r))
        pb = mm(mm(l, q0), adj(l))
        pa = mm(mm(r, q0), adj(r))
        assert trace(mm(l, adj(l))) == trace(mm(r, adj(r))) == 2
        assert mm(pb, z) == mm(z, pa) == mm(mm(pb, z), pa)
        assert sq(plus(z, scale(mm(pb, z), -1))) == F(1, 64)
        return "support projections, noncommuting row cuts, retained Fourier interference"

    def check_unfolding():
        # Store a Bell-inserted column without 1/sqrt(2).
        # Coordinates are ordered (label, input copy).
        v = [[F(3, 5)], [0], [0], [F(4, 5)]]
        w = [[F(4, 5)], [0], [0], [F(-3, 5)]]
        p = mm(v, adj(v))
        q = mm(w, adj(w))
        assert p[0][3] and mm(p, q) == scale(p, 0)
        high, low = F(3, 4), F(1, 4)
        cols = [scale(v, high), scale(w, low)]
        env = scale(plus(*(mm(a, adj(a)) for a in cols)), F(1, 2))
        assert mm(env, p) == scale(p, high*high/2)
        assert mm(env, q) == scale(q, low*low/2)
        assert low*low/2 < F(1, 8) < high*high/2
        # Unfold the padded range projection. The sqrt(2) is kept outside U.
        u = [[p[2*l+i][j] for i, j in product(range(2), range(4))]
             for l in range(2)]
        ptr = [[sum(p[2*l+i][2*r+i] for i in range(2)) for r in range(2)]
               for l in range(2)]
        assert mm(u, adj(u)) == ptr
        assert ptr[0][1] == ptr[1][0] == 0
        assert max(2*ptr[i][i] for i in range(2)) <= 2**4
        for a in cols:
            hi = mm(p, a)
            lo = plus(a, scale(hi, -1))
            for i, label in product(range(2), repeat=2):
                factored = sum(u[label][4*i+j]*hi[j][0] for j in range(4))
                assert factored == hi[2*label+i][0]
                assert factored + lo[2*label+i][0] == a[2*label+i][0]
        # Check the Bell transpose identity for a complex, nonsymmetric input.
        rho = [[0.5, -0.5j], [0.5j, 0.5]]
        z = [[1j, 1], [-1j, 0]]
        zv = [[x] for row in z for x in row]
        bell_density = scale(mm(zv, adj(zv)), 0.5)
        def from_copy(weight):
            y = mm(kron(eye(2), scale(weight, 2)), bell_density)
            return [[sum(y[2*r+i][2*s+i] for i in range(2))
                     for s in range(2)] for r in range(2)]
        physical = mm(mm(z, rho), adj(z))
        assert from_copy(list(zip(*rho))) == physical
        assert from_copy(rho) != physical
        return "label-mixing projection, unfolding, Bell copy convention"

    def check_crossed():
        # Each common vector is a matrix. L acts by right multiplication,
        # B by left multiplication, with noncommuting entries on both sides.
        bit = range(2)
        u = [pauli(1, 1), [[1j, 1], [0, -1]]]
        v = [pauli(3, 1), [[0, 1j], [1, 1]]]
        def arr(i, o, seed):
            return [[(1j ** ((i+x+2*y+o*seed) % 4)) * (1 + x*o + y*seed + i*y)
                     for y in bit] for x in bit]

        ket = [[arr(i, o, 1) for o in bit] for i in bit]
        bra = [[arr(j, o, 2) for o in bit] for j in bit]
        h = [[(x-y+1j*(1+x*y)) / 16 for y in range(4)] for x in range(4)]
        def inner(a, b):
            return trace(mm(adj(a), b))

        for i, ip, j, jp, f, fp in product(bit, repeat=6):
            raw, moved = 0, 0
            for o, op in product(bit, repeat=2):
                pair = h[op*2+fp][o*2+f]
                raw += pair*inner(mm(bra[jp][op], u[ip]), mm(v[j], ket[i][o]))
                fg = mm(ket[i][o], adj(u[ip]))
                gg = scale(mm(adj(v[j]), bra[jp][op]), pair.conjugate())
                moved += inner(gg, fg)
            assert raw == moved
        return "64 crossed coefficients including both reference legs"

    def check_grouped_hash_and_index():
        # Each output character on three GF(8) chunks is a binary bilinear
        # form of rank at most three. Check exact cut collisions as well.
        fields = range(8)
        mul = [[gf(x, y, 3, 11) for y in fields] for x in fields]
        for x in range(1, 8):
            assert sorted(mul[x]) == list(fields)
            assert [sum((z & 3) == c for z in mul[x]) for c in range(4)] == [2]*4
        for c in product(range(4), repeat=3):
            rows = [sum(parity(mask & mul[1 << x][z]) << z for z in fields)
                    for mask in c for x in range(3)]
            assert rank(rows) == (3 if any(c) else 0)
        # Distinct public indices are represented by their nonzero difference.
        # Count frequencies of effective-label differences. Orthogonality is analytic.
        for a, b in product(fields, repeat=2):
            if a == b == 0:
                continue
            counts = [0]*8
            for r, t in product(fields, repeat=2):
                counts[mul[t][a ^ mul[b][r]]] += 1
            assert sum(counts) == 64 and max(counts) <= 16
        # For a two-bit local purity test and one GF(4) word of data, check
        # the two syndrome maps for every binary shift and every key.
        # Single-word polynomial evaluation is independent of its argument.
        def dot(matrix, x):
            return parity(matrix[0] & x) | (parity(matrix[1] & x) << 1)

        def transpose(matrix):
            return tuple(sum(((matrix[i] >> j) & 1) << i for i in range(2))
                         for j in range(2))

        def multiplier(a):
            return transpose((gf(1, a, 2, 7), gf(2, a, 2, 7)))

        shifts = list(product(range(4), repeat=3))
        bit = [0]*64
        phase_counts = [0]*64
        for a, b, r0, r1 in product(range(4), repeat=4):
            am, bm, cm = multiplier(a), multiplier(b), (r0, r1)
            bt, ct = transpose(bm), transpose(cm)
            for idx, (x, y, z) in enumerate(shifts):
                bit[idx] += (y == dot(am, x ^ dot(bt, z)) ^ dot(cm, z))
                phase_counts[idx] += (z == dot(bm, x) ^ dot(ct, y))
        assert bit[0] == phase_counts[0] == 256
        assert max(bit[1:]) == max(phase_counts[1:]) == 64
        return "64 grouped characters, 63 index differences, 256 local purity keys"

    def check_four_rows():
        # One tag bit per row. Construct the transported checks on six qubits.
        # Controlled addition is self-inverse in its own data bases.
        size = 64
        rows = []
        for j, (x, y) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
            def both_basis(col):
                result = list(col)
                for q in ([0]*x + [1]*y):
                    for a in range(size):
                        if not (a >> q) & 1:
                            b = a ^ (1 << q)
                            result[a], result[b] = result[a]+result[b], result[a]-result[b]
                return result

            cols = []
            for col in eye(size):
                amps = both_basis(col)
                perm = [amps[a ^ ((1 << (2+j)) if a & 3 == 3 else 0)] for a in range(size)]
                cols.append([v / (1 << (x+y)) for v in both_basis(perm)])
            row = adj(cols)
            assert mm(row, row) == eye(size)
            rows.append(row)
        prefix = eye(size)
        transported = []
        word = 9
        for j, row in enumerate(rows):
            prefix = mm(prefix, row)
            branch = [[x * (((z >> (2+j)) ^ (word >> j)) & 1 == 0)
                       for z, x in enumerate(line)] for line in prefix]
            transported.append(mm(branch, adj(prefix)))
        accept = [[x * (z >> 2 == word) for z, x in enumerate(line)] for line in prefix]
        full = mm(accept, adj(prefix))
        for x, y in product(transported, repeat=2):
            assert mm(x, y) == mm(y, x)
        for order in (transported, transported[::-1]):
            acc = eye(size)
            for p in order:
                acc = mm(acc, p)
            assert acc == full and trace(acc) == 4
        # Bell splitting. Integer coefficients omit one common sqrt(2).
        for a, b in product(range(2), repeat=2):
            bell = [[1 if k == b else 0 for k in range(2)],
                    [sign(a) if k == b ^ 1 else 0 for k in range(2)]]
            assert mm(bell, adj(bell)) == mm(adj(bell), bell) == eye(2)
            for i, j in product(range(2), repeat=2):
                assert bell[1-i][1-j] == sign(a)*bell[i][j]
                assert sign(i+j)*bell[i][j] == sign(b)*bell[i][j]
        return "all 64 columns in two orders, pairwise commutation, Bell parities"

    def check_grids_and_cyclic():
        # Grid of order 4, degree one. The proof uses a much larger degree.
        # Verify the sum of overlap truth table sizes, including separate grids.
        for length in range(1, 33):
            sets = []
            remaining, grid = length, 0
            while remaining:
                b = (remaining + 1)//2
                for j in range(b):
                    now = {(grid, x, (j % 4) ^ gf(x, j//4, 2, 7)) for x in range(4)}
                    assert sum(1 << len(now & old) for old in sets) < length
                    sets.append(now)
                remaining -= b
                grid += 1
            assert len(sets) == length
        # Fourier expansion of the potential for signed real and imaginary
        # parts, evaluated exactly in the cyclic group ring with denominator 16.
        # A shorter run suffices to test one-step conditional expectation.
        for m in (2, 3, 5, 8, 11, 16):
            powers = [[1] + [0]*(m-1) for _ in range(4)]
            den = 1
            for _ in range(16):
                candidates = []
                for x in range(m):
                    nxt = []
                    for row, unit in zip(powers, (1, -1, -1j, 1j)):
                        # Store Gaussian integer pairs to avoid long float products.
                        z = [(int(v.real), int(v.imag)) if not isinstance(v, tuple)
                             else v for v in row]
                        a, b = int(unit.real), int(unit.imag)
                        out = []
                        for j in range(m):
                            r, s = z[j]
                            l, w = z[(j-x) % m]
                            u, v = z[(j+x) % m]
                            out.append((16*r+a*(l+u)+b*(v-w),
                                        16*s+a*(w+v)+b*(l-u)))
                        nxt.append(out)
                    total = sum(m*row[0][0] - sum(v[0] for v in row) for row in nxt)
                    imag = sum(m*row[0][1] - sum(v[1] for v in row) for row in nxt)
                    assert imag == 0
                    candidates.append((total, x, nxt))
                if den == 1:
                    old = 4*(m-1)
                assert sum(t[0] for t in candidates) == m*16*old
                best, _, powers = min(candidates)
                assert best <= 16*old
                old, den = best, den*16
        return "32 grid lengths and exact greedy cyclic-list potentials"

    def check_chebyshev():
        def cheb(x, n):
            a, b = F(1), x
            for _ in range(n):
                a, b = b, 2*x*b-a
            return a
        for count in (2, 3, 5, 8, 13, 21):
            for p in (1, 2, 3):
                j = isqrt((10*p*p)**2 * count - 1)+1
                denom = cheb(F(count+1, count-1), j)
                for z in range(count + 1):
                    value = cheb(F(count+1-2*z, count-1), j)/denom
                    assert value == 1 if z == 0 else abs(value)*(1 << (4*p*p)) <= 1
        return "rational polynomial filters on full integer failure spectra"

    def check_scales():
        # Exact comparisons of exponents. No inference of a finite onset
        # from a power-law calculation ignoring constants or logarithms.
        assert 2*12 + 3 == 27 and 2*12 + 36 == 60
        assert 2 + 12//2 + 60 < 100
        assert 2 + 12//2 < 12
        assert 60 < 76 < 88 < 100
        assert 3*76 < 240 < 1000 and 7*100 < 1000
        for denom in (128, 4096, 1000000):
            a = F(1, denom)
            xi = 5*a
            assert (1-a-a/4096)/2 > F(1, 2) - xi
            # A large symbolic length suffices for the linear gaps. Tag
            # exponents and the routing overhead are handled separately.
            p = 1 << 18
            n = p**1000
            u = n//denom
            h = u//4096
            cutoff = h//4096
            r = cutoff//1000
            rb = cutoff//40
            m0 = n//(p**12)
            d0, gamma = a/(1 << 40), a/(1 << 50)
            assert r > 4*d0*n
            assert 8*gamma*(n+m0) < F(r, 2)
            assert 16*cutoff < F(h, 4)
            assert 3*rb+1+4*r < F(cutoff, 3)
            assert 2*h+2*cutoff+p**240+8 < F(u, 512)
            assert p**76 * 1000 < p**88
            bg = 1 << ((u//4).bit_length()-1)
            sg = 2*bg
            assert u < 8*bg and 2*sg <= u
            assert 2*u-2*sg-p**88 > u//2
            assert bg - F(2*u, 64) > F(u, 128)
            for v in (0, u//64, u//2, u, 2*u, 2*n):
                # Nullity and coefficient counting, keeping the P^88 slack explicitly.
                exponent = -2*u + sg + max(2*u-v-2*sg-p**88, 0) + sg+p**88
                assert exponent <= -min(v, 2*u-2*sg) + p**88
        return "integer floors, linear gaps and leading-power comparisons"

    def main():
        if not __debug__:
            raise RuntimeError("Run without -O so the checks are enabled.")
        checks = (check_augmentation, check_fourier, check_gram_circuit,
                  check_resolvent, check_choi, check_polar, check_unfolding,
                  check_crossed, check_grouped_hash_and_index, check_four_rows,
                  check_grids_and_cyclic, check_chebyshev, check_scales)
        for check in checks:
            print("PASS", check.__name__, "-", check())
        print("PASS", len(checks), "finite checks. The general theorem is analytic.")


    main()


def classical_quantum_tests():
    prng = random.Random(874119)
    rng = random.Random(130247)
    TOL = 3e-9

    def near(a, b, reason):
        close(a, b, reason, TOL)


    if hasattr(int,"bit_count"):
        def parity(x):
            return x.bit_count() & 1
    else:
        def parity(x):
            return bin(x).count("1") & 1

    def mask(n):
        return (1 << n) - 1

    def positions(v):
        while v:
            a = v & -v
            yield a.bit_length() - 1
            v ^= a

    @lru_cache(maxsize=65536)
    def gf(x, y, t):
        """Tower multiplication in degree t a power of two. Trace is the top bit."""
        if not x or not y:
            return 0
        if x == 1 or y == 1:
            return x * y
        h = t // 2
        a, b = x & mask(h), x >> h
        c, d = y & mask(h), y >> h
        ac, bd = gf(a, c, h), gf(b, d, h)
        lo = ac ^ gf(bd, 1 << (h - 1), h)
        hi = gf(a ^ b, c ^ d, h) ^ ac
        return lo | (hi << h)

    @lru_cache(None)
    def modulus(d):
        def rem(x, y):
            while x.bit_length() >= y.bit_length():
                x ^= y << (x.bit_length() - y.bit_length())
            return x
        for f in range(1 << d, 2 << d):
            if all(rem(f, g) for g in range(2, 1 << (d // 2 + 1))):
                return f
        raise ValueError("no irreducible polynomial")

    def grid_mul(x, y, d):
        if not d & (d-1):
            return gf(x, y, d)
        f, ans = modulus(d), 0
        while y:
            if y & 1:
                ans ^= x
            y >>= 1
            x <<= 1
            if x >> d:
                x ^= f
        return ans

    def grid_sets(count, t, g=20):
        """Return disjoint-grid offsets, in the order of the output rows."""
        q, sets, base = 2*t, [], 0
        d = q.bit_length()-1
        while len(sets) < count:
            take = (count-len(sets)+(1 << g)-1) >> g
            check(take <= q**(g+1), "grid overflow")
            for index in range(take):
                if index < q:
                    sets.append(tuple(range(base+index,base+q*q,q)))
                    continue
                pts = []
                for x in range(q):
                    y = 0
                    for j in range(g, -1, -1):
                        y = grid_mul(x, y, d) ^ ((index >> (j*d)) & (q-1))
                    pts.append(base+q*x+y)
                sets.append(tuple(pts))
            base += q*q
        return sets, base

    def take_positions(bits, indices):
        return sum(((bits >> i) & 1) << j for j, i in enumerate(indices))

    @lru_cache(None)
    def trace_basis(i,t):
        return sum((gf(1<<i,1<<j,t) >> (t-1)) << j for j in range(t))

    @lru_cache(maxsize=65536)
    def trace_coeff(z,t):
        w = 0
        for i in positions(z):
            w ^= trace_basis(i,t)
        return w

    def row(bits, n, t):
        """Coefficients of Tr(u P_w(a))."""
        a, z = bits & mask(t), bits >> t
        ans = 0
        for i in range(0, n, t):
            ans |= (trace_coeff(z,t) & mask(min(t,n-i))) << i
            z = gf(z, a, t)
        return ans

    def batch(n, count, t, read, padded=True):
        sets, used = grid_sets(count, t)
        if padded:
            check(used <= t**3, "size below padded grid regime")
        bits = read(t**3 if padded else used)
        data = (bits & mask(used)).to_bytes((used+7)//8,"little")
        return [row(sum(((data[j>>3] >> (j&7))&1) << i for i,j in enumerate(s)), n, t)
                for s in sets]

    def rank(rows):
        pivots = {}
        for v in rows:
            while v:
                j = v.bit_length()-1
                if j not in pivots:
                    pivots[j] = v
                    break
                v ^= pivots[j]
        return len(pivots)

    def sp(u, v, k):
        return parity((u & (v >> k)) ^ ((u >> k) & v))

    def split_pairs(rows, k):
        """Symplectic elimination, allowing extra bits beyond the 2k physical bits."""
        rows = list(rows)
        pairs, radical = [], []
        physical = mask(k)
        def sym(x, y):
            return parity(((x & (y>>k)) ^ ((x>>k) & y)) & physical)
        while rows:
            u = rows.pop(0)
            j = next((i for i, v in enumerate(rows) if sym(u, v)), None)
            if j is None:
                radical.append(u)
                continue
            v = rows.pop(j)
            pairs.append((u, v))
            rows = [x ^ (u if sym(v, x) else 0) ^ (v if sym(u, x) else 0)
                    for x in rows]
        return pairs, radical

    def isotropic(rows, k):
        count = len(rows)//2
        if rank(rows) != len(rows):
            return [1 << (k+j) for j in range(count)], False
        pairs, rad = split_pairs(rows, k)
        return ([u for u, _ in pairs]+rad)[:count], True

    def columns(rows, n):
        out = [0]*n
        for i, v in enumerate(rows):
            for j in positions(v):
                out[j] |= 1 << i
        return out

    def gate_columns(tab, op, k):
        """Conjugation of many Pauli labels in parallel, ignoring signs."""
        name, i, *tail = op
        if name == "H":
            tab[i], tab[i+k] = tab[i+k], tab[i]
        elif name in ("S", "Sd"):
            tab[i+k] ^= tab[i]
        elif name == "CX":
            j, = tail
            tab[j] ^= tab[i]
            tab[i+k] ^= tab[j+k]
        elif name == "CZ":
            j, = tail
            tab[i+k] ^= tab[j]
            tab[j+k] ^= tab[i]
        elif name == "SWAP":
            j, = tail
            for d in (0, k):
                tab[i+d], tab[j+d] = tab[j+d], tab[i+d]
        else:
            raise ValueError(name)

    def inverse(gates):
        rev={"S":"Sd", "Sd":"S"}
        return [(rev[op[0]],op[1]) if op[0] in rev else op for op in reversed(gates)]

    def conjugate(rows, gates, k):
        tab = columns(rows, 2*k)
        for op in gates:
            gate_columns(tab, op, k)
        return columns(tab, len(rows))

    def reduce_z(rows, k, offset=0):
        """Synthesize a Clifford taking ordered commuting labels to Z_0,Z_1,..."""
        tab = columns(rows, 2*k)
        gates = []
        def apply(name, *ij):
            gate_columns(tab, (name, *ij), k)
            gates.append((name, *(offset+i for i in ij)))
        for j in range(len(rows)):
            bit = 1 << j
            for i in range(j, k):
                if tab[i] & bit:
                    if tab[k+i] & bit:
                        apply("S", i)
                    apply("H", i)
            i = next(i for i in range(j, k) if tab[k+i] & bit)
            if i != j:
                apply("SWAP", j, i)
            for i in range(k):
                if i != j and tab[k+i] & bit:
                    apply("CX", i, j)
        check(tab == [0]*k+[1 << j for j in range(len(rows))]+[0]*(k-len(rows)),
              "isotropic synthesis")
        return gates

    def rotation(k, t, read, *, padded=True, audit=None):
        """Uniform forward Clifford gate list. No state or subspace argument."""
        L = (2*k+2)//3
        m1 = L+16*t
        if k < 256 or m1 > k or t < 1 or t & (t-1):
            raise ValueError("infeasible widths")
        def draw(w,b):
            return isotropic(batch(2*w, 2*b, t, read, padded), w)
        stages, c = [], 0
        for _ in range(2):
            w = k-c
            a = 15*w//32
            hs, ok = draw(w,a)
            stages.extend(reduce_z(hs,w,c) if ok else [])
            if audit is not None:
                audit.setdefault("spread",[]).append(ok)
            c += a
        # After reduction to the first c Z coordinates the remaining qubits
        # are a concrete symplectic model for H^perp/H.
        pull, c = [], 0
        while L-c >= 4*t:
            b = (L-c)//4
            hs, _ = draw(k-c,b)
            pull.extend(reduce_z(hs,k-c,c))
            c += b
        while c < m1:
            w = k-c
            h = row(read(2*t),2*w,t) or (1 << w)
            pull.extend(reduce_z([h],w,c))
            c += 1
        rs = []
        for i in range(0,m1,k//256):
            rs += batch(k, min(k//256,m1-i),t,read,padded)
        shear = shear_gates(rs,k)
        if audit is not None:
            audit.update(pull=pull, shear=len(shear))
        return stages + shear + inverse(pull)

    def rotation_from_index(k,t,index,width,*,padded=True,audit=None):
        """Use t=P**100, width=P**320, and an unsigned width-bit public index."""
        if index < 0 or index.bit_length() > width:
            raise ValueError("public index out of range")
        pos = 0
        def read(w):
            nonlocal pos
            if pos+w > width:
                raise ValueError("public bit budget exceeded")
            out = (index >> pos) & mask(w)
            pos += w
            return out
        gates=rotation(k,t,read,padded=padded,audit=audit)
        if audit is not None:
            audit["bits_used"]=pos
        return gates

    def shear_gates(rs, k):
        rs = rs + [0]*(k-len(rs))
        return [("CZ", i, j) for i in range(k) for j in range(i+1,k)
                if ((rs[i] >> j) ^ (rs[j] >> i)) & 1]

    def circuit_checks():
        for t in (1,2,4,8):
            for x in range(1,1 << t):
                check(len({gf(x,y,t) for y in range(1 << t)})==1 << t,
                      "tower field multiplier")
                v, z = x, 0
                for _ in range(t):
                    z ^= v
                    v = gf(v,v,t)
                check(z==x >> (t-1), "tower trace")
        for t,g,count in [(4,2,53),(8,3,91),(16,4,147)]:
            sets,_ = grid_sets(count,t,g)
            for i,s in enumerate(sets):
                check(sum(1 << len(set(s)&set(u)) for u in sets[:i]) < count,
                      "overlap bound")
        for t,n in [(2,7),(4,13)]:
            vals=[row(b,n,t) for b in range(1 << (2*t))]
            counter = Counter(vals)
            counts = [counter[i] for i in range(1 << n)]
            for j in range(n):
                for i in range(1 << n):
                    if not i & (1 << j):
                        l = i | (1 << j)
                        a, b = counts[i], counts[l]
                        counts[i], counts[l] = a+b, a-b
            peak=max(map(abs, counts[1:]))
            check(peak <= ((n-1)//t)*(1 << t), "row bias")
        # With padding the reader must advance by the entire reserved grid.
        t, count = 16, 3
        _, used = grid_sets(count, t)
        check(used < t**3, "fixture must include unused positions")
        low = random.Random(55304).getrandbits(used)
        reads = []

        def padded_source(width):
            reads.append(width)
            return low | (mask(width) ^ mask(used))

        got = batch(67, count, t, padded_source, padded=True)
        check(reads == [t**3], "padded reader width")
        check(got == batch(67, count, t, lambda width: low, padded=False),
              "padding bits changed the extracted rows")
        try:
            batch(67, t//4+1, t, padded_source, padded=True)
        except AssertionError as exc:
            check(str(exc) == "size below padded grid regime", "unexpected guard")
        else:
            raise AssertionError("oversize padded batch was accepted")
        check(reads == [t**3], "oversize batch consumed the reader")
        print("PASS padded grid, padding invariance and oversize rejection")
        # Deliberately outside the asymptotic range. This field is too
        # small for the desired ranks. It exercises the specified fallback.
        k,t = 416,8
        audit = {}
        width = 1 << 20
        seed = random.Random(55304).getrandbits(width)
        trial = rotation_from_index(k,t,seed,width,padded=False,audit=audit)
        check(0 < audit["bits_used"] < width, "public index position")
        check(not all(audit["spread"]), "small-field fallback was not exercised")
        probes = [1 << j for j in range(0,2*k,37)]
        check(conjugate(conjugate(probes,trial,k),inverse(trial),k)==probes,
              "fallback must still be exactly invertible")
        print(f"fallback: {k} qubits, spread {audit['spread']}, inverse OK")
        k,t = 800,16
        local = random.Random(55304)
        audit = {}
        gates = rotation(k,t,local.getrandbits,padded=False,audit=audit)
        probes = [prng.getrandbits(2*k) for _ in range(36)]
        moved = conjugate(probes,gates,k)
        check(conjugate(moved,inverse(gates),k)==probes, "inverse Clifford")
        check(all(sp(x,y,k)==sp(u,v,k) for x,u in zip(probes,moved)
                  for y,v in zip(probes,moved)), "Clifford form")
        L = (2*k+2)//3
        spaces = [[1 << (k+i) for i in range(L)],
                  [1 << (i//2+(i%2)*k) for i in range(L)],
                  [prng.getrandbits(2*k) for _ in range(L)]]
        packed = conjugate(sum(spaces,[]),audit["pull"],k)
        for j,typ in enumerate(("commuting","mixed","random")):
            xs = [x & mask(L+16*t) for x in packed[j*L:(j+1)*L]]
            check(rank(xs)==L, "separating projection "+typ)
        check(all(audit["spread"]), "larger spreading rank")
        check(audit["shear"]>k, "empty shear")
        print(f"binary circuit: {k} qubits, {len(gates)} gates, spread {audit['spread']},"
              f" all three projections of rank {L}")


    adj = dag
    trnorm = tn

    def sample(*shape):
        return gauss(rng, *shape)

    def state(d, degree=None):
        x = sample(d, degree or d)
        return (x @ adj(x)) / frob(x)**2

    def mpow(x, p):
        vals, vecs = eigh(x)
        check(min(vals) > -TOL, "matrix power on indefinite matrix")
        return (vecs * vals.map(lambda x: max(0, x)**p)) @ adj(vecs)

    def pmat(v, k):
        d = 1 << k
        x,z = v & (d-1),v >> k
        p = zeros((d,d))
        for y in range(d):
            p[y^x, y] = (-1)**parity(y & z)
        return p*(1j**parity(x & z))

    def basis_products(rows,k):
        ans = [eye(1 << k)]
        for r in rows:
            p = pmat(r,k)
            ans += [p @ a for a in ans]
        return array(ans)

    def span_words(rows):
        words = [0]
        for r in rows:
            words += [x^r for x in words]
        return words

    def corner(rows, v, psi, k):
        words = span_words(rows)
        stack = array([pmat(x,k) @ psi for x in words]).T
        return trnorm(adj(stack) @ pmat(v,k) @ stack)/len(words)

    def label_checks():
        # Every subspace of F2^4, including degenerate ones.
        seen = set()
        rho = state(4,2)
        for n in range(5):
            for rows in combinations(range(1,16),n):
                if rank(rows)<n:
                    continue
                key = tuple(sorted(span_words(rows)))
                if key in seen:
                    continue
                seen.add(key)
                d = len(key)
                vs = basis_products(rows,2)
                gram = contract("xij,yij->xy", vs@rho, vs.conj())/d
                proj = sum((trace(adj(v)@rho)/4)*v for v in vs)
                near(trnorm(gram-eye(d)/d), trnorm(proj-eye(4)/4), "Pauli algebra norm")
        check(len(seen)==67,"subspace enumeration")
        # Weighted Fourier identities with genuinely quantum side information.
        r, b, e = 2,4,3
        raws = [state(b*e,3) for _ in range(b)]
        sigma = state(e)
        wt = kron(eye(b),mpow(sigma,-.25))
        zs = [wt @ ((i+1)*x/10) @ wt for i,x in enumerate(raws)]
        p = [kron(pmat(x,r),eye(e)) for x in range(b*b)]
        vals = zeros((b,b*b))
        for u,v in indices(vals.shape):
            z = sum((-1)**parity(u&a)*x for a,x in enumerate(zs))
            val = trace((p[v]@z).reshape(b,e,b,e),axis1=0,axis2=2)
            vals[u,v] = frob(val)**2
        near(vals.sum(), b*b*sum(frob(z)**2 for z in zs), "weighted Parseval")
        for c,v in indices(vals.shape):
            fourier = sum((-1)**(parity(c&u)^sp(v,w,r))*vals[u,w]
                          for u,w in indices(vals.shape))
            rhs = b*b*sum(trace(z@p[v]@zs[a^c]@p[v]) for a,z in enumerate(zs))
            near(fourier,rhs,"weighted Fourier")
            check(fourier>=-TOL,"negative Fourier coefficient")
        print("Pauli tests: all 67 two-qubit subspaces, all 64 weighted Fourier identities")

    def overlap_checks():
        def mean(seq):
            return sum(seq)/len(seq)
        # In the first degree-one grid use r_0=graph(0), r_1=graph(X).
        # Each fresh inside assignment changes a bit shared with an earlier row.
        k, m = 5,4
        library,used = grid_sets(9,2,1)
        sets = [library[i] for i in (0,4,5,6)]
        inner = sets[1]
        check(len(set(sets[0])&set(inner))==1, "overlap not genuine")
        bits = prng.getrandbits(used) | (1 << sets[0][2])
        def sampled(u):
            s = bits
            for j,p in enumerate(inner):
                s = (s & ~(1 << p)) | (((u >> j)&1) << p)
            return [row(take_positions(s,S),k,2) for S in sets]
        families = [sampled(u) for u in range(16)]
        psi = sample(1 << k)
        psi /= frob(psi)
        base = [(1 << j) | (prng.getrandbits(1) << m) |
                (prng.getrandbits(k) << k) for j in range(m)]
        zlabels = [1 << (k+j) for j in range(m)]
        alt = sorted({rs[0] for rs in families})
        check(len(alt)==2,"overlap did not change a row")
        big = zlabels+[base[0] ^ (r << k) for r in alt]
        strict=0
        for rs in families:
            moved = conjugate(base,shear_gates(rs,k),k)
            for i,v in enumerate(base):
                diag = sum(parity(v & r) << j for j,r in enumerate(rs))
                check(moved[i]==v^((rs[i]^diag)<<k),"symmetric shear")
            simple = base[1]^(rs[1]<<k)
            enlarged = corner(big,simple,psi,k)
            changed = corner(big,moved[1],psi,k)
            near(enlarged,changed,"row permutation in the corner")
            small = corner(moved[:1],moved[1],psi,k)
            check(small<=enlarged+TOL,"pinching did not contract")
            strict += int(small+1e-5<enlarged)
        check(strict>0,"pinching check was vacuous")

        # Second moment on a translated Z subgroup. S is the weight of B.1.
        k,a=5,2
        d, s = 1<<k, 1<<a
        psi=array([cmath.exp(1j*rng.uniform(-3,3)) for _ in range(d)])/sqrt(d)
        vs=basis_products([3|(6<<k), 5|(10<<k)],k)
        joint=(vs @ psi).T/sqrt(s)
        sigma=(joint.T@joint.conj()+eye(s)/s)/2
        weighted=joint@mpow(sigma,-.25).T
        v=7|(9<<k)
        def sq(Q, lab):
            return frob(adj(Q) @ pmat(lab,k) @ Q)**2
        vals=[sq(weighted,v^(w<<k)) for w in range(d)]
        center=[sq(weighted,w<<k) for w in range(d)]
        check(mean(vals)<=mean(center)+TOL,"Z coset inequality")
        near(mean(center),sum(frob(q)**4 for q in weighted), "Z Parseval")
        check(mean(center)<=2*s/d+TOL, "weighted diagonal estimate")
        test = [row(u,k,4) for u in range(256)]
        bias=max(abs(sum((-1)**parity(f&x) for x in test))/len(test)
                 for f in range(1,d))
        expected=mean([vals[x] for x in test])
        check(expected<=mean(vals)+bias*sq(weighted,0)+TOL,"biased coset")
        actual=mean([trnorm(adj(joint) @ pmat(v^(x<<k),k) @ joint)**2 for x in test])
        check(actual<=expected+TOL and expected<=2*s/d+2*bias<1, "shear estimate")
        print(f"shear: {strict}/16 strict corner contractions, mean cost {actual:.6f}"
              f" <= {2*s/d+2*bias:.6f}")

    def tag_checks():
        # Count over masks, not just over a preselected fixed forged tag.
        j,h=4,2
        N,D=1<<j,1<<h
        for r,r2 in product(range(N),repeat=2):
            if r==r2:
                continue
            counts=zeros((D,D))
            for u,c in product(range(N),range(D)):
                counts[c^(gf(u,r,j)&(D-1)), c^(gf(u,r2,j)&(D-1))]+=1
            check(all(x==N//D for x in counts.data),"tag pairwise independence")
        for i in range(N):
            counts=zeros((N,D,D))
            for u,c in product(range(N),range(D)):
                seen=c ^ (gf(u,i,j)&(D-1))
                for altered in range(N):
                    if altered!=i:
                        counts[altered,seen,c^(gf(u,altered,j)&(D-1))]+=1
            check(all(x==N//D for j,row0 in enumerate(counts) if j!=i for x in row0.data), "changed public index")
        print("tag: exact conditional counts for every ordered distinct nonce/index pair")

    def choi_checks():
        # Compare forward channel, transposed Choi leg, and full coherent label Gram.
        r,k = 3,2
        B,D=1<<r,1<<k
        env=3
        Kraus = orthogonalize(sample(env*D,B)).reshape(env,D,B)
        J0=contract("tei,tfj->iejf",Kraus,Kraus.conj())/B
        near(contract("ieje->ij",J0),eye(B)/B,"channel normalization")
        h=array([[1,1],[1,-1]])/sqrt(2)
        U=kron(kron(h,diag([1,1j])@h),diag([1,1j]))
        U=diag([(-1)**(((x>>2)&1)*(x&1)) for x in range(B)])@U
        shifts = span_words([2, 1|(1<<r), 6|(4<<r)])
        pads = span_words([9,19,32])
        gram=zeros((D**2,D,D**2,D))
        out=zeros((D,D,D,D))
        copy=zeros(out.shape)
        classical_energies=0.0
        for a in range(B):
            sh, pad = pmat(shifts[a],r),pmat(pads[a],r)
            V=sh@pad@U
            amp=(Kraus@V).reshape(env,D,D,B//D)
            out+=contract("teiy,tfjy->iejf",amp,amp.conj())/B**2
            back=contract("pi,peuf,uj->iejf",V,J0,V.conj())
            copy+=contract("iaejaf->iejf",back.reshape(D,B//D,D,D,B//D,D))/B
            shifted=contract("pi,peuf,uj->iejf",sh,J0,sh.conj())
            classical_energies+=D*frob(shifted/B)**2
            signs=[]
            for v in range(D**2):
                z=U@kron(pmat(v,k),eye(B//D))@adj(U)
                signs.append((pad@z@adj(pad)).T)
            signs=array(signs)
            pair = contract("xip,yiu->xpyu", signs, signs.conj())
            gram += contract("xpyu,peuf->xeyf", pair, shifted)/(D**2*B)
        near(out,copy,"normalized input-copy transpose")
        near(classical_energies,D*frob(J0)**2/B,"classical collision factor")
        check(classical_energies<=D**2/B**2+TOL,"pinching budget")
        result=out.reshape(D*D,D*D)
        Je=contract("ieif->ef",J0)
        actual=trnorm(result-kron(eye(D)/D,Je))
        lifted=trnorm(gram.reshape(D**3,D**3)-kron(eye(D**2)/D**2,Je))
        near(actual,lifted,"full label algebra")
        check(actual>1e-4,"trivial channel test")
        print(f"Choi: forward, transpose, and Gram comparisons agree, distance {actual:.6f}")

    def carrier_checks():
        # Resolvent on a nontracial Hilbert-Schmidt realization of M_3.
        d=3
        weights=array([.04,.23,.73])
        om=diag(weights.map(sqrt))
        z=sample(d,d)
        y=sample(d,d)
        lam=.76
        ratio=weights[:,None]/weights[None,:]
        x=(om@y)/(lam+ratio) @ spectral_function(om, lambda a: 1/a)
        check(op(x)<=op(y)/(2*sqrt(lam))+TOL,"modular bound")
        for _ in range(4):
            a,b=sample(d,d),sample(d,d)
            near(vdot(a@om,b@om@y),lam*vdot(a@om,b@x@om)+vdot(a@adj(x)@om,b@om),
                 "modular resolvent right action")
        step=.02
        def integrand(j):
            t = j*step
            factor = step*cmath.exp(-1j*t*math.log(lam))/(2*sqrt(lam)*math.cosh(math.pi*t))
            return factor*ratio.map(lambda x: cmath.exp(1j*t*math.log(x)))*y
        yavg = sum(integrand(j) for j in range(-550,551))
        near(z@x,z@yavg,"Fourier inversion of the modular orbit")
        # Whole-block compression by a projection that does not reduce the dilation.
        ni,no,l,env=2,3,4,2
        Q = orthogonalize(sample(no*env*l,ni*l)).reshape(no,env,l,ni,l)
        C=contract("rtxia,stxjb->riasjb",Q.conj(),Q)
        u=orthogonalize(sample(l,2))
        Cp=contract("ap,riasjb,bq->ripsjq",u.conj(),C,u)
        near(contract("riprjq->ipjq",Cp).reshape(4,4),eye(4),"compressed unitality")
        M=Cp.reshape(no*4,no*4)
        check(min(eigenvalues(M))>-TOL, "compressed Choi positivity")
        V=mpow(M,.5).reshape(no*4,no,ni*2)
        near(contract("tri,trj->ij",V.conj(),V),eye(4),"fresh dilation")
        wrong=contract("xp,rtxia,ab->rtpib",u.conj(),Q,u).reshape(-1,4)
        check(frob(adj(wrong)@wrong-eye(4))>.05,"ineffective Kraus countercheck")
        # Fine D blocks are singular and do not commute with their F blocks.
        ds=[state(3,2)*.3,state(3,2)*.2]
        fs=[z+state(3)*.25 for z in ds]
        D,F=sum(ds),sum(fs)
        def resolvent(B,A,t):
            f,U=eigh(B)
            p,V=eigh(A)
            pos=p>1e-11
            p,V=p[pos],V[:,pos]
            v=mpow(A,.5)
            coeff=adj(U)@v@V
            return U@(coeff/(t+f[:,None]/p))@adj(V),v
        gaps=[]
        for t in (.005,.1,1,4,80):
            w,v=resolvent(F,D,t)
            delta=-vdot(v,w).real
            err=0
            lift_norm=0
            for A,B in zip(ds,fs):
                wf,vf=resolvent(B,A,t)
                lifted=w@mpow(D,-.5)@vf
                err+=frob(wf-lifted)**2
                lift_norm+=frob(lifted)**2
                delta+=vdot(vf,wf).real
            near(lift_norm,frob(w)**2,"common amplitude lift")
            check(delta>=t*err-TOL,"3a with singular finer densities")
            gaps.append(delta-t*err)
        check(max(gaps)>1e-4, "zero resolvent gaps")
        print("carrier: whole Choi block, right action, modular integral, singular resolvents OK")

    def cutoff_checks():
        d,R=8,3
        # Coherently entangled extension. The first marginal has one outlier.
        raw=[state(d*R,2) for _ in range(5)]
        raw[0]=kron(diag([1]+[0]*(d-1)),state(R))
        joint=sum(raw)/len(raw)
        def marginal(a):
            return contract("iaja->ij",a.reshape(d,R,d,R))
        D=marginal(joint)
        w,U=eigh(D)
        keep=U[:,w<=2/d]
        check(0<keep.shape[1]<d, "cutoff never triggered")
        P=kron(keep@adj(keep),eye(R))
        def refill(X):
            bad=(eye(d*R)-P)@X@(eye(d*R)-P)
            return P@X@P+kron(eye(d)/d,contract("iaib->ab",bad.reshape(d,R,d,R)))
        dist=sum(trnorm(refill(x)-x) for x in raw)/len(raw)
        clipped=marginal(refill(joint))
        near(trace(clipped),1,"refill trace")
        check(dist<=6*sqrt(trnorm(D-eye(d)/d)), "cutoff damage")
        check(max(eigenvalues(clipped))<=3/d+TOL,"cutoff domination")
        near(contract("iaib->ab",refill(joint).reshape(d,R,d,R)),
             contract("iaib->ab",joint.reshape(d,R,d,R)),"extension marginal")
        print("cutoff: nonempty high spectrum, refill order and extension marginal OK")

    def interference_checks():
        # Direct amplified cross term versus rectangular pullback.
        m,i,o,c,b,e,r=2,3,2,3,2,4,3
        K=orthogonalize(sample(2*i,m)).reshape(2,i,m)
        W=sample(o,c,b)
        U=sample(e,c,i)
        V=sample(o,e,b,i)
        VL=contract("eci,ocb->oebi",U,W)
        ket=sample(b,m,r)
        ket/=frob(ket)
        H=state(o*r,4).reshape(o,r,o,r)
        dep=eye(i*m).reshape(i*m,i,m)/sqrt(i)
        def cross(A,B,channel):
            def action(mat):
                return contract("oebi,tim,bmr->toer",mat,channel,ket)
            return contract("toer,orps,tpes->",action(A).conj(),H,action(B))
        for V2 in (V,VL):
            actual=cross(VL,V2,K)-cross(VL,V2,dep)
            M=contract("eci,oebj->ocibj",U.conj(),V2)
            pull=contract("tim,ocibj,tjn->ocmbn",K.conj(),M,K)
            avg=contract("ocibi,mn->ocmbn",M,eye(m))/i
            second=contract("ocmbn,bnr->ocmr",pull-avg,ket)
            first=contract("orps,ocb,bmr->pcms",H.conj(),W,ket)
            near(actual,vdot(first,second),"interference pullback with reference")
            check(abs(actual)>.01,"zero cross term")
        for channel in (K,dep):
            left=cross(V,V,channel)-cross(V-VL,V-VL,channel)
            right=2*cross(VL,V,channel).real-cross(VL,VL,channel)
            near(left,right,"signed restoration")
        print("interference: both rectangular pairings and the signed sum agree")

    def cyclic_list(m):
        """Greedy cyclic shifts with Gaussian integer coefficients.
        The common denominator after j updates is 16**j.
        """
        if m==1:
            return [0]
        choices=[]
        data=[]
        for re,im in ((1,0),(-1,0),(0,-1),(0,1)):
            data.append((re,im,[1]+[0]*(m-1),[0]*m,1))
        for _ in range(256*ceil(log2(4*m))):
            def objective(x):
                total=0
                for re,im,A,B,mass in data:
                    a0=16*A[0]+re*(A[-x]+A[x])+im*(B[x]-B[-x])
                    total+=m*a0-(16+2*re)*mass
                return total
            x=min(range(m),key=objective)
            choices.append(x)
            new=[]
            for re,im,A,B,mass in data:
                R,I=[],[]
                for j in range(m):
                    p,q=j-x,(j+x)%m
                    R.append(16*A[j]+re*(A[p]+A[q])+im*(B[q]-B[p]))
                    I.append(16*B[j]+im*(A[p]-A[q])+re*(B[p]+B[q]))
                new.append((re,im,R,I,mass*(16+2*re)))
            data=new
        return choices

    def budget_checks():
        for m in (5,8,16):
            sh=array(cyclic_list(m))
            moduli=[abs(sh.map(lambda j: cmath.exp(2j*math.pi*f*j/m)).mean()) for f in range(1,m)]
            check(max(moduli)<=.5,"cyclic averaging gap")
        # Exact leading coefficients, independent of the astronomical tree threshold.
        for a in (7,8,20,50,100):
            x=Fraction(1,2**a)
            R=1-4*x
            K=(Fraction(3,4)-x)*R
            jmin,jmax=x/64,x/32
            r1=x/4096/1024
            gamma=x/4096/2**22
            check(K/2>Fraction(3,8)-10*x, "rate slack")
            check(3*R-4*K>0 and 2*K-R < 2*K/3,"coherent/rank budgets")
            check(R+jmax<1 and R+4*jmax<1-3*x,"length/key budget")
            check(4*jmax<x/4 and x/4+4*x/100<x, "report fit")
            check(10*r1<jmin/8 and 8*gamma<r1/2,"unfolded norm and prefix cuts")
        # Finite-width radical recurrence for the actual rounded batch rule.
        for start in range(2,1001):
            rem=start
            v=0
            it=0
            t=5
            while rem:
                b=(rem+1)//2
                rem-=b
                # Maximize over every integer old radical dimension up to v.
                v=max(b,abs(v-b))+2*t
                it+=1
                check(v<=b+it*(2*t+1),"radical recurrence")
            check(v<=4*it*t,"final radical")
        # Floors in the corner estimate, tested past the elementary k/t threshold.
        for t in (2,16,256):
            for k in range(4096*t,4096*t+1536):
                m1=(2*k+2)//3+16*t
                a=15*k//32
                u=a+15*(k-a)//32
                check(40*(u-m1-2*(k//256))>=k,"corner slack")
        print("cyclic lists, exact leading budgets, radical recurrence and corner slack OK")

    def main():
        circuit_checks()
        label_checks()
        overlap_checks()
        tag_checks()
        choi_checks()
        carrier_checks()
        cutoff_checks()
        interference_checks()
        budget_checks()
        print("PASS finite CQ identities and circuit fixtures")

    main()


def coherent_control_test():
    """Check the orientation of the transferred off-diagonal block."""
    # A dyadic pure state on the retained copy and a second wire.
    v = array([1, 1j, -1, 1]).reshape(4, 1)/2
    rho = v@dag(v)
    swap = array([[1,0,0,0], [0,0,1,0], [0,1,0,0], [0,0,0,1]])
    test = swap@diag([1j,1,-1,-1j])
    flip = array([[0,1], [1,0]])
    phase = diag([1,1j])
    unitaries = [kron(u,eye(2)) for u in (eye(2),flip,phase,flip@phase)]
    probe = kron(array([[0,0], [1,0]]),test)
    reversed_probe = kron(array([[0,1], [0,0]]),test)
    nonreal = reversed_failures = 0
    for u,w in product(unitaries,repeat=2):
        # Stack both arms without 1/sqrt(2) and divide the density by two.
        t = join([u,w])
        post = t@rho@dag(t)/2
        assert trace(post) == trace(rho) == 1
        expected = trace(dag(w)@test@u@rho)
        assert 2*trace(probe@post) == expected
        nonreal += (expected.imag != 0)
        reversed_failures += (2*trace(reversed_probe@post) != expected)
    assert nonreal and reversed_failures
    print("PASS one-qubit control, 16 ordered pairs,", nonreal, "nonreal values")


def purity_independence_test():
    """A fixed lab-controlled Pauli against a uniform X or Z basis check."""
    bases = (array([[0, 1], [1, 0]]), diag([1, -1]))
    # Columns are the two lab flags. For fixed flags the nonidentity
    # test passes half the time. A lab flag revealing the basis breaks it.
    table = []
    for axis in bases:
        projs = [(eye(2)+axis*sign)*F(1,2) for sign in (1,-1)]
        assert (sum(projs)/2).data == (eye(2)/2).data
        table.append([sum(trace(p@u@p@u.T) for p in projs)*F(1,2)
                      for u in bases])
    assert table == [[1, 0], [0, 1]]
    assert sum(map(sum, table))*F(1,4) == F(1,2)
    assert (table[0][0]+table[1][1])*F(1,2) == 1
    print("PASS purity control, independent lab 1/2, basis-dependent lab 1")


def share_length_tests():
    """Check the updated CQ budgets at both ends of dyadic intervals."""
    # The sample h=P^32 dominates the asymptotic O(P^28 polylog(n))
    # eventually. This is an arithmetic fixture, not a threshold for the list.
    count = 0
    for p in (1 << 10, 1 << 17):
        for n in ((p//2)**1000+1, p**1000):
            assert (p//2)**1000 < n <= p**1000
            m, h, d, e, f = p**100, p**32, p**36, p**320, p**320
            for dx in (8, 12, 21):
                x = F(1, 1 << dx)
                j = 1 << ((ceil(x*n/64)-1).bit_length())
                assert e <= j and F(j,2) < x*n/64 <= j
                assert m**3+m <= f and 2*h < m//5
                for private in (False, True):
                    r = int(((F(1, 2) if private else 1)-4*x)*n)
                    k = r if private else int((F(3,4)-x)*r)
                    ka = 2*r+m if private else r
                    key = ka+f+3*h+6*m+m*m+4*j
                    quantum = d+e+j+3*h+2*m+r
                    assert key <= (1-3*x)*n and ka <= n
                    assert quantum <= (n//2 if private else n)
                    target = F(1,4) if private else F(3,8)
                    assert F(k,2*n) > target-10*x
                    if private and n%2 == 0:
                        assert F(k,n+n//2) > F(1,3)-10*x
                    count += 1
    print("PASS revised key and share budgets,", count, "CQ arithmetic examples")


def converse_tests():
    """Exact arithmetic for the threshold, the two-copy average and the twirl."""
    # Two noncommuting spectral resolutions on F x B. Both positive
    # eigenvalues of omega are 1/2. The FB basis uses B as the low bit.
    a, b = F(5, 13), F(12, 13)
    columns = array([[a, 0, 0, b], [0, b, a, 0]]).T
    omega = (columns @ columns.T)*F(1, 2)
    marginal = trace(omega.reshape(2, 2, 2, 2), 0, 2)
    g = kron(eye(2), marginal)*F(1, 2)
    assert trace(omega.reshape(2, 2, 2, 2), 1, 3).data == (eye(2)*F(1, 2)).data
    assert (g@omega).data != (omega@g).data
    # h=1, 2^q=2. The dyadic cutoff really removes part of each column.
    kept = diag([int(g[i, i] >= F(1, 8)) for i in range(4)]) @ columns
    weight = trace(kept.T @ kept)*F(1, 2)
    assert weight == b*b == trace(columns.T @ kept)*F(1, 2)
    smooth = (kept @ kept.T)*F(1, 2)/weight
    assert trace(smooth) == 1
    majorant = g*8/weight - smooth
    assert all(x >= 0 if i == j else x == 0
               for i, row in enumerate(majorant) for j, x in enumerate(row))

    # On two qubits, enumerate all ordered images of X_T and Z_T.
    # Each anticommuting pair extends to equally many symplectic bases.
    # Signs do not affect P tensor P. Track Hermitian Y phases as integers.
    def parity(z):
        return bin(z).count("1") % 2

    def anti(u, v):
        return parity(((u & 3) & (v >> 2)) ^ ((v & 3) & (u >> 2)))

    triples = [(u, v, u ^ v) for u, v in product(range(1, 16), repeat=2)
               if anti(u, v)]
    assert len(triples) == 120
    freq = Counter(p for row in triples for p in row)
    assert set(freq.values()) == {24} and len(freq) == 15
    d1, d2, D = 2, 2, 4
    c = F(d1*(d2*d2-1), D*D-1)
    f = F(d2*(d1*d1-1), D*D-1)
    swap_mean = zeros((D*D, D*D))
    for p, count in [(0, len(triples))]+list(freq.items()):
        x, z = p & 3, p >> 2
        for i, j in product(range(D), repeat=2):
            sign = (-1)**parity(z & (i ^ j ^ x))
            swap_mean[D*(i ^ x)+(j ^ x), D*i+j] += F(sign*count, d1*len(triples))
    for i, j, l, m in product(range(D), repeat=4):
        assert swap_mean[D*i+j, D*l+m] == c*((i,j)==(l,m))+f*((i,j)==(m,l))

    # A correlated theta_FB with omega_B=diag(16,1)/17. For whitening
    # omit a common sqrt(17) and restore it when squaring. The two
    # commuting F observables cannot both lie in a one-qubit frame.
    sig = diag([F(16,17), F(1,17)])
    x = array([[0, 1], [1, 0]])
    z = diag([1, -1])
    scale = F(1, 64)
    terms = {4: x*scale, 8: z*scale}
    theta = (kron(eye(D), sig)+kron(kron(eye(2), z), terms[4])
             +kron(kron(z, eye(2)), terms[8]))*F(1, D)
    # Strict diagonal dominance proves positivity of theta and 2G-theta.
    for mat in (theta, kron(eye(D), sig)*F(2, D)-theta):
        assert all(row[i] > sum(abs(y) for j, y in enumerate(row) if j != i)
                   for i, row in enumerate(mat))
    w = diag([F(1,2), 1])

    def whitened_purity(mat):
        a0 = kron(eye(len(mat)//2), w)
        white = a0@mat@a0
        return 17*trace(white@white)

    total = whitened_purity(theta)
    reduced = trace(theta.reshape(D, 2, D, 2), 0, 2)
    assert reduced.data == sig.data and total <= F(2, D)
    kept_purity = whitened_purity(reduced)
    centered = norm2 = 0
    for row in triples:
        active = [p for p in row if p in terms]
        assert len(active) <= 1
        # A local change of basis sends any one surviving Pauli to Z.
        delta = kron(z, terms[active[0]] if active else zeros((2,2)))*F(1, d1)
        # delta^2 is scalar, hence ||delta||_1^2 = 4 tr(delta^2).
        square = delta@delta
        assert square.data == (eye(4)*square[0,0]).data
        lhs, rhs = 4*trace(square), whitened_purity(delta)
        assert lhs <= d1*rhs
        centered += rhs
        norm2 += lhs
    centered /= len(triples)
    norm2 /= len(triples)
    assert centered == (c-F(1,d1))*kept_purity + f*total
    assert 0 < norm2 <= d1*centered <= F(d1,d2)*total
    assert norm2 == F(1,2560)
    print("PASS exact QQ cutoff, 120 frames, all 256 swap entries, E||delta||_1^2 =", norm2)

    # Qubit amplitude damping. Survival amplitude 3/5, jump amplitude 4/5.
    # Compute F_e from Kraus traces and average affine Bloch maps over all
    # 24 orientation-preserving signed permutations, including translation.
    k0, k1 = diag([1,F(3,5)]), array([[0,F(4,5)],[0,0]])
    assert (k0.T@k0+k1.T@k1).data == eye(2).data
    fe = sum(trace(k)**2 for k in (k0, k1))*F(1,4)
    eta = (4*fe-1)/3
    linear = diag([F(3,5), F(3,5), F(9,25)])
    shift = array([0,0,F(16,25)])
    mats, shifts = [], []
    for perm in itertools.permutations(range(3)):
        inv = sum(perm[i] > perm[j] for i,j in combinations(range(3),2))
        for signs in product((-1,1), repeat=3):
            if (-1)**inv*math.prod(signs) == 1:
                rot = array([[signs[i]*int(perm[i]==j) for j in range(3)]
                             for i in range(3)])
                mats.append(rot.T@linear@rot)
                shifts.append(rot.T@shift)
    assert len(mats) == 24 and sum(shifts).data == [0]*3
    assert (sum(mats)/24).data == (eye(3)*eta).data and eta == F(13,25)
    joint = diag([F(1,2),0,F(1,6),F(1,3)])
    prod0 = kron(eye(2),trace(joint.reshape(2,2,2,2),0,2))*F(1,2)
    post = eta*joint+(1-eta)*eye(4)*F(1,4)
    prod1 = kron(eye(2),trace(post.reshape(2,2,2,2),0,2))*F(1,2)
    assert any((joint-prod0).data) and (post-prod1).data == (eta*(joint-prod0)).data
    # Saturation of the Schmidt-rank witness for t=1, k=2.
    bell4 = eye(4).reshape(16)*F(1,2)
    cut = diag([1,1,0,0]).reshape(16)
    assert vdot(bell4,cut)**2/vdot(cut,cut) == F(2,4)
    # CQ sign flip, including the factor of two from the input norm.
    assert (x@z@x).data == (-z).data and sum(abs(z).data) == 2
    print("PASS exact transmission twirl, centered correlation, Schmidt overlap and CQ flip")


def six_query_tests():
    """Exact finite-field, ordered-product and evaluation fixtures."""
    from fractions import Fraction as F
    from itertools import combinations, product, permutations
    from functools import lru_cache, reduce
    from math import factorial
    from operator import xor
    from hashlib import sha256

    def check(ok, msg="check failed"):
        if not ok:
            raise AssertionError(msg)

    def mul(a,b,mod=11):
        p=0
        while b:
            if b&1: p ^= a
            a <<= 1
            if a >= 1 << (mod.bit_length()-1): a ^= mod
            b >>= 1
        return p

    def cube(a,mod=11):
        return mul(a,mul(a,a,mod),mod)

    def add(x,y,k=1):
        z=x.copy()
        for a,b in y.items():
            z[a]=z.get(a,0)+k*b
            if not z[a]: del z[a]
        return z

    def scale(x,k):
        return {i:v*k for i,v in x.items() if v*k}

    def inv(B):
        n=len(B)
        U=[list(map(F,r))+[F(j==i) for j in range(n)] for i,r in enumerate(B)]
        for i in range(n):
            j=next(j for j in range(i,n) if U[j][i])
            U[i],U[j]=U[j],U[i]
            U[i]=[x/U[i][i] for x in U[i]]
            for j in range(n):
                if i!=j and U[j][i]:
                    U[j]=[x-U[j][i]*y for x,y in zip(U[j],U[i])]
        return [r[n:] for r in U]

    def matching(n,version=0):
        # Construct all three matrices here. The two digests are fixed
        # regression constants for the row-major serialization, not file hashes.
        E=list(product(range(n), repeat=2))
        def valid(t):
            return len(t)==len({x for x,y in t})==len({y for x,y in t})
        B=[frozenset()]+[frozenset([e]) for e in E]+[frozenset(c) for c in combinations(E,2) if valid(c)]
        h2=(0,1,2,4,3)
        c2=((5,6,4,1,7),(1,0,3,2,5))[version]
        density=F(1,(300,500)[version])
        def flags(indices,f):
            return (reduce(xor,indices)==0, reduce(xor,(f[i] for i in indices))==0)
        def g0(t):
            if not valid(t): return 0
            r=len(t)
            if n==4: return (1,F(1,16),F(1,192),F(1,1536),0)[r]
            k=1
            if r==4:
                rows,cols=zip(*t)
                H,C=flags(rows,h2),flags(cols,c2)
                if any(C):
                    k=0 if all(C) else 8*int(H[C.index(True)])
            return density**r * F(factorial(5-r),factorial(5)) * k
        G=[[g0(x|y) for y in B] for x in B]
        if n==5:
            check(len(G)==226)
            digest=sha256(' '.join(str(x) for row in G for x in row).encode()).hexdigest()
            check(digest==("8447ecb5533a8c956061135b129d908921f64f44c1e54ff6ac1b873ef7c210d0",
                           "0d3696f54fcbe2be0418aead3d411a46b6c61cf6d1b8095a11e4a367b3565ce4")[version],
                  "unexpected rational Gram serialization")
            h=[16**len(x) for x in B]
            for i,r in enumerate(G):
                check(2*r[i]*h[i]>sum(abs(v)*k for v,k in zip(r,h)), "scaled Gram")
        def dot(x,y):
            return sum(u*v*G[i][j] for i,u in x.items() for j,v in y.items())
        @lru_cache(None)
        def space(t,u):
            L=[i for i,b in enumerate(B) if (t,u) in b]
            return L,inv([[G[i][j] for j in L] for i in L])
        def P(t,u,x):
            L,H=space(t,u)
            if all(j in L for j in x): return x
            b=[sum(G[i][j]*c for j,c in x.items()) for i in L]
            y={i:sum(a*v for a,v in zip(r,b)) for i,r in zip(L,H)}
            return {i:v for i,v in y.items() if v}
        w={0:1}
        z=w
        edges=((3,3),(0,0),(1,1),(2,2)) if n==4 else ((1,4-version),(2,2),(3,1),(4,0))
        for i,j in reversed(edges): z=P(i,j,z)
        d=P(*edges[0],P(*edges[2],w))
        check(dot(w,z)==0 and dot(z,z)>0, "scalar versus vector")
        check(P(0,0,P(1,1,P(2,2,w)))!=P(1,1,P(0,0,P(2,2,w))))
        if n==4:
            check(dot(d,z)==F(115,1990656))
        else:
            check(dot(d,z)==(F(539249,788194800000000000), F(499583,5628750000000000000))[version])
            check(dot(d,z)>F(1,8**32) and dot(z,z)>F(1,8**64))
            print("Matching",len(G),"Gram","witness",dot(d,z))
        for i in range(n):
            for j in range(i):
                for k in range(n):
                    check(not any(G[c][e] for c,x in enumerate(B) if (k,i) in x
                                  for e,y in enumerate(B) if (k,j) in y))
        return w,P,dot

    def parity():
        d=512
        # x^9 + x^4 + 1 has no root in F_8 and divides X^512-X.
        check(power(2,512,0x211)==2 and power(2,8,0x211)!=2)
        f=[cube(j,0x211) for j in range(d)]
        check(len(set(f))==d)
        def A(t,a,z):
            y={}
            for i,b in z.items():
                k=i^t
                c=d*int((f[i]^f[k])==a)
                y[i]=y.get(i,0)+F(c+1,2*d)*b
                y[k]=y.get(k,0)+F(c-1,2*d)*b
            return {i:a for i,a in y.items() if a}
        def dot(x,y): return sum(v*y.get(i,0) for i,v in x.items())
        # Sum over y,b by exact Walsh orthogonality. The two surviving
        # coordinates of the (j,k) entry are x=j+k and a=f(j)+f(k).
        raw=0
        for x in range(d):
            for j in range(d):
                k=j^x
                raw+=A(x,f[j]^f[k],{j:1}).get(k,0)
        raw/=d*d
        mixed=(raw+F(1,d))/2
        check(mixed==F((d+1)**2,4*d*d))
        w={0:1,1:2,2:-3,3:1}
        def B(t,b,z):
            v=[(-1)**(bin((t&i)^(b&f[i])).count("1")%2) for i in range(d)]
            c=F(sum(v[i]*a for i,a in z.items()),2*d)
            return {i:c*a+F(z.get(i,0),2*d) for i,a in enumerate(v) if c*a+F(z.get(i,0),2*d)}
        check(A(1,f[1],A(2,f[2],w))!=A(2,f[2],A(1,f[1],w)))
        check(B(1,1,B(2,2,w))!=B(2,2,B(1,1,w)))
        print("Parity, h=9, mixed bias", mixed)
        return w,A,B,dot

    def history_test(w,P,dot,sets,us):
        # Both directions of the tensor estimate with the *actual* defect,
        # including failures of the repeated-column word premise.
        for reverse in (False,True):
            for mask in (0,1):
                order=[us if reverse else g for g in sets]
                X={i:scale(w,(-1)**(sum(i)+mask*i[0]*i[-1])*(1+(sum(i)%3))) for i in product(*order)}
                E0=sum(dot(z,z) for z in X.values())
                err=0
                for ts in sets[::-1]:
                    Y={}
                    for key in set(k[:-1] for k in X):
                        for j in (ts if reverse else us):
                            Y[(j,)+key]={}
                    # Store processed slots at the front.
                    for key in set(k[:-1] for k in X):
                        for u in us:
                            V=[P(t,u,X[key+((u if reverse else t),)]) for t in ts]
                            err+=sum(2*abs(dot(x,y)) for x,y in combinations(V,2))
                            for t,v in zip(ts,V):
                                j=(t if reverse else u)
                                Y[(j,)+key]=add(Y[(j,)+key],v)
                    X=Y
                    check(sum(dot(z,z) for z in X.values())<=E0+err, "ordered history")
                # A two-coordinate contraction test.
                a,b=list(X.values())[:2]
                m=dot(a,a)+dot(b,b)
                check((2*dot(a,b))**2<=m*m)
        return True

    def cut_test(w,P,dot):
        # A scalar-index dual ball at a 3 | 3 cut. Use 2-outcome
        # coarse-grainings of actual effects, retaining their complements.
        # Compute both the Gram pairing and the direct six-letter value.
        def step(k,x):
            t,u,sign=k
            y=P(t,u,x)
            return add(x,y,-1) if sign else y
        def word(seq):
            z=w
            for k in seq: z=step(k,z)
            return z
        left=[((1,1,1),(2,0,1),(3,0,b)) for b in range(2)]
        right=[((2,0,1),(3,0,1),(1,1,b)) for b in range(2)]
        X=[word(k) for k in left]
        Y=[word(k) for k in right]
        n1=sum(dot(x,x) for x in X)
        n2=sum(dot(y,y) for y in Y)
        check(0<n1<=dot(w,w) and 0<n2<=dot(w,w))
        a,b,c,d=[dot(x,y) for x in X for y in Y]
        for i,j in product(range(2),repeat=2):
            check(dot(X[i],Y[j])==dot(w,word(right[j]+left[i][::-1])))
        # Exact squared trace norm of a 2 x 2 real matrix.
        nuclear2=a*a+b*b+c*c+d*d+2*abs(a*d-b*c)
        check(nuclear2<=n1*n2)
        for k,l in product((0,1),repeat=2):
            value=a+(-1)**k*b+(-1)**l*c-(-1)**(k+l)*d
            check(value**2<=2*nuclear2)
        # Check the Hilbert centering identity on the two rows.
        dev=add(X[0],X[1],-1)
        check(dot(dev,dev)==2*dot(X[0],X[0])+2*dot(X[1],X[1])-dot(add(*X),add(*X)))
        # Project a slightly enlarged positive Gram matrix. Its eigenvalues
        # sum to 1+eta. The residual is normal to the trace-norm ball.
        u,v,r=(F(dot(X[i],X[j]),n1) for i,j in ((0,0),(0,1),(1,1)))
        det=u*r-v*v
        check(u+r==1 and det>=0)
        eta=min(F(1,256),det) if det else F(1,256)
        a,b,c=((1+eta)*t for t in (u,v,r))
        A,B,C=(a-eta/2,b,c-eta/2) if det else (u,v,r)
        check(A+C==1 and A*C>=B*B)
        x,y,z=a-A,b-B,c-C
        check(x*A+2*y*B+z*C==(eta/2 if det else eta))
        check(x*x+2*y*y+z*z<=eta**2)
        resolvent_test(w,P,dot)

    @lru_cache(None)
    def finite_walk():
        # Paired involutions over F_8. Invert I-T plus the mean projection.
        F8=range(8)
        a0,a1,a,ap=[v for v in F8 if tracef(v,11)]
        def J(k,x):
            return mul(k,power(x,6,11))
        def adj(s,r):
            return [8*(s^1)+(r^1)]+[8*J(k,s)+J(l,r)
                                     for k,l in ((a0,a0),(a1,a1),(a,ap))]
        G=[adj(s,r) for s,r in product(F8,repeat=2)]
        L=len(G)
        B=[[F(4*(i==j)-G[i].count(j),8)+F(1,L) for j in range(L)] for i in range(L)]
        return G,inv(B)

    def resolvent_test(w,P,dot):
        # Evaluate the centered inverse and its energy bound on arrays of
        # actual word vectors, using their small Gram matrix as coordinates.
        G,H=finite_walk()
        L=len(G)
        a,b=P(1,1,w),P(2,0,w)
        V=[w,a,b,P(1,1,b),P(2,0,a)]
        M=[[dot(x,y) for x in V] for y in V]
        def inner(x,y):
            return sum(i*j*M[k][l] for k,i in enumerate(x) for l,j in enumerate(y))
        def diff(x,y): return tuple(a-b for a,b in zip(x,y))
        def mean(rows): return tuple(F(sum(c),len(rows)) for c in zip(*rows))
        U=[(s-r,s^r,mul(s,r),mul(s,s)^r,s^mul(r,r)) for s,r in product(range(8),repeat=2)]
        mu=mean(U)
        X=[diff(x,mu) for x in U]
        D=[diff(x,mean([x]*4+[X[j] for j in G[i]])) for i,x in enumerate(X)]
        check(not any(mean(D)))
        for row,x in zip(H,X):
            check(tuple(sum(a*b for a,b in zip(row,c)) for c in zip(*D))==x)
        energy=sum(inner(x,d) for x,d in zip(X,D))
        edges=[diff(x,X[j]) for i,x in enumerate(X) for j in G[i]]
        check(16*energy==sum(inner(y,y) for y in edges))
        size=sum(inner(x,x) for x in X)
        check(0<size<=8*L**2*energy)
        check(size<=(8*L**2)**2*sum(inner(d,d) for d in D))

    def one_way_example():
        # Integer coordinates for a column-orthogonal array with repeated rows.
        for q in (4,6,8):
            def row(s,r):
                return [1+(-1)**r*(q*(s==k)-1) for k in range(q)]
            def dot(x,y): return sum(i*j for i,j in zip(x,y))
            for i in range(q):
                for V in ([row(i,j) for j in range(q)],[row(j,i) for j in range(q)]):
                    check(all(sum(c)==q for c in zip(*V)))
                check(all(dot(row(j,i),row(k,i))==0 for j,k in combinations(range(q),2)))
                check(dot(row(i,0),row(i,2))==q*q)
                check(dot(row(i,0),row(i,1))==q*(2-q))

    def pilot():
        for n,version in ((4,0),(5,0),(5,1)):
            w,P,d=matching(n,version)
            cut_test(w,P,d)
            history_test(w,P,d,[(0,1),(2,),(3,) if n==4 else (3,4)],(0,1,3))
            if n==5:
                # Append a sixth deterministic row with a fresh column.
                def ext(t,u,v):
                    if t==5: return v if u==5 else {}
                    return P(t,u,v) if u<5 else {}
                history_test(w,ext,d,[(0,1),(2,),(3,),(4,),(5,)],(0,1,5))
                moment_test(w,P,d,226)
        print("Four-row value and two 226-dimensional Grams OK")
        w,A,B,d=parity()
        cut_test(w,A,d)
        cut_test(w,B,d)
        history_test(w,A,d,[(1,2),(3,4),(5,6)],(0,1,8))
        history_test(w,B,d,[(1,2),(3,4),(5,6)],(0,1))
        history_test(w,A,d,[(1,2),(3,),(4,),(5,),(6,)],(0,1,8))
        history_test(w,B,d,[(1,2),(3,),(4,),(5,),(6,)],(0,1))
        moment_test(w,A,d,512)
        moment_test(w,B,d,512)
        print("exact forward and reverse tensor estimates with word residuals OK")

    def moment_test(w,P,dot,d):
        # A two-coefficient evaluation over F_2. Test the full noncommuting
        # expansion against a sum of four rank-one blocks, with cap 1/4.
        # For rows 1,2 use outcomes 0,1. No spectral commutations.
        def apply(i,x,z): return P(1+i, (x&1)^(i*(x>>1)), z)
        mass=linear=second=rep=good=0
        for x in range(4):
            v=scale(w,F(1,2 if dot(w,w)==1 else 8))
            if x%2: v=add(v,P(1,0,v),-1)
            vv=dot(v,v)
            check(vv<=F(1,4))
            mass+=vv
            f=[apply(i,x,v) for i in range(2)]
            av=scale(add(*f),F(1,2))
            linear+=dot(v,av)
            second+=dot(av,av)
            rep+=sum(dot(y,y) for y in f)/4
            good+=dot(f[0],f[1])/2
        check(mass<=1 and linear**2<=second*mass and second==rep+good)
        check(rep<=mass/2 and good**2<=F(d,16))
        for a,b in ((0,1),(1,0)):
            check(len({((x&1)^((x>>1)*a),(x&1)^((x>>1)*b)) for x in range(4)})==4)

    def tracef(x,mod):
        s=0
        for i in range(mod.bit_length()-1):
            s^=x
            x=mul(x,x,mod)
        check(s in (0,1))
        return s

    def shift_phase():
        # Realify the Gaussian-integer phased Walsh bases.  For fixed t
        # these diagonalize the shifts X_a Z_{ta}, with the harmless phase
        # making them Hermitian. Inner products are real after doubling.
        for n,mod in ((2,7),(3,11)):
            q=1<<n
            E=range(q)
            def phase(t,u,x):
                b=[1<<i for i in range(n) if x>>i&1]
                y=sum(tracef(mul(t,mul(i,j,mod),mod),mod) for i in b for j in b)
                return (y+2*bin(x&u).count("1"))%4
            H={(t,u):[phase(t,u,x) for x in E] for t in E for u in E}
            for (t,u),(s,v) in product(H,repeat=2):
                dif=[(a-b)%4 for a,b in zip(H[t,u],H[s,v])]
                sq=(dif.count(0)-dif.count(2))**2+(dif.count(1)-dif.count(3))**2
                check(sq==(q if t!=s else q*q*int(u==v)))
            for (t,u),row in H.items():
                for a in E:
                    check(len({(row[x^a]-row[x]-2*tracef(mul(mul(t,a,mod),x,mod),mod))%4
                               for x in E})==1)
            def dot(x,y):
                return sum(v*y.get(i,0) for i,v in x.items())
            def P(t,u,z):
                out={}
                for d in (0,1):
                    row={(i+q*((d+a)%2)):(-1)**(((d+a)%4)//2) for i,a in enumerate(H[t,u])}
                    out=add(out,row,F(dot(row,z),q))
                return out
            w={0:1}
            check(P(0,0,P(1,0,w))!=P(1,0,P(0,0,w)))
            for t in E:
                v={}
                for u in E: v=add(v,P(t,u,w))
                check(v==w)
            cut_test(w,P,dot)
            moment_test(w,P,dot,2*q)
            subsets=[(0,1),(2,),(3,)] if q==4 else [(0,1),(2,),(3,),(4,),(5,6)]
            history_test(w,P,dot,subsets,(0,1))
        print("Exact realified shift-phase bases over F_4 and F_8 OK")

    def graphtest(q,mod):
        tr=[a for a in range(q) if tracef(a,mod)]
        for a0,a1,a,ap in permutations(tr,4):
            theta=next(i for i in range(q) if mul(i,a0,mod)==a1)
            if mul(theta,theta,mod) in (theta,theta^1): continue
            def J(k,x):
                return 0 if not x else next(y for y in range(q) if mul(x,y,mod)==k)
            def actions(a):
                out=[[x^1 for x in range(q)]]+[[J(k,x) for x in range(q)] for k in (a0,a1,a)]
                for x in range(q):
                    moved=[g[x] for g in out if g[x]!=x]
                    check(len(set(moved))==len(moved))
                    check(all(g[g[x]]==x for g in out))
                return out
            R,S=actions(ap),actions(a)
            vertices={(0,0)}
            for j in range(q*q):
                adj={(g[x],h[y]) for x,y in vertices for g,h in zip(R,S)}
                if adj<=vertices: break
                vertices.update(adj)
            check(len(vertices)==q*q)
            for r,s in permutations(range(q),2):
                check(any(mul(mul(r^s,r^b,mod),s^b,mod) in (1,theta,1^theta) for b in range(q)))
            if q==16: break
        check(len(vertices)==q*q)
        print("Completion and paired graph connectivity over F_%d OK"%q)

    def subfield_test():
        # F_16 over F_4. Relative trace and the common argument for all tests.
        mod=19
        def m(x,y): return mul(x,y,mod)
        def p4(x): return m(m(x,x),m(x,x))
        def tr(x): return x^p4(x)
        L=range(16)
        U=[x for x in L if x==p4(x)]
        check(len(U)==4 and all(sum(tr(m(a,x))==b for x in L)==4 for a in range(1,16) for b in U))
        for a,b,z,y in product(L,L,U,L):
            check(tr(m(a^m(z,b),y))==tr(m(a,y))^m(z,tr(m(b,y))))
        for z1,z2 in permutations(U,2):
            check(len({(a^m(z1,b),a^m(z2,b)) for a,b in product(L,L)})==256)
        # All characters of a projected row factor through the same four bits.
        for z in U:
            for c in product(U,repeat=2):
                rows=set()
                for x,y in product(L,L):
                    v=x^m(z,y)
                    rows.add(tuple(tracef(m(v,m(c[j//4],1<<(j%4))),mod) for j in range(8)))
                check(len(rows)<=16)
        print("QQ simultaneous projection, trace balance and Vandermonde recovery OK")

    def walsh():
        # Every nonzero coefficient matrix on the indicated binary cuts.
        for n,m in [(2,2),(1,3)]:
            for coeff in product(range(2),repeat=n*m):
                if not any(coeff): continue
                def act(x):
                    return tuple(sum(x[i]*coeff[m*i+j] for i in range(n))%2 for j in range(m))
                T=list(product(range(2),repeat=n))
                U=list(product(range(2),repeat=m))
                A=[[(-1)**sum(i*j for i,j in zip(act(t),u)) for u in U] for t in T]
                k=len(set(map(act,T)))
                for x,r in zip(T,A):
                    check(sum(abs(sum(i*j for i,j in zip(r,s))) for s in A)*k==len(T)*len(U))
        print("All small cross-cut Walsh norm identities OK")

    def power(a,n,mod):
        out=1
        while n:
            if n&1: out=mul(out,a,mod)
            a=mul(a,a,mod)
            n//=2
        return out

    def rank(A,mod):
        """Eliminate over a polynomial basis."""
        a=[list(row) for row in A]
        r=0
        for j in range(len(a[0])):
            k=next((i for i in range(r,len(a)) if a[i][j]),None)
            if k is None: continue
            a[k],a[r]=a[r],a[k]
            ij=power(a[r][j],(1<<(mod.bit_length()-1))-2,mod)
            check(mul(a[r][j],ij,mod)==1)
            a[r]=[mul(x,ij,mod) for x in a[r]]
            for i in range(r+1,len(a)):
                if a[i][j]:
                    a[i]=[x^mul(a[i][j],y,mod) for x,y in zip(a[i],a[r])]
            r+=1
        return r

    def pencil_test():
        # 2 field symbols per point, 2x2 pencil [[1,e1],[e3,e2+a]].
        # Coefficients e1,e2,e3 are those of the interpolant of Z^6.
        mod=19
        def m(x,y): return mul(x,y,mod)
        def entries(t):
            h=[1]
            for z in t:
                h=[u^m(v,z) for u,v in zip(h+[0],[0]+h)]
            return h[1:4]
        for T in ((0,1,2,3,4,5),(1,2,3,7,11,14),(2,4,6,8,10,15)):
            e1,e2,e3=entries(T)
            for a in range(16):
                # Unknowns v_0,v_1 then the two degree <=5 coefficient lists.
                # Fixed constraints: v0 + Y1[5], a*v1+Y0[3]+Y1[4].
                C=[[0]*14 for i in range(2)]
                C[0][0]=C[0][13]=C[1][5]=C[1][12]=1
                C[1][1]=a
                check(rank(C,mod)==2)
                for z in T:
                    for i in (0,1):
                        row=[0]*14
                        row[i]=power(z,6,mod)
                        for j in range(6):
                            row[2+6*i+j]=power(z,j,mod)
                        C.append(row)
                check(rank(C,mod)-2==12-int(a==(e2^m(e1,e3))))
                check(rank(C[:-2]+C[2:4],mod)-2<=10)
        print("Interpolant pencil and six-letter stacked ranks OK")

    def six_colors():
        mod=0x1100b
        def m(a,b): return mul(a,b,mod)
        check(power(2,65536,mod)==2 and power(2,256,mod)!=2)
        # The polynomial has degree 16. A generator of order 65535
        # certifies that the quotient is a field.
        check(all(power(2,65535//d,mod)!=1 for d in [3,5,17,257]))
        one=[i for i in range(1,65536) if tracef(i,mod)==1][:6]
        a0,a1,a,ap=one[:4]
        theta=m(a1,power(a0,65534,mod))
        check(power(theta,256,mod)!=theta)
        E=list(combinations(range(6),2))
        pairs=[(a,b) for a,b in combinations(E,2) if len(set(a+b))==4]
        triples=[(a,b,c) for a,b,c in combinations(E,3) if len(set(a+b+c))==6]
        check((len(pairs),len(triples))==(45,15))
        def score(C,k):
            out=0
            for i,j,l in triples:
                x,y,z=C[i],C[j],C[l]
                v=m(m(x^y,y^z),z^x)
                if v in (1,theta,1^theta): out|=32
            for i,j in pairs:
                x,y=C[i],C[j]
                if x==y: out|=16
                if x^y==1: out|=8
                for j0,c in enumerate((a0,a1,k)):
                    if m(x,y)==c: out|=4>>j0
            return out
        def inner(x,y):
            r=0
            for u,v in zip(x,y): r^=m(u,v)
            return r
        def realize(C):
            t=[]
            for j in range(6):
                x=[int(i==j) for i in range(6)]
                for i in range(j): x[i]=C[i,j]^inner(x,t[i])
                t.append(x)
            check({e:inner(t[e[0]],t[e[1]]) for e in E}==C)
        # Isolate each of the six score bits with explicit field arithmetic.
        r=37
        invr=power(r,65534,mod)
        for bit,b in [(16,r),(8,r^1),(4,m(a0,invr)),(2,m(a1,invr)),(1,m(a,invr)),(32,91)]:
            C={e:power(2,991+71*i,mod) for i,e in enumerate(E)}
            C[0,1]=r
            C[4,5]=b
            if bit==32:
                C[2,3]=next(z for z in range(65536)
                             if m(m(z^r,z^b),r^b) in (1,theta,1^theta))
            realize(C)
            check(score(C,a)==bit)
            if bit==1: check(score(C,ap)==0)
            for perm in permutations(range(6)):
                permuted={e:C[tuple(sorted((perm[e[0]],perm[e[1]])))] for e in E}
                check(score(permuted,a)==bit)
        print("All six score bits, advice change, dot realization and 720 permutations OK")

    def ordered_game():
        # A genuine two-stage game. Finite words are evaluated on right
        # effects, with left label X' = X. Each affine evaluation costs 2 bits.
        # In contrast to a scalar moment, retain the squared length.
        vec=((1,0),(1,1),(1,-2),(2,1))
        slots=list(product(range(4),range(2)))
        def apply(t,e,v):
            a,b=vec[t]
            if e: a,b=b,-a
            k=F(a*v[0]+b*v[1],a*a+b*b)
            return k*a,k*b
        def stack(ts): return 2*min(2,len(set(ts)))
        def rec(ts,us,v):
            nonlocal count
            if ts:
                # For any changed address t+1 a correct guess requires slope 0.
                mass=F(1,4) if ts!=us else F(1)
                c=mass*(v[0]**2+v[1]**2)
                check(c<=F(2)**(stack(us)-stack(ts)), "finite W")
                count+=1
            if len(ts)==6: return
            for t,e in slots:
                rec(ts+(t,),us+(t^e,),apply(t,e,v))
        count=0
        rec((),(),(1,0))
        check(count==sum(8**j for j in range(1,7)))
        print("Noncommuting affine game, W through length six:",count,"supported words OK")

    def suffix_and_purity():
        """Exhaustive two-word suffix and multiplier checks over F_8."""
        def pair(a, b):
            return bin(a & b).count("1") % 2

        def frequency(u, z):
            # The six-bit frequency has two coefficients, low word first.
            return mul(z, (u & 7) ^ mul(z, u >> 3))

        def mask_value(y, z):
            return sum(pair(frequency(1 << i, z), y) << i for i in range(6))

        for z in range(8):
            masks = [mask_value(y, z) for y in range(8)]
            counts = Counter(x ^ mask for x in range(64) for mask in masks)
            check(counts == Counter({x: 8 for x in range(64)}),
                  "suffix fibers at fixed seed")
            for u in range(64):
                check(all(pair(u, masks[y]) == pair(frequency(u, z), y)
                          for y in range(8)), "suffix transpose")
        for u in range(1, 64):
            histogram = Counter(frequency(u, z) for z in range(8))
            check(max(histogram.values()) <= 2, "suffix frequency root count")

        for v in range(1, 8):
            images = {mul(a, v) for a in range(8)}
            transpose = {sum(pair(mul(a, 1 << i), v) << i for i in range(3))
                         for a in range(8)}
            check(images == transpose == set(range(8)), "purity multiplier")
        print("PASS suffix fibers, frequency multiplicities and purity transpose")

    def constants():
        # Powers of q for q>=2^32. Entries are in units of 1/32.
        D=4096
        check(-D//2+22<-1800)
        e=F(-900)
        for _ in range(4): e=e/2+2+F(7,32)
        check(e<-50 and e+7<-40)
        check(F(1,6)-F(1,128)-F(3,2**14)>F(1,8))
        # Check ratios in the QQ comparison separately. The values here
        # are not a simultaneous choice of code lengths.
        R=F(1)
        e=b=R/2**16
        rho=R/2**16
        tiny=R/16000
        p=4096*tiny
        check(2*16*tiny+40*tiny<p/3)
        check(e+b+16*rho+80*tiny+2*R<8*R)
        check(16*R+8*rho+32*tiny<4096*R/4)
        check(2*4096*R+e+2*R<4096**2*R/256)
        print("Exponent margins OK")


    pilot()
    print("Ordered high-part moment on both controls OK")
    shift_phase()
    one_way_example()
    print("Trace-ball projections, centered resolvents and one-way example OK")
    graphtest(8,11)
    graphtest(16,19)
    walsh()
    subfield_test()
    pencil_test()
    six_colors()
    ordered_game()
    suffix_and_purity()
    constants()
    print("PASS six-query and projected-row checks")


def interactive_tests():
    """Exact integer and rational checks. Error exponents bound log2(error)
    above unless a positive decay exponent is explicitly returned."""
    def require(test, reason):
        if not test:
            raise AssertionError(reason)

    def ceildiv(x, y):
        return -(-x // y)

    def lg(x):
        """Ceiling of the binary logarithm, exactly, for a positive integer."""
        require(x > 0, "log domain")
        return (x-1).bit_length()

    def down(x):
        require(x > 0, "dyadic floor domain")
        return 1 << (x.bit_length()-1)

    def up(x):
        return 1 << lg(x)

    def sumlog(*exponents):
        """If each summand is <= 2**e_i, the sum is <= 2**this result."""
        return max(exponents) + lg(len(exponents))

    def matrix_product(a, b):
        return tuple(tuple(sum(x*y for x, y in zip(r, c)) for c in zip(*b))
                     for r in a)

    def transpose(a):
        return tuple(zip(*a))

    def plus(*items):
        return tuple(tuple(map(sum, zip(*rows))) for rows in zip(*items))

    def times(k, a):
        return tuple(tuple(k*x for x in row) for row in a)

    def trace(a):
        return sum(row[i] for i, row in enumerate(a))

    def square(a):
        return matrix_product(transpose(a), a)

    def eye(d):
        return tuple(tuple(int(i == j) for j in range(d)) for i in range(d))

    def flag_checks():
        # Rational two-outcome filters. Effects at different questions need not commute.
        ident = eye(2)
        pz = ((1, 0), (0, 0))
        px = times(F(1, 2), ((1, 1), (1, 1)))
        require(matrix_product(px, pz) != matrix_product(pz, px), "noncommuting control")

        def filter_pair(p, a, b, norm):
            # Success is (a/norm) P, failure is I-P+(b/norm)P.
            v = times(F(a, norm), p)
            f = plus(ident, times(F(b, norm)-1, p))
            pair = square(v), square(f)
            require(plus(*pair) == ident, "one-bit local complement")
            return pair

        alice = [filter_pair(pz, 3, 4, 5), filter_pair(px, 5, 12, 13)]
        bob = [filter_pair(px, 8, 15, 17), filter_pair(pz, 7, 24, 25)]
        # A normalized Bell prior has weights Tr(A^T B)/2.
        weights = {}
        for x, y in product(range(2), repeat=2):
            w = {(i, j): F(trace(matrix_product(transpose(alice[x][i]), bob[y][j])), 2)
                 for i, j in product(range(2), repeat=2)}
            require(min(w.values()) >= 0 and sum(w.values()) == 1, "four disjoint records")
            for i in range(2):
                require(w[i, 0]+w[i, 1] == F(trace(alice[x][i]), 2), "Alice marginal")
                require(w[0, i]+w[1, i] == F(trace(bob[y][i]), 2), "Bob marginal")
            weights[x, y] = w
        require(weights[0, 0][0, 0] != weights[0, 1][0, 0], "joint success is not constant")
        # Compress the joint and product distributions to the 00 record.
        # Compare subnormalized full norms, without dividing by a branch probability.
        joint = {}
        for (x, y), table in weights.items():
            for flags, mass in table.items():
                joint[x ^ y, y, flags] = mass/4
        distance = {}
        for flags in product(range(2), repeat=2):
            distance[flags] = sum(abs(joint[k, y, flags] -
                                      sum(joint[j, y, flags] for j in range(2))/2)
                                   for k, y in product(range(2), repeat=2))
        total = sum(distance.values())
        require(0 < distance[0, 0] < total, "compression of both terms")
        ok = sum(t[0, 0] for t in weights.values())/4
        require(distance[0, 0]/ok > distance[0, 0], "normalizing can inflate error")
        # Teleportation on the two matrix-unit columns of the input is linear.
        for x, z in product(range(2), repeat=2):
            byproduct = tuple(tuple(((-1)**(z*i) if j == (i ^ x) else 0)
                                    for i in range(2)) for j in range(2))
            contracted = tuple(tuple(sum(F(((-1)**(z*i))*int(l == (i ^ x))*int(l == j), 2)
                                         for l in range(2)) for i in range(2)) for j in range(2))
            require(matrix_product(transpose(byproduct), contracted) == times(F(1, 2), ident),
                    "Bell contraction and correction")
        for budget in range(1, 14):
            require(sum(F(1, 2**j) for j in range(1, budget+1))+F(1, 2**budget) == 1,
                    "variable-length tree with a last fork")
        print("PASS  Two local failure bits, subnormalized restriction, teleportation")

    def mul(x, y):
        # F_16 in the polynomial basis for t^4+t+1.
        z = 0
        while y:
            if y & 1:
                z ^= x
            x <<= 1
            if x & 16:
                x ^= 19
            y >>= 1
        return z

    def tr16(x):
        a = 0
        for _ in range(4):
            a ^= x
            x = mul(x, x)
        require(a in (0, 1), "binary trace")
        return a

    def parity(x):
        return bin(x).count("1") % 2

    def six_query():
        field = list(range(16))
        inv = [0] + [next(y for y in field if mul(x, y) == 1) for x in field[1:]]
        theta = next(x for x in field if tr16(x))
        a0 = next(x for x in field if tr16(x) and tr16(mul(theta, x)))
        a1 = mul(theta, a0)
        advice = [x for x in field if tr16(x) and x not in (a0, a1)]
        for r, s in combinations(field, 2):
            require(any(mul(mul(r ^ s, r ^ b), s ^ b) in (1, theta, 1 ^ theta)
                        for b in field), "middle color completion")
        def neighbors(x, a):
            return (x ^ 1,) + tuple(mul(b, inv[x]) for b in (a0, a1, a))

        for a, b in combinations(advice, 2):
            visited = {(0, 0)}
            frontier = list(visited)
            while frontier:
                x, y = frontier.pop()
                moves = [j for j in neighbors(x, a) if j != x]
                require(len(moves) == len(set(moves)), "distinct moved neighbors")
                for pair in zip(neighbors(x, a), neighbors(y, b)):
                    if pair not in visited:
                        visited.add(pair)
                        frontier.append(pair)
            require(len(visited) == 16**2, "paired transitivity")
        # Ordered-word and Fourier losses measured as powers of q.
        D = 4096
        require(256*D//2 == 128*D and 18-128 < -40, "rank and word losses")
        require(20-D//2+10 < -900 and 2-D//2+8 < -1800, "cut losses")
        require(sum(2**i for i in range(6)) == 63 < 128, "weighted rank gap")
        err = F(-900)
        # 100 <= q^(1/4) for binary degree at least 32.
        for _ in range(4):
            err = err/2 + F(9, 4)
        require(err < -50 and err+7 < -40, "four transport steps and column sum")
        # A coarse implementation bound, not an enumeration of the pencils.
        # Triple factors have degree 6 in coordinates, 15 matchings, 3 targets.
        # Substitution by degree-five interpolants adds z-weight <= 5*270.
        degree = 6*15*3
        require(4*45 <= degree, "two-edge degree")
        total_degree = 6*degree
        nvars = 6*(D+1)
        mono = (nvars+1)**total_degree
        pencil = 3 + (total_degree+1)*mono
        B = 128 + 63*(D+1)*pencil
        cu = 256*D*B
        require(6*cu < 2**24400, "fixed pencil envelope")
        print("PASS  Six-query colors, paired actions, rank and resolvent margins")
        return 6*cu, cu, D

    def row_average():
        # A short field step: every nontrivial frequency sees at most two roots.
        labels = [mul(t, r) | (mul(t, mul(r, r)) << 4) for r, t in product(range(16), repeat=2)]
        bias = [F(sum((-1)**parity(c & x) for x in labels), len(labels)) for c in range(256)]
        require(bias[0] == 1 and max(map(abs, bias[1:])) <= F(2, 16), "polynomial step")
        # Matrix-valued Fourier coefficients for real X^a Z^b on a 2-qubit row.
        # A transpose is the adjoint in this real basis.
        def pauli(x):
            a, b = x & 3, x >> 2
            return tuple(tuple(int(i == (j ^ a))*(-1)**parity(j & b)
                               for j in range(4)) for i in range(4))

        def tensor(a, b):
            return tuple(tuple(x*y for x in ar for y in br) for ar in a for br in b)

        def partial_trace(a):
            return tuple(tuple(sum(a[2*i+j][2*i+k] for i in range(4)) for k in range(2))
                         for j in range(2))

        coeff = [((i+1, -i), (1-i, (i*i) % 7)) for i in range(16)]
        pieces = [tensor(pauli(i), coeff[i]) for i in range(16)]
        op = plus(*pieces)
        require(partial_trace(square(op)) == times(4, plus(*map(square, coeff))),
                "operator-valued Pauli orthogonality")
        # Use the first four bits of the step as the pad. Shift each character.
        for tag in range(16):
            def frequency(c):
                return ((c & 3) << 2) | (c >> 2)
            diff = plus(*(times(bias[frequency(c ^ tag)] if c != tag else 0, pieces[c])
                          for c in range(16)))
            left = times(F(1, 4), partial_trace(square(diff)))
            right = plus(*(times(bias[frequency(c ^ tag)]**2 if c != tag else 0,
                                 square(coeff[c])) for c in range(16)))
            require(left == right, "shifted row second moment")
            residual = plus(times(F(1, 64), plus(*map(square, coeff))), times(-1, left))
            require(residual[0][0] >= 0 and residual[1][1] >= 0 and
                    residual[0][0]*residual[1][1] >= residual[0][1]**2,
                    "row-marginal estimate")
        print("PASS  Small-bias field step and operator-valued row estimate")

    def grid_bound(N, a, b, delta):
        """Lower bound on -log2(strong half trace error) of the grid map."""
        require(N >= b + delta > b > 0 and delta >= 512, "grid entropy requirement")
        width = delta // 256
        stages = ceildiv(b, width)
        seed = a // stages
        # A power of four large enough for all three grid constraints.
        need = max(4, ceildiv(32*N, seed))
        U = 1 << (2*ceildiv(lg(need), 2))
        v = down(seed // (2*U*U))
        require(2*v*U*U <= seed < 4*v*U*U, "grid dyadic symbols")
        require(ceildiv(width, v) <= U**3 and 2*v*comb(U+2, 3) >= N, "grid capacity")
        require(256*v <= delta and 2*30*(width+v) <= delta, "advice loss")
        # After advice the entropy is >= delta/2 >= 2v. The two terms
        # inside the square root sum to at most 4*2**(-v).
        exponent = v//2-lg(stages*U**3)
        require(exponent > 0, "grid error versus the number of hybrids")
        return exponent

    def header(n, ax, ay, sizes, length=None, allowance=None):
        """Use the explicit pencil envelope for a conservative feasible scale."""
        cx, cu, D = sizes
        short = length is None
        chi = min(ax, ay) if short else min(ay, ax-2*length)
        require(0 < chi <= min(ax, ay) <= max(ax, ay) <= n, "positive header slack")
        bstar = chi >> 24 if allowance is None else allowance
        require(0 < bstar <= chi >> 24, "communication allowance")
        cap = 2*cx+2*cu+10*D
        M = down((bstar-1)//(16*cap))
        s = M//256
        require(16*cap*M < bstar and M == 256*s, "inner-game sizing")
        require(cx*M <= ax and s+D*M <= ay and cu*M <= n, "raw fields fit")
        # First seed, transfer T, then the long or short finishing maps.
        errors = [grid_bound(ax, s, s, ax//3-s), grid_bound(ay, s, 8*s, ay//3-8*s)]
        if short:
            require(ax == ay, "two-sided version")
            errors += [grid_bound(ay, s, 2*s, ay//3-2*s), grid_bound(ax, s, s, ax//3-s)]
        else:
            errors += [grid_bound(ay, s, s, ay//3-s), grid_bound(ax, s, length, chi//2)]
        p = down(min((M-3)//4, s//4096, min(errors)//200))
        require(4096*p <= s and 4*p <= M-3 and p >= 16 and 4*lg(n) <= p, "fingerprint")
        require(min(errors) >= 200*p, "all strong errors chosen before p")

        # Four p-bit prefixes, four evaluations, two word equalities, two local failures.
        base = 4*p+4*p+2
        bits = base+1+1
        require(bits == 8*p+4 and bits-base == 2, "two additional failure flags")
        rare = bits-32*p
        require(rare == 4-24*p and rare-(base-32*p) == 2, "rare transcript loss")
        require(rare+1 == 5-24*p and 32*p < M, "discarding on both sides")
        collision = 1+lg(n)-p
        require(collision <= -p//2, "polynomial collision before selection")
        sent = bits+2*s+2*D*M+2*s+cu*M+8*s
        require(2*(sent+8*s) < bstar, "full protocol, including rare and failed records")
        require(4*(32*p+bstar) < min(ax, ay), "raw entropy after filtering")
        require(ax-1 >= ax//3, "first consistency bit")
        if short:
            h = ax
            require(3*(h-2*(h//4)-bstar-32*p-4*s) > h, "idle qubits in either direction")
        else:
            require(2*(ax-32*p-bstar-length) >= 2*length+chi, "whole changed-key report")

        guess = -M+32*p+2*s
        require(guess < -250*s, "ordered guess and both seed disclosures")
        excess = 1+lg(n)-4*s
        half = F(s+sumlog(guess, excess), 2)-1
        require(half <= -s, "final short polynomial hash")
        # Convert the normalized strong errors to factor distance just once.
        z = F(1-200*p+32*p, 2)
        require(z <= -83*p, "prefix seed after record normalization")
        independent = F(1-200*p, 2)
        t_err = sumlog(z+1, independent)
        v_err = sumlog(t_err+1, F(1-s, 2))
        require(v_err <= -79*p, "fresh value including the partner")
        final = v_err
        for _ in range(3):
            final = sumlog(final+1, independent)
        # Allow one further marginal comparison and the full-norm conversion.
        require(final+2 <= -70*p, "ending transfers")
        total = sumlog(-70*p, rare+1, collision+1)
        require(3*total <= -p, "total e_H, including all discarded masses")
        return p, s, bstar

    def free_walk(n, d, mu, eta):
        # Both physical headers are fixed before rounding the active width.
        w0 = F(n, 1)/(d+4+2*eta)
        ay, ax = int(eta*w0), int((4+eta)*w0)
        base, extra = divmod(n-ax-ay, d)
        widths = tuple(base+int(i < extra) for i in range(d))
        w = mu*(w0//mu)
        ell = 2*w+(3*d-2)*mu
        require(0 <= eta*w0-ay < 1 and 0 <= (4+eta)*w0-ax < 1, "header floors")
        require(sum(widths)+ax+ay == n and max(widths)-min(widths) <= 1,
                "balanced distribution of residual physical length")
        require(all(a >= w and -1 < a-w0 < 1+F(2,d) for a in widths),
                "active width and bounded discrepancy from limiting proportions")
        require(0 <= w0-w < mu and w % mu == 0, "active width only")
        require(ax-2*ell >= eta*w0-1-2*(3*d-2)*mu > 0, "free walk slack")
        return ax, ay, w, int(w0)

    def support_trace_checks():
        # A rank-two band on a three-dimensional ambient wire.
        # Matrix entries outside the support vanish in each compressed effect.
        phi = ((F(3,5), 0, 0), (0, F(4,5), 0), (0, 0, 0))
        support = ((1,0,0), (0,1,0), (0,0,0))
        q0 = trace(support)
        require(trace(square(phi)) == 1 and trace(square(support)) == q0 == 2,
                "state norm versus contraction norm")
        def tau0(matrix):
            return F(trace(matrix), q0)
        tags = range(3)
        # Three scalar multiples of a POVM, with weights summing to 1.
        z = ((1,0,0), (0,0,0), (0,0,0))
        x = times(F(1,2), ((1,1,0), (1,1,0), (0,0,0)))
        left, right = {}, {}
        for t, prob in zip(tags, (F(1,4), F(1,4), F(1,2))):
            for j, proj in enumerate((z, x)):
                left[2*j,t] = times(prob/2, proj)
                left[2*j+1,t] = times(prob/2, plus(support,times(-1,proj)))
        require(plus(*left.values()) == support, "sum of left effects before repetition")
        for j, proj in enumerate((x, z)):
            right[2*j] = times(F(1,2),proj)
            right[2*j+1] = times(F(1,2),plus(support,times(-1,proj)))
        c = {y: times(q0,matrix_product(transpose(phi),matrix_product(a,phi)))
             for y,a in right.items()}
        require(sum(map(tau0,c.values())) == 1, "right mass on a single support")
        require(sum(tau0(a) for a in c.values() for _ in tags) == len(tags),
                "right mass after repetition")
        total = 0
        for y,a in right.items():
            pulled = matrix_product(transpose(phi),matrix_product(a,phi))
            for word in range(4):
                old = sum(trace(matrix_product(left[word,t],pulled)) for t in tags)
                new = sum(tau0(matrix_product(left[word,t],c[y])) for t in tags)
                require(old == new and new >= 0, "ambient and tag-summed joint weights")
                total += new
        require(total == 1, "joint mass with no tag loss")
        print("PASS  Ambient, support and tag-summed traces on a rank-two band")

    def css_checks():
        # Lagrange weights and the one-row syndrome over the four-bit field.
        field = range(16)
        inv = [0] + [next(y for y in field if mul(x,y) == 1) for x in range(1,16)]
        for d in (3,4,5,7,16):
            v = []
            for j in range(d):
                denom = 1
                for i in range(d):
                    if i != j:
                        denom = mul(denom,i ^ j)
                v.append(next(x for x in field if mul(x,x) == inv[denom]))
            orthogonal = 0
            for weight in v:
                orthogonal ^= mul(weight,weight)
            require(orthogonal == 0 and 0 not in v, "self-orthogonal CSS check")
            for a in range(1,16):
                require(any(tr16(mul(a,z)) for z in field), "nondegenerate field pairing")
                for inverse in (False,True):
                    hits = Counter(mul(mul(v[-1],a), inv[x or 1] if inverse else x or 1)
                                   for x in field)
                    require(hits[0] == 0 and max(hits.values()) == 2,
                            "single-site syndrome and maximum scaling atom")
        print("PASS  CSS checks, trace pairing and scaling atoms over F_16")

    def rounding_checks():
        count = 0
        for d, eta in product((3, 4, 9, 16, 31), (F(1,8), F(1,4), F(3,8))):
            K = (d+2)**2 * 2**16
            for j in (3, 11, 31, 54):
                # Two dyadic phases, one boundary and the two adjacent integers.
                for n in (K*2**j, (3*K//4)*2**j, K*2**j-1, K*2**j+1):
                    mu = up(ceildiv(n,K))
                    ax, ay, w, _ = free_walk(n, d, mu, eta)
                    den = d+4+2*eta
                    require(abs(F(ay,n)-eta/den) < F(1,n) and
                            abs(F(ax,n)-(4+eta)/den) < F(1,n), "fixed physical proportions")
                    count += 1
        print("PASS  Header-first rounding at", count, "lengths and parameter choices")

    def entropy_checks():
        # Exact log2 spectra for a product set of words tensored with
        # a projection of normalized trace 2**(-h) on the side algebra.
        for B, shift in product((2, 4, 16), (4, 6, 8)):
            g = F(1,2**shift)
            J, rho = 2**(shift+1), g*g
            m = 2**(4*shift+10)
            paths, chunk = 4, 32
            R = 4*paths**B*B**J*chunk*m
            h = int(rho*m)
            chi = 1+h+J*2*shift
            require(h > F(chi,B) and chi <= 2*g*g*m, "side loss occurs in each child")
            for j in range(J):
                sc = R//B**(j+1)
                require(m <= sc and F(chi,sc) <= 2*g*g, "uniform loss at stopping depths")
            sc = R//B
            joint, side, child = R//8-h, -h, sc//8-h
            require(B*child == joint+(B-1)*side >= R//8-B*chi, "joint child entropy")
            require(child-side == sc//8 and sc//8-child <= chi, "conditional and joint means")
        print("PASS  Joint child surprisal, repeated side entropy and uniform slack")

    def many_shares(sizes):
        count = 0
        for t in (5, 6, 7, 8, 9, 12, 17, 31, 64, 257):
            for equal, walk in product((False, True), repeat=2):
                if walk and equal and t < 8:
                    continue
                d = t-(5 if equal and walk else 2)
                require(d >= 3, "CSS residual dimension")
                # Lengths have no special divisibility by t or by the field degree.
                n = (1 << 82234) + (1 << 82231) + 3*t + 1
                den = 2**16*t*t
                mu = up(ceildiv(n, den))
                require(n <= mu*den < 2*n, "dyadic linear row symbol")
                if walk:
                    # eta = 1/8. The walk alone is a fixed-slack comparison.
                    if equal:
                        ax, ay = 4*(n//t), n//t
                        target_width = 7*ay//8
                        w = (target_width//mu)*mu
                    else:
                        ax, ay, w, target_width = free_walk(n, d, mu, F(1,8))
                    length = 2*w+(3*d-2)*mu
                    demand = F(7*(d-2), 8*t) if equal else F(4*(d-2), 4*(d+4)+1)
                    require(F((d-2)*w, n) >= demand-F(2*(d-2), den)-F(2*d, n),
                            "walk rounding loss")
                    if equal:
                        require(ax-2*length >= F(ay,2)-2*(3*d-2)*mu > 0, "equal walk slack")
                else:
                    ax = ay = n//t if equal else n//(4*d)
                    target_width = n//t if equal else (n-ax-ay)//d
                    w = (target_width//mu)*mu
                    length = 3*d*mu
                    require(24*d*n < min(ax, ay)*den and 4*length <= ax, "independent pad slack")
                    if equal:
                        require(F(3, t) > F(2*(d-2), den), "equal slack at target")
                        require(t*(d-2)*w > (t-7)*n, "literal equal rate")
                    else:
                        gap = F(1, d)-F(1, 2*d*d)-F(1, d+4)
                        require(gap == F(7*d-4, 2*d*d*(d+4)) > F(2, den), "free target margin")
                        require((t+2)*(d-2)*w > (t-4)*n, "literal free rate")
                require(d*w+ax+ay <= n and w > 0 and w % mu == 0, "storage and row lengths")
                require(0 <= target_width-w < mu, "width rounding")
                require(d <= mu and 2*w <= 2*n, "field capacity")
                p, _, _ = header(n, ax, ay, sizes, length)
                R = mu//(8*d)
                require(8*d*R <= mu < 8*d*(R+1), "spectral cutoff")
                z = lg((d-1 if walk else d)*ceildiv(2*w, mu))-mu
                e1 = 1+F(sumlog(1-mu, z), 2)
                walk_cost = z+2*d+d*R
                require(8*d*R <= mu and walk_cost <= -R, "low-part perturbation")
                e2 = d+F(sumlog(-R, walk_cost), 2)
                require(e2 <= 0 and z+d*R < 0, "all-high and mixed terms")
                # Many-share comparison with 2+e2_actual <= 4, then transcript summation.
                log_delta = sumlog(F(-p, 3), 1+e1, 2+e2, z+d*R)
                floor_exp = min(F(p, 3), F(n, den*16*d))
                budget = int(floor_exp/2)
                require(budget > 0 and 2+budget+log_delta <= -floor_exp/4,
                        "linear transcript sum leaves exponential margin")
                require(2*(budget//2) <= budget < 2*(budget//2+1), "qubit conversion")
                count += 1
        print("PASS  Long header, both pad choices, rates and error in", count, "allocations")

    def rank_recurrence():
        # Integer rounding in the last batch and the two independent nullspaces.
        for L0 in range(3, 72):
            for tf in (1, 2, 4, 11):
                for x0 in range(0, 2*L0+1, 3):
                    j = i = 0
                    max_null = x0
                    while j < L0:
                        remaining = L0-j
                        b = remaining if remaining <= tf else ceildiv(remaining, 2)
                        require(2*b <= remaining+tf, "batch ceiling")
                        # The maximum of |x-b| on [0,max_null] is at an endpoint.
                        max_null = max(b, abs(max_null-b))+2*tf
                        i += 1
                        j += b
                        require(max_null <= max(x0, L0)-j+4*i*tf, "paired nullities")
        for u in (2**17+3, 2**28, 2**36-5):
            sg = 2*down(u//4)
            Jtf = F(u, 100*2**14)
            require(2*(F(1, 8)-F(2, 64)) > F(2, 150), "small-rank norm")
            require(F(u, 64)-14*Jtf > F(2*u, 150), "large-rank norm")
            require(sg <= u//2 and 2*u-2*sg-10*Jtf > Jtf, "span slack")
            require(F(1, 150)-F(2, 2**16) > F(1, 256), "rectangular reference factor")
        print("PASS  Rank recurrence, radical, reference and frame losses")

    def two_shares(sizes):
        # The analytic list constants need not be numerical. These scale tests
        # treat D_0, rho and the projection fraction as independent parameters.
        # The margin implications use only the upper bounds of the two-share comparison.
        count = 0
        for xi, dlist, ratio, rho_shift in (
                (F(1, 4), 1, 90, 10), (F(1, 10), 37, 110, 45),
                (F(1, 100), 1 << 120, 210, 88), (F(1, 2**18), 1 << 600, 620, 600),
                (F(1, 2**32), 1 << 1200, 1600, 1350)):
            n = (1 << 99999) + (1 << 99996) + 1
            alpha = F(1, 1 << (lg(xi.denominator)+10))
            require(alpha < min(xi/4, F(1, 100)), "dyadic payload slack")
            u = int(alpha*n)
            h = u//4096
            R = h//4096
            r = R//1000
            e = R >> 16
            p, s, bstar = header(n, h, h, sizes, allowance=min(R >> 16, h >> 24))
            lam_den = 2**40*alpha.denominator
            tf = n//lam_den
            J = 4+lg(8*lam_den)
            require(100*J*tf*2**14 <= u and tf >= 1, "index slack")
            # One common grid bound works for every b<=2n and every N<=4n.
            cf_n = grid_bound(4*n, e//J, 2*n, tf)-1
            n0 = up(n)
            d0_den = alpha.denominator << 40
            gamma_den = alpha.denominator << 50
            require(n0 <= (r-1)*d0_den and 64*(n+n0) <= r*gamma_den, "list parameters")
            m0 = n0 >> ratio
            L = ceildiv(n, m0)
            Lstar = 1 << ratio
            require(0 < L <= Lstar and m0 <= R >> 16, "bounded chunks")
            gm = m0//gamma_den
            rho_m = m0 >> rho_shift
            tau = (8*m0)//gamma_den
            cap = min(cf_n//32, u//2**16, r//(16*(Lstar+1)), p//2**12)
            # A constructive solution to the tag inequalities for any fixed
            # D_0, L_*, gamma, rho once all lengths are sufficiently large.
            m = down(cap//4)
            b2 = down(min(gm//16, rho_m//16, r//16, cap//(16*dlist*Lstar)))
            b1 = down(b2//(2000*dlist*Lstar**2))
            H12 = 2*dlist*L*b1
            H = H12+2*dlist*L*b2
            require(m0 % b1 == m0 % b2 == 0 and b1 % 2 == 0, "subfields and tag pairs")
            require(16*b1 <= 16*b2 <= min(gm, rho_m, r), "one-row slack")
            require(2000*dlist*Lstar**2*b1 <= b2 and H12*1000*Lstar <= b2,
                    "Fourier resolution cost")
            require(H+m <= cap and H+m <= R >> 14, "total tag and purity budget")
            ell = H+16*m
            w = n-h-H//2-2*m-e
            k = w-u
            require(ell <= s and w+h+H//2+2*m+e == n, "key and storage")
            for outer in (0, 1):
                require(w-outer+h+H//2+2*m+e+outer == n, "source coordinates")
                require(F(k-outer, 2*n+1) >= F(1, 2)-xi, "two-share rate with odd padding")
            bg = down(u//4)
            sg = 2*bg
            L0 = 2*k+2*sg+10*J*tf
            require(2*w-L0 >= tf and L0-4*J*tf >= 2*(k+sg), "symplectic pairs")
            remaining = L0
            steps = 0
            while remaining:
                b = remaining if remaining <= tf else ceildiv(remaining, 2)
                remaining -= b
                steps += 1
            require(steps <= J and 2*(H+1)+lg(16*J) < cf_n//2, "index union bound")
            require(8*(L+1)*H <= r and 8*L*tau <= r, "ordered cut")
            require(-r+H+L*(tau+H) <= -F(3*r, 4), "heavy-bin exponent")
            require(gm+F(b2-tau, 2) < -b2 and 16*b2 <= rho_m, "light bins and tail")
            rb = R//40
            require(H//2-F(R, 12) < -F(R, 16) and
                    1+F(R, 12)-F(R, 2) <= -F(R, 3), "split tags")
            require(-3*r+H <= -r and rb-F(R, 3) <= -r and
                    1+3*rb-F(R, 3) <= -4*r, "changing both bases")
            require(F(R, 8)+H//2+2*m-R <= -F(R, 2), "rescaled low effects")
            require(4*(16*R+8*m0+32*(H+m)+8) < h, "idle including completion")
            require(2*ell+40*(H+m)+20-F(p, 3) < -F(p, 4), "small-rank input")
            prefactor = bstar+e+16*m0+80*(H+m)+24+4+2*R
            require(prefactor-8*R < -5*R, "large-rank input")
            require(prefactor-F(u, 256) < -F(u, 512), "real versus mixed data")
            require(4+2*h+e+4+2*R < F(u, 512), "nine terms and all return labels")
            Lambda = min(cf_n, R, p, m, b1//Lstar)
            minimum = min(F(b2, 30*Lstar)-H12, F(b1, 24*Lstar), rb,
                          F(R, 24)-F(H, 4), F(R, 16)-1-bstar-e)
            require(minimum >= F(Lambda, 64), "band and rectangle exponent before sums")
            require(min(F(u, 512), F(p, 4), 5*R, m-lg(2*n+1)) >= F(Lambda, 8),
                    "comparisons and local purity")
            require(Lambda > 2**20, "asymptotic comparison scale")
            # In these examples choosing a=Lambda/n at this scale checks the
            # b <= a*N/2^16 implication. The uniform lower bound is analytic.
            budget = (Lambda*(2*n+1))//(n*2**16)
            require(budget > 0 and 2+budget-F(Lambda, 4096) < -F(Lambda, 8192),
                    "linear two-share communication with total storage 2n+1")
            require(2+4+budget-F(Lambda,4096) < -F(Lambda,8192), "outer Bell overhead")
            count += 1
        print("PASS  Two-sided flag/idle bounds, four rows and communication at", count, "scales")

    def converse():
        # Two-copy swap coefficients and the exact decoupling exponent.
        for k in range(2, 34):
            D = 2**k
            for t in range(1, k):
                d1, d2 = 2**t, 2**(k-t)
                c = F(d1*(d2*d2-1), D*D-1)
                f = F(d2*(d1*d1-1), D*D-1)
                require(c*D*D+f*D == d1*d2*d2 and c*D+f*D*D == d1*d1*d2,
                        "swap traces")
                require(c*d1 <= 1 and f*d2 <= 1, "swap coefficients")
                eta = (d1*d1*F(1, 3)-1)/(d1*d1-1)
                require(0 < eta <= F(1, 3), "depolarizing twirl")
            for i2 in range(0, 4*k+1, 3):
                iB = F(i2, 2)
                penalty = F(k, 16)
                t = int((k-iB/2-penalty)//1)
                require(2*t-2*k+iB+penalty <= -penalty, "one-sided exponent")
        # Direct messages and teleportation give the same integral q at a fixed b.
        for bc, bq in product(range(33), repeat=2):
            require((bc+2*bq)//2 == bq+bc//2, "mixed budget")
        for n in range(2, 25):
            for a in range(1, n):
                for b in range(1, min(a, n-a)+1):
                    rest = n-a-b
                    for q in range(2*n+1):
                        add = min(rest, 2*(q//2))
                        left = min(q//2, add)
                        right = add-left
                        require(2*max(left, right) <= q and left+right <= rest, "two cuts")
                        require(add == min(rest, q-q%2), "rounding two cuts")
                        A, B = a+left, b+right
                        residual = n-A-B
                        require(A+B+2*residual == 2*n-A-B, "crosswise chain rule")
                        require(abs((A+B)-min(n, a+b+q)) <= 1, "finite cap error")
        for t in range(2, 105):
            threshold = F(t-1, t)
            old = F(3, 2)*threshold
            # Check both endpoints and both unit conventions, and the half-rate ceiling.
            for kappa in (F(0), F(1, 2*t), F(t-2, t), threshold/2,
                          threshold-F(1, 4*t), threshold, old, F(2)):
                first = 1-min(F(1, 2), F(1, t)+kappa/2)
                second = 2*max(0, threshold-kappa)
                upper = min(first, second)
                require(first == 1-F(1, 2)*min(1, F(2, t)+kappa), "paired ceiling")
                require(0 <= upper <= 1-F(1, t), "capacity interval")
                if kappa >= F(t-2, t):
                    require(first == F(1, 2), "half-rate ceiling")
                if kappa >= threshold:
                    require(upper == 0, "zero threshold including equality")
                if kappa == 0:
                    require(upper == threshold and (t != 2 or upper == F(1, 2)),
                            "zero communication")
                if kappa == old:
                    require(second == 0 and old >= threshold, "three-halves implication")
                for n in (t*t+7, t*1000+1, 10**10+t):
                    a = ceildiv(n, t)
                    for unit in (1, 2):
                        # unit=1 counts qubits, unit=2 counts classical bits.
                        q = (int(kappa*n*unit))//unit
                        if q >= t-1:
                            x = min(n-a, q-(t-1))
                            require(x+t-1 <= q, "one decision to each other lab")
                            missing = n-a-x
                            require(0 <= missing <= n*max(0, threshold-kappa)+t,
                                    "entropy ceiling with constant reserve")
                            if kappa >= threshold:
                                require(missing <= t, "rounded endpoint")
            for step in range(7):
                largest = F(1, t)+(1-F(1, t))*F(step, 8)
                second_largest = (1-largest)/(t-1)
                require(largest+second_largest >= F(2, t), "allocation inequality")
                for kappa in (threshold, old, 1-largest):
                    require(2*max(0, 1-largest-kappa) == 0, "allocation-specific zero")
        print("PASS  Swap, information, integer budgets, disjoint cuts and zero endpoints")

    def coefficient_checks():
        """Scale-free inequalities. Fractions refer to the named length in each group."""
        # For p>=16, log2(n)<=p/4 and s>=4096p. Allow the two local failures
        # at the record, then use a single normalization charge of 32p.
        invp = F(1, 16)
        log_n = F(1, 4)
        rare = 8+(2+2)*invp-32
        require(rare == -24+4*invp, "two equality and two failure bits")
        require(max(rare+invp, 2*invp+log_n-1, F(-70))+2*invp <= -F(1, 3),
                "all record errors as fractions of p")
        invs = invp/4096
        require(-256+F(32, 4096)+2 <= -250, "guessing exponent relative to s")
        require((1+max(-250, -4+invs+log_n/4096)+invs)/2-invs <= -1,
                "hash comparison relative to s")
        # Do not rely on the subtractive factor 1/2 at unbounded s.
        require((1+max(-250, -4+invs+log_n/4096)+invs)/2 <= -1,
                "hash comparison without prefactor")
        # L_rec + 20s <= 1 M. The coefficient multiplying M in the sizing
        # condition dominates this plus all query and answer messages.
        require(F(8, 4096)+4*invs+20 < 256, "classical sends including both flags")
        require(2+1 < 10 and 1 < 2, "query and answer coefficients")
        # M < b_*/16 and b_* <= chi*2^(-24) (or h*2^(-24)).
        s_over_raw = F(1, 16*256*2**24)
        deficit = F(1, 2**24)+F(32, 4096)*s_over_raw
        require(deficit < F(1, 4) and 1-deficit > F(1, 2), "report slack")
        require(F(1, 2)-deficit-4*s_over_raw > F(1, 3), "idle and report slack")
        # Worst-case factor losses per p for all p>=16. Each sum of two
        # powers costs <=1/p in the normalized exponent.
        z = (32-200+invp)/2
        independent = (invp-200)/2
        t = max(z+invp, independent)+invp
        v = max(t+invp, (invp-4096)/2)+invp
        require(z <= -83 and v <= -79, "record-to-V factor loss")
        for _ in range(3):
            v = max(v+invp, independent)+invp
        require(v+2*invp <= -70, "short and long ending losses")
        # Rate comparisons for all d>=3. Clear the positive denominators of
        # (7d-4)/(2d^2(d+4)) > 2/(2^16(d+2)^2) and translate d=j+3.
        # The resulting polynomial must be positive on the nonnegative ray.
        def positive_on_ray(coeff):
            shift = [sum(c*comb(i, k)*3**(i-k) for i, c in enumerate(coeff) if i >= k)
                     for k in range(len(coeff))]
            return shift[0] > 0 and min(shift) >= 0
        power = 2**16
        require(positive_on_ray([-16*power, 12*power, 24*power-16, 7*power-4]),
                "all d, free target")
        require(positive_on_ray([6*power+4, 3*power-2]), "all d, equal target")
        require(power > 96 and power > 24, "header slack in both allocations")
        # Constants in the large-n exponent bound for the many-share comparison, normalized by mu.
        # log2(z)/mu = -1+o(1) at each fixed d,beta. Floors cost O(1).
        require(-1+F(1, 8) < -F(1, 8*3), "mixed term dominated by 2^-R")
        require(F(1, 2) > F(1, 16*3), "root loss in e1")
        require(F(1, 2)*F(1, 8) == F(1, 16), "coefficient of mu/d in e2")
        # Coefficient checks for any allowed D_0,L_*,rho and projection length.
        # Suppress constant summands only where the inequalities have strict slack.
        u_over_R = 4096**2
        tags_over_R = F(1, 2**14)
        proj_over_R = F(1, 2**16)
        rec_over_R = F(1, 2**15)
        require(16+8*proj_over_R+32*tags_over_R < 4096//4, "idle transfer")
        require(F(72, 4096)-F(1, 3) < -F(1, 4), "guessed-label prefactor")
        charge = rec_over_R+16*proj_over_R+80*tags_over_R+2
        require(charge-8 < -5 and charge < F(u_over_R, 512), "both transferred squares")
        require(2*4096+2+rec_over_R < F(u_over_R, 512), "arbitrary joint test")
        require(F(1, 30)-F(1, 1000) > F(1, 64) and F(1, 40) > F(1, 64)
                and F(1, 24)-tags_over_R/4 > F(1, 64)
                and F(1, 16)-rec_over_R > F(1, 64), "pre-summation decay")
        require(F(1, 4096)-F(3, 2**16) > F(1, 8192), "communication slack")
        # w-u=n-u-h-e-H_*/2-2m and alpha_0<xi/4.
        require((1+F(1, 4096)+F(3, 65536))/8 < 1, "asymptotic rate slack")
        print("PASS  Scale-free coefficient bounds and polynomial rate inequalities")


    support_trace_checks()
    css_checks()
    entropy_checks()
    rounding_checks()
    coefficient_checks()
    flag_checks()
    sizes = six_query()
    row_average()
    many_shares(sizes)
    rank_recurrence()
    two_shares(sizes)
    converse()


def allocation_tests():
    """Share allocation, projected returns and moment identities."""
    from fractions import Fraction as Q
    from itertools import product, combinations_with_replacement
    from math import factorial
    from collections import Counter

    def allocation():
        # Positive integer proportions. In addition to eliminating the linear
        # program, test actual integer designs after service and reserve charges.
        checked = 0
        branches = set()
        for t in range(3, 7):
            for rows in combinations_with_replacement(range(1, 11), t):
                a, c = rows[-1], rows[-2]
                b = sum(rows[:-1])
                n = a + b
                target = min(2*n-a-c, 4*b)  # twice the optimum
                if a == c:
                    assert target == 2*(n-a)
                    continue
                assert target > 2*b and b > c
                branches.add((a*2 <= n, 2*n-a-c <= 4*b))
                # Eliminate the logical split in half-qubit units.
                best = max(min(a+y, 2*(b+y)) + 2*(b-y)
                           for y in range(c, min(a, b)+1))
                assert best == target
                assert target*t <= 2*n*(t-1)
                for unit, h in ((1024, 1), (2049, 3)):
                    u = h
                    widths = [unit*w-4*h for w in rows]
                    x, z = widths[-1], widths[-2]
                    v = sum(widths[:-1])
                    y = z+u
                    ell = v-y
                    k = min((2*(x+v)-x-y)//2, 2*v)-u
                    j = k-ell
                    assert z < y < min(v, x)
                    assert j > y and ell > 0
                    assert x+y-2*j >= 2*u and x-j >= u
                    assert k-2*(j-y) == 2*v-k >= u
                    assert 0 <= unit*target-2*k <= 2*(8*t+4)*h
                    checked += 1
        assert len(branches) == 3
        print("PASS allocation, integral losses and both active bounds:", checked)

    def xor_code(label, gauge, r, frame):
        """A reversible 1 + 2 to 3 bit Clifford in a computational basis."""
        u, v = gauge
        if r:
            u, v = v, u
        a, b, c = label ^ u ^ v, label ^ u, label ^ v
        if frame:
            b ^= a
        return a, b, c

    def entropy_witness():
        # Binary extension field of degree four, modulus X^4+X+1.
        def mul(a, b):
            v = 0
            while b:
                if b & 1:
                    v ^= a
                a <<= 1
                if a & 16:
                    a ^= 19
                b >>= 1
            return v
        inv = {i: next(j for j in range(1, 16) if mul(i, j) == 1)
               for i in range(1, 16)}
        def rank(rows):
            a = [list(row) for row in rows]
            r = 0
            for i in range(len(a[0]) if a else 0):
                k = next((j for j in range(r, len(a)) if a[j][i]), None)
                if k is None:
                    continue
                a[k], a[r] = a[r], a[k]
                a[r] = [mul(x, inv[a[r][i]]) for x in a[r]]
                for j in range(r+1, len(a)):
                    if a[j][i]:
                        a[j] = [x ^ mul(a[j][i], y) for x, y in zip(a[j], a[r])]
                r += 1
            return r
        def evaluate(data):
            d = len(data)
            assert 2*d <= 16
            out = []
            for x in range(d, 2*d):
                row = [0]*len(data[0])
                for i, basis in enumerate(data):
                    weight = 1
                    for j in range(d):
                        if i != j:
                            weight = mul(weight, mul(x ^ j, inv[i ^ j]))
                    row = [v ^ mul(weight, z) for v, z in zip(row, basis)]
                out.append(row)
            return out
        examples = [(6, [2], 2, 4), (5, [3], 3, 4), (4, [2, 1], 2, 3),
                    (4, [2, 1, 1], 2, 3), (6, [1, 1], 1, 3), (3, [1, 1, 1], 1, 2)]
        for x, small, y, j in examples:
            v = sum(small)
            ell = v-y
            k = j+ell
            n = x+v
            eye = [[int(i == h) for h in range(n)] for i in range(n)]
            core = evaluate(eye[:j]+eye[k:])
            out = core[:x]+evaluate(eye[j:k]+core[x:])
            assert rank(out) == n
            # Entropy of a subset of a uniform linear-code superposition
            # equals the two projection ranks minus the full dimension.
            rows = eye+out
            def ent(cut):
                return (rank(r for i, r in enumerate(rows) if i in cut)
                        + rank(r for i, r in enumerate(rows) if i not in cut)-n)
            ref = set(range(k))
            def info(sub):
                return ent(ref)+ent(sub)-ent(ref | sub)
            assert ent(ref) == k and info(set(range(n, 2*n))) == 2*k
            assert info(set(range(n, n+x))) == 2*(j-y)
            assert info(set(range(n+x, 2*n))) == 2*ell
            start = n+x
            for w in small:
                assert info(set(range(start, start+w))) == 0
                start += w
        print("PASS finite-field entropy witnesses and exact recovery:", len(examples))

    def row_trace():
        # Matrix units on the acted-on row span all its operators. Two gauges
        # and two possible frame transformations are tested. Environment
        # coefficients are spectators in the matrix-unit identity.
        bits = (0, 1)
        gauges = list(product(bits, repeat=2))
        count = 0
        for r, frame in product(bits, repeat=2):
            assert len({xor_code(l, g, r, frame)
                        for l in bits for g in gauges}) == 8
            for row in range(3):
                for l, ll, u, v in product(bits, repeat=4):
                    val = 0
                    for g in gauges:
                        x = xor_code(l, g, r, frame)
                        y = xor_code(ll, g, r, frame)
                        val += (x[row] == u and y[row] == v and
                                x[:row]+x[row+1:] == y[:row]+y[row+1:])
                    assert Q(val, 4) == Q(int(u == v and l == ll), 2)
                    count += 1
        # The identity circuit on (logical, gauge) fails on the row-0
        # matrix unit |0><1|, logical coordinates 0,1.
        images = {(l, g): (l,)+g for l in bits for g in gauges}
        trace = sum(images[0, g][0] == 0 and images[1, g][0] == 1
                    and images[0, g][1:] == images[1, g][1:] for g in gauges)
        assert Q(trace, 4) == 1 
        print("PASS amplified row trace on a matrix-unit basis:", count)

    def coherent_control():
        # Fourier dephasing on an arbitrary restricted control. Equation (5)
        # is checked on exact real vectors, without normalizing a bad branch.
        size = 4
        sign = [[(-1)**(bin(m & x).count("1")) for x in range(size)]
                for m in range(size)]
        for i, j in product(range(size), repeat=2):
            assert sum(row[i]*row[j] for row in sign) == size*(i == j)
        count = 0
        for bad in product((0, 1), repeat=size):
            for vec in product(range(-2, 3), repeat=size):
                norm2 = sum(x*x for x in vec)
                good2 = sum(x*x for x, b in zip(vec, bad) if not b)
                for row in sign:
                    amp = sum(x*z for x, z in zip(vec, row))
                    assert amp**2 <= 2*size*good2 + 2*sum(bad)*norm2
                    count += 1
        print("PASS Fourier projection and diagonal upper bound:", count)

    def outer(matrix, vec, coeff):
        for i, x in vec:
            for j, y in vec:
                matrix[i][j] += coeff*x*y

    def zero(n):
        return [[Q(0)]*n for _ in range(n)]

    def positive(matrix):
        """Exact PSD by symmetric Schur elimination, including zero pivots."""
        n = len(matrix)
        assert all(len(row) == n for row in matrix)
        assert all(matrix[i][j] == matrix[j][i] for i in range(n) for j in range(i))
        a = [row[:] for row in matrix]
        for k in range(n):
            pivot = a[k][k]
            if pivot < 0:
                return False
            if pivot == 0:
                if any(a[k][k+1:]):
                    return False
                continue
            for i in range(k+1, n):
                if not a[i][k]:
                    continue
                q = a[i][k]/pivot
                for j in range(k+1, n):
                    a[i][j] -= q*a[k][j]
        return True

    def compressed_output():
        # Copy dimension 8, interacting output 2, independently prepared
        # marginal dimension 2. Accommodate a nonuniform weight and a
        # postselection that changes the marginal on successful outcomes.
        d0, d, w = 8, 2, 2
        def idx(i, v, z):
            return (i*d+v)*w+z
        n = d0*d*w
        count = 0
        for roots in ((Q(3, 5), Q(4, 5)), (Q(5, 13), Q(12, 13))):
            for kind in ("direct", "filtered", "entangled"):
                mat = zero(n)
                if kind == "entangled":
                    for i in range(d0):
                        outer(mat, [(idx(i, z, z), roots[z]) for z in range(w)],
                              Q(1, d0))
                else:
                    for spare, z in product(range(d0//d), range(w)):
                        v = []
                        for j in range(d):
                            i = spare*d+j
                            amp = Q(1, 3) if kind == "filtered" and (i+z) % 3 else Q(1)
                            v.append((idx(i, j, z), amp))
                        outer(mat, v, roots[z]**2/d0)
                assert positive(mat)
                diff = zero(d0*w)
                for i, j, z, zz in product(range(d0), range(d0), range(w), range(w)):
                    val = sum(mat[idx(i, v, z)][idx(j, v, zz)] for v in range(d))
                    diff[i*w+z][j*w+zz] = (roots[z]**2/d0 if i == j and z == zz else 0)-val
                assert positive(diff)
                dom = [[-x for x in row] for row in mat]
                for i in range(n):
                    dom[i][i] += Q(d, d0)*roots[i % w]**2
                assert positive(dom)
                mass = sum(mat[i][i] for i in range(n))
                h = sum(d*mat[i][j]**2/(roots[i % w]*roots[j % w])
                        for i in range(n) for j in range(n))
                assert 0 < mass <= 1 and 0 < h <= d*d*mass/d0
                if kind == "direct":
                    assert h == Q(d*d, d0)
                count += 1
        print("PASS normalized Choi order, weighted square and saturation:", count)

    def transpose(a):
        return [list(row) for row in zip(*a)]

    def identity(n):
        return [[Q(i == j) for j in range(n)] for i in range(n)]

    def scaled(a, c):
        return [[x*c for x in row] for row in a]

    def plus(*matrices):
        return [[sum(entries) for entries in zip(*rows)] for rows in zip(*matrices)]

    def times(a, b):
        assert len(a[0]) == len(b)
        return [[sum(x*y for x, y in zip(row, col) if x and y)
                 for col in zip(*b)] for row in a]

    def tensor(a, b):
        return [[x*y for x in row for y in other] for row in a for other in b]

    def gram(mat):
        return times(transpose(mat), mat)

    def leq(a, b):
        return positive(plus(b, scaled(a, -1)))

    def walsh(i, j):
        return (-1)**(bin(i & j).count("1"))

    def bell_relocation():
        # A four-dimensional physical input, four auxiliary returns, four
        # main returns. The isometry has Bell singular weights 4/9,4/9,1/9,0.
        # A strict threshold 1/4 selects exactly two auxiliary directions.
        n = 4
        labels = range(n)
        amplitudes = [Q(c, 3) for c in (2, 2, 1, 0)]
        h = [[Q(walsh(i, j), 2) for j in labels] for i in labels]
        assert gram(h) == identity(n)
        shifts = [[[Q(m == (x ^ i)) for x in labels] for m in labels] for i in labels]
        # Use Bell insertion on each component of the original isometry.
        v = [plus(*(scaled(shifts[i], h[o][i]*amplitudes[i]) for i in labels))
             for o in labels]
        assert plus(*(gram(z) for z in v)) == identity(n)
        w = [[c/2 for row in z for c in row] for z in v]
        horizontal = gram(w)
        p = zero(n*n)
        for i in labels:
            vec = [[Q(c, 2)] for row in shifts[i] for c in row]
            assert times(horizontal, vec) == scaled(vec, amplitudes[i]**2)
            if amplitudes[i]**2 > Q(1, 4):
                p = plus(p, times(vec, transpose(vec)))
        assert gram(p) == p
        assert sum(row[i] for i, row in enumerate(p)) == 2
        wh = times(w, p)
        wl = plus(w, scaled(wh, -1))
        assert leq(gram(wl), scaled(identity(n*n), Q(1, 4)))
        # Verify the norm in (20) by unfolding the copy of the projection.
        term = [[2*p[n*m+x][i] for i in range(n*n) for x in labels] for m in labels]
        assert leq(times(term, transpose(term)), scaled(identity(n), 16))
        # The other column has a full auxiliary output and a main output.
        other = [scaled(shifts[(o+1) % n], Q(1, 2)) for o in labels]
        assert plus(*(gram(z) for z in other)) == identity(n)
        # Joint bras form an entangled orthonormal basis, indexed by (z,f).
        bras = [[Q(walsh(f, o), 2) if u == o ^ z else 0
                 for o in labels for u in labels] for z, f in product(labels, repeat=2)]
        assert gram(bras) == identity(n*n)
        # Evaluate the original high coefficient and the relocated instrument
        # separately, with the returned-label shift already applied on the right.
        high = [plus(*(scaled(shifts[i], h[o][i]*amplitudes[i]) for i in (0, 1)))
                for o in labels]
        assert all(2*wl[o][n*m+x]+high[o][m][x] == v[o][m][x]
                   for m, x, o in product(labels, repeat=3))
        count = 0
        for k, bra in enumerate(bras):
            # Readout on the other party using the prepared finite wire o.
            inst = [plus(*(scaled(other[u], bra[n*o+u]) for u in labels))
                    for o in labels]
            for a, b, x, y in product(labels, repeat=4):
                corrected = b ^ (k % n)
                direct = sum(bra[n*o+u]*high[o][a][x]*other[u][corrected][y]
                             for o, u in product(labels, repeat=2) if bra[n*o+u])
                moved = sum(2*p[n*a+x][i]*wh[o][i]*inst[o][corrected][y]
                            for o in labels for i in range(n*n)
                            if p[n*a+x][i] and wh[o][i])
                assert direct == moved
                count += 1
        print("PASS Bell split, unfolded projection and relocated auxiliary bras:", count)

    def opposite_records():
        # Matrix-valued readout, with real noncommuting blocks. The label
        # is on the right on the ket and the left on the bra. The external
        # prior vectors need not be equal. Four Paulis are used modulo phase.
        i2 = identity(2)
        x = [[Q(0), Q(1)], [Q(1), Q(0)]]
        z = [[Q(1), Q(0)], [Q(0), Q(-1)]]
        paulis = [tensor(a, i2) for a in (i2, x, z, times(x, z))]
        h = [[Q(walsh(i, j), 2) for j in range(4)] for i in range(4)]
        rot = tensor(i2, [[Q(3, 5), Q(4, 5)], [Q(-4, 5), Q(3, 5)]])
        swap = [[Q((a, b) == (d, c)) for c, d in product(range(2), repeat=2)]
                for a, b in product(range(2), repeat=2)]
        i4 = identity(4)
        t = times(swap, rot)
        up = times(h, rot)
        vset = range(4)
        tv = [scaled(times(h, p), Q(1, 2)) for p in paulis]
        uv = [scaled(times(swap, paulis[(v+1) % 4]), Q(1, 2)) for v in vset]
        test = [times(paulis[v], times(rot, h if v % 2 else swap)) for v in vset]
        assert plus(*(gram(y) for y in tv)) == plus(*(gram(y) for y in uv)) == i4
        left = [times(transpose(tv[v]), times(test[v], t)) for v in vset]
        right = [times(transpose(up), uv[v]) for v in vset]
        assert times(right[0], right[1]) != times(right[1], right[0])
        assert leq(plus(*(gram(transpose(y)) for y in left)), i4)
        assert leq(plus(*(gram(y) for y in right)), i4)
        direct = plus(*(times(transpose(tensor(tv[v], up)),
                              times(tensor(test[v], i4), tensor(t, uv[v]))) for v in vset))
        moved = plus(*(tensor(left[v], right[v]) for v in vset))
        assert direct == moved and any(x for row in direct for x in row)
        # For identical amplitudes the column is contractive whereas the
        # coherent sum has norm 2. This would invalidate a one-sided sum.
        amplitudes = [scaled(i4, Q(1, 2)) for _ in vset]
        assert plus(*(gram(y) for y in amplitudes)) == i4
        assert not leq(gram(plus(*amplitudes)), i4)

        def partial(a):
            return [[sum(a[2*r+i][2*r+j] for r in range(2))/2
                     for j in range(2)] for i in range(2)]
        def average(op, weights):
            return plus(*(scaled(times(transpose(p), times(op, p)), w)
                          for p, w in zip(paulis, weights)))
        count = 0
        for theta in (Q(0), Q(1, 11), Q(1, 3), Q(7, 9), Q(1)):
            uniform = [Q(1, 4)]*4
            for pivot in vset:
                prob = [(1-theta)/4+theta*(v == pivot) for v in vset]
                err = [plus(average(y, prob), scaled(average(y, uniform), -1)) for y in right]
                square = plus(*(gram(y) for y in err))
                assert leq(partial(square), scaled(i2, theta**2))
                assert leq(square, scaled(i4, 4))
                if theta:
                    assert any(y for row in square for y in row)
                count += 1
        print("PASS cross-location interference and operator-valued pad bound:", count)

    def record_cuts():
        # Independent tracial prior can be entangled between two finite labs.
        # Each of n left records has squared amplitude 1/n. The common right
        # discarded spectral part can be paid for just once.
        i2 = identity(2)
        cut = [[Q(0), Q(0)], [Q(0), Q(1, 64)]]
        assert leq(cut, scaled(i2, Q(1, 32)))
        for n in (4, 16, 64, 256):
            effects = [[[Q(2*(r % 2 == 0), n), Q(0)],
                        [Q(0), Q(2*(r % 2 == 1), n)]] for r in range(n)]
            assert plus(*effects) == i2
            total = plus(*(tensor(e, cut) for e in effects))
            assert total == tensor(i2, cut)
            assert leq(total, scaled(identity(4), Q(1, 32)))
        # Verify the obstruction to commuting an environment-controlled
        # translation past the horizontal cap in the reverse order.
        for d in (2, 4, 8):
            for corrected in (False, True):
                m = [[sum((a == (x if corrected else x ^ j)) *
                          (a == (x if corrected else x ^ k))
                          for a in range(d) for x in range(d))
                      for k in range(d)] for j in range(d)]
                assert m == [[d*int(corrected or j == k) for k in range(d)]
                             for j in range(d)]
                assert sum(m[0])//d == (d if corrected else 1)
        print("PASS common right cut and controlled-translation obstruction")

    def two_sizes():
        # Formal lengths after fixing positive estimator/list exponents.
        # Only scale separation is checked, not sampler or extractor existence.
        for scale in (1, 3, 5):
            def bits(i):
                return scale*2**i
            e1, h, w, e0, ra, mu = map(bits, (304, 280, 256, 232, 208, 184))
            r, rb, bstar, p = map(bits, (160, 160, 136, 112))
            u0 = u1 = bits(120)
            h1, m1, main_exp, h0, m0 = map(bits, (96, 88, 64, 32, 24))
            short = h1+14*m1
            q = 2*mu+short
            ell = h0+14*m0
            c0, c1 = [6*(z+2*m+1) for z, m in ((h0, m0), (h1, m1))]
            b0, b1 = [200*(u+z+2*m+1) for u, z, m in ((u0, h0, m0), (u1, h1, m1))]
            sc = 100*(bstar+q+r+rb+ra+b0+b1+c0+c1+1)
            rect = 100*(bstar+q+w+r+rb+ra+c1+1)
            small = 30*(bstar+short+r+rb+c0+c1+1)
            assert 4*sc < min(e0, e1) and 4*rect < e1
            assert 4*small < min(e0, e1//2, mu)
            assert 32*bstar < r and 32*(bstar+short) < rb and 32*(bstar+q) < ra
            assert 4*(h0+4*m0) < min(main_exp, rb//16) and 6*(ell+h0+4*m0) < p
            assert q <= w//4 and 4*(2*w+h0+4*m0) < h
            assert 8*(h1//2+2*m1) < rb and 8*(h0//2+2*m0) < r
            assert h0+4*m0+bstar+short < rb//8
            assert h0+4*m0+bstar+q < ra//8
            # The prohibited substitution of the long left cutoff into the
            # small comparison cannot satisfy its last margin.
            assert small+ra > mu and q > rb
        print("PASS formal two-share exponent budgets and both cutoff orders")

    def matchings(p):
        # At even zero-based positions the left slot uses X and the right Y.
        # A match is (right slot of i, left slot of j) with opposite parities.
        def walk(i, used, pairs):
            if i == p:
                yield tuple(pairs)
                return
            yield from walk(i+1, used, pairs)
            for j in range(1-i % 2, p, 2):
                if j not in used:
                    yield from walk(i+1, used | {j}, pairs+[(i, j)])
        yield from walk(0, set(), [])

    def paths(p, pairs, is_gauge):
        # Free slots 0..2p-1. External A endpoints are -1 and 2p.
        edges = ([(i, i+1) for i in range(0, 2*p, 2)] if is_gauge
                 else [(i, i+1) for i in range(-1, 2*p, 2)])
        edges.extend((2*i+1, 2*j) for i, j in pairs)
        adj = {}
        for i, j in edges:
            adj.setdefault(i, []).append(j)
            adj.setdefault(j, []).append(i)
        seen, cycles, open_edges = set(), 0, []
        for x in adj:
            if x in seen:
                continue
            stack, ends = [x], []
            while stack:
                node = stack.pop()
                if node in seen:
                    continue
                seen.add(node)
                if len(adj[node]) == 1:
                    ends.append(node)
                else:
                    assert len(adj[node]) == 2
                stack.extend(adj[node])
            if not ends:
                cycles += 1
            else:
                assert len(ends) == 2
                open_edges.append(tuple(ends))
        return cycles, open_edges

    def wick_graphs():
        # Enumerate all orientations for each partial pairing. Reduce to
        # signatures only after checking graph implications. The checker is
        # independent of a random operator or any laboratory representation.
        signatures = {2: set(), 4: set(), 6: set()}
        for p in signatures:
            npairs = configs = 0
            for pairs in matchings(p):
                npairs += 1
                h = len(pairs)
                hx = sum(i % 2 for i, j in pairs)
                assert max(hx, h-hx) <= p//2
                forward = sum(j > i for i, j in pairs)
                fa, pa = paths(p, pairs, False)
                fg, pg = paths(p, pairs, True)
                assert len(pa) == p+1-h and len(pg) == p-h
                assert forward >= fa and 2*fg <= h and fa+fg <= h
                free = sorted(u for e in pg for u in e)
                assert len(free) == len(set(free)) == 2*(p-h)
                assert set(free) | {-1, 2*p} == {u for e in pa for u in e}
                for values in product((0, 1), repeat=len(free)):
                    col = dict(zip(free, values))
                    col[-1] = col[2*p] = 0
                    a = sum(col[i] ^ col[j] for i, j in pa)
                    g = sum(col[i] ^ col[j] for i, j in pg)
                    q = sum(values)
                    assert (a+g) % 2 == 0
                    if q and not a+g:
                        assert fa+fg < h
                    if q and not h:
                        assert a+g >= 2
                        assert 2*p-q >= max(0, 2-a)
                    signatures[p].add((h, forward, fa, fg, q, a, g))
                    configs += 1
            n = p//2
            counts = [factorial(n)**2//(factorial(n-j)**2*factorial(j))
                      for j in range(n+1)]
            assert npairs == sum(counts)**2
            assert configs == sum(v*4**(n-j) for j, v in enumerate(counts))**2
            print("PASS Wick graph order", p, "pairings", npairs, "placements", configs)
        return signatures

    def ordered_wires():
        # Check (21) directly for a noncommuting orthogonal block operator.
        # P is a signed permutation of the two wires, followed by reflection.
        # A product of P and its transpose uses the original time order.
        B = 2
        mat = [[Q((1 if i == j else 0)) - Q(1, 2) for j in range(4)]
               for i in range(4)]
        mat[1], mat[3] = mat[3], mat[1]
        mat[0] = [-x for x in mat[0]]
        for i, j in product(range(4), repeat=2):
            assert sum(mat[i][h]*mat[j][h] for h in range(4)) == (i == j)
        def block(i, left, right):
            return [[mat[2*left+a][2*right+b] if i % 2 == 0 else
                     mat[2*right+b][2*left+a] for b in range(2)] for a in range(2)]
        def mul(x, y):
            return [[sum(x[i][u]*y[u][j] for u in range(2))
                     for j in range(2)] for i in range(2)]
        def transpose(x):
            return [list(row) for row in zip(*x)]
        def add(x, y):
            return [[a+b for a, b in zip(u, v)] for u, v in zip(x, y)]
        assert mul(block(0, 0, 0), block(0, 1, 0)) != mul(block(0, 1, 0), block(0, 0, 0))
        p = 4
        words = {}
        for bits in product(range(B), repeat=2*p):
            v = [[Q(1), Q(0)], [Q(0), Q(1)]]
            for i in range(p):
                v = mul(v, block(i, bits[2*i], bits[2*i+1]))
            words[bits] = v
        count = 0
        for pairs in matchings(p):
            paired = {2*i+1 for i, _ in pairs} | {2*j for _, j in pairs}
            groups = {}
            for bits, v in words.items():
                if any(bits[2*i+1] != bits[2*j] for i, j in pairs):
                    continue
                key = tuple(x for i, x in enumerate(bits) if i not in paired)
                groups[key] = add(groups.get(key, zero(2)), v)
            gram = zero(2)
            for v in groups.values():
                gram = add(gram, mul(transpose(v), v))
            # Unscaled operators were used, restoring B**p on the right.
            bound = Q(B)**(p+len(pairs)-2*sum(j > i for i, j in pairs))
            assert positive([[bound*(i == j)-gram[i][j] for j in range(2)]
                             for i in range(2)])
            count += 1
        print("PASS ordered block contractions for all fourth-power matchings:", count)

    def rate(p, b):
        return min(Q(1, 2), Q(2*(p+2), p+4)*b, (1+(p-1)*b)/(p+1))

    def rates(signatures):
        count = 0
        for p, sig in signatures.items():
            for denom in (31, 50, 101):
                for num in range(1, (denom+1)//2):
                    b = Q(num, denom)
                    a = 1-b
                    cap = rate(p, b)
                    assert b < cap <= min(2*b, Q(1, 2))
                    if p == 4:
                        assert (cap > min(4*b/3, Q(1, 2))) == (b < Q(3, 11))
                    r = (99*cap+b)/100
                    g = 1-r
                    lam = r-2*b
                    e0 = p//2*lam
                    e1 = r+(p//2+1)*lam
                    e2 = r-a+p*(r-b)
                    assert max(e0, e1, e2, 2*r-1) < 0
                    delta = min(-e1, -e2, -lam, 1-2*r)/(4*p)
                    s = -lam-delta
                    assert 0 < s < r
                    for h, f, fa, fg, q, aa, gg in sig:
                        # Logarithms in units N_d. Verify the simplification in
                        # (24) independently, using equal band ranks at the
                        # worst endpoint of (23).
                        k0 = (fg-h)*g+fa*a-f*b
                        assert k0 <= ((h+1)//2)*lam
                        if h == p:
                            assert k0 <= e0
                        else:
                            raw = ((r-a)/2 + (Q(p+1-h-aa, 2)+fa)*a
                                   + (Q(p-h-gg, 2)+fg)*g + q*b/2
                                   + r/2 + (p+h)*s/2 - p*(s+b/2+g)
                                   + (Q(h, 2)-f)*b)
                            cost = r+(p-h)*(lam-s)/2+k0+(q*b-aa*a-gg*g)/2
                            assert raw == cost
                            assert cost <= (e1 if not q else e2)+p*delta/2 < 0
                        count += 1
        assert rate(4, Q(1, 5)) == Q(3, 10)
        assert rate(6, Q(1, 8)) == Q(1, 5)
        for d in range(8, 2001):
            b = Q(1, d)
            p = 2*((d-1)//2)
            assert 2*b-4*b*b <= rate(p, b) < 2*b
        print("PASS exact moment exponents, examples and small-share schedules:", count)


    allocation()
    entropy_witness()
    row_trace()
    coherent_control()
    compressed_output()
    bell_relocation()
    opposite_records()
    record_cuts()
    two_sizes()
    sig = wick_graphs()
    ordered_wires()
    rates(sig)


def unequal_tests():
    """Unequal quantum shares and rectangular frame tests."""
    from collections import defaultdict
    from fractions import Fraction as F
    from functools import lru_cache
    from itertools import product
    from random import Random

    def weight(x):
        return bin(x).count("1")

    def parity(x):
        return weight(x) & 1

    def split(u, n):
        return u & ((1 << n) - 1), u >> n

    def bracket(u, v, n):
        x, z = split(u, n)
        y, t = split(v, n)
        return parity((x & t) ^ (y & z))

    @lru_cache(maxsize=None)
    def phase(u, v, n):
        """P_u P_v = phase(u,v) P_(u xor v)."""
        x, z = split(u, n)
        y, t = split(v, n)
        return (1, 1j, -1, -1j)[(weight(x & z) + weight(y & t)
                                - weight((x ^ y) & (z ^ t)) + 2*weight(z & y)) % 4]

    def apply_pauli(u, i, n):
        x, z = split(u, n)
        return i ^ x, (1, 1j, -1, -1j)[weight(x & z) % 4] * (-1)**parity(z & i)

    def rank(columns):
        pivots = {}
        for x in columns:
            while x:
                r = x.bit_length()
                if r not in pivots:
                    pivots[r] = x
                    break
                x ^= pivots[r]
        return len(pivots)

    def multiply(a, b, p):
        irr = {1: 0b11, 2: 0b111, 4: 0b10011, 8: 0x11B}[p]
        z = 0
        while b:
            if b & 1:
                z ^= a
            b >>= 1
            a <<= 1
            if a >> p:
                a ^= irr
        return z

    def mask(word, p, count):
        r, t = split(word, p)
        out = 0
        for pos in range(0, count, p):
            t = multiply(t, r, p)
            out ^= t << pos
        return out & ((1 << count) - 1)

    def check_masks():
        checked = 0
        for p, k in ((2, 2), (4, 3), (4, 5)):
            size = 1 << (2*p)
            masks = [mask(i, p, 2*k) for i in range(size)]
            for x in range(1 << (2*k)):
                vec = [(-1)**bracket(x, h, k) for h in masks]
                half = 1
                while half < size:
                    for start in range(0, size, 2*half):
                        for i in range(start, start+half):
                            v, w = vec[i], vec[i+half]
                            vec[i], vec[i+half] = v+w, v-w
                    half *= 2
                if x:
                    assert max(map(abs, vec)) <= ((2*k+p-1)//p) * (1 << p)
                else:
                    assert vec == [size] + [0]*(size-1)
                assert sum(v*v for v in vec) == size*size
                checked += size
        print("PASS  polynomial mask and every additive offset,", checked, "coefficients")

    def conjugate(u, gates, n):
        """Signed symplectic action in Hermitian coordinates."""
        x, z = split(u, n)
        sig = 1
        for gate, a, b in gates:
            i, j = 1 << a, 1 << b
            if gate == "H":
                if x & z & i:
                    sig *= -1
                if (x ^ z) & i:
                    x ^= i
                    z ^= i
            elif gate == "S":
                if x & i:
                    if z & i:
                        sig *= -1
                    z ^= i
            else:
                assert gate == "C" and a != b
                if x & i and z & j and bool(x & j) == bool(z & i):
                    sig *= -1
                if x & i:
                    x ^= j
                if z & j:
                    z ^= i
        return x | (z << n), sig

    def frame_expansion(gates, n):
        """Pauli coefficients for a sequence of CNOTs via its projectors."""
        poly = {0: 1}
        for op, a, b in gates:
            assert op == "C"
            z, x = 1 << (a+n), 1 << b
            terms = ((0, 1), (z, 1), (x, 1), (x | z, -1))
            new = defaultdict(complex)
            for i, sign in terms:
                for j, value in poly.items():
                    new[i ^ j] += sign * value * phase(i, j, n) / 2
            poly = {i: v for i, v in new.items() if v}
        return poly

    def local_label(u, a, n):
        x, z = split(u, n)
        lo = (1 << a)-1
        return (x & lo) | ((z & lo) << a), (x >> a) | ((z >> a) << (n-a))

    def embedded(x, l, n, k):
        xx, xz = split(x, k)
        return xx | ((xz | (l << k)) << n)

    def pullback(gates, n, a):
        return {conjugate(embedded(u, 0, n, a), gates[::-1], n)[0]: u
                for u in range(1 << (2*a))}

    def fixed_embedding(n, a, k, g, frames):
        rng = Random(379001)
        for _ in range(1500):
            gates = []
            for _ in range(120):
                i, j = rng.sample(range(n), 2)
                gates.append((rng.choice("HSCC"), i, j))
            basis = [conjugate(embedded(1 << h, 0, n, k), gates, n)[0]
                     for h in range(2*k)]
            basis += [conjugate(embedded(0, 1 << h, n, k), gates, n)[0]
                      for h in range(g)]
            images = [[local_label(conjugate(b, f, n)[0], a, n) for b in basis]
                      for f in frames]
            if (all(rank(t[0] for t in im) == 2*k+g for im in images)
                    and rank(t[1] for t in images[0][-g:]) == g
                    and all(rank(t[1] for t in im[:2*k]) == 2*(n-a) for im in images)):
                return gates
        raise AssertionError("No fixture")

    def check_gram():
        # Small fixtures exercise identities, with no claim of asymptotic gaps.
        n, a, k, g = 4, 3, 2, 2
        identity = []
        first = [("C", 0, 3)]
        second = [("C", 3, 1), ("C", 2, 3)]
        frames = [identity, first, second]
        gates = fixed_embedding(n, a, k, g, frames)
        logical = range(1 << (2*k))
        coords = range(1 << (2*a))
        T = {conjugate(embedded(x, l, n, k), gates, n)[0]: (x, l)
             for x in logical for l in range(1 << g)}
        signs = {i: conjugate(embedded(x, l, n, k), gates, n)[1]
                 for i, (x, l) in T.items()}
        T0 = {i for i, (_, l) in T.items() if l == 0}
        assert len(T) == 1 << (2*k+g)
        for i, j in product(T, repeat=2):
            x, l = T[i]
            y, r = T[j]
            assert T[i ^ j] == (x ^ y, l ^ r)
            assert signs[i]*signs[j]*phase(i, j, n) == signs[i ^ j]*phase(x, y, k)
        for u, v, j in product(logical, logical, range(1 << k)):
            h, c0 = apply_pauli(v, j, k)
            i, c1 = apply_pauli(u, h, k)
            p, c2 = apply_pauli(u ^ v, j, k)
            assert i == p and c0*c1 == c2*phase(u, v, k)
        # Each list z_i is constructed independently of the Gram expansion.
        checked, nonzero = 0, 0
        transports = set()
        for left, right in [(identity, identity), (identity, first), (first, second),
                            (second, first), (identity, second)]:
            A, Apr = pullback(left, n, a), pullback(right, n, a)
            p_sign = {p: conjugate(embedded(u, 0, n, a), left[::-1], n)[1]
                      for p, u in A.items()}
            q_sign = {q: conjugate(embedded(w, 0, n, a), right[::-1], n)[1]
                      for q, w in Apr.items()}
            v = 2*a - rank(A.keys() & Apr.keys())
            transports.add(v)
            K = [(p, q) for p in A for q in Apr if p ^ q in T0
                 and all(not bracket(q, u, n) for u in T0)]
            X = {T[p ^ q][0] for p, q in K}
            hsize = sum(p == q for p, q in K)
            assert len(K) == len(X)*hsize
            assert len(K) <= (1 << (2*a-2*k))*len(T0.intersection(A))
            assert len(X) == 1 << rank(X)
            Y = {T[p ^ q][0] for p in A for q in Apr if p ^ q in T}
            if v == 0:
                assert all(T[t][1] == 0 or T[t][0] != 0 for t in T if t in A)
            zarrays = {}
            for i in T:
                tmp = defaultdict(complex)
                for u, s in frame_expansion(left, n).items():
                    for w, r in frame_expansion(right, n).items():
                        coeff = signs[i]*s*r.conjugate()*phase(u, i, n)*phase(u ^ i, w, n)
                        tmp[local_label(u ^ i ^ w, a, n)] += coeff
                zarrays[i] = {key: value for key, value in tmp.items() if value}
                assert sum((z*z.conjugate()).real for z in zarrays[i].values()) == 1
            # Three positive densities: tracial, one retained Pauli, one exterior.
            outside = next((x for x in logical if x not in Y), 0)
            for mode, marker in (("full", 0), ("full", max(X)), ("shift", 3),
                                 ("masked", outside), ("masked", 5)):
                moment = {x: int(x == 0 or x == marker) for x in logical}
                if mode == "masked":
                    d = {i: sum((-1)**(bracket(x, mask(r, 1, 2*k), k) ^ parity(l & r))
                                for r in range(4))/4
                         for i, (x, l) in T.items() if i != 0}
                else:
                    d = {i: (-1)**bracket(x, 7, k) for i, (x, l) in T.items()
                         if l == (2 if mode == "shift" else 0)}
                d = {i: z for i, z in d.items() if z}
                rows = defaultdict(list)
                for i, coeff in d.items():
                    for (u, b), value in zarrays[i].items():
                        rows[b].append((u, T[i][0], coeff*value))
                gram = defaultdict(complex)
                for row in rows.values():
                    for (u, x, r), (w, y, t) in product(row, repeat=2):
                        gram[u, w] += r.conjugate()*t*phase(x, y, k)*moment[x ^ y]
                assert all(gram[u, w] == gram[w, u].conjugate()
                           for u, w in product(coords, repeat=2))
                diagonals = defaultdict(list)
                for (r, t), value in gram.items():
                    if value:
                        diagonals[r ^ t].append((t, value))
                for p, u in A.items():
                    for q, w in Apr.items():
                        delta = p ^ q
                        lhs = sum(term*phase(u, t, a)*phase(u ^ t, w, a)
                                  for t, term in diagonals[u ^ w])
                        rhs = 0
                        if delta in T and moment[T[delta][0]]:
                            for i, ci in d.items():
                                j = i ^ delta
                                if j in d:
                                    x, y = T[i][0], T[j][0]
                                    rhs += (ci.conjugate()*d[j]*signs[i]*signs[j] *
                                            phase(i, p, n)*phase(i ^ p, j, n) *
                                            phase(x, y, k))
                        # U_p and U_q in (8) are signed pullbacks.
                        rhs *= p_sign[p]*q_sign[q]
                        assert lhs == rhs, (mode, v, p, q, lhs, rhs)
                        if mode != "masked":
                            assert bool(lhs) == ((p, q) in K and bool(moment[T[delta][0]]))
                            if lhs:
                                assert lhs.real**2+lhs.imag**2 == (1 << (4*k))
                        if mode == "masked" and v == 0 and marker == outside:
                            if p != q:
                                assert not lhs
                        checked += 1
                        nonzero += bool(lhs)
        assert {0, 1, 2} <= transports and nonzero > 25
        print("PASS  ordered unequal-frame Gram coefficients,", checked,
              "including", nonzero, "nonzero, transport", sorted(transports))


    class Vector:
        """Sparse integer-amplitude circuit. Each H is sqrt(2) times Hadamard."""
        def __init__(self, coefficients):
            self.start = dict(coefficients)
            self.data = self.start.copy()
            self.hadamards = 0

        def h(self, j):
            out = defaultdict(int)
            bit = 1 << j
            for i, x in self.data.items():
                out[i & ~bit] += x
                out[i | bit] += -x if i & bit else x
            self.data = {i: x for i, x in out.items() if x}
            self.hadamards += 1

        def xor(self, j, func):
            self.data = {i ^ (int(func(i)) << j): x for i, x in self.data.items()}

        def diagonal(self, func):
            self.data = {i: -x if func(i) else x for i, x in self.data.items()}

        def check_restored(self):
            assert self.hadamards % 2 == 0
            assert self.data == {i: x << (self.hadamards//2) for i, x in self.start.items()}

    def toy_circuit(auxiliary, word, index, gauge, fallback):
        # Each row uses the two bits of a toy bilinear answer. This is a
        # reversible wiring test, not an instance of the asymptotic list lemma.
        k = 4 if auxiliary else 2
        n = 6 if auxiliary else 5
        a = 3
        ref = n+12
        check_bit = index if auxiliary else word >> 3
        original = (word if auxiliary else 0) | (gauge << k)
        psi = Vector({original: 1} if auxiliary else
                     {original: 1, original | 1 | (1 << ref): -2, original | 3: 3})
        seeds = index if auxiliary else (word >> 2) & 1

        def data_layer(inverse):
            def logical_mask():
                def pad(i):
                    return mask((i >> k) & 3, 1, 2*k)
                # A fixed order for X and Z, reversed by the inverse.
                def px():
                    psi.data = {i ^ (pad(i) & ((1 << k)-1)): x for i, x in psi.data.items()}

                def pz():
                    psi.diagonal(lambda i: parity(i & (pad(i) >> k)))
                for gate in ((pz, px) if inverse else (px, pz)):
                    gate()

            def selected():
                if fallback:
                    return
                ops = [(0, n-1), (n-2, 1), (2, a), (n-1, 2)]
                if seeds:
                    ops += [(1, n-1), (0, a)]
                if inverse:
                    ops.reverse()
                for i, j in ops:
                    psi.xor(j, lambda z: (z >> i) & 1)

            def rotate():
                if not auxiliary:
                    psi.h(index & 1)
            for step in ((selected, logical_mask, rotate) if inverse else
                         (rotate, logical_mask, selected)):
                step()

        def row(j):
            x, y = j % a, a+(j % (n-a))
            if j & 1:
                psi.h(x)
            if j & 2:
                psi.h(y)
            psi.xor(n+2*j, lambda z: (z >> x) & (z >> y) & 1)
            psi.xor(n+2*j+1, lambda z: (z >> ((x+1) % a)) & (z >> y) & 1)
            if j & 2:
                psi.h(y)
            if j & 1:
                psi.h(x)

        def bell(inverse):
            for j in range(4):
                x = n+2*j
                if not inverse:
                    psi.h(x)
                psi.xor(x+1, lambda z: (z >> x) & 1)
                if inverse:
                    psi.h(x)

        def bpad(inverse):
            if auxiliary:
                return
            u, v = split(mask(word & 3, 1, 2*(n-a)), n-a)
            if inverse:
                psi.diagonal(lambda z: parity((z >> a) & v))
            psi.data = {i ^ (u << a): x for i, x in psi.data.items()}
            if not inverse:
                psi.diagonal(lambda z: parity((z >> a) & v))

        def purity(side, inverse):
            l = n+8+2*side
            z0, f0 = check_bit ^ (index if not side else 0), side
            pos = a if side else 0
            tag = n+side
            if not inverse:
                psi.xor(l, lambda _: z0)
                psi.xor(l+1, lambda _: f0)
                psi.h(l+1)
            def shift():
                psi.xor(pos, lambda x: (x >> (l+1)) & 1)

            def answer():
                psi.xor(l, lambda x: ((x >> pos) ^ (x >> tag) ^ (x >> (l+1))) & 1)
            for op in ((shift, answer) if inverse else (answer, shift)):
                op()
            if inverse:
                psi.h(l+1)
                assert all(((i >> l) & 3) == z0+2*f0 for i in psi.data)
                psi.xor(l, lambda _: z0)
                psi.xor(l+1, lambda _: f0)

        data_layer(False)
        tags = 0xA6 if check_bit else 0x59
        psi.xor(n, lambda _: tags)
        for j in reversed(range(4)):
            row(j)
        bell(False)
        bpad(False)
        purity(0, False)
        purity(1, False)
        norm = sum(x*x for x in psi.data.values())
        assert norm == sum(x*x for x in psi.start.values()) << psi.hadamards
        purity(1, True)
        purity(0, True)
        bpad(True)
        bell(True)
        for j in range(4):
            row(j)
        assert all(((i >> n) & 255) == tags for i in psi.data)
        psi.xor(n, lambda _: tags)
        data_layer(True)
        psi.check_restored()
        if auxiliary:
            assert len(psi.data) == 1
            return next(iter(psi.data)) & 15
        return None

    def check_inverse():
        for z in range(16):
            failure = z in (3, 14)
            recovered = toy_circuit(True, z, z % 2, (3*z+1) % 4, failure)
            assert recovered == z
            toy_circuit(False, recovered, (z >> 1) & 1, (z*3+1) % 8, failure)
        print("PASS  16 two-block wiring fixtures with checked inverses and reference")

    def check_history_and_measurement():
        # Explicitly change the logical-copy history from Paulis to units.
        # Use unnormalized amplitudes, undo the transpose by the usual trace.
        k = 2
        d = 1 << k
        psi = [[(j+1)*(2-t) + 1j*(t-2*j) for t in range(3)] for j in range(d)]
        coeff = defaultdict(complex)
        for x, j in product(range(d*d), range(d)):
            i, ph = apply_pauli(x, j, k)
            for m in range(d):
                out, amp = apply_pauli(x, m, k)
                for t in range(3):
                    coeff[i, j, out, t] += ph.conjugate()*amp*psi[m][t]
        for i, j, out, t in product(range(d), range(d), range(d), range(3)):
            assert coeff[i, j, out, t] == (d*psi[j][t] if i == out else 0)
        # Effective coarsening of the shared v coordinate and the two lists
        # in (23). The v-dependent matrices below are not simultaneously diagonal.
        rng = Random(211)
        def scalar():
            return rng.randrange(-2, 3)+1j*rng.randrange(-2, 3)
        def matrix(m, n):
            return [[scalar() for _ in range(n)] for _ in range(m)]
        def adj(x):
            return [[z.conjugate() for z in row] for row in zip(*x)]
        def mm(x, y):
            return [[sum(a*b for a, b in zip(row, col)) for col in zip(*y)]
                    for row in x]
        def kron(x, y):
            return [[a*b for a in row for b in col] for row in x for col in y]
        def vec(x):
            return matrix(x, 1)
        def form(bra, mat, ket):
            return mm(adj(bra), mm(mat, ket))[0][0]
        T, U = matrix(3, 2), matrix(2, 3)
        ket, bra = vec(6), vec(6)
        direct = grouped = 0
        for _ in range(9):
            V, W, J = matrix(3, 2), matrix(2, 3), matrix(3, 3)
            direct += form(mm(kron(V, U), bra), kron(J, [[1, 0], [0, 1]]),
                           mm(kron(T, W), ket))
            grouped += form(bra, kron(mm(adj(V), mm(J, T)), mm(adj(U), W)), ket)
        assert direct == grouped != 0
        print("PASS  matrix-factor history and mixed readout contraction")

        # Mixed readout in the unequal two-share construction. T, U', J_v
        # have denominator 4. The two stacked columns have denominator 8.
        # All numerators are small real integers. No tolerance is used.
        def total(mats):
            return [[sum(entries) for entries in zip(*rows)] for rows in zip(*mats)]
        def bounded(gram, scale):
            x, z = gram[0]
            z2, y = gram[1]
            assert z == z2 and x <= scale and y <= scale
            assert (scale-x)*(scale-y) >= z*z
        def realmat():
            return [[rng.randrange(-2, 3) for _ in range(2)] for _ in range(2)]
        for _ in range(16):
            t, up = realmat(), realmat()
            tp, u, jv = [[realmat() for _ in range(3)] for _ in range(3)]
            for a in [t, up]+jv:
                bounded(mm(adj(a), a), 4**2)
            for col in (tp, u):
                bounded(total([mm(adj(a), a) for a in col]), 8**2)
            left = [mm(adj(a), mm(b, t)) for a, b in zip(tp, jv)]
            right = [mm(adj(up), a) for a in u]
            bounded(total([mm(a, adj(a)) for a in left]), (8*4*4)**2)
            bounded(total([mm(adj(a), a) for a in right]), (4*8)**2)
            # Compare all input/output entries before summing any test.
            separated = total([kron(a, b) for a, b in zip(left, right)])
            first = [row for v in tp for row in kron(v, up)]
            second = [row for v in u for row in kron(t, v)]
            full_test = [[jv[i//4][i//2 % 2][j//2 % 2]
                          if i//4 == j//4 and i % 2 == j % 2 else 0
                          for j in range(12)] for i in range(12)]
            assert mm(adj(first), mm(full_test, second)) == separated
        print("PASS  Stacked readout bounds and recombined matrix")

    def dyadic(x):
        assert x > 0
        return 1 << (x.bit_length()-1)

    def check_sizes():
        # These exercise the OUTER implications of (24). Lambda, K, the
        # list constants, and rank/header exponents are positive test values
        # only. They are not inferred numerical constants for analytic lemmas.
        N = 1 << 4096  # allow two successive rounds of dyadic answer rounding
        cases = 0
        for denom in (5, 7, 8, 10, 13, 16, 31, 64, 101, 503):
            for num in range(1, (denom+1)//2):
                b = F(num, denom)
                capacity = min(F(1, 2), 2*b)
                for gap_divisor in (2, 10, 1024):
                    pct = capacity - (capacity-b)/gap_divisor
                    k = int(pct*N)
                    nb = int(b*N)
                    na = N-nb
                    h = dyadic(min(k-nb, N-2*k, 2*nb-k, na-k, nb)//1024)
                    a, c = na-4*h, nb-4*h
                    n = a+c
                    margin = min(k-c, n-2*k, 2*c-k, a-k, c)
                    m = dyadic(margin//128)
                    assert margin >= 100*m
                    pg = dyadic(m//64)
                    g = 2*pg
                    L = k-10*m
                    assert m < 64*g and 32*g <= m
                    assert 2*k-2*c+m+20*m <= L
                    assert 2*c-20*m > 2*g
                    assert 4*k+4*g+2-2*n < -m
                    assert 2*k-2*a+(2*a-2*c+m)-L <= -19*m
                    assert 2*k-2*a+max(0, 2*a-20*m-2*k)+m <= -19*m
                    assert g+1+m//300 < 19*m//2
                    assert pg - ((2*k+pg-1)//pg).bit_length() > m//300
                    total = 2*k+4*g
                    t = g >> 20
                    rem = total-2*g
                    radical, batches = 2*g, 1
                    while rem:
                        size = rem if rem <= t else (rem+1)//2
                        rem -= size
                        radical = abs(radical-size)+2*t
                        batches += 1
                        assert radical <= rem+4*batches*t
                    assert 10*batches*t < g and total-radical-2*g >= 2*k
                    assert total+t < 2*a
                    eg = m//300
                    e = dyadic(min(eg, h) >> 10)
                    lam = e >> 20
                    w = dyadic(min(h, lam, eg) >> 14)
                    e0strong = w//400
                    RA = dyadic(e0strong >> 16)
                    mu = dyadic(RA >> 12)
                    f = dyadic(mu >> 12)
                    K = f >> 24
                    r = R = dyadic(K >> 12)
                    bud = dyadic(R >> 30)
                    e0 = bud
                    bp = bud+e0
                    assert bud <= h >> 24
                    sh = bud >> 40
                    ph = sh >> 28

                    def row(cut, bound):
                        proj = dyadic(cut >> 30)
                        chunks = (N+proj-1)//proj
                        list_size = 65536
                        small_cut = cut//1000
                        gamma = dyadic(small_cut//256)
                        assert 8*gamma*2 <= small_cut//8
                        b2 = dyadic(min(gamma*proj//N, proj//4096, small_cut,
                                         bound//(list_size*chunks),
                                         small_cut//(list_size*chunks*(chunks+1))) >> 12)
                        b1 = dyadic(b2//(4096*list_size*chunks**2))
                        assert 2000*list_size*chunks*chunks*b1 <= b2
                        assert proj % b1 == proj % b2 == 0 and b1//(200*chunks) > 0
                        H = 2*list_size*chunks*(b1+b2)
                        assert (chunks+1)*H*16 <= small_cut and H <= cut//65536
                        label = b1 >> 10
                        assert 8*(H//2+2*label) < cut
                        return H, label, 200*(proj+H+2*label+1), b1//(200*chunks)

                    H1, p1, B1, eta1 = row(R, min(R//1024, f >> 32))
                    s1 = H1+16*p1
                    q = 2*mu+f+s1
                    H0, p0, B0, eta0 = row(r, min(R//1024, ph, eta1, sh, e0 >> 32))
                    ell0 = H0+16*p0
                    assert 0 < ell0 <= sh and eta0 > 0
                    assert w >= 100*q and 2*w+H0+4*p0+e0 <= h//4
                    ag = 2*dyadic(w//128)
                    assert 2*q+4*ag < 3*w//2
                    assert ag//2-((2*q+ag//2-1)//(ag//2)).bit_length() > w//400
                    assert 2*q+ag-w//4 < -w//400
                    cost = h+w+(H0+H1)//2+2*p0+2*p1
                    assert a+cost+e0+e <= na and c+cost <= nb
                    Ds = 100*(bp+q+r+R+RA+B0+B1+H0+H1+1)
                    Da = 100*(bp+q+w+r+R+RA+H1+1)
                    Db = 40*(bp+s1+r+R+H0+H1+1)
                    Dc = 40*(bp+r+R+1)
                    assert 4*Ds < min(e0strong, lam, eg)
                    assert 4*Da < lam and 2*(Da+e) < eg
                    assert 4*(Db+2*f) < min(e0strong, mu)
                    assert 4*Dc < min(K, lam)
                    assert 32*bp < r and 32*(bp+s1) < R and 32*(bp+q) < RA
                    assert 4*(H0+4*p0) < min(eta1, R//16)
                    assert 6*(ell0+H0+4*p0) < ph
                    cases += 1
        print("PASS  exact outer budgets at", cases, "unequal allocations and gaps")

    def check_order_dominance():
        # Binary symplectic orthogonals and the twirl coset count used in (7).
        # All subspaces of F_2^4, including degenerate ones.
        labels = range(16)
        spaces = {frozenset((0,))}
        for x in labels:
            spaces |= {s | {x ^ y for y in s} for s in spaces}
        assert len(spaces) == 67
        perp = {s: frozenset(x for x in labels if all(not bracket(x, y, 2) for y in s))
                for s in spaces}
        pairs = 0
        for Y, X in product(spaces, repeat=2):
            if not Y <= X:
                continue
            assert perp[X] <= perp[Y]
            assert len(perp[Y])*len(Y) == len(perp[X])*len(X) == 16
            cosets = {frozenset(u ^ v for v in perp[X]) for u in perp[Y]}
            assert perp[X] in cosets and len(cosets)*len(Y) == len(X)
            for z in X:
                assert sum((-1)**bracket(min(coset), z, 2) for coset in cosets) == (
                    len(cosets) if z in Y else 0)
            pairs += 1
        print("PASS  Pauli projection cosets for", pairs, "nested subspace pairs")

    def dependencies(columns):
        """Basis of relations among binary columns, packed as bit vectors."""
        pivots, kernel = {}, []
        for i, x in enumerate(columns):
            coeff = 1 << i
            while x:
                j = x.bit_length()
                if j not in pivots:
                    pivots[j] = (x, coeff)
                    break
                y, c = pivots[j]
                x ^= y
                coeff ^= c
            if not x:
                kernel.append(coeff)
        return kernel

    def symplectic_pairs(rows, n):
        """Greedy alternating elimination, skipping the remaining radical."""
        rows, pairs = list(rows), []
        while rows:
            u = rows.pop()
            j = next((j for j, y in enumerate(rows) if bracket(u, y, n)), None)
            if j is None:
                continue
            v = rows.pop(j)
            pairs.append((u, v))
            rows = [y ^ (u if bracket(y, v, n) else 0)
                    ^ (v if bracket(y, u, n) else 0) for y in rows]
        return pairs

    def check_large_ranks():
        # Fixed binary examples for (4) and (7). The raw full-width vectors
        # are test fixtures, not samples from the asymptotic short-seed grid.
        rng = Random(152379)
        cases, proper, truncated = 0, 0, 0
        for a, c, k in ((98, 40, 56), (141, 40, 60), (93, 50, 63),
                        (84, 54, 62), (78, 56, 60)):
            n, g, L = a+c, 4, k-3
            assert c < k < 2*c and 4*k+4*g+2 < 2*n
            assert rank([1 << i for i in range(2*n)]) == 2*n
            raw = [rng.getrandbits(2*n) for _ in range(2*k+4*g)]
            # An isotropic subspace can include the radical of batch one.
            pairs = symplectic_pairs(raw[:2*g], n)
            G = [p for p, _ in pairs]
            if len(G) < g:
                mat = [sum(bracket(x, y, n) << j for j, y in enumerate(raw[:2*g]))
                       for x in raw[:2*g]]
                for relation in dependencies(mat):
                    z = 0
                    for j in range(2*g):
                        if (relation >> j) & 1:
                            z ^= raw[j]
                    G.append(z)
            G = G[:g]
            assert rank(G) == g and not any(bracket(x, y, n) for x, y in product(G, repeat=2))
            constraints = [sum(bracket(x, y, n) << j for j, y in enumerate(G)) for x in raw]
            inside = []
            for relation in dependencies(constraints):
                z = 0
                for j, x in enumerate(raw):
                    if (relation >> j) & 1:
                        z ^= x
                inside.append(z)
            T0 = [x for pair in symplectic_pairs(inside, n)[:k] for x in pair]
            T = T0+G
            assert len(T0) == 2*k and rank(T) == 2*k+g
            assert not any(bracket(x, y, n) for x, y in product(T0, G))

            def paulis(indices):
                return [1 << (i+j) for i in indices for j in (0, n)]

            A = paulis(range(a))
            B = paulis(range(a, n))
            assert rank(T+B) == len(T)+len(B)
            for swapped in (0, 1, 3, 9, c//2, c-1, c):
                Ap = paulis(list(range(a-swapped))+list(range(a, a+swapped)))
                Bp = paulis(list(range(a-swapped, a))+list(range(a+swapped, n)))
                assert rank(T+Bp) == len(T)+len(Bp)
                v = rank(A+Ap)-2*a
                assert v == 2*swapped
                if v <= 6:
                    assert rank(A+Ap+G) == rank(A+Ap)+g
                    assert len(T)+rank(A+Ap)-rank(T+A+Ap) <= L
                def evaluations(q):
                    return sum(bracket(q, t, n) << j for j, t in enumerate(T0))
                common = set(A).intersection(Ap)
                h = len(common)-rank(evaluations(p) for p in common)
                cols = A+[q | (evaluations(q) << (2*n)) for q in Ap]+T0
                kernel = dependencies(cols)
                dimX = rank(z >> (4*a) for z in kernel)
                assert len(kernel) == h+dimX
                assert len(kernel) == 2*a-2*k+len(A)+len(T0)-rank(A+T0)
                exponent = 2*k-2*a+h+max(0, dimX-L)
                assert exponent == max(2*k-2*a+h, 2*k-2*a+len(kernel)-L)
                if v >= 18:
                    assert exponent+2*g < 0
                proper += (0 < dimX <= L)
                truncated += (dimX > L)
                cases += 1
        assert min(proper, truncated) > 0
        print("PASS  strict-rate binary rank fixtures,", cases,
              "including", truncated, "with dim X above L")


    check_masks()
    check_gram()
    check_order_dominance()
    check_large_ranks()
    check_inverse()
    check_history_and_measurement()
    check_sizes()


def bell_tests():
    """Interactive communication and coarsened Bell labels."""
    from fractions import Fraction as Q
    from itertools import product
    from math import pi, sqrt
    from cmath import exp
    from random import Random

    rng = Random(37914306)
    TOL = 3e-10

    def parity(x):
        return bin(x).count("1") % 2

    def sign(x):
        return 1 - 2 * parity(x)

    def symp(x, y, n):
        m = (1 << n) - 1
        return parity(((x & m) & (y >> n)) ^ ((y & m) & (x >> n)))

    def fwht(a):
        a = a[:]
        t = 1
        while t < len(a):
            for i in range(0, len(a), 2*t):
                for k in range(i, i+t):
                    a[k], a[k+t] = a[k]+a[k+t], a[k]-a[k+t]
            t *= 2
        return a

    def mat(n, m, f):
        return [[f(i, j) for j in range(m)] for i in range(n)]

    def eye(n):
        return mat(n, n, lambda i, j: int(i == j))

    def adj(a):
        return [[x.conjugate() for x in row] for row in zip(*a)]

    def trans(a):
        return list(map(list, zip(*a)))

    def mul(*args):
        a = args[0]
        for b in args[1:]:
            assert len(a[0]) == len(b)
            cols = list(zip(*b))
            a = [[sum(x*y for x, y in zip(row, col)) for col in cols] for row in a]
        return a

    def add(*args):
        assert args and all((len(a), len(a[0])) == (len(args[0]), len(args[0][0]))
                            for a in args)
        return [[sum(v) for v in zip(*rows)] for rows in zip(*args)]

    def sc(c, a):
        return [[c*x for x in row] for row in a]

    def sub(a, b):
        return add(a, sc(-1, b))

    def tr(a):
        assert len(a) == len(a[0])
        return sum(row[i] for i, row in enumerate(a))

    def kron(a, b):
        return [[x*y for x in row for y in line] for row in a for line in b]

    def drop_first(a, n):
        m = len(a)//n
        return mat(m, m, lambda i, j: sum(a[k*m+i][k*m+j] for k in range(n)))

    def drop_last(a, m):
        n = len(a)//m
        return mat(n, n, lambda i, j: sum(a[i*m+k][j*m+k] for k in range(m)))

    def near(a, b, tol=TOL):
        if isinstance(a, (list, tuple)):
            assert len(a) == len(b)
            for x, y in zip(a, b):
                near(x, y, tol)
        else:
            assert abs(a-b) <= tol*(1+abs(b)), (a, b)

    def randmat(n, m):
        return mat(n, m, lambda i, j: complex(rng.random()-.5, rng.random()-.5))

    def density(n):
        a = randmat(n, n)
        b = mul(a, adj(a))
        return sc(1/tr(b), b)

    def det2(a):
        return a[0][0]*a[1][1]-a[1][0]*a[0][1]

    def psd2(a):
        near(a, adj(a))
        assert min(a[0][0].real, a[1][1].real, det2(a).real) >= -TOL

    def root2(a):
        psd2(a)
        x = sqrt(max(0, det2(a).real))
        b = sc(1/sqrt(tr(a).real+2*x), add(a, sc(x, eye(2))))
        near(mul(b, b), a)
        return b

    def inv2(a):
        return sc(1/det2(a), sub(sc(tr(a), eye(2)), a))

    def pauli(v, n):
        d = 1 << n
        x, z = v % d, v//d
        phase = 1j**bin(x & z).count("1")
        return mat(d, d, lambda i, j: phase*sign(j & z) if i == j ^ x else 0)

    def finite_fields():
        # Small binary field checks of the cubic coloring.
        for t, modulus in [(2, 7), (3, 11), (4, 19), (5, 37), (6, 67), (7, 131)]:
            size = 1 << t

            def times(a, b):
                z = 0
                while b:
                    if b & 1:
                        z ^= a
                    b >>= 1
                    a <<= 1
                    if a >= size:
                        a ^= modulus
                return z

            assert all(len({times(x, y) for y in range(size)}) == size
                       for x in range(1, size))
            cubes = [times(x, times(x, x)) for x in range(size)]
            for a in range(1, size):
                ft = fwht([sign(a & c) for c in cubes])
                assert max(v*v for v in ft) <= 4*size
                roots = [h for h in range(size)
                         if times(times(a, a), times(times(h, h), times(h, h))) ==
                         times(a, h)]
                assert len(roots) <= 4
            if t == 4:
                # p=3, four-bit words, binary two-dimensional logical space.
                counts = [0]*4096
                raw = []
                for x, y in product(range(size), repeat=2):
                    def image(a):
                        z = times(a, y or 1)
                        return z | (times(z, x) << 4) | (times(times(z, x), x) << 8)
                    v = [image(i) for i in range(4)]
                    assert len(set(v)) == 4 and v[3] == v[1] ^ v[2]
                    raw.append(v)
                    for a in v[1:]:
                        counts[a] += 1
                assert max(fwht(counts)[1:]) <= 3*4*size
                # A small list of invertible binary shears for this fixture.
                shears = [(0, 0)]+[(1 << i, 1 << j)
                                   for i in range(12) for j in range(12) if i != j]
                def change(v, ij):
                    i, j = ij
                    return v ^ (j if v & i else 0)
                used = set()
                selected = [0]*4096
                for vs in raw:
                    g = next(ij for ij in shears
                             if symp(change(vs[1], ij), change(vs[2], ij), 6))
                    used.add(g)
                    for a in vs[1:]:
                        selected[change(a, g)] += 1
                major = [sum(counts[change(a, g)] for g in used) for a in range(4096)]
                assert all(a <= b for a, b in zip(selected, major))
                assert max(fwht(major)[1:]) <= len(used)*3*4*size
                assert sum(major) == 3*len(used)*size**2
        print("PASS  Binary fields, cubic colors, polynomial images and placements")

    def pauli_spaces():
        spaces = sorted({tuple(sorted([0, a, b, a ^ b]))
                         for a, b in product(range(1, 16), repeat=2)
                         if symp(a, b, 2)})
        assert len(spaces) == 20
        hist = [sum(v in s for s in spaces) if v else 0 for v in range(16)]
        assert hist == [0]+[4]*15
        for z in range(1, 16):
            vals = []
            for space in spaces:
                p = all(symp(z, a, 2) == 0 for a in space)
                v = sum((-1)**symp(z, a, 2) for a in space if a)
                assert v == 4*p-1
                vals.append(v)
            assert Q(vals.count(3), len(vals)) == Q(4-1, 16-1)
            assert sum(vals) < 0 and Q(sum(v*v for v in vals), len(vals)) <= 4
        # Actual positive-definite profiles, including nonuniform lists.
        for sublist in [spaces, spaces[::3], spaces[:1], spaces[-8:]]:
            h = [Q(sum(v in s for s in sublist), len(sublist)) if v else Q(0)
                 for v in range(16)]
            ft = fwht(h)
            c, b = ft[0]/16, max([0]+ft[1:])
            for s in spaces:
                profile = [int(i in s) for i in range(16)]
                assert min(fwht(profile)) >= 0
                assert sum(h[i]*profile[i] for i in range(16)) <= c*sum(profile)+b
        print("PASS  All 20 symplectic planes, character moments and copy inequalities")

    def twirl_histories():
        n, dim, count = 3, 8, 64
        # Nonlinear two-color partition. Each fiber has nontrivial bias 1/4.
        colors = [((v >> 5) ^ (v & (v >> 1)) ^ ((v >> 2) & (v >> 3))) & 1
                  for v in range(count)]
        fibers = [[i for i, c in enumerate(colors) if c == j] for j in (0, 1)]
        assert list(map(len, fibers)) == [32, 32]
        coeff = [[Q(sum((-1)**symp(v, z, n) for v in f), len(f))
                  for z in range(count)] for f in fibers]
        beta = max(abs(x) for row in coeff for x in row[1:])
        assert beta == Q(1, 4)
        assert all(sum(x*x for x in row[1:]) == 1 for row in coeff)
        p, q = next((p, q) for p in range(1, count) for q in range(1, count)
                    if coeff[0][p] and coeff[0][q] and symp(p, q, n))
        # A Bell label and one more correlated qubit, with noncommuting effects.
        i2, ident = eye(2), eye(16)
        z, x = pauli(2, 1), pauli(1, 1)
        pa, pb = kron(pauli(p, n), z), kron(pauli(q, n), z)
        pc = kron(eye(dim), x)
        obs = sc(1/sqrt(3), add(pa, pb, pc))
        near(mul(obs, obs), ident)
        F = sc(.5, add(ident, obs))
        A = sc(.5, add(ident, sc(.7, trans(pa))))
        G = [ident, F, sub(ident, F)]
        E = [sub(ident, A), A, A]
        bits = [(1, 0), (1, 1), (1, 1)]
        near(add(*(sc(2**(-b), a) for a, (_, b) in zip(E, bits))), ident)
        near(add(*(sc(2**(-a), b) for b, (a, _) in zip(G, bits))), ident)
        twists = [kron(pauli(v, n), i2) for v in range(count)]
        def bell(a, b):
            return tr(mul(trans(a), b))/16
        total_abs = 0
        masses = [0, 0]
        for k, (a, b) in enumerate(zip(E, G)):
            mean = kron(eye(dim), sc(1/dim, drop_first(b, dim)))
            for j, fiber in enumerate(fibers):
                avg = sc(1/len(fiber), add(*(mul(adj(twists[v]), b, twists[v])
                                              for v in fiber)))
                delta = sub(avg, mean)
                expected = sc([0, 1, -1][k]/(2*sqrt(3)),
                              add(sc(float(coeff[j][p]), pa), sc(float(coeff[j][q]), pb)))
                near(delta, expected)
                dsq = mul(delta, delta)
                near(dsq, sc(dsq[0][0], ident))
                psd2(drop_first(sub(sc(float(beta**2), mul(b, b)), dsq), dim))
                if k:
                    assert any(abs(v) > 1e-5 for row in sub(mul(delta, mean),
                               mul(mean, delta)) for v in row)
                masses[j] += bell(a, avg)
                total_abs += bell(a, sc(sqrt(max(0, dsq[0][0].real)), ident)).real/2
        near(masses, [1, 1])
        assert 0 < total_abs <= 2*beta
        near(sum(bell(a, kron(eye(dim), sc(1/dim, drop_first(b, dim))))
                 for a, b in zip(E, G)), 1)
        print("PASS  Color twirl, both history weights, correlated inputs and masses")

    def effect_splitting():
        # C <= r^2 D + E. Exercise an explicitly noncommuting contraction row.
        for i in range(64):
            r = 2
            D = sc(.25, density(2))
            E = sc(.01, density(2))
            S = add(sc(r*r, D), E)
            sr = root2(S)
            C = mul(sr, density(2), sr)
            cr, dr, er = map(root2, [C, D, E])
            row = mul(cr, inv2(S))
            l0 = sc(r, mul(row, dr))
            l1 = mul(row, er)
            psd2(sub(eye(2), add(mul(l0, adj(l0)), mul(l1, adj(l1)))))
            X, Y = sc(r, mul(l0, dr)), mul(l1, er)
            near(cr, add(X, Y))
            T = sub(sc(2, density(2)), eye(2))
            H = mul(cr, T, cr)
            psd2(add(C, H))
            psd2(sub(C, H))
            h0 = mul(adj(l0), T, l0)
            psd2(sub(mul(adj(l0), l0), mul(h0, h0)))
            state = density(2)
            val = lambda x: tr(mul(state, x)).real
            actual = abs(val(sub(H, mul(adj(X), T, X))))
            assert actual <= 2*sqrt(val(C)*val(E))+val(E)+TOL
            # Check the sandwiched quadratic form at a nontracial marginal.
            R = mul(dr, state, dr)
            Z = mul(dr, sub(density(2), state), dr)
            rinv = inv2(root2(R))
            quad = tr(mul(Z, rinv, Z, rinv)).real
            assert abs(tr(mul(Z, h0)))**2 <= quad*tr(mul(R, h0, h0)).real+TOL
        print("PASS  Noncommuting effect domination, row factorization and weighted tests")

    def insertion(r, t):
        d = r*t
        def entry(a, b, i, j):
            x, y = divmod(a, d)
            u, v = divmod(b, d)
            return int(x//t == u//t and y//t == v//t and x % t == y % t
                       and u % t == i and v % t == j)
        return [mat(d*d, d*d, lambda a, b: entry(a, b, i, j))
                for i, j in product(range(t), repeat=2)]  # multiply by 1/sqrt(t)

    def realign(a, d):
        return mat(d*d, d*d, lambda i, j: a[(i//d)*d+j//d][(i % d)*d+j % d])

    def quotient():
        for r, t in [(1, 2), (1, 3), (2, 1), (2, 2), (2, 3), (3, 2)]:
            n, d = r*r, r*t
            D = d*d
            ks = insertion(r, t)
            assert add(*(mul(adj(k), k) for k in ks)) == sc(t, eye(D))
            for K in ks:
                R = realign(K, d)
                gram = mul(R, adj(R))
                assert tr(gram) == t*r*r
                assert mul(gram, gram) == sc(r*r, gram)
            assert Q(len(ks)*r*r*t, D) == t
            # Build n^2 times the centered retained factor in (A).
            def retained(x, y):
                return n*int(x//n == x % n and y//n == y % n)-int(x == y)
            z = mat(n*n, n*n, retained)
            assert drop_last(z, n) == sc(0, eye(n))
            assert mul(z, z) == add(sc(n*n-2, z), sc(n*n-1, eye(n*n)))
            # Pair the actual listed Kraus vectors against the factored witness.
            # Each K is still unscaled. The input trash has an identity test.
            def unpack(o, i):
                x, y = divmod(o, d)
                u, v = divmod(i, d)
                ret = ((x//t)*r+y//t)*n+(u//t)*r+v//t
                return ret, (x % t == y % t), (u % t, v % t)
            pairing = 0
            for K in ks:
                entries = [unpack(o, i) for o in range(D) for i in range(D) if K[o][i]]
                for a, b, c in entries:
                    for a1, b1, c1 in entries:
                        if b and b1 and c == c1:
                            pairing += z[a][a1]
            # Factors: physical Choi D, two K scalings t, witness n^2*t.
            value = Q(pairing, D*t*n*n*t)
            assert value == 1-Q(1, n*n)
            if r == 1:
                assert value == 0
            else:
                assert value / ((1-Q(1, n*n))/t) == t
            # An equal Schmidt superposition attains the one-amplitude bound.
            K = add(*(ks[i*t+i] for i in range(t)))
            R = realign(K, d)
            gram = mul(R, adj(R))
            assert tr(gram) == t*t*r*r and mul(gram, gram) == sc(r*r, gram)
            assert Q(t*t*r, t) == d
        print("PASS  Exact centered Choi witness, frame costs and one-amplitude equality")

    def fourier(n):
        return mat(n, n, lambda i, j: exp(2j*pi*(i*j/n + (i*i+3*j)/(3*n+1)))/sqrt(n))

    def gauge():
        # Six Pauli eigenstates are a 2-design on a one-qubit gauge.
        m, g = 2, 2
        d = m*g
        U = fourier(d)
        near(mul(adj(U), U), eye(d))
        X = randmat(m, m)
        A, B = randmat(d, d), randmat(d, d)
        AU, BU = (mul(adj(U), a, U) for a in (A, B))
        xg = kron(X, sc(1/g, eye(g)))
        center = mul(sc(1/g, drop_last(AU, g)), X, sc(1/g, adj(drop_last(BU, g))))
        target = sc(Q(g*g, 4*(g*g-1)), sub(drop_last(mul(AU, xg, adj(BU)), g), center))
        terms = []
        for z, s in product((1, 2, 3), (1, -1)):
            P = sc(.5, add(eye(g), sc(s, pauli(z, 1))))
            R = kron(eye(m), sub(eye(g), P))
            terms.append(drop_last(mul(R, AU, kron(X, sc(1/g, P)), adj(BU), R), g))
        near(sc(1/6, add(*terms)), target)
        # A trace-preserving mixture containing a retained-register replacement.
        D, m, g = 16, 2, 8
        U = fourier(D)
        klist = [sc(sqrt(.3), eye(D))]+[sc(sqrt(.7/2), a) for a in insertion(2, 2)]
        near(add(*(mul(adj(k), k) for k in klist)), eye(D))
        alpha = [tr(k)/D for k in klist]
        p = sum(abs(x)**2 for x in alpha)
        assert 0 < p < 1
        avg = [sc(1/g, drop_last(mul(adj(U), k, U), g)) for k in klist]
        psd2(sub(eye(m), add(*(mul(adj(a), a) for a in avg))))
        def out(ks):
            yy = sc(1/D, add(*(mul(k, adj(k)) for k in ks)))
            return drop_last(mul(adj(U), yy, U), g)
        omega = out([sub(k, sc(a, eye(D))) for k, a in zip(klist, alpha)])
        psd2(omega)
        near(tr(omega), 1-p)
        q = sc(1/m, add(*(sc(a.conjugate(), k) for k, a in zip(avg, alpha))))
        near(omega, add(out(klist), sc(-1, q), sc(-1, adj(q)), sc(p/m, eye(m))))
        print("PASS  Complementary gauge split, contraction column and positive simulator")

    def gaussian():
        # Integrate quadratic expressions exactly in the entries by summing over
        # matrix units with weight 1/n. All computations here use complex floats.
        M, h = 2, 3
        n, D = M*h, 2*M*h
        P = randmat(M, M)
        P = sc(1/sqrt(tr(mul(P, adj(P))).real), P)
        C = randmat(n, n)

        def shape(c, psi, G):
            a = mul(c, G)
            def f(i, j):
                o, ref = divmod(i, M)
                u, v = divmod(j, h)
                return sum(a[o*h+u][x*h+v]*psi[x][ref] for x in range(M))/sqrt(h)
            return mat(M*M, h*h, f)

        def before(c, psi, G):
            a = mul(c, G)
            return mat(len(c)*M, h, lambda i, j: sum(
                a[i//M][x*h+j]*psi[x][i % M] for x in range(M))/sqrt(h))

        def units():
            for a, b in product(range(n), repeat=2):
                yield mat(n, n, lambda i, j: int((i, j) == (a, b)))

        for c in [C, mul(kron(eye(M), [[1, 0, 0], [0, 0, 0], [0, 0, 1]]), C)]:
            yy = [shape(c, P, G) for G in units()]
            cov = sc(1/n, add(*(mul(adj(y), y) for y in yy)))
            sigma = sc(1/D, drop_first(mul(c, adj(c)), M))
            near(cov, sc(D/(n*h), kron(trans(sigma), eye(h))))
            near(tr(cov), tr(mul(c, adj(c)))/n)
            y0 = [before(c, P, G) for G in units()]
            near(sc(1/n, add(*(mul(adj(y), y) for y in y0))),
                 sc(tr(mul(c, adj(c)))/(n*h), eye(h)))
        G, H = randmat(n, n), randmat(n, n)
        A, B = randmat(n, n), randmat(n, n)
        p2 = randmat(M, M)
        def cross(x, y):
            return mul(shape(A, P, x), adj(shape(B, p2, y)))
        x, y = sc(1/sqrt(2), add(G, H)), sc(1/sqrt(2), sub(G, H))
        near(sub(cross(G, G), cross(H, H)), add(cross(x, y), cross(y, x)))
        # Trace out the common output gauge before the two dyads are compared.
        t = mul(before(A, P, G), adj(before(B, p2, H)))
        reduced = mat(M*M, M*M, lambda i, j:
                      sum(t[((i//M)*h+a)*M+i % M][((j//M)*h+a)*M+j % M]
                          for a in range(h)))
        near(cross(G, H), reduced)
        print("PASS  Gaussian covariance with transpose, gauge clipping and polarization")

    def common_unitary():
        # Exact group actions on the two smallest binary fields.
        for order in [2, 4]:
            def times(a, b):
                if order == 2:
                    return a*b
                z = a if b & 1 else 0
                if b & 2:
                    z ^= (a << 1) ^ (7 if a & 2 else 0)
                return z
            group = [(a, b, c, d) for a, b, c, d in product(range(order), repeat=4)
                     if times(a, d) ^ times(b, c) == 1]
            assert len(group) == order*(order**2-1)
            total_error = 0
            for a, b, c, d in group:
                mass = Q(1+int((a, c) == (1, 0)), order**3)
                total_error += abs(mass-Q(1, len(group)))
            assert total_error <= Q(2, order**2)
            for x, z in product(range(order), repeat=2):
                if not x and not z:
                    continue
                freq = [0]*(order**2)
                for a, b, c, d in group:
                    i = times(a, x) ^ times(b, z)
                    j = times(c, x) ^ times(d, z)
                    freq[order*i+j] += 1
                assert freq == [0]+[order]*(order**2-1)
        # Averaging an arbitrary single qubit Kraus map over 24 lifts.
        x = randmat(2, 2)
        A = randmat(2, 2)
        H = sc(1/sqrt(2), [[1, 1], [1, -1]])
        S = [[1, 0], [0, 1j]]
        lifts = [eye(2), H, S, mul(H, S), mul(S, H), mul(H, S, H)]
        units = [mul(pauli(i, 1), l) for i, l in product(range(4), lifts)]
        twirled = sc(1/24, add(*(mul(adj(u), A, u, x, adj(u), adj(A), u)
                                 for u in units)))
        mass = tr(mul(A, adj(A)))/2
        p = abs(tr(A)/2)**2
        target = add(sc(p, x), sc((mass-p)/3,
                     add(*(mul(pauli(i, 1), x, pauli(i, 1)) for i in (1, 2, 3)))))
        near(twirled, target)
        washed = sc(1/24, add(*(mul(A, u, x, adj(u), adj(A)) for u in units)))
        near(washed, sc(tr(x)/2, mul(A, adj(A))))
        # One controlled unitary in a Bell basis. Compare the two decoders on
        # a fully coherent input, not just an encoded state.
        bell = [sc(1/sqrt(2), [[pauli(i, 1)[b][a]] for a, b in product(range(2), repeat=2)])
                for i in range(4)]
        proj = [mul(v, adj(v)) for v in bell]
        near(add(*proj), eye(4))
        ops = [eye(2), H, H, eye(2)]
        U = add(*(kron(p0, u) for p0, u in zip(proj, ops)))
        near(mul(adj(U), U), eye(8))
        near(mul(U, kron(sc(.25, eye(4)), x), adj(U)),
             sc(.25, add(*(kron(p0, mul(u, x, adj(u))) for p0, u in zip(proj, ops)))))
        Y = randmat(8, 8)
        c = [kron(v, eye(2)) for v in bell]
        near(drop_first(mul(adj(U), Y, U), 4),
             add(*(mul(adj(u), adj(v), Y, v, u) for v, u in zip(c, ops))))
        print("PASS  Transitive Clifford action, Choi twirls and coherent gauge decoding")

    def copy_test():
        # Full pullback of a signed test for one history. Both inner ports
        # initially share a Bell pair. Each local unitary also uses a tracial gauge.
        # Wire orders on the direct side are data A, label A, label B, data B.
        # A keeps a private work index. Its output label is tested with B's.
        W, r, ell = 4, 2, 2
        ua = [fourier(W), mul(fourier(W), pauli(7, 2))]
        ub = [mul(pauli(6, 2), fourier(W)), fourier(W)]
        # The following columns need only be contractions for this leaf.
        A = sc(.38, randmat(4, W*ell))
        B = sc(.31, randmat(4, ell*W))
        assert tr(mul(A, adj(A))).real < 1 and tr(mul(B, adj(B))).real < 1
        # With private index i, A_i maps data and old label to returned label.
        aa = [A[i*2:(i+1)*2] for i in range(2)]
        def bell(v):
            p = pauli(v, 1)
            return sc(1/sqrt(2), [[p[b][a]] for a, b in product(range(2), repeat=2)])
        bproj = [mul(bell(i), adj(bell(i))) for i in range(4)]
        # Kets on physical A with physical A copy, and on label A with label B.
        seed = mat(W*ell*ell, W, lambda idx, j:
                   (1/sqrt(W*ell) if idx//4 == j and (idx//2) % 2 == idx % 2 else 0))
        # Construct phi on W-copy, returned A label, original B label.
        xs = [mul(kron(a, eye(ell)), seed) for a in aa]
        phi = add(*(mul(v, adj(v)) for v in
                  [mat(W*4, 1, lambda i, j: z[i % 4][i//4]) for z in xs]))
        R = drop_first(phi, W)
        sigma = kron(sc(.5, eye(r)), R)
        for j in [0, 1]:
            # Resolve the transposed Clifford and trace only the local gauge copy.
            cs = [kron(trans([[row[2*i+k] for i in range(2)] for row in ua[j]]),
                       eye(4)) for k in (0, 1)]
            rho = add(*(mul(c, phi, adj(c)) for c in cs))
            near(drop_first(rho, r), R)
            # Input to B in coordinates (logical A copy, returned A, old B).
            # The other data port receives the logical copy plus its own gauge.
            vs = [mat(16, 8, lambda a, b:
                      ub[j][a % 4][2*(b//4)+k]/sqrt(2)
                      if a//4 == b % 4 else 0) for k in (0, 1)]
            near(add(*(mul(adj(v), v) for v in vs)), eye(8))
            color = [j, j+2]
            tests = []
            effects = []
            for v in color:
                b = mul(B, kron(pauli(v, 1), eye(W)))
                full = kron(eye(2), b)
                # Different tests may be used at every v and every joint outcome.
                measured = add(*(kron(proj, sc(((-1)**(v//2+p))*.8,
                                   pauli((v+p) % 4, 1))) for p, proj in enumerate(bproj)))
                pulled = [mul(full, y) for y in vs]
                h = add(*(mul(adj(y), measured, y) for y in pulled))
                tests.append(h)
                effects.append(add(*(mul(adj(y), y) for y in pulled)))
                # Independently prepare and propagate the real state as pure branches.
                raw = 0
                dummy = 0
                for a in aa:
                    leaf = kron(a, B)
                    for ka, kb in product(range(2), repeat=2):
                        def component(idx, l, m):
                            return (ua[j][idx//16][2*l+ka]*bell(v)[(idx//4) % 4][0]
                                    *ub[j][idx % 4][2*m+kb]/2)
                        vec = mat(64, 1, lambda i, z:
                                  (component(i, 0, 0)+component(i, 1, 1))/sqrt(2))
                        y = mul(leaf, vec)
                        raw += mul(adj(y), measured, y)[0][0]
                        for la, lb in product(range(2), repeat=2):
                            vec = mat(64, 1, lambda i, z: component(i, la, lb)/2)
                            y = mul(leaf, vec)
                            dummy += mul(adj(y), measured, y)[0][0]
                near(raw, tr(mul(rho, h)))
                near(dummy, tr(mul(sigma, h)))
            near(sum(tr(mul(sub(rho, sigma), h)) for h in tests)/2,
                 tr(mul(sub(rho, sigma), sc(.5, add(*tests)))))
            # The averaged opposite effect after tracing the logical copy.
            g = mul(adj(B), B)
            raw_effect = sc(.5, add(*(mul(kron(pauli(v, 1), eye(W)), g,
                                         kron(pauli(v, 1), eye(W))) for v in color)))
            near(sc(.5, drop_first(sc(.5, add(*effects)), r)),
                 kron(eye(2), sc(.25, drop_last(raw_effect, W))))
        print("PASS  Direct correlated and dummy preparations versus full signed pullback")

    def rates():
        # Exact leading exponents and rounded finite examples. Nothing is inferred
        # here from the behavior of a point sample of adversarial channels.
        for Mbits in range(2, 34):
            for b in range(8, 80, 5):
                m = Mbits
                lam = 4
                for a in (6, 8):
                    u = a*m+lam
                    s = b+u+lam
                    s += s % 2
                    w = 2*m+(s+b+1)//2+lam
                    assert s % 2 == 0 and u <= s and w >= m
                    assert 0 <= (2*w+s)-(3*b+2*(a+2)*m+6*lam) <= 3
                    assert b+u-s <= -lam
                    assert 4*m+s+b-2*w <= -2*lam
                    if a == 6:
                        assert 6*m-u <= -lam and 4*m-u <= -lam
                    else:
                        assert 8*m-u <= -lam
        assert (Q(1, 2)-3*Q(1, 8))/8 == Q(1, 64)
        assert Q(1, 2)-3*Q(1, 6) == 0
        for k in (Q(1, 10), Q(1, 8), Q(3, 20), Q(4, 25), Q(1, 6)-Q(1, 6000)):
            for a in (6, 8):
                room = Q(1, 2)-3*k
                m = Q(9, 10)*room/(a+2)
                lam = room/60
                b = 2*k
                u = a*m+lam
                s = b+u+lam
                w = 2*m+(s+b)/2+lam
                assert w+s/2 == 3*k+(a+2)*m+3*lam < Q(1, 2)
                if a == 8:
                    assert s-u >= u and 2*w >= u/2
        # The comparisons used to pass from (23) to (25), all dyadic profiles.
        for j in range(1, 10):
            d = 1 << j
            for k in range(j+1):
                M = 1 << k
                g = d*d//M
                h = g//2
                for l, q in product([1 << i for i in range(2*j+1)],
                                    [1 << i for i in range(k+1)]):
                    if l*q >= d:
                        assert g <= d*l
                        assert Q(M*q, h*h) <= Q(4*d, g)
                        assert Q(q, h*l) <= Q(2*d, g)
                    else:
                        assert Q(2*l*q, h) <= Q(4*d, g)
        print("PASS  Integer lengths, rate slopes, near-threshold slack and rank bounds")


    finite_fields()
    pauli_spaces()
    twirl_histories()
    effect_splitting()
    copy_test()
    common_unitary()
    quotient()
    gauge()
    gaussian()
    rates()


def projective_walk_tests():
    """Check the integer identities behind the increasing partial matchings."""
    def multiply(x, y):
        a, b, c, d = x
        e, f, g, h = y
        return (a*e+b*g, a*f+b*h, c*e+d*g, c*f+d*h)

    def adjugate(x):
        a, b, c, d = x
        return d, -b, -c, a

    def determinant(x):
        a, b, c, d = x
        return a*d-b*c

    prime = 7
    # Distinct image and kernel lines modulo the prime.
    def line(a, b):
        if not a % prime:
            assert b % prime
            return prime
        return b*pow(a, -1, prime) % prime

    def image(x):
        a, b, c, d = x
        return line(a, c) if a % prime or c % prime else line(b, d)

    matrices, images, kernels = [], set(), set()
    for x in product(range(-3, 4), repeat=4):
        if determinant(x) != prime:
            continue
        i, k = image(x), image(adjugate(x))
        if i not in images and k not in kernels:
            matrices.append(x)
            images.add(i)
            kernels.add(k)
        if len(matrices) == 4:
            break
    assert len(matrices) == 4
    identity = (1, 0, 0, 1)
    numerators = {}
    counts = Counter()
    for indices in product(range(len(matrices)), repeat=6):
        actual = identity
        stack = []
        for position, index in enumerate(indices):
            x = matrices[index]
            actual = multiply(actual, x if position % 2 else adjugate(x))
            if stack and stack[-1] == index:
                stack.pop()
            else:
                stack.append(index)
        removed = (6-len(stack))//2
        counts[removed] += 1
        divisor = prime**removed
        assert all(z % divisor == 0 for z in actual)
        reduced = tuple(z//divisor for z in actual)
        assert determinant(reduced) == prime**len(stack)
        if stack:
            assert any(z % prime for z in reduced)
            assert image(adjugate(reduced)) == image(adjugate(matrices[stack[-1]]))
        else:
            assert reduced == identity
        assert numerators.setdefault(actual, tuple(stack)) == tuple(stack)
    assert set(counts) == set(range(4))
    # Check both types of difference, using a small determinant shell.
    shell = [x for x in product(range(-4, 5), repeat=4) if determinant(x) == 9]
    cases = Counter()
    for x, y in product(shell, repeat=2):
        if x == y:
            continue
        b = tuple(j-i for i, j in zip(x, y))
        z = multiply(adjugate(b), x)
        assert z[0]+z[3] == -determinant(b)
        assert determinant(z) == 9*determinant(b)
        cases[determinant(b) == 0] += 1
    assert all(cases[v] for v in (False, True))
    print("PASS  Projective word reductions and determinant identities,",
          sum(counts.values()), "words and", sum(cases.values()), "pairs")


def interactive_threshold_tests():
    """Exact examples for the polynomial Bell signs and the interactive bound."""
    Q = Fraction

    def parity(n):
        return bin(n).count("1") % 2

    def mul(x, y, mod):
        degree = mod.bit_length() - 1
        ans = 0
        while y:
            if y & 1:
                ans ^= x
            y >>= 1
            x <<= 1
            if x >> degree:
                x ^= mod
        return ans

    def fpow(x, exponent, mod):
        acc = 1
        while exponent:
            if exponent & 1:
                acc = mul(acc, x, mod)
            x = mul(x, x, mod)
            exponent >>= 1
        return acc

    def field_trace(x, mod):
        acc = 0
        for _ in range(mod.bit_length() - 1):
            acc ^= x
            x = mul(x, x, mod)
        assert acc in (0, 1)
        return acc

    def rank2(vectors):
        basis = {}
        for value in vectors:
            x = value
            while x:
                k = x.bit_length()
                if k not in basis:
                    basis[k] = x
                    break
                x ^= basis[k]
        return len(basis)

    def pairing(x, y, n):
        mask = (1 << n) - 1
        return parity(((x >> n) & y & mask) ^ ((y >> n) & x & mask))

    def pairing_rows(left, right, n):
        return [sum(pairing(x, y, n) << i for i, y in enumerate(right))
                for x in left]

    def check_grid():
        for mod in (7, 11, 19, 0x11b):
            size = 1 << (mod.bit_length() - 1)
            assert all(fpow(v, size - 1, mod) == 1 for v in range(1, size))
            assert len({tuple(field_trace(mul(1 << j, v, mod), mod)
                              for j in range(mod.bit_length() - 1))
                        for v in range(size)}) == size
            c = next(x for x in range(size) if field_trace(x, mod))
            assert all(mul(x, x, mod) ^ x ^ c for x in range(size))
        graphs = []
        for a, b, c in product(range(4), repeat=3):
            graphs.append({(x, a ^ mul(x, b ^ mul(x, c, 7), 7)) for x in range(4)})
        assert len(graphs) == 4**3
        assert max(len(f & g) for f, g in combinations(graphs, 2)) == 2
        # First-coordinate bias on a multilinear graph over GF(16), with q=1.
        # The multiplier is averaged exactly, including its zero.
        mod = 19
        signs = [sum((-1)**(mul(a, b, mod) & 1) for a in range(16))
                 for b in range(16)]
        assert signs == [16] + [0]*15
        for coeff in ((1, 0, 0, 0), (0, 1, 0, 1), (0, 0, 0, 1), (3, 2, 7, 9)):
            def bilinear(x, y):
                a, b, c, d = coeff
                return a ^ mul(b, x, mod) ^ mul(c ^ mul(d, x, mod), y, mod)
            total = 0
            for x, y in product(range(16), repeat=2):
                v = bilinear(x, y)
                c00 = bilinear(0, 0)
                c10, c01 = bilinear(1, 0) ^ c00, bilinear(0, 1) ^ c00
                c11 = bilinear(1, 1) ^ c00 ^ c10 ^ c01
                assert v == (c00 ^ mul(c10, x, mod) ^ mul(c01, y, mod)
                             ^ mul(c11, mul(x, y, mod), mod))
                total += signs[v]
            assert Q(abs(total), 16**3) <= Q(4, 16)
        # Independence on the radical, its loss under extension, and the
        # existence of a nondegenerate subspace containing the tag rows.
        for rows in combinations(range(1, 16), 3):
            if rank2(rows) < 3:
                continue
            pr = rank2(pairing_rows(rows, rows, 2))
            assert pr == 2
            for v in range(1, 16):
                if rank2(rows + (v,)) == 4:
                    assert rank2(pairing_rows(rows+(v,), rows+(v,), 2)) == 4
            for tag in rows:
                if rank2(pairing_rows((tag,), tuple(x for x in rows if x != tag), 2)):
                    assert any(pairing(tag, r, 2) for r in rows)
        # Pairing independence of a whole new batch with the old radical.
        old = (1, 2)
        for a, b in product(range(16), repeat=2):
            if rank2(pairing_rows((a, b), old, 2)) == 2:
                assert rank2(pairing_rows(old+(a,b), old+(a,b), 2)) == 4
        for nold in range(40):
            for batch in range(1, 9):
                if nold <= 19*8:
                    assert (nold-batch if nold >= 18*8 else nold+batch) <= 19*8
        # Private formal slots keep the coefficients independent even if
        # the physical rows actually agree.
        assert rank2([5 + (1 << (4+i)) for i in range(6)]) == 6

    # Polynomial arithmetic, low coefficient first.
    def trim(p):
        p = list(p)
        while p and not p[-1]:
            p.pop()
        return tuple(p)

    def padd(p, r):
        a = list(p) + [0]*max(0, len(r)-len(p))
        for i, c in enumerate(r):
            a[i] ^= c
        return trim(a)

    def pmul(p, r, mod):
        if not p or not r:
            return ()
        s = [0]*(len(p)+len(r)-1)
        for i, a in enumerate(p):
            for j, b in enumerate(r):
                s[i+j] ^= mul(a, b, mod)
        return trim(s)

    def prem(p, r, mod):
        assert r
        inv = fpow(r[-1], (1 << (mod.bit_length()-1))-2, mod)
        p = trim(p)
        while len(p) >= len(r):
            s = (0,)*(len(p)-len(r))+(mul(p[-1], inv, mod),)
            p = padd(p, pmul(s, r, mod))
        return p

    def pgcd(p, r, mod):
        while r:
            p, r = r, prem(p, r, mod)
        if not p:
            return ()
        inv = fpow(p[-1], (1 << (mod.bit_length()-1))-2, mod)
        return pmul(p, (inv,), mod)

    def peval(p, x, mod):
        y = 0
        for a in reversed(p):
            y = a ^ mul(y, x, mod)
        return y

    def roots(p, mod):
        p = trim(p)
        assert p
        q = mod.bit_length()-1
        t = (0, 1)
        for _ in range(q):
            t = prem(pmul(t, t, mod), p, mod)
        f = pgcd(p, padd(t, (0, 1)), mod)
        pieces = [f] if len(f) > 1 else []
        for i in range(q):
            u, t = (), (0, 1 << i)
            for _ in range(q):
                u = padd(u, t)
                t = prem(pmul(t, t, mod), f, mod)
            split = []
            for a in pieces:
                for bit in (0, 1):
                    v = pgcd(a, padd(u, (bit,)), mod)
                    if len(v) > 1:
                        split.append(v)
            pieces = split
        assert all(len(a) == 2 and a[1] == 1 for a in pieces)
        return {a[0] for a in pieces}

    def check_list_lemma():
        # S=1, H=2, d=1, D=2. A rational chart on x != y.
        # t z = z^3 + a + b z, t = c + d' z at x,y imply d'=0.
        # Numerator degree <= 3 after a common denominator of x+y.
        mod = 11
        for x, y in combinations(range(8), 2):
            den = x ^ y
            assert den
            for t in range(8):
                v = mul(t, x, mod) ^ fpow(x, 3, mod)
                w = mul(t, y, mod) ^ fpow(y, 3, mod)
                b = mul(v ^ w, fpow(den, 6, mod), mod)
                a = v ^ mul(b, x, mod)
                c = t
                ds = mul(t ^ t, fpow(den, 6, mod), mod)
                assert ds == 0
                assert all(a ^ mul(b, z, mod) ^ fpow(z, 3, mod) == mul(t, z, mod)
                           and c ^ mul(ds, z, mod) == t for z in (x, y))
        C, l, e, r = 4, 3, 3, 120
        assert comb(r+C, C) > comb(e*r+l, l)
        assert 2*2 > 1+2
        # Nonzero obstruction polynomial d' avoided deterministically.
        for t in range(8):
            hits = [z for z in range(8) if z == t and fpow(z, 3, mod) == mul(t, z, mod)]
            assert len(hits) < 2
        # Interpolation with multivariate coordinates.
        for points in combinations(tuple(product(range(4), repeat=2)), 3):
            for wanted in points:
                factors = []
                for other in points:
                    if other == wanted:
                        continue
                    j = next(i for i in range(2) if other[i] != wanted[i])
                    factors.append((j, other[j], fpow(other[j] ^ wanted[j], 2, 7)))
                for x in points:
                    a = 1
                    for j, c, inv in factors:
                        a = mul(a, mul(x[j] ^ c, inv, 7), 7)
                    assert a == int(x == wanted)
        # Nontrivial reductions x^3=y+a, y^3=x+b. Implied degree-nine
        # univariate equations on x and on y. Compare with every solution.
        for a, b in product(range(8), repeat=2):
            def eliminate(c, d):
                p = (c, 0, 0, 1)
                return padd(pmul(pmul(p, p, mod), p, mod), (d, 1))
            rx, ry = eliminate(a, b), eliminate(b, a)
            sx, sy = roots(rx, mod), roots(ry, mod)
            assert sx == {x for x in range(8) if not peval(rx, x, mod)}
            assert sy == {x for x in range(8) if not peval(ry, x, mod)}
            def matches(x, y):
                return fpow(x, 3, mod) == y ^ a and fpow(y, 3, mod) == x ^ b
            assert {(x,y) for x in sx for y in sy if matches(x,y)} == {
                (x,y) for x in range(8) for y in range(8) if matches(x,y)}
        # A bounded list with genuine ties: z^4+z=t and z^2+z=s over GF(8).
        assert 3*2 > 2+3
        counts = []
        for t, s in product(range(8), repeat=2):
            hits = roots((t,1,0,0,1), mod) & roots((s,1,1), mod)
            counts.append(len(hits))
        assert max(counts) == 2 and sum(counts) == 8

    # Exact Gaussian integers. Real denominators are carried outside sums.
    def plus(*args):
        return (sum(x for x, y in args), sum(y for x, y in args))

    def times(a, b):
        return (a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0])

    def cc(a):
        return (a[0], -a[1])

    def scale(a, c):
        return (a[0]*c, a[1]*c)

    def phase(i):
        return ((1,0), (0,1), (-1,0), (0,-1))[i % 4]

    def pauli(t, x, n):
        mask = (1 << n)-1
        a, b = t & mask, t >> n
        return x ^ a, phase(bin(a & b).count("1")+2*parity(b & x))

    def check_bell():
        for n in (1,2):
            size = 1 << n
            for t, r in product(range(size**2), repeat=2):
                # Apply P_r and conjugate(P_r) to the unnormalized Bell label t.
                sign = (-1)**pairing(t, r, n)
                for i in range(size):
                    j, c = pauli(t, i, n)
                    k, a = pauli(r, i, n)
                    l, b = pauli(r, j, n)
                    p, v = pauli(t, k, n)
                    assert p == l and times(c, times(a, cc(b))) == scale(v, sign)
                # Matrix coefficient of an individual Bell projector.
                s = sum((-1)**pairing(t ^ r, y, n) for y in range(size**2))
                assert s == int(t == r)*size**2
        # Dualities behind the history estimate on a qubit and a qubit side.
        # Use 3/4 Bell + 1/4 tracial. D_x=(3/8)P_x^T for x != 0.
        weights = [Q(1)] + [Q(9,16)]*3
        assert sum(weights) == Q(43,16) <= Q(13,4)
        ft = [sum((-1)**pairing(x,y,1)*weights[x] for x in range(4))
              for y in range(4)]
        assert min(ft) >= 0 and sum(ft) == 4*weights[0]
        for probs in [(Q(1,4),)*4, (Q(2,5),Q(1,5),Q(1,5),Q(1,5))]:
            bias = max(abs(sum((-1)**pairing(x,y,1)*probs[x] for x in range(4)))
                       for y in range(1,4))
            qmean = sum(x*y for x,y in zip(probs, weights))
            assert qmean <= Q(13,16)+bias
            assert (probs[0]+sum(probs[1:])*Q(3,4))**2 <= qmean
        # Exact transpose identity for a complex Clifford on a Bell vector.
        U = [[(1,0), (1,0)], [(0,1),(0,-1)]]  # common sqrt(2) denominator
        for x, y in product(range(2), repeat=2):
            lhs = plus(*(scale(U[x][i], int(y == i)) for i in range(2)))
            rhs = plus(*(scale(U[i][y], int(x == i)) for i in range(2)))
            assert lhs == rhs
        # On the second Bell tag, conjugate and discard extra copies.
        # The tracial input becomes a sum of diagonal blocks. Tracing
        # permuted extras preserves each side matrix entry.
        for z in range(4):
            for x in range(4):
                perm = [(e ^ x ^ (mul(z,x,7) << 2)) for e in range(16)]
                assert sorted(perm) == list(range(16))
                for side0, side1 in product(range(2), repeat=2):
                    def entry(e):
                        return ((3*e+side0+side1) % 13, (side0-side1)*e)
                    assert plus(*(entry(e) for e in perm)) == plus(
                        *(entry(e) for e in range(16)))

    def check_history():
        # Z is a pair of qubits in a pure vector with integer coefficients.
        # Histories use the ordered products Z^b X^a, with phases included.
        v = [[(1,0), (0,2)], [(1,-1), (-2,1)]]
        vnorm = sum(times(t, cc(t))[0] for row in v for t in row)
        hist = {}
        for word in range(4):
            for x, f in product(range(2), repeat=2):
                out = x ^ (word & 1)
                hist[word,out,f] = scale(v[x][f], (-1)**((word >> 1)*out))
        assert sum(times(c, cc(c))[0] for c in hist.values()) == 4*vnorm
        for a,b,c,d,e,f in product(range(2), repeat=6):
            # Transform each history coordinate to sqrt(2) matrix units.
            # sum_z (-1)^(a*z) Z^z X^(a xor b) = 2|a><b|.
            def changed(i,j,k,l):
                return plus(*(scale(hist[(i^j)+2*s,k,l], (-1)**(i*s))
                              for s in range(2)))
            test = plus(*(times(changed(a,b,i,e), cc(changed(c,d,i,f)))
                          for i in range(2)))
            assert test == scale(times(v[b][e], cc(v[d][f])), 4*int(a == c))
        # Explicit new history blocks and Pauli differences on the traced copy.
        for r,s in product(range(4), repeat=2):
            for p,t in product(range(2), repeat=2):
                lhs = plus(*(times(hist[r,i,p], cc(hist[s,i,t])) for i in range(2)))
                x1, z1, x2, z2 = r & 1, r >> 1, s & 1, s >> 1
                rhs = plus(*(scale(times(v[i][p], cc(v[i^x1^x2][t])),
                                   (-1)**((z1^z2)*(i^x1))) for i in range(2)))
                assert lhs == rhs
        # VV* has spectrum in {0,1} and the trace comparison costs 2^l.
        columns = [[int(out == (x ^ (word & 1)))*(-1)**((word >> 1)*out)
                    for word in range(4) for out in range(2)] for x in range(2)]
        for x,y in product(range(2), repeat=2):
            assert sum(a*b for a,b in zip(columns[x], columns[y])) == 4*int(x == y)
        # The Schur-complement scalar inequality (squares avoid rounding).
        for a,b,t in product(range(6), range(6), range(1,8)):
            bound = a+b-abs(a-b)
            assert (Q(a*t,3)+Q(3*b,t))**2 >= 4*a*b >= bound**2

    def check_ties():
        # Extra shifts separate even arbitrary X projections on pulling back.
        for z, y in product(range(4), repeat=2):
            if z == y:
                continue
            for x, a in product(range(1,4), range(4)):
                assert (x^a, mul(y,x,7)^mul(z,a,7)) != (0,0)
            for tag in range(4):
                hits = 0
                for e, f in product(range(4), repeat=2):
                    # Binary transpose of the linear control matrix acts on Z labels.
                    def tshift(j):
                        return sum(parity(mul(j,1<<i,7) & f)<<i for i in range(2))
                    hits += int((e ^ tshift(y) ^ tag ^ e ^ tshift(z)) == 0)
                assert Q(hits,16) == Q(1,4)
        # A full commuting toy code in the Bell basis, indexed by three
        # seeds. Label coordinates are (Z syndrome, extra Z label, data).
        # For z in {0,1,2} use syndrome M_z^T f. Seed 3 is a bad fallback.
        good = (0,1,2)
        star = 4
        def calc(z, f):
            return sum(parity(mul(z,1<<j,7) & f)<<j for j in range(2))
        def matches(t):
            return [i for i in good if calc(i,t[1]) == t[0]]
        def enc(z, f, data):
            t = (calc(z,f), f, data)
            flag = z if z not in good or len(matches(t)) > 1 else star
            return (flag,t)
        def dec(flag, t):
            hit = matches(t)
            if flag == star:
                if len(hit) != 1:
                    return None
                z = hit[0]
            else:
                z = flag
                if t[0] != calc(z,t[1]) or (z in good and len(hit) == 1):
                    return None
            return z,t[1],t[2]
        table = {}
        for z, f, data in product(range(4), range(4), range(2)):
            w = enc(z,f,data)
            assert w not in table and dec(*w) == (z,f,data)
            table[w] = (z,f,data)
        for flag,r,f,data in product(range(5),range(4),range(4),range(2)):
            t = r,f,data
            assert dec(flag,t) == table.get((flag,t))
        assert enc(1,0,0)[0] == 1 and enc(1,1,1)[0] == star
        # On this superposition the off-diagonal survives removing the
        # flag coherently. A measured flag would kill that matrix element.
        v = {(1,0,0):(3,0),(1,1,1):(0,4)}
        encoded = {enc(*k):a for k,a in v.items()}
        recovered = {dec(*k):a for k,a in encoded.items()}
        assert recovered == v
        assert times(recovered[1,0,0], cc(recovered[1,1,1])) == (0,-12)
        assert len({w[0] for w in encoded}) == 2
        # Inclusion-exclusion and both flag bras on every label, including
        # invalid ones. The D-th match is absent.
        for size in range(2,7):
            for D in range(2,size+2):
                for mask in range(1<<size):
                    hit = [z for z in range(size) if (mask>>z) & 1]
                    if len(hit) >= D:
                        continue
                    for z in hit:
                        term = sum((-1)**k*comb(len(hit)-1,k) for k in range(D-1))
                        assert term == int(len(hit) == 1)
                        for flag in (z,star+size):
                            assert (int(flag == z) + term*(1-2*int(flag == z))
                                    == int((flag == z) == (len(hit) >= 2)))
                assert 1+2*sum(comb(size-1,k) for k in range(D-1)) <= 3*D*size**(D-1)

    def check_tree():
        # A complete adaptive tree. Alice speaks first, then the speaker
        # depends on the prefix. Private classical prior correlations may
        # change both parties' instruments.
        for hidden in (0,1):
            cut = [("",Q(1),Q(1),0,0)]
            for level in range(5):
                assert sum(f*g for path,f,g,a,b in cut) == 1
                assert sum(f*Q(1,1<<b) for path,f,g,a,b in cut) == 1
                assert sum(g*Q(1,1<<a) for path,f,g,a,b in cut) == 1
                assert sum(f for path,f,g,a,b in cut) <= 1<<max(b for path,f,g,a,b in cut)
                assert sum(g for path,f,g,a,b in cut) <= 1<<max(a for path,f,g,a,b in cut)
                nxt = []
                for path,f,g,a,b in cut:
                    if path == "10":
                        nxt.append((path,f,g,a,b))
                        continue
                    speakA = not path or path[-1] == "1"
                    p = Q(1+((2*a+3*b+hidden) % 5),6)
                    for bit,weight in enumerate((p,1-p)):
                        nxt.append((path+str(bit), f*weight if speakA else f,
                                    g if speakA else g*weight,
                                    a+int(speakA), b+int(not speakA)))
                cut = nxt
        # Change of local alignments, including noncommuting maps on
        # the sender's side. A Bell vector with a nontrivial relative sign.
        def act(A, B, v):
            return tuple(sum(A[i][k]*B[j][l]*v[2*k+l]
                             for k,l in product(range(2),repeat=2))
                         for i,j in product(range(2),repeat=2))
        I = ((1,0),(0,1))
        X = ((0,1),(1,0))
        Z = ((1,0),(0,-1))
        P = (((1,0),(0,0)), ((0,0),(0,1)))
        v = (Q(3,5),0,0,Q(-4,5))
        def dist(x,y):
            return sum((a-b)**2 for a,b in zip(x,y))
        for alice in (False,True):
            for olda,oldb in product((I,X,Z),repeat=2):
                parent = dist(act(olda,I,v),v)+dist(act(I,oldb,v),v)
                first, second, newerr, allerr = 0,0,0,0
                for bit in range(2):
                    A,B = (P[bit],(X,Z)[bit]) if alice else ((Z,X)[bit],P[bit])
                    na,nb = (Z,X) if bit else (X,Z)
                    before = act(A,B,act(olda,oldb,v))
                    passive = act(A,B,v)
                    final = act(na,nb,passive)
                    old_sender = act(olda,I,v) if alice else act(I,oldb,v)
                    old_receiver = act(I,oldb,v) if alice else act(olda,I,v)
                    aa = act(na,I,passive)
                    bb = act(I,nb,passive)
                    m1 = act(A,B,old_receiver)
                    mid = act(na,I,m1) if alice else act(I,nb,m1)
                    assert dist(before,mid) == dist(act(A,B,old_sender),aa if alice else bb)
                    assert dist(mid,final) == dist(m1,bb if alice else aa)
                    first += dist(act(A,B,old_sender),passive)
                    second += dist(m1,passive)
                    newerr += dist(aa,passive)+dist(bb,passive)
                    allerr += dist(before,final)
                assert first+second == parent
                assert allerr <= 4*(parent+newerr)

    def check_channels():
        # Unnormalized teleportation branch including its correction, on
        # both basis inputs. Every corrected Kraus operator is I/2.
        for tag,x,y in product(range(4),range(2),range(2)):
            p,c = pauli(tag,x,1)
            k,d = pauli(tag,p,1)
            # The physical Bell bra conjugates the Pauli, giving a global
            # sign if the Pauli is Y. Use conjugate Pauli for the correction.
            assert scale(times(cc(c), cc(d)), int(y == k)) == (int(y == x),0)
        assert 4*Q(1,2)**2 == 1
        # Coherent two-control polarization. A_l is the outer product
        # with common factor 1/8, projected onto the physical success.
        ket = [(1,0), (0,-2), (3,1)]
        alt = [(1,1), (2,1), (-2,3)]
        for x,y in product(range(3),repeat=2):
            weighted = []
            for l in range(4):
                u = plus(ket[x],times(phase(l),alt[x]))
                v = plus(ket[y],times(phase(l),alt[y]))
                weighted.append(times(phase(l), times(u,cc(v))))
            assert scale(plus(*weighted),Q(2,8)) == times(ket[x],cc(alt[y]))
        # Check the two completions on a qubit example. They differ
        # only by a signed preparation on the missing trace functional.
        for k in range(9):
            for l in range(9):
                s, t = Q(k,8),Q(l,8)
                # Success is a dephased preparation with trace s,t.
                muZ = abs(s-t)/2
                # Max column l1 norm on the centered classical input.
                left = max(sum(abs(a) for a in v) for v in
                           [((t-s)/2,(s-t)/2),((s-t)/2,(t-s)/2)])
                assert left == 2*muZ
                for delta in (Q(0),Q(1,16),Q(1)):
                    bound_mu = (2*delta+2*delta+2*(2*delta))/2
                    assert bound_mu == 4*delta and 2*delta+bound_mu == 6*delta
        # Positive repair on finite spectra. E is the (one-sided)
        # positivity deficit, the best test across basis inputs.
        for M in (2,3):
            for p8 in range(-4,13):
                p = Q(p8,8)
                if p < 0:
                    err = max(0, -p-(1-p)/M**2)
                    assert -p <= 2*(err+Q(1,M**2))
                    assert err+2*abs(p) <= 7*err+Q(4,M**2)
                    continue
                # Work in eighths, clearing both denominators in the
                # renormalization. Include zero and all-negative spectra.
                for vals in product(range(-3,6),repeat=M):
                    flag = 8-p8-sum(vals)
                    if flag < 0:
                        continue
                    H = vals + (flag,)
                    loss = max(sum(max(0,-v-p8*int(i==j)) for i,v in enumerate(H))
                               for j in range(M))
                    neg = sum(max(0,-x) for x in H)
                    assert neg <= 2*loss
                    if p8 <= 8:
                        pos = sum(max(0,v) for v in H)
                        K = [max(0,v)*(8-p8) for v in H]
                        assert min(K) >= 0 and sum(K) == pos*(8-p8)
                        assert sum(abs(pos*x-y) for x,y in zip(H,K)) == 2*neg*pos
                        if not pos:
                            assert p8 == 8 and not any(H)
                    else:
                        assert p8-8 <= neg
                        assert p8-8 + sum(abs(x) for x in H) <= 3*neg
        assert 2*4*6 == 48 and 2*48 == 96 and 7*96 == 672

    def floor_pow2(x):
        n = int(x)
        assert n >= 1
        return 1 << (n.bit_length()-1)

    def ceil_div(n,m):
        return -(-n//m)

    def pow2ceil(n):
        return 1 << (n-1).bit_length()

    def check_parameters():
        for kappa,lower,upper in ((Q(0),Q(1,2),Q(1,2)), (Q(1,6),Q(1,3),Q(1,2)),
                                  (Q(1,4),Q(1,4),Q(1,2)), (Q(2,5),Q(1,10),Q(1,5)),
                                  (Q(1,2),Q(0),Q(0))):
            assert Q(1,2)-kappa == lower and min(Q(1,2),1-2*kappa) == upper
        # Synthetic rational inner constants, not measurements of the
        # inner code. Large lengths are kept as integers, never arrays.
        for kappa in (Q(0), Q(1,80), Q(1,6), Q(1,5), Q(1,4),
                  Q(3,8), Q(2,5), Q(49,100), Q(499,1000), Q(1,2)):
            low, high = Q(1,2)-kappa, min(Q(1,2),1-2*kappa)
            assert high-low == min(kappa,Q(1,2)-kappa)
            assert (high < Q(1,2)) == (kappa>Q(1,4))
            if not low:
                continue
            for gap in (Q(1,8), Q(1,50)):
                alpha = low*(1-gap)
                gamma = gap/2
                R = alpha*(1-gap)
                c0, c1, c2 = gap/4, gap/8, gap/16
                lam = min((1-2*alpha-2*kappa)/128, c0*alpha/64)
                D = int(3/lam)+1
                rho = min(lam/128, c1*alpha/(128*D))
                B = pow2ceil(int(4/rho)+23)
                P = 4*B
                S = 4*B*P**2
                for N in (2**640, 3**450+1):
                    n, a, k, b = N//2,int(alpha*N),int(R*N),int(2*kappa*N)
                    q = floor_pow2(rho*N/S)
                    u = S*q
                    g = 2*u
                    h = u*ceil_div(lam.numerator*N,lam.denominator*u)
                    H = h//q
                    m, w = a+h+g,n-2*g-u-1
                    T, d = 2*m+20*u,ceil_div(2*w,q)
                    assert 0 < k <= (1-gamma)*a and 2*alpha+2*kappa<1
                    assert rho*N/2 < u <= rho*N
                    assert lam*N <= h < (lam+rho)*N and h%u == 0
                    assert S == 4*B*P**2 <= P**3
                    assert all(v == floor_pow2(v) for v in (B,P,q,u,g))
                    assert 2*w >= 2*m+b+40*u
                    assert 2*(h+g)+2 <= c0*a and 2*D*u <= c1*a/2
                    assert H >= S and D*H > d+D*S and D*(h-u) > 2*w+q
                    assert T <= B*u and 4*q >= 1 and P-1 >= ((2*w - 1) // (4*q)).bit_length()
                    assert a+h+g+(w-m)+2*g+(u+1) == n
                    assert T+16*u-2*w+b <= -4*u and T-2*h-16*u >= 4*u
                    logK = (B*S).bit_length()
                    assert 4*q >= P.bit_length()+3*q and q <= u//4
                    assert logK+q-u < -q and logK+q-2*u < -q
                    assert 2*logK+P.bit_length()+2*q-4*q <= -q
                    assert (9*D**2).bit_length() + (2*D-1)*u-c1*a <= -c1*a/2
                    assert 2**10 < q < c2*a and g-u == u
                    assert Q(2*k,N) <= 1-Q(b,N)
        # Exact support test in the independent complementary comparison.
        for w in range(1,10):
            for m,t in product(range(w+1),repeat=2):
                d = 1 << (m+t)
                r = min(d,1 << (2*w-t-m))
                extra = max(0,m+t-w)
                dist = r*(Q(1,r)-Q(1,d))+(d-r)*Q(1,d)
                assert dist == 2*(1-Q(1,4**extra))
                if extra:
                    assert dist >= Q(3,2)
        for N in range(2,34,2):
            for b in range(N+1):
                assert b//2 == (b%2 + 2*(b//2))//2
                for sent in range(b+1):
                    per_side = max(sent,b-sent)
                    assert b <= 2*per_side <= 2*b

    def check_alignment():
        # Two real vectors of arbitrary mass. The trace norm of
        # vv* - ww* is the sum of the absolute eigenvalues. If the
        # determinant vanishes the same trace norm formula still holds.
        vecs = tuple(product(range(-2, 3), repeat=2))
        for (a, b), (c, d) in product(vecs, repeat=2):
            x, y = a*a+c*c, b*b+d*d
            m, n = a*a+b*b, c*c+d*d
            overlap = abs(a*c+b*d)
            det = (a*a-c*c)*(b*b-d*d)-(a*b-c*d)**2
            norm2 = (m-n)**2-4*det
            assert det <= 0 and norm2 == (m+n)**2-4*overlap**2
            assert 0 <= m+n-2*overlap and (m+n-2*overlap)**2 <= norm2
            # Spectral projections of a diagonal test. The sum of the
            # two absolute mass differences is bounded by the trace norm.
            tv = abs(a*a-c*c)+abs(b*b-d*d)
            assert tv**2 <= norm2
            for h, k in ((Q(1), Q(1)), (Q(1, 3), Q(2)), (Q(5, 2), Q(1, 4))):
                value = a*a*h+b*b*k+c*c/h+d*d/k
                assert value >= x+y-tv
                if (a, b) == (c, d) and h == k == 1:
                    assert value == 2*overlap == 2*m

    for test in (check_grid, check_list_lemma, check_bell, check_history,
                 check_ties, check_tree, check_channels, check_parameters,
                 check_alignment):
        test()
        print("PASS ", test.__name__)


def cq_profile_tests():
    """Finite width identities, independent of list constants and channel tests."""
    for a, z in product(range(160), repeat=2):
        n = min(a, 2*z)
        qa = min(z, (3*n)//2)
        cap4 = min(4*a, 4*z, a+2*z)
        assert n <= 2*qa <= 3*n
        assert 0 <= cap4-n-2*qa <= 1
        assert n//2 == min(a//2, z)
        assert 5*cap4 <= 8*(a+z) and 3*n <= 2*(a+z)
        assert (5*cap4 == 8*(a+z)) == (3*a == 2*z)
        assert (3*n == 2*(a+z)) == (a == 2*z)
    # Illustrative widths for terminal overhead inequalities only.
    # These numbers do not estimate list constants or a usable block length.
    for den, shift, offset in product((128, 512, 4096), (92, 105), range(-3, 4)):
        a = (1 << shift)+offset
        for z in (a//3, a//2-1, a//2, a//2+1, 2*a//3, a, 5*a//4,
                  3*a//2-1, 3*a//2, 3*a//2+1, 2*a, 4*a):
            n = min(a, 2*z)
            qa = min(z, 3*n//2)
            d = F(n, den)
            rc = (den-4)*n//den
            rq = (den-4)*qa//den
            k = math.floor(F(rc+2*rq, 4)-d)
            gap = int(d/16)
            size = 2*k+gap
            assert F(min(4*a, 4*z, a+2*z), 4)-k <= 5*d+2
            assert 4*d <= rc+2*rq-4*k and rc+2*rq <= 4*n
            assert min(rc, rq)-k >= d-1 and 2*rq-size >= d
            assert 4*k+gap+2-rc-2*rq <= -3*d
            limit = max(0, 2*k-rc)+2*gap
            assert k-limit >= d/2
            suffix = k
            while 2*suffix >= k-limit:
                new = (17*suffix+31)//32
                assert 0 < new < suffix
                suffix = new
            assert 2*(k-suffix) > k+limit
            priv_q = rc//2
            priv_k = (den-2)*rc//(2*den)
            assert min(rc, 2*priv_q)-(2*priv_k+gap) >= d
            j = 1 << (ceil(d/64)-1).bit_length()
            f = int(d)//(1 << 32)
            h = m = e = head = f//(1 << 16)
            assert 0 < m and h+2*m <= min(j, int(d)//(1 << 26))//100
            assert f+3*h+7*m+4*j <= d/4
            assert rc+f+3*h+7*m+4*j <= n-3*d
            overhead = head+e+j+3*h+2*m
            assert rq+overhead <= qa and priv_q+overhead <= n//2
    # Inverting towers avoids ever writing the tallest one. For integer N,
    # ceil(log2 N) suffices at each step since all threshold values are integers.
    def iterlogs(n):
        count = 0
        while n > 1:
            n = (n-1).bit_length()
            count += 1
        return count
    for level, threshold in enumerate((1, 2, 4, 16, 65536, 1 << 65536)):
        assert iterlogs(threshold) == level
        assert iterlogs(threshold+1) == level+1
        if threshold > 2:
            assert iterlogs(threshold-1) == level
    # Illustrative list sizes for the terminal report, not extractor constants.
    for exponent, den, count in product((250, 271), (128, 512, 4096), (7, 256, 65536)):
        n = (1 << exponent)+den+3
        slack = F(n, den)
        rc = math.floor(n-4*slack)
        R = 1 << (rc-1).bit_length()
        j = 1 << (ceil(slack/64)-1).bit_length()
        cut = int(slack)//(1 << 26)
        field = R >> 60
        chunks = (2*n+field-1)//field
        bits = field >> 112
        h = count*chunks*bits
        m, f = bits, cut//1024
        assert field % bits == 0 and R % field == 0 and 0 < field < cut//100
        assert h+2*m <= min(cut, j)//100
        extra = f+3*h+7*m+4*j
        assert extra <= slack/4
        assert extra+ceil(4*slack/100)+field+h <= int(slack)
        assert bits//(200*chunks) > 0
    print("PASS  Slow schedule boundaries and conditional report widths")
    print("PASS  CQ allocation, rotation slack and terminal wire counts")


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    channel_tests()
    rational_checks()
    quantum_pair_tests()
    classical_quantum_tests()
    cq_profile_tests()
    coherent_control_test()
    purity_independence_test()
    share_length_tests()
    converse_tests()
    six_query_tests()
    projective_walk_tests()
    interactive_tests()
    allocation_tests()
    unequal_tests()
    bell_tests()
    interactive_threshold_tests()
    print("PASS. All finite checks completed.")


if __name__ == "__main__":
    main()
