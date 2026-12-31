# Exact Capacities and Pure-Exponential Error for Quantum Split-State Non-Malleable Codes against Commuting Operators

**Qian Peng and Peiwei Wu**  
v3.1.0 · December 31, 2026  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

## Capacity without communication

Let $N$ count the total number of stored qubits, including all public fields and padding. For any fixed number $t\ge 2$ of quantum shares with limiting storage fractions $\alpha$, let $a$ and $c$ be the largest and second largest fractions. The capacity is

$$
C_t(\alpha)=\min\{1-(a+c)/2,\;2(1-a)\}.
$$

| Storage | Capacity |
| --- | --- |
| Two quantum shares, smaller fraction $b$ | $\min\{1/2,2b\}$ |
| Equal quantum shares, or optimized lengths | $1-1/t$ |
| One classical and one quantum share of equal size | $3/8$ |
| Equal classical and quantum shares with individual reference privacy | $1/4$ |
| Two classical bits per quantum qubit, with or without individual reference privacy | $1/3$ |

At every fixed positive rate gap $\xi$, the constructions have exact recovery, uniform polynomial-time encoding and decoding, and pure exponential error $2^{-c_\xi N}$ for some $c_\xi>0$. For the quantum share-vector formula, a single family can take just the integer lengths and approach capacity with negligible error. Its guaranteed exponent coefficient tends to zero as the gap closes.

The security comparison is in full diamond norm. For each physical protocol a single mixture of the identity inclusion and a fixed replacement works for every input and reference. The decoded output includes rejection. Laboratory records are discarded. The commuting-operator model allows infinite-dimensional prior resources without a finite trace or a Connes embedding assumption.

## Interactive communication

For two equal quantum shares, charge $b_c$ classical bits and $b_q$ qubits across all turns and directions. The limiting budget fraction is $\kappa=\lim_N\lfloor(b_c+2b_q)/2\rfloor/N$. For $0\le\kappa\le1/2$ put

$$
L_*(\kappa)=\max\{0,1/2-8\kappa,\min(1/9,1/2-7\kappa),\min(1/12,1/2-5\kappa)\}.
$$

The unrestricted capacity satisfies

$$
\max\{L_*(\kappa),(1/2-3\kappa)/8\}\le C_2(\kappa)\le\min\{1/2,1-2\kappa\}.
$$

The distributed Bell label gives $L_*$ in uniform polynomial time. Coarsening that label gives the existential bound with denominator 8 and a uniform polynomial-time bound $(1/2-3\kappa)/10$ on $[1/10,1/6)$. All these bounds give exponential error at a fixed strict rate. The common-unitary corollary gives a positive rate below $1/6$ with a tracial gauge. The separate uniform Haar estimate concerns channels with specified Kraus structure.

The exact unrestricted curve remains open for $0<\kappa<1/2$, including whether capacity is positive for $1/6\le\kappa<1/2$. Capacity is zero at and above $1/2$.

## Reading and verification

The manuscript, proofs and bibliography are in `main.tex`. Theorem 1 and Corollary 1 give the allocation formula and the single family. Theorem 2 states the uniform Haar estimate. The interactive results distinguish unrestricted protocols from restricted joint returns.

From this directory, run the finite checks with Python 3.9 or later.

```sh
python3 -I -B -W error verify.py
```

The program uses only the Python standard library. It combines integer and rational checks, exhaustive small examples, and numerical matrix tests with fixed seeds. It covers the channel reduction, six-query estimates, classical and quantum coding identities, width allocations, unequal-frame comparisons, Bell labels and interactive rates. A successful run ends with `PASS. All finite checks completed.` and returns zero. The program checks finite identities and examples. Security against arbitrary commuting operators, concentration estimates and asymptotic rates are proved analytically.

## Citation and licensing

Use `CITATION.cff` for the software authors and [Zenodo concept DOI](https://doi.org/10.5281/zenodo.25824397). The [previous version](https://doi.org/10.5281/zenodo.25834184) is v3.0.0. The manuscript is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The verification program is covered by the MIT license in `LICENSE`.
