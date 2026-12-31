# Exact Capacities and Pure-Exponential Error for Quantum Split-State Non-Malleable Codes against Commuting Operators

Qian Peng and Peiwei Wu  
Version 3.2.0 · December 31, 2026  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

## Capacity without communication

For every fixed number $t\ge 2$ of quantum shares with limiting storage fractions $\alpha$, write $a,c$ for the largest and second largest fractions, including ties. Theorem 1 gives the exact capacity

$$
C_t(\alpha)=\min\{1-(a+c)/2,\;2(1-a)\}.
$$

Total storage $N$ counts all bits and qubits, including public fields, flags and padding. At every fixed positive rate gap $\xi$, encoding and decoding run in uniform polynomial time with exact recovery and full diamond error at most $2^{-c_\xi N}$ for some $c_\xi>0$. Corollary 1 gives a single uniform polynomial-time family for each fixed $t$ that takes just the integer widths, with no input $\xi$. Its rate tends to capacity with negligible error. The guaranteed exponent coefficient tends to zero as the gap closes.

| Storage at zero communication | Capacity |
| --- | --- |
| Two quantum shares, smaller fraction $b$ | $\min\{1/2,2b\}$ |
| Equal quantum shares or optimized lengths | $1-1/t$ |
| One classical share of fraction $x$ and one quantum share | $\min\{x,\,1-x,\,(2-x)/4\}$ (equal $3/8$, optimum $2/5$ at $x=2/5$) |
| Classical share of fraction $x$ with individual reference privacy | $\min\{x/2,\,1-x\}$ (equal $1/4$, optimum $1/3$ at $x=2/3$) |

## Two equal quantum shares with interaction

Charge $b_c$ classical bits and $b_q$ qubits across both directions and all turns in the worst case. The public decision tree is prefix-free. Write $b=b_c+2b_q$ and $\kappa=\lim_{N\to\infty}\lfloor b/2\rfloor/N$. Theorem D gives

$$
\tfrac12-\kappa\le C_2(\kappa)\le\min\{\tfrac12,1-2\kappa\}
\qquad(0\le\kappa\le\tfrac12).
$$

For every $0\le\kappa<1/2$, every fixed positive rate below $1/2-\kappa$ is attainable with uniform polynomial-time encoding and decoding, exact recovery and pure exponential diamond error $2^{-\Omega(N)}$. The first zero is exactly $\kappa_*=1/2$. Capacity is zero at and above it. The exact curve for $0<\kappa<1/2$ remains open.

| Budget fraction $\kappa$ | Lower bound | Upper bound |
| --- | --- | --- |
| $0$ | $1/2$ | $1/2$ |
| $1/6$ | $1/3$ | $1/2$ |
| $1/4$ | $1/4$ | $1/2$ |
| $2/5$ | $1/10$ | $1/5$ |
| $1/2$ | $0$ | $0$ |

The construction uses conjugate local Cliffords and two sets of Bell pairs. Polynomial equations limit the number of candidate seeds on every return. A reversible flag resolves ties while preserving superpositions. The security proof compares the entire interaction on each complete cut of the public tree before analyzing the decoder. The constants in the polynomial algorithms can be large at fixed slack.

## Security and reading guide

The commuting-operator model $C_{\mathrm{qc}}$ permits arbitrary infinite-dimensional prior resources, including models without a Connes embedding. The prior is independent of the message, reference and encoder coins. For each allowed physical protocol, one mixture of the accepting identity and a fixed replacement works for all inputs and references in full diamond norm. The decoded output includes rejection. The observer does not receive laboratory records.

The manuscript `main.tex` contains the proofs and bibliography. For the interactive result, read Theorems B–D, “The inner code and the distributed label”, “Polynomial Bell signs and exact recovery” and “Security up to the two-share threshold”. The separate common-unitary corollary and the uniform Haar estimate have their own hypotheses.

## Finite verification

From this directory run the standard-library verifier with Python 3.9 or later.

```sh
python3 -I -B -W error verify.py
```

A successful run ends with `PASS. All finite checks completed.` and returns zero. The program combines exact integer and rational checks, exhaustive small examples and numerical matrix tests with fixed seeds. It covers the channel reduction, six-query estimates, classical and quantum coding identities, width allocations, unequal frames and interactive bounds. Further checks cover polynomial list recovery, coherent ties, Pauli histories, adaptive speaker order, channel completions, positivity repair and the threshold arithmetic.

The parameter examples use synthetic inner constants. The verifier tests finite identities and examples. The operator-algebra estimates, asymptotic rates, uniform running time and security against arbitrary commuting protocols rely on the manuscript's proofs.

## Lean 4 formalization scope

The companion archive `commuting-operator-quantum-nmc-lean4-v320.tar.gz` formalizes selected finite algebraic and combinatorial cores used in the paper: the share-allocation optimization identities, the algebraic steps of the conditional converse bounds (including $C_{\mathrm{CQ}}(x)=\min\{x,1-x,(2-x)/4\}$ and $C_{\mathrm{priv}}(x)=\min\{x/2,1-x\}$), the finite-field six-query rank constructions, and the finite Pauli/Clifford and collision estimates. Physical channel-entropy assumptions, uniform polynomial-time complexity, and all operational capacity and commuting-operator security theorems remain proved in the manuscript.

## Citation and licensing

Use `CITATION.cff` for author identifiers, the repository and the [Zenodo concept DOI](https://doi.org/10.5281/zenodo.25824397) for the series. The manuscript is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The verification program is covered by the MIT license in `LICENSE`.
