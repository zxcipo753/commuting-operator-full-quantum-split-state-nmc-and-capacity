# Exact Capacities and Pure-Exponential Error for Quantum Split-State Non-Malleable Codes against Commuting Operators

**Qian Peng and Peiwei Wu**  
Version 3.0.0 · December 31, 2026 · [Zenodo series DOI](https://doi.org/10.5281/zenodo.25824397)  
Corresponding author [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Manuscript](main.pdf) · [LaTeX source](main.tex) · [Verification program](verify.py)

## What communication changes

Two quantum shares have capacity **1/2 under every sublinear communication budget**. At each fixed rate below 1/2 a positive linear budget is possible with exponentially small error. For more shares the achievable rate increases with the number of laboratories, while the allowed communication fraction can shrink.

Let N count all stored bits and qubits, including headers and padding. For a fixed number t of laboratories, the worst-case totals across all directions and rounds are b_c bits and b_q qubits. Write b = b_c + 2 b_q and κ = lim (b_q + ⌊b_c/2⌋)/N. The decoder measures acceptance, returning either a message or an orthogonal failure symbol. An observer receives the decoded output and the message reference. The transcript stays private.

| Quantum storage | Communication | Guarantee |
| --- | --- | --- |
| Two shares, equal or free lengths | b = o(N) | Capacity 1/2 |
| Two equal shares | b ≤ c N | Rate at least 1/2 − ξ |
| t ≥ 5, free lengths | b ≤ c N | Rate at least (t − 4)/(t − 2) − ξ |
| t ≥ 5, equal lengths | b ≤ c N | Rate at least (t − 4)/t − ξ |
| Any t ≥ 2 | κ ≥ 1 − 1/t | Capacity zero, including equality |

The positive coefficient c depends on t and the fixed slack ξ. The positive-budget constructions have full diamond error 2<sup>−Ω<sub>t,ξ</sub>(N)</sup>. They also attain (t − 4)/(t + 2) for free lengths at t ≥ 5 and (t − 7)/t for equal lengths at t ≥ 8 without subtracting further slack. With free lengths every share has a strictly positive limiting proportion.

Theorem B gives allocation-dependent upper bounds. At zero communication, 1 − 1/t is an upper bound for t quantum shares, tight here for t = 2. The first budget at which capacity vanishes and the complete tradeoff between rate and communication remain open.

## Guarantees without communication

| Interface | Rate or capacity | Error at fixed positive slack ξ |
| --- | --- | --- |
| Classical message in two n-bit shares | Rate at least 1/2 − ξ | Worst-message total variation 2<sup>−Ω<sub>ξ</sub>(n)</sup> |
| Quantum message in two quantum shares | Capacity 1/2, attained asymptotically at equal lengths | Diamond error 2<sup>−Ω<sub>ξ</sub>(n)</sup> at n qubits per share |
| n classical bits and n qubits | Capacity 3/8 | Diamond error 2<sup>−Ω<sub>ξ</sub>(n<sup>1/1000</sup>)</sup> |
| Same lengths with individual reference privacy | Capacity 1/4 | Same bound on error and leakage |
| 2n classical bits and n qubits | Capacity 1/3 with or without privacy | Same bound on error and, for the private construction, leakage |

The four capacities are from the [previous deposit](https://doi.org/10.5281/zenodo.25826750). The positive balanced CQ rate applies to a specified allocation. A single rate required to work uniformly over arbitrarily small quantum fractions can only be zero. The QQ and classical constructions now have linear error exponents for arbitrary commuting prior resources. The algorithms are uniform polynomial time for fixed slack, use no shared secret, and recover exactly. Each quantum protocol admits one identity-plus-replacement simulator for all messages and references. The classical simulator uses a copy symbol.

## Reading the proof

| Sections | Contents |
| --- | --- |
| 1–2 | Model, four capacities, Theorems B and C, fixed-decoder transmission, two disjoint cuts and the common decision bound |
| 3–5 | Reduction of whole channels, positive comparison over prefix-free transcripts, conditional entropy, short reports and purity |
| 6–10 | CQ constructions, compression and uniform Clifford rotations |
| 11–14 | One six-query proof, ordered products, dual norms, a resolvent, the projection list and two endings of the header comparison |
| 15–18 | Classical code and coherent recovery from separate reports |
| 19–24 | Two-share quantum code, reference estimates, four projected rows and a positive comparison per transcript |
| 25–26 | Many-share code, two pad distributions, physical allocations and completion of the interactive bounds |
| 27 | Finite checks and their limits |

The two-share construction sends computational source fields directly. An optional Bell-coordinate variant uses one additional qubit on each side. Both share the same proof after fixing the outer labels. The many-share construction uses the long header with the entire changed key available. For the walk, it allocates the two headers before rounding the active data width, so dyadic field sizes do not change limiting physical proportions.

## Reproduction

Check the distributed files before rebuilding, since Tectonic can change PDF timestamps. The manifest covers the other seven files, including the hidden metadata file.

~~~sh
shasum -a 256 -c SHA256SUMS.txt
python3 -I -B -W error verify.py
tectonic main.tex
~~~

The verifier needs Python 3.8 or later with assertions enabled. It uses the standard library, reads no files and needs no network connection. A successful run exits with status zero and ends with “PASS. All finite checks completed.” Tectonic uses its standard TeX bundle.

- The channel and converse fixtures include a rational average over 120 Pauli frames and all 256 entries of a two-copy identity. The larger Clifford examples use 416 and 800 qubits. A separate padded grid checks read lengths, padding invariance and fallback.
- The six-query examples include selected histories, a trace-norm cut, a centered inverse and 299,592 supported words of a small affine game. The toy pencil and score permutations are separate tests.
- The interactive tests cover the two success flags, both extraction schedules, child entropy on a projection, 240 length and rounding cases, 37 many-share allocations, five two-share parameter scales and the integer communication bounds.

Integer, rational and finite-field checks are exact. Numerical matrix examples use fixed seeds and explicit tolerances. The projection-list constants are inputs to the scale tests. The infinite-dimensional reductions, uniform parameter choices, asymptotic security and capacity results are analytic. The program does not enumerate all strategies or implement the complete asymptotic encoders.

## Citation and license

[CITATION.cff](CITATION.cff) identifies the software and series DOI. The manuscript is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The verification software is covered by the [MIT license](LICENSE).
