# Exact Capacities of Quantum Split-State Non-Malleable Codes for Commuting Operators

**Qian Peng and Peiwei Wu**  
Version 2.0.0 · December 31, 2026 · [Zenodo concept DOI](https://doi.org/10.5281/zenodo.25824397)  
Qian Peng is the sole corresponding author. Contact [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au).

## Results

The rate counts the message qubits divided by the total storage in both shares, including public fields and padding. QQ denotes two quantum shares. CQ denotes a classical left share and a quantum right share.

| Interface | Share lengths | Individual reference privacy required | Capacity |
| --- | --- | --- | --- |
| QQ | Arbitrary, attained asymptotically at (n, n) | No | 1/2 |
| CQ | (n, n) | No | 3/8 |
| CQ | (n, n) | Yes | 1/4 |
| CQ | (2n, n) | Optional | 1/3 |

Each rate is a supremum. For every fixed positive slack, uniform polynomial-time circuits give exact honest recovery at rates within that slack for all sufficiently large lengths. The QQ error is at most \(2^{-n^{1/1000}}\) and the CQ errors are \(2^{-\Omega(n^{1/1000})}\). The latter bound also applies to individual reference leakage for the private constructions.

The model allows a single use of two commuting laboratories with an input-independent shared resource, including infinite-dimensional representations. For each attack a single mixture of the identity and a replacement must simulate the decoded channel in full diamond norm. The comparison includes the reference and the failure flag. Private laboratory remnants are discarded. The lower bounds avoid Connes embedding. The converses use only finite-dimensional shared entanglement. The QQ converse imposes no condition on one-share privacy, header returns or the order of local operations.

## Reading the manuscript

[main.tex](main.tex) is self-contained LaTeX source with an inline bibliography. It uses the standard article class, geometry, amsmath, amssymb, amsthm, mathtools, booktabs, enumitem, microtype and hyperref. Cross-references and the table of contents require multiple passes when typeset.

- Sections 1–2 define the model, state Theorems 1–3 and prove the converses. Lemma 4 and Proposition 5 handle arbitrary QQ splits. Proposition 6 treats balanced CQ.
- Sections 3–5 reduce whole channels to tracial form and develop the common extraction and authentication estimates.
- Sections 6–10 construct the CQ codes, including the private mask, the logical algebra argument and the public Clifford rotations.
- Sections 11–16 construct the QQ code and prove a channel comparison for arbitrary inputs and references.
- Section 17 specifies the scope of the finite checks.

This version extends [version 1.0.0](https://doi.org/10.5281/zenodo.25824398). Section 1 identifies the results inherited from that version, the restricted hypotheses removed from its near-half-rate analysis, and the relationship to our classical entangled and commuting-operator companion preprints ([10.5281/zenodo.25820357](https://doi.org/10.5281/zenodo.25820357) and [10.5281/zenodo.25821621](https://doi.org/10.5281/zenodo.25821621)). The bibliography gives the published comparisons and operator-algebra sources.

## Reproducing the finite checks

From the directory containing [verify.py](verify.py), run the following command with Python 3.9 or later.

```sh
python3 -I -B -W error verify.py
```

The program uses the standard library, requires no data files or network access and keeps assertions enabled. A successful run exits with status 0 and ends with `PASS. All finite checks completed.` Integer and fraction tests are exact. The numerical matrix tests use fixed seeds (658377, 862, 874119, 130247 and 55304), with primary comparison tolerances of \(2\times10^{-10}\) and \(3\times10^{-9}\). Spectral routines check their own residuals.

| Test group | Selected checks |
| --- | --- |
| Channel and rational checks | Whole Choi matrices, corner compression, fresh dilation, recovery, field coordinates, ordered cuts, coherent interference and hashing |
| QQ | Projected nullspaces, Gram entries and coefficient sums, composition of right actions, 16 ordered pairs of coherent basis changes, crossed reference legs, field differences, four complementary checks and polynomial filters |
| CQ | Forward and inverse Clifford gates, all 67 two-qubit Pauli subspaces, weighted Fourier transforms, shears, tag counts, channel transposes and cutoff refilling |
| Independence and budgets | A basis-dependent laboratory flag as a negative control and 24 sample evaluations of the revised length formulas |
| Converse | Noncommuting spectral cutoff, 120 Pauli frames, 256 two-copy swap entries, exact mean squared trace norm \(1/2560\), transmission twirl, centered correlations, Schmidt overlap and CQ sign flip |

These tests check finite identities and examples. They cannot establish asymptotic security, optimize over arbitrary attacks or determine a minimum usable block length. The rectangular calculation checks entry conversion and Gram coefficient sums. The proof supplies the norm bound. The index test counts field differences. The common unitary in the proof gives orthogonality. The mean squared trace norm above is an average over the 120 frames. The two-copy swap average agrees with its Haar counterpart.

## Citation and license

[CITATION.cff](CITATION.cff) gives the authors, repository and concept identifier. [.zenodo.json](.zenodo.json) supplies deposit metadata. The concept DOI identifies all versions. The version 1.0.0 DOI identifies only the earlier deposit.

Released under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
