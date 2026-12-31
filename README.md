# Quantum Split-State Non-Malleable Codes for Commuting Operators and the Capacity of Balanced Classical-Quantum Shares

**Qian Peng** (corresponding author, [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au)) and **Peiwei Wu**  
December 31, 2026

[Manuscript](main.pdf) · [LaTeX source](main.tex) · [Verification program](verify.py) · [Citation metadata](CITATION.cff)

A quantum message is encoded into two shares. Each laboratory acts locally without communication, using a shared resource independent of the input. For each pair of operations a single mixture of identity and replacement simulates the decoded channel on **every input and reference**. The error is measured in full diamond norm. The decoder may signal failure, and the test sees the decoded output and the reference. Recovery without tampering is exact.

CQ means one classical share and one quantum share. QQ means two quantum shares. Rates divide the number of message qubits by the sum of the two share lengths.

## Commuting laboratories

Theorem 2 covers arbitrary commuting-operator channels, including infinite-dimensional representations. For every fixed $\xi>0$ the following rates hold for all sufficiently large $n$, with error at most $2^{-\Omega(n/(\log n)^C)}$ for an absolute $C$.

| Shares | Lengths | Rate at least | Construction |
| --- | --- | --- | --- |
| CQ | $(n,n/2)$ | $1/3-\xi$ | Uniform polynomial time |
| QQ | $(n+o(n),n/2)$ | $1/3-\xi$ | Uniform polynomial time, entangled shares |
| QQ | $(n,n)$ | $1/4-\xi$ | Uniform polynomial time, entangled shares |
| CQ | $(n,n)$ | $1/3-\xi$ | Finite algebraic table, existential |

Section 2 reduces the whole channel at fixed wire sizes to a limit of left and right multiplication models. The finite tracial algebra may be diffuse. The proof needs neither Connes embedding nor finite-dimensional approximation of the laboratories. Sections 3–7 construct the codes and a simulator independent of the input. Appendices C and D prove the table and extraction estimates.

## Balanced shares with arbitrary tensor-product entanglement

For $n$ classical bits and $n$ qubits, Theorem 3 gives capacity **$3/8$** under the decoded-channel test. Requiring each share separately to hide the reference gives capacity **$1/4$**. Both capacities are asymptotic suprema with exact recovery and vanishing error.

Section 8 proves the converse. For $k$ message qubits, recovery forces at least $2k-n$ bits of mutual information between the reference and the right share. A compression to $k$ qubits can retain only $o(n)$ of this information. The discarded qubits account for at most $2(n-k)$ more, giving $4k\le 3n+o(n)$. Individual reference privacy gives $2k\le n+o(n)$ directly.

Sections 9–11 and Appendix A achieve $3/8-\xi$ with error at most $2^{-n^{1/2000}}$. The construction uses a **finite existential family of public rotations**. No efficient implementation is claimed. Storing the left share diagonally gives the same lower bound for unrestricted QQ tampering in this model.

**The unrestricted QQ capacity remains open between $3/8$ and $1/2$.** Appendix B gives a separate QQ construction approaching $1/2$. Its subnormalized accepting map on unchanged headers is diamond-close to a scalar multiple of the identity. The changed-header comparison requires both returns to be fixed before either quantum block is touched. One side may retain at most $P^{24}$ control qubits, including its header information, and the message marginal must satisfy $\rho_M\le 2^{P^8/16}I/2^k$, where $P=2^{\lceil (\log_2 n)/1000\rceil}$. A normalized Bell input satisfies the marginal condition.

## Reproduction and scope

Check the six distributed files before rebuilding. Recompilation can change the PDF checksum. Run the commands from this directory with Python 3, NumPy and Tectonic installed.

```sh
shasum -a 256 -c SHA256SUMS.txt
python3 verify.py
tectonic main.tex
```

The program was tested with Python 3.8.10 and NumPy 1.24.4. Run with assertions enabled. The numerical tests use fixed seeds 658377 and 862 and comparison tolerances of $2\times10^{-10}$. The second suite contains 17 checks using integers and rational arithmetic.

- Finite matrix tests cover Choi blocks, compression and fresh dilation, opposite multiplication, and selected bounds on channel differences. Two-layer recovery is checked on 80 Kraus pairs with an independently constructed inverse.
- The field test distinguishes the trace-dual basis from the primal basis on 65,536 cases over $\mathbb F_{16}$. A constant Pauli observable detects omission of a nonce character. A numerical example tests both labelled and unlabelled hash errors with noncommuting projections.
- The rational tests include Pauli Fourier sums, a matrix-algebra extension, prefix projections, sharing and exponent calculations. The correlated-return example checks a factorization and a depolarizing average. The two rational hash examples check only the effect. Section 12 details the scope.

These are finite regression tests. The infinite-dimensional reduction, uniform concentration, asymptotic security and capacity statements are proved analytically. The program does not optimize over all tampering operations.

## Related classical results

- [Near-Half-Rate Classical Split-State Non-Malleable Codes Against Arbitrary Entangled Quantum Tampering](https://doi.org/10.5281/zenodo.25820358)
- [Near-Half-Rate Classical Split-State Non-Malleable Codes Under Commuting-Operator Tampering](https://doi.org/10.5281/zenodo.25821621)
