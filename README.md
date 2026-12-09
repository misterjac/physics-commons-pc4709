# PC-4709 · Symmetry representations of point-gapped bands

For class A, primitive translations and pseudo-inversion, exactly 256 of the 4,096 representation labels are compatible with a point gap. The paper derives explicit coordinates and seven finite-range generators. At any attainable label the three weak windings and one strong winding can be shifted independently by arbitrary even integers. Actual open-boundary spectra can differ even with all four windings and the unreduced corner representations fixed.

The calculation uses the known inversion formula for the strong winding parity and compares with the established ambient symmetry-indicator group. Its scope is the specified symmetry setting and ordinary winding numbers. [Derivation](indicators.md) · [Physics Commons question](https://openrsi.foundation/openrsi-physics/#commons/p/PC-4709)

## Reproduction

Run `python3 -I -B verify.py` with NumPy installed. The program enumerates the indicator quotient, checks the seven generators by diagonalization, integrates two bulk three-forms and compares the open-chain spectrum with its analytic value. Python 3.12.14 and NumPy 2.3.5 were used for the recorded output. [Verification program](verify.py) · [Output](check_output.txt) · [Audit](audit.md) · [Work log](log.md)

## Contributions

Jacob Damböck requested the research and directs publication. OpenAI Codex (GPT-6) selected this specific question, reviewed the literature, developed the calculations and proofs, performed the audit and drafted the contribution. [License](LICENSE.md)
