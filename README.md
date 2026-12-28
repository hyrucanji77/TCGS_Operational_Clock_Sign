# Can an operational clock determine the Lorentzian sign?

**Foundations of the Shadow metric in TCGS–SEQUENTION**  
Henry Arellano-Peña · Nuevo Estándar Biotropical NEBIOT S.A.S., Bogotá, Colombia  
Version 4.3 · 28 December 2026

[Read the paper (29 pages)](compiled/TCGS_Operational_Clock_Sign_v4_3.pdf) · [Probability supplement (3 pages)](compiled/TCGS_Operational_Clock_Sign_Supplement_v4_3.pdf) · [Annotated references](references/References.md)

## What the clock measures

The local test asks how the reading of a specified clock changes when its velocity varies in different directions. For a smooth positive rate, the squared clock increment has one positive and three negative directions exactly when the velocity Hessian of the rate is negative definite. For two coherent states on a common path, the change in inertia on excitation determines this curvature at rest once the energy gap is known.

The paper distinguishes this local sign from two further claims. A single quadratic metric must fit the rate over the velocity domain, and a proposed common metric must survive comparison across the specified family of clocks. Section 12.1 proposes an independent test of phase curvature and inertia for the same transition. The scripts below use synthetic examples and simulations. They do not supply experimental measurements for that proposal.

## Reproduce the calculations

The saved runs used Python 3.12.16 and NumPy 2.3.5. Start in the repository root with a Python environment of your choice. Leave assertions enabled and keep the two scripts in the same directory.

```sh
python -m pip install -r requirements.txt
python supplement/verify_clock_sign.py
python supplement/verify_clock_sign.py --paired
python supplement/simplex_signature_audit.py
```

| Calculation | What to compare |
| --- | --- |
| [Clock and branch checks](supplement/verify_clock_sign.py) | Tables 1–2, Corollaries 5.1–5.2, the 64 error vertices of Proposition 6, signed heights and the harmonic bound in Equation (42). The short run ends with `Checks completed.` |
| Clock checks with `--paired` | [Clock transcript](supplement/clock_run.txt) including the paired counts and standard error for Table B.1. |
| [Simplex audit](supplement/simplex_signature_audit.py) | [Simplex transcript](supplement/simplex_run.txt) including all face selections in Table B.1, the support example and the estimates in Table S.1. |

The full runs generate their samples locally. Table B.1 uses one million paired draws, PCG64 seed 20261227 and batches of 25,000. The fraction of cells with signature (3, 1, 0) changes from 85.3430% under uniform edge lengths to 75.4237% under uniform squared lengths. The paired difference is 9.9193 percentage points.

For the rare signature (1, 3, 0), the supplement uses ten million proposals per cutoff. The seeds are 20261228, 20261229 and 20261230 for cutoffs 0, 1 and 2 respectively. Appendix B.3 proves that the signature has nonzero support for cutoffs below 5/2. This explains why a zero count in an ordinary sample at cutoff 2 cannot establish impossibility.

## Citation and license

Arellano-Peña, H. (2026). *Can an operational clock determine the Lorentzian sign? Foundations of the Shadow metric in TCGS–SEQUENTION*. Version 4.3, 28 December 2026. [Project repository](https://github.com/hyrucanji77/TCGS_Operational_Clock_Sign).

© 2026 Henry Arellano-Peña. The article, supplement and original computational materials are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The works cited in the reference guide retain their respective licenses.
