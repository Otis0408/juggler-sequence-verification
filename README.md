# Juggler Sequence Verification to 10^8

Supplementary code and data for the paper:

**"Computational Verification of the Juggler Sequence to 10^8 with Statistical Observations on Extreme Trajectories"**

Lei Cui, Hong Tao (2026)

## Results Summary

- Verified the Juggler sequence conjecture for all starting values n ≤ 10^8
- New height record: n = 92,502,777 produces a peak value of ~10^(139,486,096) digits
- 35,178 extreme cases (peak > 10,000 digits) and 22 super-extreme cases (peak > 10,000,000 digits)
- Three conjectures and one observation on the statistical structure of extreme trajectories

## Environment

- **Hardware**: Apple M4 Pro (14 cores), 48 GB RAM
- **OS**: macOS Tahoe 26.2, arm64
- **Python**: 3.14.3
- **gmpy2**: 2.3.0 (GMP backend)
- **Total computation time**: ~1.5 hours (main verification + anomaly re-verification)

## Repository Structure

```
├── scripts/
│   ├── verify.py                # Main verification script (Python, no GMP)
│   ├── verify_gmp.py            # GMP-accelerated verification script
│   ├── verify_anomalies_gmp.py  # Anomaly re-verification with GMP
│   ├── cross_verify.py          # Independent cross-verification (two methods)
│   ├── deep_analysis.py         # Statistical analysis and conjecture generation
│   └── supplementary_analysis.py # Random baseline + low/high R² analysis
├── data/
│   ├── verification_100000000.json      # Main verification output
│   ├── anomalies_10e8_gmp.json          # 22 super-extreme cases (GMP verified)
│   ├── cross_verification.txt           # Cross-verification results
│   ├── supplementary_analysis.txt       # Random baseline + group analysis
│   └── deep_analysis_results.txt        # Full statistical analysis report
└── README.md
```

## Reproducing Results

### 1. Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install gmpy2 matplotlib numpy scipy
```

### 2. Main verification (≈1 hour on 14-core machine)
```bash
python scripts/verify_gmp.py 100000000
```

### 3. Cross-verification of Top 10
```bash
python scripts/cross_verify.py
```

### 4. Statistical analysis
```bash
python scripts/deep_analysis.py
python scripts/supplementary_analysis.py
```

## Checksums (SHA-256)

```
verification_100000000.json:  [to be computed after final run]
anomalies_10e8_gmp.json:      [to be computed after final run]
```

## License

MIT License

## Citation

```bibtex
@article{CuiTao2026juggler,
  author  = {Cui, Lei and Tao, Hong},
  title   = {Computational Verification of the Juggler Sequence to $10^8$
             with Statistical Observations on Extreme Trajectories},
  journal = {Journal of Integer Sequences},
  year    = {2026},
  note    = {Submitted}
}
```
