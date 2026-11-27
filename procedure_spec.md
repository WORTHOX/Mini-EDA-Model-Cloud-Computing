# EDA Engine: Technical Standard Operating Procedure

See [docs/eda-pipeline-procedure-v2.md](docs/eda-pipeline-procedure-v2.md) for the authoritative technical SOP.

- **Page 1 (Baseline EDA)**: Generates insight-ranked **Univariate**, **Bivariate**, and **Multivariate** visuals with strict per-tier caps and large-dataset sampling.
- **Page 2 (Interactive QA)**: Uses semantic column/value resolution + deterministic whitelisted Pandas execution (`0 eval()/exec()`) to return plain-English answers, column/filter provenance, and responsive charts.
