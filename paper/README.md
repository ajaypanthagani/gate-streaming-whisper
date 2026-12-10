# Paper: GATE

- `main.tex`: the paper (plain two-column article, 4 pages + references).
  `main.pdf`: the built paper.
- `refs.bib`: bibliography.
- Numbers: every number in the text comes from a script output or from
  `PLAN.md` (development experiments, labelled as such in the paper):
  - Tables 1-2: `scripts/paper_numbers.py` -> `numbers.json`;
    `scripts/ablation_numbers.py` -> `ablation_numbers.json`;
    `scripts/holm_family.py` -> `holm10.json`
  - Table 3: `scripts/simul_numbers.py` -> `simul_numbers.json`
  - Table 4: `scripts/ami_numbers.py` -> `results/ami_numbers.json`
  - Section 8 noise test: `scripts/explore/gap_cut_noise.py` -> `results/gap-cut-noise.log`
- `figs/`: figures from `scripts/paper_numbers.py` (not used in the current
  version, for space).

Build with [tectonic](https://tectonic-typesetting.github.io) (fetches TeX
packages on first use):

    tectonic -X compile main.tex

or upload this folder to Overleaf. The arXiv source package (comments
stripped, bibliography inlined) is built by `scripts/make_arxiv.py`.
