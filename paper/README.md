# The LumaCryst paper

Draft manuscript for arXiv (physics.comp-ph, cross-listed to cond-mat.mtrl-sci) and then
*Journal of Applied Crystallography*, Computer Programs section.

- `main.tex`, `refs.bib`: the manuscript. Text in red (`\owner{...}`) is for the author to
  fill in or decide; none of it may go to arXiv.
- `figures/architecture.tex`: Fig. 2, compiled on its own to `architecture.pdf`.
- The other figures are the gallery images in `src/lumacryst/help/images/`, copied here by
  `make figures`. They are screen captures and must be replaced by 600 dpi exports before
  submission.

Build:

```bash
cd paper
make
```

Every DOI in `refs.bib` was resolved against Crossref when the draft was written.
