# TSARN Paper Draft

This folder contains a full LaTeX draft manuscript aligned with the codebase.

## Compile

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## 中文稿编译

- 中文稿入口：`main_cn.tex`
- 推荐编译方式：XeLaTeX
- 命令示例：`latexmk -xelatex main_cn.tex`

## Files

- `main.tex`: entry point
- `00_abstract.tex`: abstract + keywords
- `01_introduction.tex`: introduction
- `02_related_work.tex`: related work
- `03_preliminaries.tex`: preliminaries + data construction
- `04_proposed_model.tex`: proposed method (TSARN)
- `05_experiments.tex`: experiments (tables contain TODO placeholders)
- `06_conclusion.tex`: conclusion
- `07_appendix.tex`: reproducibility notes
- `refs.bib`: bibliography placeholders

## Notes

- Replace `Author Names Omitted for Review` with actual author list.
- Fill `TODO` results in `05_experiments.tex` after running experiments.
- Add your figure file and set `\ref{fig:tsarn_overview}` in Section 4.
