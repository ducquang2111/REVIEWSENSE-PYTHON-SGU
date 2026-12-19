#!/bin/sh
# Sinh main.tex từ body.md (cần pandoc), rồi biên dịch bằng XeLaTeX.
pandoc body.md -f markdown-smart -s -o main.tex --shift-heading-level-by=-1 -H header.tex -B cover.tex \
  -V documentclass=article -V papersize=a4 -V fontsize=12pt \
  -V geometry:"top=2.5cm,bottom=2.5cm,left=3cm,right=2cm" -V mainfont="TeX Gyre Termes" \
  -V lang=vi -V linestretch=1.3 -V colorlinks=true -V linkcolor=black -V urlcolor=blue -V toccolor=black \
  --metadata title-meta="Báo cáo ReviewSense"
xelatex -interaction=nonstopmode main.tex && xelatex -interaction=nonstopmode main.tex && xelatex -interaction=nonstopmode main.tex
