IMG = ../src/lumacryst/help/images
FIGS = figures/pipeline.png figures/adsorption.png figures/polyhedra.png \
       figures/grains.png figures/phonons.png figures/stacking_faults.png \
       figures/step_paths.png figures/srtio3_pathtraced.jpg figures/nanoparticle_pathtraced.jpg

main.pdf: main.tex refs.bib figures/architecture.pdf $(FIGS)
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

figures/architecture.pdf: figures/architecture.tex
	cd figures && pdflatex -interaction=nonstopmode -halt-on-error architecture.tex

figures/%.png: $(IMG)/%.png
	cp $< $@
figures/%.png: $(IMG)/gallery/%.png
	cp $< $@
figures/%.jpg: $(IMG)/gallery/%.jpg
	cp $< $@

figures: $(FIGS)

clean:
	latexmk -C main.tex
	rm -f figures/*.aux figures/*.log $(FIGS)

.PHONY: figures clean
