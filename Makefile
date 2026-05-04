.PHONY: pdf

pdf: errata.pdf

errata.pdf: src/errata.tex Tectonic.toml
	tectonic -X build
	cp build/errata/errata.pdf errata.pdf
