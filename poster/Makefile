TYPST ?= pixi run typst
SRC   := poster.typ
PDF   := poster.pdf

.PHONY: all watch clean tiles

all: $(PDF)

$(PDF): $(wildcard *.typ) $(wildcard figures/*)
	$(TYPST) compile $(SRC) $(PDF)

# 8 A4 landscape sheets (2 x 4) to print the A1 poster at home
tiles: poster-tiles.pdf

poster-tiles.pdf: tiles.typ $(PDF)
	$(TYPST) compile tiles.typ poster-tiles.pdf

watch:
	$(TYPST) watch $(SRC) $(PDF)

clean:
	rm -f $(PDF) poster-tiles.pdf
