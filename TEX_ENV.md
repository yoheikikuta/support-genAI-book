# LaTeX PDF build environment

This branch keeps the LaTeX source and Tectonic build metadata for generating
the errata PDF.

## Tooling

- Tectonic: 0.16.9
- Build bundle: `https://data1.fullyjustified.net/tlextras-2022.0r0.tar`
- Main Japanese font: `Hiragino Mincho ProN`
- Code font: `Menlo`

The fonts above are macOS system fonts. Tectonic may warn that it accesses
absolute system font paths; this is expected for this local build setup.

## Build

Build and copy the PDF to the repository root:

```sh
make pdf
```

This target uses the Tectonic project config:

```sh
tectonic -X build
```

The standalone command also works, but writes the PDF next to the source file:

```sh
tectonic src/errata.tex
```
