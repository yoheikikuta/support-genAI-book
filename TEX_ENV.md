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

## Updating the errata PDF on `main`

Start after the corrections to [errata.md](./errata.md) have landed on
`main`. The LaTeX source is maintained by hand on `tex-env`. Only the
root-level [errata.pdf](./errata.pdf) is published back to `main`.

### 1. Check the changes and merge `main` into `tex-env`

Run the commands from the repository root. Start with a clean working
tree and no unpublished commits on either branch. Review the Markdown
diff **before** the merge so you can see every correction since the last
PDF update.

```sh
git status --short
git fetch origin main tex-env
git switch main
git merge --ff-only origin/main
git switch tex-env
git merge --ff-only origin/tex-env
git diff HEAD main -- errata.md
git merge --no-commit --no-ff main
git status --short
```

If the root PDF conflicts, leave it unresolved until the build below.
Resolve any source conflicts before building.

### 2. Update the source, build and review

Apply the Markdown changes to [src/errata.tex](./src/errata.tex). Match
the section, row order, formulas, printing information and attribution.
Check the existing entries against the published PDF as well, since
earlier edits may have been made only on `main`.

Force a fresh build with `-B`. A checkout or merge can give the old PDF
the same timestamp as the edited source, causing `make pdf` to skip it.
The build overwrites a file that `main` already tracks under `build/`.
After verifying the copy, restore that intermediate file from the index
so the update affects only the root PDF.

```sh
make -B pdf
cmp build/errata/errata.pdf errata.pdf
git restore --worktree -- build/errata/errata.pdf
```

Open the root PDF and compare the entries with `errata.md`. Check formulas,
links, headings and page numbers on every page. Stage the rebuilt PDF to
resolve any PDF conflict, then review the merge and commit it.

```sh
git add -- src/errata.tex errata.pdf
git diff --cached --check
git diff --cached --exit-code main -- errata.md build/errata/errata.pdf
git diff --cached --stat
git diff --cached -- src/errata.tex
git commit -m "Update errata PDF with latest corrections"
```

### 3. Publish the root PDF and synchronize the branches

Copy the committed PDF to `main`. Confirm that the staged diff contains
only `errata.pdf` before committing.

```sh
git switch main
git restore --source=tex-env -- errata.pdf
git add -- errata.pdf
git diff --cached --stat
git commit -m "Update errata PDF"
```

Merge this PDF-only commit back into `tex-env` to keep it up to date
without rewriting published history. The Markdown and both PDF paths
must match, and the first count below (commits unique to `main`) must
be zero.

```sh
git switch tex-env
git merge --no-edit main
git diff --exit-code main tex-env -- errata.md errata.pdf build/errata/errata.pdf
git rev-list --left-right --count main...tex-env
git diff --name-status main tex-env
```

Once the remaining differences are confined to the LaTeX environment,
push both branches together. If either remote branch has advanced, fetch
and review the new commits before retrying.

```sh
git push --atomic origin tex-env main
git switch main
git status --short --branch
```
