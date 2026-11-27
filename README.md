# ssimfloor

[![CI](https://github.com/SlateGitOrg/ssimfloor/actions/workflows/ci.yml/badge.svg)](https://github.com/SlateGitOrg/ssimfloor/actions/workflows/ci.yml)

![ssimfloor](assets/hero.png)

ssimfloor recompresses product photos to JPEG or WebP at the lowest quality whose structural
similarity (SSIM) to the prepared source stays at or above a floor you choose. It bisects the
integer quality setting per image, guards against non-monotone quality curves, picks the smaller
of the candidate formats, strips metadata, and records every choice in a manifest so unchanged
files are skipped on the next run. The built-in test images are synthetic.

## The problem

A retailer publishes thousands of product photos under a page-weight budget. One global JPEG
quality wastes bytes on flat studio shots while smearing fabric texture and small label text, and
phone-shot images still carry GPS EXIF and a rotation flag. Batch tools pick quality blindly and
nobody can say how much quality was given up. ssimfloor makes the floor explicit: every output
has a recorded SSIM at or above it, or is flagged `FLOOR_UNREACHABLE` and its prepared pixels are kept losslessly as PNG.

## How it works

```mermaid
flowchart LR
    A[Source images] --> B[prep<br/>orientation, metadata, alpha, resize]
    B --> C[search per encoder<br/>guarded bisection]
    C --> D[SSIM on BT.601 luma<br/>11x11 Gaussian window]
    D --> C
    C --> E[smallest passing format]
    E --> F[Output tree]
    E --> G[Manifest<br/>sha256 + settings hash]
    G --> H[Budget report]
```

* `ssim`: mean SSIM and SSIM map per Wang et al. (2004), computed with a separable Gaussian
  filter in NumPy (window 11, sigma 1.5, K1 0.01, K2 0.03, L 255, valid borders).
* `encode`: Pillow JPEG (optimised, progressive, 4:2:0 or 4:4:4) and lossy WebP behind one
  `encode`/`decode` interface.
* `search`: tries `q_min` first (if it passes nothing cheaper exists, one encode), then bisects
  integer quality in `[q_min, q_max]`. A guard then checks the two qualities below the answer; if
  one passes it keeps walking down. Two far probes (mid-bracket and `q_min`) always run, however
  many encodes the bisection used. Any violation triggers a linear scan of the bracket. When even
  `q_max` misses the floor the result is `FLOOR_UNREACHABLE`. "Passing" also requires that a
  white backdrop stays exactly (255, 255, 255) deep inside (JPEG and WebP, see Design decisions).
* `prep`: EXIF orientation applied, all metadata dropped, alpha flattened on white, optional
  Lanczos shrink to a maximum long edge.
* `batch`: sorted folder walk, manifest keyed by source sha256 plus a settings hash, optional
  process pool where only the parent writes files, so output does not depend on scheduling.
* `budget`: bytes per top-level folder before and after, images over a byte cap, quality histogram.
* `synth`: seeded generator for the test images (seed 3).

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
ssimfloor demo
python -c "from pathlib import Path; from ssimfloor.synth import write_set; write_set(Path('photos'))"
ssimfloor run photos optimized --floor 0.985 --formats jpeg,webp --workers 4
ssimfloor report optimized --cap 150000
ssimfloor probe photos/fabric_00.png --format jpeg --step 5
pytest -q
```

The `python -c` line writes the 18 synthetic images into `photos/`; point `run` and `probe` at
your own folder and files instead.

`--max-edge N` shrinks the long edge before searching. `--q-min` and `--q-max` set the search
range (default 30 to 95). Formats are `jpeg`, `jpeg444` and `webp`.

## Example output

`ssimfloor demo` writes the 18 synthetic files to a temporary folder, runs the batch at floor 0.985
with JPEG and WebP candidates, and compares with fixed quality 85 on the same prepared images:

```text
            Synthetic set, floor 0.985, jpeg+webp            
┏━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━┓
┃ class    ┃ images ┃ q85 KB ┃ after KB ┃ mean q ┃ min ssim ┃
┡━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━┩
│ flat     │      4 │   12.2 │      2.8 │   42.5 │   0.9945 │
│ fabric   │      4 │   77.9 │     96.7 │   87.2 │   0.9851 │
│ text     │      4 │   57.0 │     23.8 │   30.0 │   0.9898 │
│ gradient │      4 │    9.4 │      1.4 │   30.0 │   0.9901 │
│ exif     │      1 │    6.6 │     13.4 │   94.0 │   0.9868 │
│ rgba     │      1 │    3.4 │      1.5 │   86.0 │   0.9993 │
│ total    │     18 │  166.6 │    139.6 │        │          │
└──────────┴────────┴────────┴──────────┴────────┴──────────┘
total bytes 142,998 vs 170,611 at fixed quality 85
```

Text and gradient images sit at the lowest allowed quality (30) and still clear the floor, flat
shots sit higher because their white backdrop has to decode exactly white;
fabric needs the top of the range and ends up larger than at quality 85, which is the cost of
holding its SSIM at 0.985. The demo then prints the JPEG curve for one fabric image
(`ssimfloor probe` prints the same table for any file):

```text
         fabric_00.png: jpeg curve         
┏━━━━━━━━━┳━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━━┓
┃ quality ┃  bytes ┃   ssim ┃ floor 0.985 ┃
┡━━━━━━━━━╇━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━━┩
│      30 │  4,441 │ 0.4885 │             │
...
│      85 │ 20,066 │ 0.9402 │             │
│      90 │ 24,982 │ 0.9698 │             │
│      95 │ 34,353 │ 0.9917 │          ok │
└─────────┴────────┴────────┴─────────────┘
bisection stops at quality 94
```

And `ssimfloor probe fabric_00.png` ends with the exact crossing:

```text
floor crossed at quality 94: 31,723 bytes, ssim 0.9884, 9 encodes
```

## Design decisions

* **SSIM on luma, valid borders.** Pinned by closed-form cases (identical images give 1, flat
  images with means a and b give (2ab + C1)/(a^2 + b^2 + C1)) instead of a second library. The
  price is a map that is 10 pixels smaller than the image in each dimension; images under 11 px
  are rejected.
* **Bisection plus a guard, not bisection alone.** Real JPEG curves wiggle and WebP can too. The
  guard costs 2 to 3 extra encodes on a well-behaved image (a typical image takes 8 or 9; a flat
  one that passes at `q_min` takes 1) and falls back to a linear scan only
  when it sees a violation. A fake encoder with a deliberate dip shows plain bisection returning
  a larger file than the sweep oracle while the guarded search matches it. The guard is a heuristic:
  a violation hidden between probes is not detected.
* **The parent process does all writes.** Workers return bytes; the parent sorts by path before
  writing and building the manifest, so a pool run and a serial run give identical manifests.
* **Manifest key is content, not mtime.** Source sha256 plus a hash of floor, formats, quality range
  and max edge. A changed setting re-runs everything; a touched but identical file is skipped.
* **Floor unreachable keeps the pixels, not the source file.** A recompressed file below the floor
  is never written. The entry is flagged and the prepared pixels (orientation applied, metadata
  dropped, alpha flattened) are written losslessly as `<name>.png`; copying the source bytes would
  have carried GPS and the rotation flag into the output tree.
* **White stays white.** SSIM barely notices a uniform one-level shift, yet a 254 box on a white
  product page is visible. When 10% or more of an image is pure white, the search for every
  format requires every pixel at least 16 px inside the white area to decode to exactly
  (255, 255, 255) as well as meeting the floor. Lossy WebP lands one level off at some qualities
  and exact at others (not monotonically), so it is checked per quality like SSIM and leans on the
  guard. On the synthetic set this changes the flat shots and the RGBA image: with JPEG and WebP
  candidates the RGBA image used to ship as a WebP at quality 30 whose corner decoded as 254; it now
  ships at quality 86 with a pure white corner.
* **Failed and deleted sources.** A file that fails keeps its previous manifest row and its old
  output, and is listed under failures. A source deleted from the source folder is dropped from
  the manifest on the next run, but its output file is left in place and `report` no longer
  counts it; remove such files by hand.
* **Encode counts.** Well-behaved images take at most 9 encodes. An image whose curve wiggles takes
  more (up to 11 on the synthetic set) because the guard walks down and then still runs its far
  probes.

## Testing

75 tests, about 40 s on a laptop. They check SSIM closed forms, symmetry and monotone decay under
noise; the guarded search against an exhaustive quality 30 to 95 sweep on all 16 labelled images
(floor met, within 2% of the smallest qualifying size, at most 9 encodes unless the guard
fires); interior bisection accuracy; the white-backdrop rule for JPEG and WebP; same-stem output collisions; a far-probe pocket that only the
mid-bracket probe finds; the non-monotone fake
encoder; orientation and metadata removal; alpha flattening; manifest skipping; byte-identical
repeat runs; pool versus serial manifests; budget arithmetic and the CLI. Assertions are on
relations and floors, never exact byte counts.

```bash
GITHUB_ACTIONS=true CI=true COLUMNS=80 pytest -q
```

## Project layout

```text
src/ssimfloor/
  ssim.py     SSIM and SSIM map
  encode.py   JPEG and WebP encoders
  search.py   guarded bisection, format selection, sweep oracle
  prep.py     orientation, metadata, alpha, resize
  batch.py    folder walk, manifest, process pool
  budget.py   per-folder bytes, over-cap list, histogram
  synth.py    seeded synthetic product images
  demo.py     demo run behind `ssimfloor demo`
  cli.py      run, probe, report, demo
tests/        75 tests plus non-monotone fake encoder
```

## License

MIT
