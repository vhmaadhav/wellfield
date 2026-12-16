# Chart specs

All charts are drawn by `python3 launch/charts/make_charts.py`, which reads the raw `.jsonl` files directly (no
numbers are typed in by hand) and writes SVG plus PNG at triple scale (1200 px wide) into `launch/charts/`. Platform for every
chart: **Kaggle T4**. No Modal number appears in any chart.

Design (same for all): white surface; title says what is plotted, subtitle gives units, model and platform; thin
horizontal bars with a square baseline and a 4 px rounded data end; one value label at each bar tip in text ink
(never in the bar colour); hairline grid; sources and `n` printed on the image as a footnote. Colours: blue
`#257de0` = wellfield now, gray `#b5b5b5` = our first run (de-emphasis), orange `#f47230` = full KV measured,
orange 45° hatch = full KV computed, light blue `#84b9f3` = a figure from only 1 or 2 runs. Blue/orange pass the colour-blind check (`dataviz/validate_palette.js`: CVD ΔE
26.6, normal ΔE 35.2); every value is also printed, so colour is never the only channel. Canvas 400 × 300 CSS px
(1200 × 900 PNG); shorter charts crop to content.

## Chart 1: `cache_flat.png` (X post 1, LinkedIn image)

- **Title:** KV cache memory by context length
- **Subtitle:** Nanbeige4.3-3B, fp16-equivalent cache size, one Kaggle T4
- **Form:** grouped horizontal bars, one group per context length, two bars per group (wellfield, full KV).
- **x axis:** GiB, linear, 0 to 180; ticks 0, 50, 100, 150. Reference line at 16 GB (T4 memory).
- **y groups:** 32K, 128K, 1M tokens.

| group | wellfield (measured) | full KV | source (claims.md) |
|---|---|---|---|
| 32K | 400 MiB (934 MiB allocated, printed beside the bar), n=65 | 5.5 GiB measured (5,615 MiB median, n=65) | C12, C18 |
| 128K | 400 MiB, n=30 | 22 GiB, computed, hatched | C12, C19 |
| 1M | 400 MiB, n=4 | 176 GiB, computed, hatched | C12, C19 |

- **Footnote on image:** 934 MiB allocated at every length; `n` per length; full KV at 128K and 1M computed (176
  KiB per token), not run.
- **Raw rows:** `cache.resident_bytes` in `kaggle_res1_32klb/out/r32k_sgf_orb.jsonl`,
  `kaggle_res2_128k/out/r128k_sgf_orb.jsonl`, `kaggle_1m_gaps/out/s1234_qa1_qa2.jsonl`; full KV
  `sgf_main_v1/out/full.jsonl` (`length == 32768`).
- **Why bars on a linear axis:** a log axis hides the point. On a linear axis the 400 MiB bar is a sliver and the
  1M full-KV bar runs off past the T4 line; that contrast is the screenshot.

## Chart 2: `prefill.png` (X post 2)

- **Title:** Time to read a 1M-token document
- **Subtitle:** Prefill wall time, field + recall, fp16, Kaggle T4, median per doc
- **Form:** horizontal bars, one per row. **x axis:** minutes, 0 to 50, ticks every 10.

| row | value | n | source |
|---|---|---|---|
| First 1M run (one T4) | 44 min | 6 | C1 |
| Now (one T4) | 17.4 min | 4 | C2 |
| Now, two T4s (tensor parallel), light blue | 12.3 min | 1 | C3 |

- **Footnote on image:** sources; the two-T4 figure is one run on a dev-seed document.
- **Change from the brief:** the brief asked for prefill tok/s first vs now. Minutes per 1M-token document is the
  same measurement read the way a user feels it, and it is the number post 2 quotes. The tok/s version is chart 2b.

## Chart 2b: `prefill_32k.png` (spare, for replies and LinkedIn carousel)

- **Title:** Prefill speed on a 32K-token document. **x axis:** tok/s, 0 to 1,000 (ticks every 250).

| row | value | n | source |
|---|---|---|---|
| First run | 103 tok/s | 50 | C5 |
| Now | 855 tok/s | 65 | C6 |

## Chart 3: `decode.png` (X post 4)

- **Title:** Decode speed with a 1M-token context
- **Subtitle:** Generation tokens/s inside full 1M-token runs, Kaggle T4, median per doc
- **Form:** horizontal bars. **x axis:** tok/s, 0 to 25, ticks every 5.

| row | value | n | source |
|---|---|---|---|
| First 1M run, fp16 | 7.1 tok/s | 6 | C8 |
| Now, fp16 | 12.5 tok/s | 4 | C9 |
| Now, 4-bit weights (W4A16), light blue | 21.1 tok/s | 2 | C10 |

- **Footnote on image:** W4A16 meaning; only 2 documents measured with W4A16; sources.

## Not made

- A cache-layout diagram for X post 7 (anchor | gist wells | recalled sentences | recent window). Optional;
  `reports/SGF_Report.pdf` has the parts.
