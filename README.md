# NFL Big Data Bowl 2027 — University Track entry

<p align="center">
  <a href="https://awesome639.github.io/repos.html"><img src="https://img.shields.io/badge/Repo%20map-13%20public-3D6BFF?style=flat-square" alt="Repo map"></a>
  <a href="https://awesome639.github.io/"><img src="https://img.shields.io/badge/Site-awesome639.github.io-12D6C4?style=flat-square" alt="Site"></a>
  <a href="https://github.com/AWEsome639"><img src="https://img.shields.io/badge/Profile-AWEsome639-2C5BFF?style=flat-square" alt="Profile"></a>
</p>

<p align="center">
  <img src="https://aka.doubaocdn.com/s/3cudxCqHi9" width="100%" alt="俯视抽象球场：细线方格与发光轨迹">
</p>

**One-line finding.** The stopwatch is not the measurement you want: top speed measured by
the Combine's own tracking system predicts in-game top speed more cleanly than the official
40-yard dash time does.

## Reproduce

```bash
pip install -r requirements.txt
# 1. place the nine competition CSVs in ./data  (2.148 GiB, CC BY-NC — not redistributed here)
# 2. run the analysis (CPU only, ~95 s, peak 689 MiB)
#    defaults to ./data and ./phase1_out beside the script;
#    override with NFL_DATA / NFL_OUT if your CSVs live elsewhere
python analysis.py --stage all
# 3. regenerate every figure (figs.py reads the same NFL_DATA / NFL_OUT locations)
python figs.py
```

`analysis.py` builds everything from the nine official CSVs:
inventory → Combine kinematics → separation → statistics → in-game linkage.
`figs.py` reads the tables it writes and regenerates `fig/fig01..fig08` at 300 dpi.

## Headline numbers

| Quantity | Value |
|---|---|
| Main relation (WR acceleration vs separation) | n = 57, r = +0.281, p = 0.040 |
| Leave-one-season-out r | +0.187 to +0.331 |
| Bonferroni across our three tests | **does not survive** (α = 0.0167) |
| Official 40 time → in-game top speed | r = −0.327 (p = .006), n = 73 |
| **Combine tracking top speed → in-game top speed** | **r = +0.297 (p = .013), n = 73** |

## Data notes worth knowing

- `game_tracking` is **18.0%** pre-season/post-season; conditioning on regular season moves
  the 2023 class coefficient from −0.42 to −0.22.
- `player_play.csv` has 314,197 records, not 327,019 — 12,822 `play_description` fields
  contain embedded `\r\r\n`, so `wc -l` overcounts.
- `combine_tracking` contains 32,095 rows of `BALL`; leaving them in reports a 52.7 mph
  "top speed" that no human ran.

## 结论的边界

- **样本不大**：两条相关都只有 57 人或 73 人，多容一个赛季就可能翻向。
- **稳健性有限**：留一赛季 r 落在 +0.187 到 +0.331 之间；三条检验做 Bonferroni 后过不了（α = 0.0167）。所以这是「更干净的测量」，不是「新发现」。
- **不推翻 40 码**：它仍是选材标准。这里只是说，Combine 自家 tracking 系统测的极速，比秒表读数更贴近场上极速。

## License

Code MIT. The competition CSVs are CC BY-NC and are **not** redistributed in this repository.
