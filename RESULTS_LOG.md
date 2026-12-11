
## Update: 5 years of data (2022 to 2026), test = 2026, MAE in ug/m3

| Horizon | Persistence | Ridge | LightGBM |
|---|---|---|---|
| 24 h | 46.2 | 40.9 | 39.7 |
| 48 h | 50.2 | 43.3 | 41.3 |
| 72 h | 51.6 | 44.9 | 44.2 |

- Gap repair on 2026 gaps: linear best up to 3 h; average of linear and neighbour-station model best from 6 h (24 h gap: 25.2 vs 37.0 for linear).
- Model-imputed training gaps gave about 1% lower test MAE; validation does not confirm it.
