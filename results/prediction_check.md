# Checking the predictions for gpt-oss-20b

I committed the predictions in `results/predictions.md` (commit 4ffaa2d) and only
then rated gpt-oss-20b on the same 50 items as the other six systems.

My mean rating: **69.5** on the 0-100 scale (50 items).
Before changing 4 ratings on a second look it was 72.0.

| method | predicted | error | 95% interval | contains my rating |
|---|---|---|---|---|
| harness | 79.4 | +9.9 | - | - |
| isotonic | 43.7 | -25.8 | - | - |
| ridge | 49.6 | -19.9 | - | - |
| model, one factor | 49.4 | -20.1 | [39.0, 60.5] | no |
| model, with content | 57.4 | -12.1 | [19.5, 89.5] | yes |
