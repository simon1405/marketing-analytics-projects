# Data

`raw/` is gitignored. Fetch the touchpoint log with:

```
python -I scripts/download_data.py
```

## Source

A public multi-touch attribution log, mirrored at
[MatCyt/Markov-Chain](https://github.com/MatCyt/Markov-Chain/blob/231850c7832403b6369ff77f9625faa361daaee2/sample_datasets/campaign_data.csv)
(~45 MB, 650,000 rows).

| column | meaning |
|---|---|
| `cookie` | anonymised user id |
| `time` | ISO-8601 timestamp, `%Y-%m-%dT%H:%M:%SZ` |
| `interaction` | `impression` or `conversion` |
| `conversion` | 1 on the converting row, else 0 |
| `conversion_value` | order value on the converting row, else 0 |
| `channel` | Facebook, Instagram, Online Display, Online Video, Paid Search |

Covers 1–31 July 2018: 240,108 users, 19,613 conversions, $122,529 revenue.

## Licensing

The dataset is third-party material and is **not** redistributed in this
repository — that is why `raw/` is ignored rather than committed. The mirror
above carries no explicit license file, so check the terms with the original
publisher before redistributing it or using it beyond analysis.

## Using your own data

Any CSV with the six columns above works:

```
python -I scripts/run_models.py --data path/to/your.csv --out outputs
```

Channel names are read from the data, so the models are not limited to five
channels — though Shapley enumerates `2**n` coalitions, which becomes the
binding constraint somewhere above roughly 20 channels.
