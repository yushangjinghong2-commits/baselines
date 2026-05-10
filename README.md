# Baselines Data

This repository stores filtered data files used for baseline evaluation.

## Prot2Text-V2 PFUD subset

Path: `Prot2Text-V2/data/`

- `all.csv`: merged PFUD `valid` + `test` rows that are present in the original Prot2Text data.
- `eval.csv`: PFUD `valid` rows matched in the original Prot2Text data.
- `test.csv`: PFUD `test` rows matched in the original Prot2Text data.
- `pfud_all.csv`: same matched rows as `all.csv`, with an extra `pfud_split` column.

The original PFUD accession field was normalized from values such as
`afdb_accesion_Q9YH05` to `Q9YH05` before matching against Prot2Text
`AlphaFoldDB`.
