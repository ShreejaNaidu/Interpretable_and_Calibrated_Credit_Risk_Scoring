# Dataset

The benchmark uses the UCI Default of Credit Card Clients dataset:

- Dataset page: <https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients>
- Expected local file: `UCI_Credit_Card.csv`
- Expected location: this directory

The CSV is included in this working copy. To prepare another checkout, download
the dataset from the UCI page, review its current terms and citation
requirements, and place the CSV here. Alternatively, pass its path to the
runner with `--data`.

The loader expects the `ID` column, the
`default.payment.next.month` target column, and the dataset's feature columns.
`ID` is excluded from model features and is not used for split generation or
analysis. See the project README for the benchmark's data-validation and
population-shift details.
