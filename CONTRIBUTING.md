# Contributing

Contributions that improve correctness, reproducibility, or documentation are
welcome.

Before opening a pull request:

1. Keep paper-reported results separate from locally measured results.
2. Include a source for every new claim or number.
3. Do not add publisher PDFs, restricted datasets, or model weights without
   explicit redistribution permission.
4. Run `python -m unittest discover -s tests -v`.
5. Describe any architecture choice that is an interpretation of the paper
   rather than a documented detail.

For substantial new features, open an issue describing the dataset, runtime,
and evidence format first.
