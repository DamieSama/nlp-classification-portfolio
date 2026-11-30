# NLP text-classification experiments

An individual NLP coursework project comparing logistic regression, a linear-kernel SVM and a 1D CNN. This public snapshot includes the authored report with its institutional cover and administrative sheet removed, along with the model source and aggregate output tables.

## Contents

- `src/LR.py`, `src/SVM.py`, `src/CNN.py`: model and text-preprocessing implementations.
- `results/`: aggregate precision, recall and F1 tables from the historical coursework run.
- `report.pdf`: 55-page report copy; its original printed page numbering starts at page 3 because the two front sheets were removed.

## Data and evidence boundary

The BBC, iPhone-review and MBTI text corpora are not included; no post or review text is redistributed. The reported outputs are historical and were not reproduced. The CNN tokenizer was fitted before the train/test split, and the test set was reused for early stopping, so its scores are not strict independent-test estimates.

No project-wide license is asserted for course materials or third-party datasets.
