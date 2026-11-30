# NLP text-classification experiments

Individual coursework code for logistic regression, a linear-kernel SVM and a 1D CNN. Original BBC, iPhone-review and MBTI text snapshots and the report are excluded; no post text is redistributed here.

## Contents

`src/` holds the three model implementations. `results/` contains the saved aggregate precision, recall and F1 tables from the historical coursework run. These outputs have not been reproduced, and the model scores are not directly comparable because validation procedures differ.

## Data and reproduction

The input corpora are not included. The CNN tokenizer was fitted before its train/test split, and the test set was reused for early stopping; its figures are not strict independent-test estimates. No project-wide license is asserted for third-party data or course materials.
