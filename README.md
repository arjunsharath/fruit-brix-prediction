\# Fruit Brix Prediction Using Multispectral Data



\## Overview



This project investigates the prediction of fruit total soluble solids (TSS), measured in degrees Brix, using multispectral sensor readings and machine learning regression.



The primary study focuses on Guava and Mango. Apple was explored as an additional extension.



\## Dataset



The primary dataset contains:

\- 442 subsample observations

\- 213 physical fruit groups

\- 326 Guava observations

\- 116 Mango observations

\- 18 spectral channels spanning 410 to 940 nm



Multiple subsamples may belong to the same physical fruit. GroupKFold validation was used to prevent related subsamples from appearing in both training and validation folds.



The Apple extension uses provisional physical-fruit grouping because verified fruit identifiers were unavailable.



Original raw datasets are maintained separately and are not included in this repository.



\## Methodology



1\. Dataset inventory and quality assessment

2\. Spectral inspection and exploratory data analysis

3\. Data preparation and fruit-group validation

4\. Baseline regression comparisons

5\. Extra Trees model tuning

6\. Fruit-type and variety investigations

7\. Grouped cross-validation

8\. Residual and error analysis

9\. Controlled modelling experiments



\## Final Model



The selected model is an Extra Trees Regressor using 18 spectral channels, fruit type and variety.



It was trained on all 442 original Guava and Mango observations.



Five-fold GroupKFold validation produced:



| Metric | Result |

|---|---:|

| RMSE | 1.7889 |

| MAE | 1.3496 |

| R-squared | 0.8911 |



These are cross-validation results, not independent test-set results.



The trained model and metadata are stored in `models/`.



\## Repository Structure



\- `experiments/` - 28 numbered research scripts

\- `data/processed/` - Processed datasets and experiment outputs

\- `figures/` - Generated plots

\- `models/` - Final trained model and metadata

\- `notebooks/` - Jupyter notebooks

\- `src/` - Source modules

\- `train\_final\_model.py` - Final model training script

\- `requirements.txt` - Python dependencies



\## Reproducing the Final Model



Install dependencies:



```bash

python -m pip install -r requirements.txt

```



Run from the repository root:



```bash

python train\_final\_model.py

```



The processed dataset required by the training script must be available under `data/processed/`.



\## Limitations



\- Performance applies to known varieties represented in training.

\- Leave-One-Variety-Out evaluation showed weaker generalisation to unseen varieties.

\- Apple grouping is provisional.

\- Spectral outlier flags were treated as diagnostic evidence, not automatic removal criteria.



\## Project Status



The experimental modelling phase is complete. The repository contains the research scripts, processed outputs, visualisations and final trained model.

