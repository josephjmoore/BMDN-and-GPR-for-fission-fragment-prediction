# Bayesian mixture density network for fission mass yields

Predicts the mass yield curve of neutron-induced fission, with uncertainties, from the atomic number, mass number and excitation energy of the nucleus.

A Bayesian neural network feeds a mixture density network, and Gaussian process regression then corrects what the smooth Gaussians miss. The final model averages three of these networks.

**[Read the full paper (PDF)](BMDN_for_Yield_Distribution_Prediction.pdf)**

![Predicted mass yields for Np-236, Am-242m and Th-227](Plots.png)

*Predictions for three nuclides the model was not trained on. Points are measurements for Np-236 and Am-242m, and the ENDF/B-VIII.1 evaluation for Th-227.*

## Results

Each of the 30 nuclides was left out of training in turn and then predicted.

| Model | RMSE (percentage yield) |
|---|---|
| Baseline (copy the nearest nuclide) | 0.511 |
| MDN | 0.386 |
| BNN + MDN | 0.370 |
| BNN + MDN + GPR | 0.353 |
| Ensemble of three | 0.350 |

The model is most reliable for nuclides with close neighbours in the training data. Its uncertainties are too small for nuclides at the edges of the data, such as Th-227.

## Running it

```
uv pip install numpy matplotlib scikit-learn torch
uv run read_data.py
uv run BMDN.py
uv run compare.py
```

| File | What it does |
|---|---|
| `read_data.py` | Reads the ENDF files and mass table, and saves `yield_curves.npz` |
| `baseline_score.py` | Scores copying the nearest nuclide |
| `MDN.py`, `BNN.py`, `GPR.py` | The three parts of the model |
| `BMDN.py` | The full model, its uncertainties and the leave-one-out test |
| `compare.py` | Compares predictions with measured yields |
| `plot_th227.py` | Plots the Th-227 prediction |
| `model_comparison.py` | Makes the results table and the training length test |

## Data

- Fission yields: ENDF/B-VIII.1
- Atomic masses: AME2020
- Measured yields: EXFOR entries 12919 (Np-236) and 13295 (Am-242m)
