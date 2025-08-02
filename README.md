# Predicting Calorie Expenditure
Working with data from a [Kaggle competition](https://www.kaggle.com/c/playground-series-s5e5). Looking for which algorithm might be best, and optimal hyperparameters for each algorithm.

## Methods
#### Random Forest
```rf.py```
RF algorithm from scikit-learn. Using only training data and performing cross-validation.

#### XGBoost
```xg.py```
XGBoost algorithm, seeing if performance can be improved

#### Neural Network
```nn.py```
Multilayer perceptron from scikit-learn. Including parameter tuning.

<!-- #### Another Neural Network
```pt.py```
Neural net from PyTorch. Including parameter tuning. -->

## Data
Data can be found on the competition page. In the root directory it sits as:
```data/test.csv```
```data/train.csv```
Each with rows of samples with 9 columns including 1 id and 8 features.