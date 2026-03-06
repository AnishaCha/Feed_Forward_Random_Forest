from random import seed
from math import sqrt
import numpy as np
from data_loader import load_csv
from random_forest import evaluate_algorithm, evaluate_algorithm1

seed(2)

filename = "train.csv"
dataset, label_class = load_csv(filename)

a, b = 0, 19

for row in dataset:
    row[b], row[a] = row[a], row[b]

n_folds = 5
max_depth = 10
min_size = 1
sample_size = 1.0
n_trees = 5
n_features = int(sqrt(len(dataset[0]) - 1))

new_dataset = evaluate_algorithm1(dataset, n_folds, max_depth, min_size, sample_size, n_trees, n_features)

join1 = np.array(new_dataset)
join2 = np.array(label_class)

dataset1 = np.column_stack((join2, join1))
dataset = dataset1.tolist()

label = 0

scores = evaluate_algorithm(dataset, n_folds, label, max_depth, min_size, sample_size, n_trees, n_features)

print("Scores:", scores)
print("Mean Accuracy:", sum(scores)/len(scores))