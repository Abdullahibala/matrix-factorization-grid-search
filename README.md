# Matrix factorization: hyperparameter grid search

A PyTorch matrix factorization recommender (user and item embeddings plus biases) trained on
MovieLens 100K, with a grid search over three hyperparameters to find which ones matter. Homework
for Recommender Systems (Bahçeşehir University).

## Results

Best configuration (lowest test RMSE): **embedding 8, learning rate 0.1, no regularization:
RMSE 1.1844, MAE 0.9356.**

- Learning rate mattered most. At 0.001 and 0.01 the model did not converge in 30 epochs.
- Smaller embeddings did better on this small dataset.
- Regularization did not help, and often made things slightly worse.

All 27 runs are tabulated in [`report.pdf`](report.pdf).

## Method

The search covers 27 configurations:

| Hyperparameter | Values |
|---|---|
| Embedding size | 8, 16, 32 |
| Learning rate (Adam) | 0.001, 0.01, 0.1 |
| L2 regularization (weight decay) | 0.0, 0.001, 0.01 |

Each configuration trains for 30 epochs on a random 80/20 split (`random_state=42`) and is scored
by RMSE and MAE on the test part.

## Run it

1. Download [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) and put `u.data`
   next to the script.
2. Install the dependencies and run the search:

```bash
pip install -r requirements.txt
python mf_grid_search.py
```

## License

Code under the [MIT License](LICENSE). MovieLens 100K is not included; it is provided by GroupLens
under its own terms.
