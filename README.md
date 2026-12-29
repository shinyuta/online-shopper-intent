<p align="center">
  <img src="docs/banner.svg" alt="Online Shopper Intent" width="100%">
</p>

<p align="center">
  <img src="docs/badge-python.svg" alt="Python 3.12 or newer" height="32">
  <img src="docs/badge-pytorch.svg" alt="PyTorch" height="32">
  <img src="docs/badge-scikit-learn.svg" alt="scikit-learn" height="32">
  <a href="LICENSE"><img src="docs/badge-license.svg" alt="MIT License" height="32"></a>
</p>

A neural network and a logistic regression model that predict whether an online shopping session will end in a purchase, using 12,205 sessions from one store.

It was my final project for CSCI 4521: Applied Machine Learning at the University of Minnesota, fall 2026.

[Notebook](notebooks/online_shopper_intent.ipynb) · [Report](docs/report.pdf) · [Poster](docs/poster.pdf)

## Results

Scores are for the buyer class on 1,831 held-out sessions, 286 of which ended in a purchase.

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|
| Neural network (MLP) | 0.613 | 0.710 | **0.658** | **0.719** | 0.918 |
| Logistic regression (LogReg) | 0.661 | 0.594 | 0.626 | 0.660 | 0.901 |
| Neural network, no PageValues | 0.302 | 0.570 | 0.395 | 0.326 | 0.753 |
| Logistic regression, no PageValues | 0.288 | 0.524 | 0.372 | 0.327 | 0.741 |

The neural network found 203 of the 286 buyers and logistic regression found 170. The network also flagged more sessions by mistake, 128 against 87. It beat logistic regression with all five random seeds I tried.

Both models depend heavily on `PageValues`, a Google Analytics metric based on a store's past sales. Without it, their PR-AUC drops to about twice the 0.16 you'd get by guessing at random.

I left accuracy out of the table because always predicting "no purchase" is 84.4% accurate and finds no buyers.

![F1, PR-AUC and ROC-AUC for both models, with all features and without PageValues](docs/pagevalues.svg)

![Precision-recall curves for both models, with and without PageValues](docs/precision-recall.svg)

## How it works

1. Remove 125 duplicate sessions, so the same one can't be in both the training and test sets.
2. Split the rest 70/15/15 into training, validation and test sets with the same share of buyers in each.
3. One-hot encode the categories and scale the numbers, both fitted on the training set only.
4. Tune both models on validation PR-AUC. The network has 16 combinations of layer size, learning rate, dropout and class weight.
5. Pick each model's cutoff on the validation set, then score it on the test set.
6. Repeat without `PageValues`, then retrain the network with five seeds.

The best network has two hidden layers of 64 and 32 units with ReLU and dropout.

## Run it

Needs Python 3.12 or newer.

```bash
git clone https://github.com/shinyuta/online-shopper-intent.git
cd online-shopper-intent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`.

Open the notebook and run all cells:

```bash
jupyter lab notebooks/online_shopper_intent.ipynb
```

Or run it from the terminal:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/online_shopper_intent.ipynb
```

It takes a few minutes on a laptop or desktop CPU, and rewrites `figures/` and `results/`. Scores can differ slightly on other hardware or package versions.

## Files

| Path | Contents |
|---|---|
| [`notebooks/`](notebooks) | The full analysis |
| [`data/`](data) | The dataset and its source |
| [`figures/`](figures) | Charts made by the notebook |
| [`results/`](results) | Test scores, tuning results and seed runs |
| [`docs/`](docs) | Report, poster and README images |

## Limitations

- The data is from one store over one year, so the results may not hold for other sites or seasons.
- I used a single train, validation and test split. The seed runs cover randomness in training, not in the split.
- `PageValues` needs a store's own sales history. A new store would get results closer to the models without it.

## Built with

Python, PyTorch, scikit-learn, pandas, Matplotlib and seaborn.

## Credits

The [dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) is by C. O. Sakar and Y. Kastro, from the UCI Machine Learning Repository, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The methods draw on slides and notebooks from CSCI 4521. Full references are in the [report](docs/report.pdf).

## License

The code is under the [MIT License](LICENSE). The dataset keeps its own license.
