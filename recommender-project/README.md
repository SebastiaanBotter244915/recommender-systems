# TikTok-style recommender

This project gives every user a **ranked top-10 feed of short videos**, built in three stages:
candidate generation → ranking → reordering for diversity. We compare it with a popularity baseline and with
DeepFM, the model used in the Monolith paper. All models are scored with the same time-based evaluation.

> **The data are synthetic.** The results show recommender-system *methodology*, not performance on a real
> platform.

## In short

**Models we trained**
- **Popularity baseline:** the videos that the most users watched at least half of. Everyone gets the same
  list.
- **Model A, three stages:** implicit ALS picks 100 candidates per user. A logistic regression ranks them on
  the user's engagement with each video's category. A diversity rule then allows at most 3 videos per
  category.
- **Model B, DeepFM:** one neural model over user, video and category embeddings, taken from the Monolith
  paper (Liu et al. 2022).

**Evaluation:** one time-based split, with training data up to 16 Oct 2025 and the test period after it. A
video counts as relevant when the user watched at least half of it. Every model is scored on the same 280
test users with NDCG@10, Recall@10, Diversity@10 and Coverage.

**Outcome:** both models beat popularity about 5× (NDCG@10 ≈ 0.11 vs. 0.02), and their scores are a tie. The
diversity rule costs about 9% NDCG@10 and raises Diversity@10 from 0.20 to 0.75.

## Read the report

| # | Document | What it covers |
|---|---|---|
| 1 | [Exploratory data analysis](docs/01_eda.md) | the data, the analyses we ran, the main findings and what counts as a relevant interaction |
| 2 | [Design choices](docs/02_design_choices.md) | four choices made before modelling, each backed by an EDA finding |
| 3 | [Modelling](docs/03_modeling.md) | training setup, the popularity baseline, Model A's three stages, Model B and its paper, hyperparameters |
| 4 | [Results and conclusions](docs/04_conclusions.md) | results table, the effect of reordering, what worked, responsibility, limits of the synthetic data, future work |
| 5 | [ClickClock demo](docs/05_demo.md) | the interactive demo: how to launch it, a walkthrough and what you can change |

## Setup

The project uses Python 3.12 and the packages in [requirements.txt](../requirements.txt), which sits in the
repository root (the folder above this one). From the repository root, with conda:

```bash
conda create -n recommender-systems python=3.12
conda activate recommender-systems
pip install -r requirements.txt
```

In VS Code, pick `recommender-systems` as the notebook kernel.

## How to run

**Notebooks.** Run them in order. Either open each notebook in `notebooks/` and choose *Run All*, or run all
four from inside `recommender-project/`:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb notebooks/02_evaluation_setup.ipynb notebooks/03_model_a.ipynb notebooks/04_model_b.ipynb
```

| Notebook | What it does | Run time (laptop CPU) |
|---|---|---|
| [01_eda](notebooks/01_eda.ipynb) | Explores the data and defines a relevant interaction | ~10 s |
| [02_evaluation_setup](notebooks/02_evaluation_setup.ipynb) | Temporal split, metrics, popularity baseline | ~10 s |
| [03_model_a](notebooks/03_model_a.ipynb) | Tunes, trains and evaluates Model A's three stages | ~30 s |
| [04_model_b](notebooks/04_model_b.ipynb) | Model B (DeepFM) and the final comparison | ~70 s |

Each notebook loads the raw CSVs itself, so you can also run one on its own. Random seeds are fixed, so the
numbers are the same on every run. The notebooks import the shared code from `src/`, so they must run from
inside `notebooks/`. VS Code and `nbconvert` do this by default.

**Demo.** From inside `recommender-project/`:

```bash
cd demo
streamlit run app.py
```

The demo opens at <http://localhost:8501>. [The demo document](docs/05_demo.md) explains what it shows.

## Project structure

| Path | Contents |
|---|---|
| `data/` | the raw data: `users.csv`, `videos.csv`, `interactions.csv` |
| `notebooks/` | the four notebooks, numbered in reading order |
| `src/data.py` | loads the three CSVs and sorts the interactions by time |
| `src/split.py` | relevance rule, temporal split and the test targets per user |
| `src/metrics.py` | NDCG@10, Recall@10, Diversity@10, Coverage and the shared `evaluate()` |
| `src/baselines.py` | popularity baseline |
| `src/model_a.py` | Model A: implicit ALS, logistic-regression ranker and category cap |
| `src/model_b.py` | Model B: DeepFM in PyTorch |
| `demo/` | ClickClock, the Streamlit demo (`app.py`; theme in `.streamlit/config.toml`) |
| `docs/` | the report, in five parts |
| `figures/` | the charts, diagrams and screenshots used in the report |

## References

- Aggarwal, C. C. (2016). *Recommender Systems: The Textbook*. Springer.
- Guo, H., Tang, R., Ye, Y., Li, Z. & He, X. (2017). DeepFM: A factorization-machine based neural network for
  CTR prediction. *IJCAI 2017*.
- Hu, Y., Koren, Y. & Volinsky, C. (2008). Collaborative filtering for implicit feedback datasets. *ICDM 2008*.
- Liu, Z. et al. (2022). Monolith: Real time recommendation system with collisionless embedding table.
  *ORSUM@ACM RecSys 2022*. [PDF in this repository](../research_papers/2209.07663v2.pdf)
- Pariser, E. (2011). *The Filter Bubble*. Penguin Press.
- Study materials, Recommender Systems elective, BUas ADS&AI (Days 1–5). The report cites them as *Day 2 §5*
  and the textbook as *Ch. 3*.

---

[Next: 1 · Exploratory data analysis →](docs/01_eda.md)
