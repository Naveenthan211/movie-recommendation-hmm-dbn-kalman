# Movie Recommendation System using HMM, DBN and Kalman Filtering

Probabilistic / sequential models for predicting movie ratings and ranking unseen movies.
Course project: Artificial Intelligence and Reasoning (M.Sc. Data Science, SASTRA).

## Dataset (synthetic, large)
`create_dataset.py` generates `dataset/movies_ratings.csv`: **1000 users, 200 movies (10 genres), 50 ratings per user = 50,000 ratings**.
Each user has a hidden preferred genre (rated ~4.3 vs ~3.0 for others), a personal rating bias, and a slowly drifting
"mood" (AR(1)) so preferences change over time. `timestamp` = order in which the user rated.
**The data is simulated, not collected from real viewers - disclose this in the report.**

## Models
| Model | Idea | Uses genre? |
|---|---|---|
| HMM (`hmm_model.py`) | 3 hidden mood states (low/medium/high), Baum-Welch (EM) implemented from scratch in NumPy (learned means ~2.1 / 3.1 / 4.0); filter state from history, predict next rating | No |
| DBN (`dbn_model.py`) | 2-slice network: previous rating bucket + user's genre affinity -> current rating bucket; CPT learned by counting | Yes |
| Kalman (`kalman_model.py`) | User-level rating filter, then a per-genre filter started from that level | Yes |

## Evaluation protocol
Time-based split: first 35 ratings per user = training, last 15 = test (15,000 test ratings).
Walk-forward: a test rating is predicted using only ratings that came *before* it.
Metrics: MAE and RMSE, compared with global-mean and user-mean baselines.

## Run
```
pip install -r requirements.txt
python create_dataset.py
python main.py evaluate
python main.py recommend --user 5 --top 5 --model Kalman
```

## Results (seed 42, 15,000 test ratings)
| Model | MAE | RMSE |
|---|---|---|
| Global mean | 0.983 | 1.189 |
| User mean | 0.942 | 1.146 |
| HMM | 0.907 | 1.102 |
| DBN | 0.938 | 1.137 |
| Kalman | 0.919 | 1.141 |

See `results.csv` / `results.png`.

## Limitations
- Synthetic data; the generator's genre preference and mood drift are exactly what the models exploit.
- The HMM sees only the rating sequence (no genre), so it models mood but cannot rank movies by genre -
  use DBN or Kalman for recommendations.
- Errors are high in absolute terms because the generated ratings are noisy (sd ~1.0).
