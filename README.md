# Movie Recommendation System using HMM, DBN and Kalman Filtering

Course project: Artificial Intelligence and Reasoning (M.Sc. Data Science, SASTRA).

## Dataset (synthetic)
`create_dataset.py` generates `dataset/movies_ratings.csv`: 1000 users, 200 movies (10 genres),
50 ratings per user = 50,000 ratings. Each user has a hidden preferred genre, a rating bias and a
drifting mood; `timestamp` is the order in which the user rated. The data is simulated, not collected
from real viewers.

## Models
| Model | Idea | Uses genre |
|---|---|---|
| HMM | 3 hidden mood states, Baum-Welch in NumPy, filtered state predicts next rating | No |
| DBN | P(rating bucket \| previous bucket, genre affinity) learned by counting | Yes |
| Kalman | per-user rating level, then a per-genre filter started from that level | Yes |
| Hybrid | linear blend of the three, weights fit on the later part of the training data | Yes |

Baselines: global mean, user mean, item popularity, random.

## Evaluation
Time-based split per user: first 35 ratings = training, last 15 = test.
- **Rating error (MAE, RMSE):** each test rating is predicted from the ratings before it.
- **Ranking (Precision@5, Hit Rate@5):** the user's 15 later movies are ranked using only the first 35
  ratings; "liked" means rating >= 4.0. Ties are broken by item popularity. Users with no liked test movie are skipped.
- **Seeds:** the whole experiment is repeated on 5 independently generated datasets (seeds 42-46).

## Run
```
pip install -r requirements.txt
python create_dataset.py
python main.py evaluate              # seed-42 dataset, saves results.csv / results.png
python main.py evaluate --seeds 5    # mean ± std over 5 datasets
python main.py recommend --user 5 --top 5 --model Hybrid
```

## Results (mean ± std over 5 seeds)
| Model | MAE | RMSE | P@5 | Hit@5 |
|---|---|---|---|---|
| Global mean | 0.978 ± 0.004 | 1.186 ± 0.002 | 0.326 ± 0.009 | 0.807 ± 0.018 |
| User mean | 0.953 ± 0.008 | 1.159 ± 0.008 | 0.326 ± 0.009 | 0.807 ± 0.018 |
| HMM | 0.912 ± 0.005 | 1.108 ± 0.004 | 0.326 ± 0.009 | 0.807 ± 0.018 |
| DBN | 0.936 ± 0.004 | 1.136 ± 0.002 | 0.406 ± 0.008 | 0.885 ± 0.014 |
| Kalman | 0.934 ± 0.010 | 1.159 ± 0.011 | 0.410 ± 0.009 | 0.890 ± 0.015 |
| Hybrid | 0.891 ± 0.006 | 1.087 ± 0.005 | 0.411 ± 0.010 | 0.890 ± 0.015 |
| Popularity | - | - | 0.326 ± 0.009 | 0.807 ± 0.018 |
| Random | - | - | 0.324 ± 0.017 | 0.805 ± 0.019 |

## Notes
- The HMM ignores genre, so it cannot rank movies; its ranking falls back to the popularity tie-break.
- Popularity is no better than random because the synthetic data has no item popularity effect.
- DBN and Kalman are not clearly different from each other; the hybrid gives the lowest rating error.
- Results come from simulated data built around genre preference and mood drift.
