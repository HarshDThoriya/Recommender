#!/usr/bin/env python3
# Item-based Collaborative Filtering (non-LLM) on MovieLens
# Patched to avoid COO indexing error on some SciPy builds.
#
# Usage:
#   python cf_itemcf_fixed.py --ml_dir /path/to/ml-latest-small --my_ratings my_ratings_seed.csv --topn 20 --k 50

import argparse, os, sys, math, csv, re
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from difflib import get_close_matches

def normalize_title(s):
    s = s.lower()
    s = re.sub(r'\s+', ' ', s)
    s = s.replace('&', 'and')
    return s.strip()

def load_movielens(ml_dir):
    movies = pd.read_csv(os.path.join(ml_dir, "movies.csv"))
    ratings = pd.read_csv(os.path.join(ml_dir, "ratings.csv"))
    title_map = {}
    for _, row in movies.iterrows():
        title_map.setdefault(normalize_title(row['title']), []).append(int(row['movieId']))
    return movies, ratings, title_map

def map_titles_to_ids(titles, movies, title_map):
    all_titles = list(title_map.keys())
    out = []
    for t in titles:
        key = normalize_title(t)
        if key in title_map:
            out.append((t, title_map[key][0], t))
        else:
            cand = get_close_matches(key, all_titles, n=1, cutoff=0.6)
            if cand:
                mtitle = cand[0]
                out.append((t, title_map[mtitle][0], mtitle))
            else:
                out.append((t, None, None))
    return out

def build_user_item_matrix(ratings, movies):
    user_ids = ratings['userId'].unique()
    movie_ids = movies['movieId'].unique()
    u_index = {u:i for i,u in enumerate(user_ids)}
    m_index = {m:i for i,m in enumerate(movie_ids)}
    rows = ratings['userId'].map(u_index).values
    cols = ratings['movieId'].map(m_index).values
    data = ratings['rating'].astype(np.float32).values
    mat = csr_matrix((data, (rows, cols)), shape=(len(user_ids), len(movie_ids)))
    return mat, u_index, m_index, user_ids, movie_ids

def predict_item_based(user_seeds, R, m_index, movie_ids, k=50):
    # Work in ITEM space (rows = items, cols = users)
    X_items = R.T.tocsr().astype(np.float32)   # ensure CSR for row slicing
    # Row-normalize (L2) so cosine similarity becomes dot product
    X = normalize(X_items, norm='l2', axis=1, copy=True)
    X = X.tocsr()  # be explicit (some ops can yield COO)

    n_items = X.shape[0]
    scores = np.zeros(n_items, dtype=np.float32)
    weights = np.zeros(n_items, dtype=np.float32)

    Xt = X.T.tocsr()  # for efficient dot below

    for (mid, r) in user_seeds:
        j = m_index.get(mid, None)
        if j is None:
            continue
        rowj = X.getrow(j)                         # safe CSR row access
        sj = rowj.dot(Xt).toarray().ravel()        # cosine sim with all items

        if k and k > 0 and k < len(sj):
            idx = np.argpartition(-sj, k)[:k]
            mask = np.zeros_like(sj, dtype=bool); mask[idx] = True
            sims = np.where(mask, sj, 0.0)
        else:
            sims = sj

        scores += sims * float(r)
        weights += np.abs(sims)

    denom = np.where(weights > 1e-8, weights, 1.0)
    pred = scores / denom
    return pred

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ml_dir", required=True)
    ap.add_argument("--my_ratings", required=True)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--topn", type=int, default=20)
    ap.add_argument("--exclude_seen", action="store_true")
    ap.add_argument("--include_seen", dest="exclude_seen", action="store_false")
    ap.set_defaults(exclude_seen=True)
    args = ap.parse_args()

    movies, ratings, title_map = load_movielens(args.ml_dir)
    mr = pd.read_csv(args.my_ratings)
    mr['title'] = mr['title'].astype(str); mr['rating'] = mr['rating'].astype(float)

    mapped = map_titles_to_ids(mr['title'].tolist(), movies, title_map)
    not_found = [t for t, mid, _ in mapped if mid is None]
    if not_found:
        print("WARNING: Could not map titles:", not_found, file=sys.stderr)
    seeds = []
    for (orig, mid, mtitle), r in zip(mapped, mr['rating'].tolist()):
        if mid is not None:
            seeds.append((mid, r))
    if not seeds:
        print("No valid seed ratings; abort.", file=sys.stderr); sys.exit(1)

    R, u_index, m_index, user_ids, movie_ids = build_user_item_matrix(ratings, movies)
    pred = predict_item_based(seeds, R, m_index, movie_ids, k=args.k)

    seen_ids = set(mid for mid,_ in seeds)
    order = np.argsort(-pred)
    recs = []
    for idx in order:
        mid = int(movie_ids[idx])
        if args.exclude_seen and mid in seen_ids:
            continue
        title = movies.loc[movies['movieId']==mid, 'title'].values[0]
        score = float(pred[idx])
        if not np.isfinite(score):
            continue
        recs.append((title, mid, score))
        if len(recs) >= args.topn:
            break

    print(f"\n=== Top {args.topn} Item-based CF recommendations ===")
    for rank,(title, mid, score) in enumerate(recs, start=1):
        print(f"{rank:>2d}. {title}  | pred_score={score:.4f}  | movieId={mid}")
    out_path = os.path.join(os.getcwd(), "recommendations_itemcf.csv")
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["rank","title","movieId","pred_score"])
        for i,(title,mid,score) in enumerate(recs, start=1):
            w.writerow([i, title, mid, f"{score:.6f}"])
    print("\nSaved:", out_path)

if __name__ == "__main__":
    main()
