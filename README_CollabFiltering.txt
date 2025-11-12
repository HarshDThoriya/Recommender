Non‑LLM Recommender (Item‑based Collaborative Filtering) — Exact Local Steps
=============================================================================

Prereqs
-------
• Python 3.9+
• pip installable deps
• MovieLens 'ml-latest-small' dataset (movies.csv, ratings.csv)

Steps (Mac/Linux)
-----------------
1) python3 -m venv .venv
2) source .venv/bin/activate
3) pip install pandas numpy scipy scikit-learn
4) Download and unzip MovieLens 'ml-latest-small' (contains movies.csv, ratings.csv)
5) Put these files together in one folder:
     - cf_itemcf.py
     - my_ratings_seed.csv
     - ml-latest-small/ (directory with CSVs)
6) Run:
     python cf_itemcf.py --ml_dir ./ml-latest-small --my_ratings my_ratings_seed.csv --topn 20 --k 50

Steps (Windows PowerShell)
--------------------------
1) py -m venv .venv
2) .\.venv\Scripts\Activate.ps1
3) pip install pandas numpy scipy scikit-learn
4) Download and unzip MovieLens 'ml-latest-small'
5) Place files like above and run:
     py cf_itemcf.py --ml_dir .\ml-latest-small --my_ratings my_ratings_seed.csv --topn 20 --k 50

Outputs
-------
• Terminal will print Top‑N recommendations.
• A CSV 'recommendations_itemcf.csv' will be written in the current folder.

Notes
-----
• You can edit my_ratings_seed.csv (keep 0.5–5.0 scale).
• To include rated items in the output, add --include_seen.
• Increase --k to use more neighbors; increase --topn for more results.
