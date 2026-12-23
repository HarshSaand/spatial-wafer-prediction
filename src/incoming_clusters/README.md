# Incoming-wafer clusters and data patterns

Data: public BOSCH plasma-etching set (Zenodo 17122442) in `work/public_data/`. 88 wafers, 10 lots, 88 sites (centre excluded).
`process_summaries.csv` holds per-wafer sensor summaries taken from the raw traces.

    python src/incoming_clusters/patterns.py   # main removal patterns and what moves with them
    python src/incoming_clusters/clusters.py   # one model vs one model per incoming-map cluster

Results go to `outputs/data_patterns/`.

Notes
- Clusters use the incoming thickness map only and are fitted on training wafers.
- Scores are R² per wafer, then averaged. Unseen lot means one whole lot held out.
- The unseen-lot gain from per-cluster models was picked after comparing several settings, so treat it as early.
- Pattern links are correlations. They do not show cause.
- 17 of 88 sites switch between two outgoing values partway through some lots. This looks like a measurement or thickness-fitting problem, not yet confirmed. `patterns.py` leaves them out, and `clusters.py` reports scores with and without them (`_steady` columns).
- These are etch results, used as a stand-in. They are not CMP validation.
