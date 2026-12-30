META = dict(
    act=6, n=4, year=2010, title="Order matters: NDCG & LambdaRank", tag="DCG/NDCG@k, RankNet & |ΔNDCG| weighting",
    minutes=20, concepts=["ranking"], models="Used in: web search, recommendations, ad auctions",
    brief="""
A search engine does not need to know that a page scores 2.7. It needs the right pages **on top**. That calls for metrics that care about order and position.

- **DCG@k** adds up `(2^rel − 1) / log₂(rank + 1)` over the top `k`. Better items count exponentially more, and lower positions count less.
- **NDCG@k** divides by the best DCG possible for that list, so 1.0 means a perfect order.
- **MRR@k** is `1 / rank` of the first relevant item.

Sorting has no useful gradient, so ranking models learn from **pairs**. **RankNet** pushes the better item of each pair up and the worse one down. **LambdaRank** does the same, but weights each pair by how much NDCG would change if the two items swapped places.

**The data is real, the lists are ours.** We shuffle Portuguese white wines and deal them into tasting flights of 12. The model sees 11 lab measurements and must rank each flight. The grade comes from the tasters' quality score: 5 or lower is 0, 6 is 1, 7 is 2, and 8 or 9 is 3. Each split trains on just 60 flights and tests on 340.
""",
    refs=[],
    reads=[
        dict(t="Burges (2010), From RankNet to LambdaRank to LambdaMART: An Overview", u="https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/"),
        dict(t="Google: Recommendation systems, re-ranking", u="https://developers.google.com/machine-learning/recommendation/dnn/re-ranking"),
        dict(t="Manning, Raghavan & Schütze, Introduction to Information Retrieval, Ch. 8: Evaluation", u="https://nlp.stanford.edu/IR-book/html/htmledition/evaluation-in-information-retrieval-1.html"),
    ],
    hints=[
        "`np.log2(np.arange(n) + 2.0)` gives the discounts for positions 0, 1, 2, … The ideal DCG is `dcg_at_k` of the relevances sorted from high to low.",
        "`rel[:, None] > rel[None, :]` is a matrix whose entry (i, j) says whether i should beat j. The same broadcasting gives `s_i - s_j` and the gain and discount differences.",
        "`|ΔNDCG|` for a pair is `|gain_i − gain_j| · |disc_i − disc_j| / ideal DCG`, where positions at or past `k` have discount 0. Each document's push is its row sum minus its column sum.",
    ],
    predict=[
        dict(id="random_ndcg", q="Shuffle each flight of 12 wines at **random**. What average NDCG@5 does that score?", lo=0.0, hi=100.0, step=1.0, start=20.0, tol=15.0, unit="%"),
        dict(id="lambda_ndcg", q="What average NDCG@5 does your trained **LambdaRank** model reach on held-out flights?", lo=0.0, hi=100.0, step=1.0, start=98.0, tol=15.0, unit="%"),
    ],
    knobs=[dict(id="k", label="NDCG cutoff k", options=[3, 5, 10], default=5)],
    goal="Show that all three trained rankers beat a random order by more than 10 points of NDCG@5 on held-out wine flights.",
    debrief="""
**Know your floor.** A random order already scores **~45%** NDCG@5 and **~61%** NDCG@10, because short lists contain several decent wines wherever you look. An NDCG means little until you compare it with random.

**LambdaRank did not win here.** At `k = 5` it scores **73.8%**, the same as RankNet (**73.8%**), and plain regression on the grade is marginally ahead at **74.4%**. This is a real result, and it makes sense: every wine is judged on one shared quality scale, so predicting the score already gives the right order, and with only 11 linear weights all three methods end up pointing in nearly the same direction.

**When the weighting matters.** Set the knob to `k = 3`: LambdaRank beats RankNet by **0.7 points** (standard error 0.3), because it stops spending capacity on pairs near the bottom. At `k = 10`, where nearly every position counts, it is **0.3 points behind**. Expect bigger gaps in web search, where lists are long, few items are relevant, and scores are not comparable between queries. Pointwise regression suffers there, since it wastes effort on modelling how queries differ from each other.

**Position is everything in the metric.** In a perfectly ranked flight, swapping the best wine with rank 2 costs **7.8** points of NDCG@5. Swapping it with rank 6, just past the cutoff, costs **40**. Swapping ranks 11 and 12 costs nothing. Those numbers are the `|ΔNDCG|` weights in your code.
""",
)
