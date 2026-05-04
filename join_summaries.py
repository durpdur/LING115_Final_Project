import pandas as pd

df1 = pd.read_csv("output_data/article_summaries_normal.csv")
df2 = pd.read_csv("output_data/article_summaries_thinking.csv")

# row_index,article,summary
joined = df1[["row_index", "article", "summary"]].merge(
    df2[["row_index", "summary"]],
    on="row_index",
    how="inner",
    suffixes=("_normal", "_thinking")
)

joined.to_csv("output_data/article_summaries_joined.csv", index=False)