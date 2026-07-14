import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

pd.options.display.max_columns = 30
plt.rcParams["font.sans-serif"] = ["SimHei"]

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Seattle_Hotels.csv"

ENGLISH_STOPWORDS = {
    "i",
    "me",
    "my",
    "myself",
    "we",
    "our",
    "ours",
    "ourselves",
    "you",
    "you're",
    "you've",
    "you'll",
    "you'd",
    "your",
    "yours",
    "yourself",
    "yourselves",
    "he",
    "him",
    "his",
    "himself",
    "she",
    "she's",
    "her",
    "hers",
    "herself",
    "it",
    "it's",
    "its",
    "itself",
    "they",
    "them",
    "their",
    "theirs",
    "themselves",
    "what",
    "which",
    "who",
    "whom",
    "this",
    "that",
    "that'll",
    "these",
    "those",
    "am",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "having",
    "do",
    "does",
    "did",
    "doing",
    "a",
    "an",
    "the",
    "and",
    "but",
    "if",
    "or",
    "because",
    "as",
    "until",
    "while",
    "of",
    "at",
    "by",
    "for",
    "with",
    "about",
    "against",
    "between",
    "into",
    "through",
    "during",
    "before",
    "after",
    "above",
    "below",
    "to",
    "from",
    "up",
    "down",
    "in",
    "out",
    "on",
    "off",
    "over",
    "under",
    "again",
    "further",
    "then",
    "once",
    "here",
    "there",
    "when",
    "where",
    "why",
    "how",
    "all",
    "any",
    "both",
    "each",
    "few",
    "more",
    "most",
    "other",
    "some",
    "such",
    "no",
    "nor",
    "not",
    "only",
    "own",
    "same",
    "so",
    "than",
    "too",
    "very",
    "s",
    "t",
    "can",
    "will",
    "just",
    "don",
    "don't",
    "should",
    "should've",
    "now",
    "d",
    "ll",
    "m",
    "o",
    "re",
    "ve",
    "y",
    "ain",
    "aren",
    "aren't",
    "couldn",
    "couldn't",
    "didn",
    "didn't",
    "doesn",
    "doesn't",
    "hadn",
    "hadn't",
    "hasn",
    "hasn't",
    "haven",
    "haven't",
    "isn",
    "isn't",
    "ma",
    "mightn",
    "mightn't",
    "mustn",
    "mustn't",
    "needn",
    "needn't",
    "shan",
    "shan't",
    "shouldn",
    "shouldn't",
    "wasn",
    "wasn't",
    "weren",
    "weren't",
    "won",
    "won't",
    "wouldn",
    "wouldn't",
}


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"找不到数据文件: {path}")
    return pd.read_csv(path, encoding="latin-1")


def print_description(df: pd.DataFrame, index: int) -> None:
    if index not in df.index:
        print(f"索引 {index} 不存在")
        return
    example = df.loc[index, ["desc", "name"]].values
    if len(example) > 0:
        print(example[0])
        print("Name:", example[1])


def get_top_n_words(corpus, n: int = 1, k: int | None = None):
    vectorizer = CountVectorizer(ngram_range=(n, n), stop_words=list(ENGLISH_STOPWORDS))
    bag_of_words = vectorizer.fit_transform(corpus)
    sum_words = bag_of_words.sum(axis=0)
    words_freq = [(word, sum_words[0, idx]) for word, idx in vectorizer.vocabulary_.items()]
    words_freq.sort(key=lambda item: item[1], reverse=True)
    return words_freq[:k]


REPLACE_BY_SPACE_RE = re.compile(r"[/(){}\[\]\|@,;]")
BAD_SYMBOLS_RE = re.compile(r"[^0-9a-z #+_]")
STOPWORDS = ENGLISH_STOPWORDS


def clean_text(text) -> str:
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = REPLACE_BY_SPACE_RE.sub(" ", text)
    text = BAD_SYMBOLS_RE.sub("", text)
    return " ".join(word for word in text.split() if word not in STOPWORDS)


def recommendations(name, df: pd.DataFrame, cosine_similarities):
    if name not in df.index:
        raise ValueError(f"未找到酒店名称: {name}")

    indices = pd.Series(df.index)
    idx = indices[indices == name].index[0]
    score_series = pd.Series(cosine_similarities[idx]).sort_values(ascending=False)
    top_10_indexes = list(score_series.iloc[1:11].index)
    return [list(df.index)[i] for i in top_10_indexes]


def main() -> None:
    df = load_data(DATA_PATH)
    print(df.head())
    print("数据集中酒店个数:", len(df))

    print("第 10 个酒店的描述：")
    print_description(df, 10)

    common_words = get_top_n_words(df["desc"].fillna(""), n=3, k=20)
    df1 = pd.DataFrame(common_words, columns=["desc", "count"])
    df1.groupby("desc").sum()["count"].sort_values().plot(
        kind="barh", title="去掉停用词后，酒店描述中的Top20词组"
    )
    plt.show()

    df["desc_clean"] = df["desc"].apply(clean_text)
    df = df.copy()
    df.set_index("name", inplace=True)

    tf = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 3),
        min_df=0.01,
        stop_words=list(ENGLISH_STOPWORDS),
    )
    tfidf_matrix = tf.fit_transform(df["desc_clean"])
    print("TFIDF feature names:")
    print(len(tf.get_feature_names_out()))

    cosine_similarities = linear_kernel(tfidf_matrix, tfidf_matrix)
    print(cosine_similarities.shape)

    print(recommendations("Hilton Seattle Airport & Conference Center", df, cosine_similarities))
    print(recommendations("The Bacon Mansion Bed and Breakfast", df, cosine_similarities))


if __name__ == "__main__":
    main()
