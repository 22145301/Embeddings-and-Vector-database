# -*- coding: utf-8 -*-
"""训练 Word2Vec 模型，并输出几个相似度示例。"""

import multiprocessing
import os
from pathlib import Path

from gensim.models import word2vec

BASE_DIR = Path(__file__).resolve().parent
SEGMENT_FOLDER = BASE_DIR / "journey_to_the_west" / "segment"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "word2Vec.model"


def main() -> None:
    if not SEGMENT_FOLDER.exists():
        raise FileNotFoundError(f"找不到分词目录: {SEGMENT_FOLDER}")

    sentences = word2vec.PathLineSentences(str(SEGMENT_FOLDER))

    model = word2vec.Word2Vec(sentences, vector_size=100, window=3, min_count=1)
    print(model.wv.similarity("孙悟空", "猪八戒"))
    print(model.wv.similarity("孙悟空", "孙行者"))
    print(model.wv.most_similar(positive=["孙悟空", "唐僧"], negative=["孙行者"]))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model2 = word2vec.Word2Vec(
        sentences,
        vector_size=128,
        window=5,
        min_count=5,
        workers=multiprocessing.cpu_count(),
    )
    model2.save(str(MODEL_PATH))
    print(model2.wv.similarity("孙悟空", "猪八戒"))
    print(model2.wv.similarity("孙悟空", "孙行者"))
    print(model2.wv.most_similar(positive=["孙悟空", "唐僧"], negative=["孙行者"]))


if __name__ == "__main__":
    main()
