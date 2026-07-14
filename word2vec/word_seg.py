# -*- coding: utf-8 -*-
"""对 txt 文件进行中文分词，并输出到 segment 目录。"""

from pathlib import Path

import jieba

from utils import files_processing

BASE_DIR = Path(__file__).resolve().parent
SOURCE_FOLDER = BASE_DIR / "journey_to_the_west" / "source"
SEGMENT_FOLDER = BASE_DIR / "journey_to_the_west" / "segment"


def segment_lines(file_list, segment_out_dir, stopwords=None):
    stopwords = set(stopwords or [])
    segment_out_dir = Path(segment_out_dir)
    segment_out_dir.mkdir(parents=True, exist_ok=True)

    for i, file_path in enumerate(file_list):
        file_path = Path(file_path)
        segment_out_name = segment_out_dir / f"segment_{i}.txt"
        with file_path.open("rb") as f:
            raw = f.read()
        try:
            document = raw.decode("utf-8")
        except UnicodeDecodeError:
            document = raw.decode("gb18030", errors="ignore")
        document_cut = jieba.cut(document)
        sentence_segment = [word for word in document_cut if word not in stopwords]
        result = " ".join(sentence_segment).encode("utf-8")
        with segment_out_name.open("wb") as f2:
            f2.write(result)


def main() -> None:
    file_list = files_processing.get_files_list(str(SOURCE_FOLDER), postfix="*.txt")
    segment_lines(file_list, SEGMENT_FOLDER)


if __name__ == "__main__":
    main()
