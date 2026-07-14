import os

import faiss
import numpy as np
from openai import OpenAI


def build_client() -> OpenAI:
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise EnvironmentError("未设置环境变量 DASHSCOPE_API_KEY")
    return OpenAI(
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )


def embed_text(client: OpenAI, text: str, dimensions: int = 1024):
    completion = client.embeddings.create(
        model="text-embedding-v4",
        input=text,
        dimensions=dimensions,
        encoding_format="float",
    )
    return completion.data[0].embedding


def main() -> None:
    client = build_client()

    documents = [
        {
            "id": "doc1",
            "text": "迪士尼乐园的门票一经售出，原则上不予退换。但在特殊情况下，如恶劣天气导致园区关闭，可在官方指引下进行改期或退款。",
            "metadata": {"source": "official_faq_v1.pdf", "category": "退票政策", "author": "Admin"},
        },
        {
            "id": "doc2",
            "text": "购买“奇妙年卡”的用户，可以享受一年内多次入园的特权，并且在餐饮和购物时有折扣。",
            "metadata": {"source": "annual_pass_rules.docx", "category": "会员权益", "author": "MarketingDept"},
        },
        {
            "id": "doc3",
            "text": "对于在线购买的迪士尼门票，如果需要退票，必须在票面日期前48小时通过原购买渠道提交申请，并可能收取手续费。",
            "metadata": {"source": "online_policy.html", "category": "退票政策", "author": "E-commerceTeam"},
        },
        {
            "id": "doc4",
            "text": "园区内的“加勒比海盗”项目因年度维护，将于下周暂停开放。",
            "metadata": {"source": "maintenance_notice.txt", "category": "园区公告", "author": "OpsDept"},
        },
    ]

    metadata_store = []
    vectors_list = []
    vector_ids = []

    print("正在为文档生成向量...")
    for i, doc in enumerate(documents):
        try:
            vector = embed_text(client, doc["text"])
            vectors_list.append(vector)
            metadata_store.append(doc)
            vector_ids.append(i)
            print(f"  - 已处理文档 {i + 1}/{len(documents)}")
        except Exception as e:
            print(f"处理文档 '{doc['id']}' 时出错: {e}")

    if not vectors_list:
        raise RuntimeError("没有成功生成任何向量，无法继续构建索引")

    vectors_np = np.asarray(vectors_list, dtype="float32")
    vector_ids_np = np.asarray(vector_ids)

    dimension = 1024
    k = 3
    index_flat_l2 = faiss.IndexFlatL2(dimension)
    index = faiss.IndexIDMap(index_flat_l2)
    index.add_with_ids(vectors_np, vector_ids_np)

    print(f"\nFAISS 索引已成功创建，共包含 {index.ntotal} 个向量。")

    query_text = "我想了解一下迪士尼门票的退款流程"
    print(f"\n正在为查询文本生成向量: '{query_text}'")

    try:
        query_vector = np.asarray([embed_text(client, query_text)], dtype="float32")
        distances, retrieved_ids = index.search(query_vector, k)

        print("\n--- 搜索结果 ---")
        for i in range(k):
            doc_id = retrieved_ids[0][i]
            if doc_id == -1:
                print(f"\n排名 {i + 1}: 未找到更多结果。")
                continue

            retrieved_doc = metadata_store[doc_id]
            print(f"\n--- 排名 {i + 1} (相似度得分? 距离: {distances[0][i]:.4f}) ---")
            print(f"ID: {doc_id}")
            print(f"原始文本: {retrieved_doc['text']}")
            print(f"元数据: {retrieved_doc['metadata']}")
    except Exception as e:
        print(f"执行搜索时发生错误: {e}")


if __name__ == "__main__":
    main()
