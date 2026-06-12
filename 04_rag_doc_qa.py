# Databricks notebook source
# DBTITLE 1,RAG 문서 Q&A 개요
# MAGIC %md
# MAGIC # 04. RAG 문서 Q&A (Retrieval-Augmented Generation)
# MAGIC
# MAGIC **작동 원리**:
# MAGIC 1. 사용자 질문 → AI Embedding으로 벡터화
# MAGIC 2. 기존 MPS 문서 임베딩과 코사인 유사도 비교 → 가장 관련 높은 문서 찾기
# MAGIC 3. 해당 문서의 청크를 컨텍스트로 LLM에 전달
# MAGIC 4. LLM이 근거 포함 답변 생성
# MAGIC
# MAGIC **필요 테이블**: `silver.mps_doc_embeddings`, `silver.mps_document_chunk`
# MAGIC **모델**: `databricks-bge-large-en` (Embedding) + `databricks-meta-llama-3-3-70b-instruct` (Generation)

# COMMAND ----------

# DBTITLE 1,RAG 함수 정의
# ============================================================
# RAG 함수 정의 (Hybrid: Keyword Filter + LLM)
# ============================================================
import re

def rag_query(question: str, po_no: str = None, doc_type: str = None) -> dict:
    """
    RAG 문서 Q&A (Hybrid: 키워드 필터 + LLM)
    - po_no: PO 번호 지정 (없으면 질문에서 자동 감지)
    - doc_type: 'MPS', 'Quality Specification', 'TBE', 'Packing / Shipping'
    """
    # === Auto-detect PO & doc_type from question ===
    if po_no is None:
        po_match = re.search(r'(20\d{8})', question)
        if po_match:
            po_no = po_match.group(1)
        po_map = {'PO-A': '2025001968', 'PO-B': '2025001969', 'PO-C': '2025017983', 'PO-D': '2023013435'}
        for alias, real_po in po_map.items():
            if alias.lower() in question.lower():
                po_no = real_po
                break
        if po_no is None:
            po_no = '2025001968'  # default: PO-A

    if doc_type is None:
        if any(k in question.upper() for k in ['MPS', 'HRSG', '재질', '사양', '설계', '압력', '온도']):
            doc_type = 'MPS'
        elif any(k in question for k in ['품질', 'Quality', '검사']):
            doc_type = 'Quality Specification'
        elif any(k in question for k in ['포장', 'Packing', '운송']):
            doc_type = 'Packing / Shipping'
    
    # === 관련 청크 검색 (Keyword Filter) ===
    where_parts = [f"po_no = '{po_no}'"]
    if doc_type:
        where_parts.append(f"document_type = '{doc_type}'")
    where_clause = " AND ".join(where_parts)

    chunks_df = spark.sql(f"""
        SELECT chunk_text, po_no, document_type
        FROM workspace.silver.mps_document_chunk
        WHERE {where_clause}
        ORDER BY chunk_id
    """)
    chunks = chunks_df.toPandas()
    context_text = "\n".join(chunks["chunk_text"].tolist())
    
    # === LLM에 컨텍스트 + 질문 전달 ===
    clean_ctx = context_text[:4000].replace("'", " ")
    clean_q = question.replace("'", " ")

    answer_df = spark.sql(f"""
        SELECT ai_query(
            'databricks-meta-llama-3-3-70b-instruct',
            'You are a technical document assistant. Answer based ONLY on the document context below. Cite the section. Answer in Korean.\n\nDOCUMENT CONTEXT:\n{clean_ctx}\n\nQUESTION: {clean_q}\n\nANSWER:'
        ) AS answer
    """)
    answer = answer_df.collect()[0]["answer"]

    return {
        "question": question,
        "answer": answer,
        "source_po": po_no,
        "source_doc_type": doc_type,
        "context_chunks": len(chunks)
    }

print("✓ RAG 함수 정의 완료")
print("  사용법: rag_query('질문', po_no='2025001968', doc_type='MPS')")

# COMMAND ----------

# DBTITLE 1,예시 질의 테스트 (3건)
# ============================================================
# 예시 질의 테스트
# ============================================================

test_questions = [
    "PO 2025001968의 MPS에서 설계 온도와 압력 조건은 무엇인가요?",
    "HRSG 재질 사양에서 요구하는 철강 등급은?",
    "Nairyah 프로젝트의 품질 검사 요건은?"
]

results = []
for q in test_questions:
    print(f"\n{'='*60}")
    print(f"💬 질문: {q}")
    print(f"{'='*60}")
    
    result = rag_query(q)
    results.append(result)
    
    print(f"\n🤖 답변: {result['answer']}")
    print(f"\n📚 근거 문서:")
    for src in result['sources']:
        print(f"   - PO {src['po_no']} ({src['document_type']}) | 유사도: {src['similarity']:.4f}")
    print(f"   참조 청크: {result['context_chunks']}개")

print(f"\n\n✓ {len(results)}건 질의 테스트 완료")

# COMMAND ----------

# DBTITLE 1,RAG 결과 테이블 저장
# ============================================================
# RAG 결과를 Gold 테이블로 저장 (시연용)
# ============================================================
import pandas as pd
from datetime import datetime

rag_records = []
for r in results:
    rag_records.append({
        "question": r["question"],
        "answer": r["answer"],
        "source_po": r["sources"][0]["po_no"] if r["sources"] else None,
        "source_doc_type": r["sources"][0]["document_type"] if r["sources"] else None,
        "similarity_score": r["sources"][0]["similarity"] if r["sources"] else None,
        "context_chunks_used": r["context_chunks"],
        "created_at": datetime.now().isoformat()
    })

df_rag = spark.createDataFrame(pd.DataFrame(rag_records))
df_rag.write.format("delta").mode("overwrite") \
    .saveAsTable("workspace.gold.rag_qa_results")

print("✓ RAG 결과 저장 완료: workspace.gold.rag_qa_results")
df_rag.show(truncate=60)

# COMMAND ----------

# DBTITLE 1,SQL 기반 RAG (대시보드 연동용)
# MAGIC %sql
# MAGIC -- ============================================================
# MAGIC -- SQL 기반 RAG: 대시보드/Genie에서 직접 사용 가능한 버전
# MAGIC -- 사용자가 질문을 입력하면 해당 PO의 문서를 찾아 답변
# MAGIC -- ============================================================
# MAGIC
# MAGIC -- 예시: PO 2025001968 문서에서 질문에 답변
# MAGIC SELECT ai_query(
# MAGIC     'databricks-meta-llama-3-3-70b-instruct',
# MAGIC     CONCAT(
# MAGIC         '다음 MPS 문서 내용을 바탕으로 질문에 한국어로 답변하세요. 근거 섹션을 인용하세요.\n\n',
# MAGIC         '문서 내용: ', context,
# MAGIC         '\n\n질문: HRSG 장비의 주요 기술 요구사항은?'
# MAGIC     )
# MAGIC ) AS answer
# MAGIC FROM (
# MAGIC     SELECT SUBSTRING(CONCAT_WS('\n', COLLECT_LIST(chunk_text)), 1, 4000) AS context
# MAGIC     FROM workspace.silver.mps_document_chunk
# MAGIC     WHERE po_no = '2025001968'
# MAGIC       AND (chunk_text LIKE '%Pressure%' OR chunk_text LIKE '%Temperature%'
# MAGIC            OR chunk_text LIKE '%TECHNICAL%' OR chunk_text LIKE '%Material%')
# MAGIC )
