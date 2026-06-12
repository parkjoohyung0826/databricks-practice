# Databricks notebook source
# DBTITLE 1,Scoring 갱신 파이프라인 개요
# MAGIC %md
# MAGIC # 03. Scoring 갱신 파이프라인 (Gold 재계산)
# MAGIC - **트리거**: Job 2 성공 후 자동
# MAGIC - **입력**: `silver.erp_po_line` + `silver.mps_doc_embeddings`
# MAGIC - **출력**: `gold.mps_vector_similarity`, `gold.similar_purchase_score`, `gold.purchase_comparison_result`

# COMMAND ----------

# DBTITLE 1,Step 1: Vector 유사도 재계산
# ============================================================
# Step 1: Vector 유사도 재계산
# Guard: Gold 테이블이 이미 최신이면 스킵
# ============================================================
try:
    gold_count = spark.table("workspace.gold.mps_vector_similarity").count()
    scoring_count = spark.table("workspace.gold.similar_purchase_score").count()
    embed_count = spark.table("workspace.silver.mps_doc_embeddings").count()
    
    if gold_count > 0 and scoring_count > 0 and gold_count >= embed_count:
        print(f"✓ Gold 테이블 이미 최신 (vector_similarity={gold_count}행, scoring={scoring_count}행)")
        print("  신규 Embedding 없음 → 재계산 불필요")
        dbutils.notebook.exit("SKIPPED - Gold tables already up to date")
except:
    print("▶ Gold 테이블 없음 → 생성 진행")
spark.sql("""
CREATE OR REPLACE TABLE workspace.gold.mps_vector_similarity AS
WITH doc_pairs AS (
  SELECT 
    a.po_no AS query_po,
    b.po_no AS candidate_po,
    AGGREGATE(
      TRANSFORM(SEQUENCE(0, SIZE(a.embedding) - 1), i -> a.embedding[i] * b.embedding[i]),
      DOUBLE(0), (acc, x) -> acc + x
    ) / (
      SQRT(AGGREGATE(TRANSFORM(a.embedding, x -> x * x), DOUBLE(0), (acc, x) -> acc + x)) *
      SQRT(AGGREGATE(TRANSFORM(b.embedding, x -> x * x), DOUBLE(0), (acc, x) -> acc + x))
    ) AS cosine_similarity
  FROM workspace.silver.mps_doc_embeddings a
  CROSS JOIN workspace.silver.mps_doc_embeddings b
  WHERE a.po_no != b.po_no
)
SELECT 
  query_po,
  candidate_po,
  ROUND(AVG(cosine_similarity), 4) AS avg_cosine,
  ROUND(MAX(cosine_similarity), 4) AS max_cosine,
  COUNT(*) AS doc_pair_count,
  ROUND(LEAST(MAX(cosine_similarity) * 40, 40), 1) AS mps_vector_score
FROM doc_pairs
GROUP BY query_po, candidate_po
""")

print("Vector 유사도 재계산 완료")
spark.table("workspace.gold.mps_vector_similarity").show()

# COMMAND ----------

# DBTITLE 1,Step 2: 종합 Scoring 갱신 (MERGE)
# ============================================================
# Step 2: 종합 Scoring 갱신 (MERGE)
# ============================================================
spark.sql("""
MERGE INTO workspace.gold.similar_purchase_score AS t
USING workspace.gold.mps_vector_similarity AS s
ON t.query_po_no = s.query_po AND t.candidate_po_no = s.candidate_po
WHEN MATCHED THEN UPDATE SET
  t.mps_pdf_score = s.mps_vector_score,
  t.total_score = t.total_score - t.mps_pdf_score + s.mps_vector_score
""")

print("종합 Scoring 갱신 완료")
spark.sql("""
  SELECT query_po_no, candidate_po_no, rank, total_score, mps_pdf_score
  FROM workspace.gold.similar_purchase_score
  ORDER BY query_po_no, rank
""").show(20)

# COMMAND ----------

# DBTITLE 1,Step 3: 비교분석 설명 생성 (LLM)
# ============================================================
# Step 3: 비교분석 설명 생성 (LLM 기반)
# ============================================================
spark.sql("""
CREATE OR REPLACE TABLE workspace.gold.purchase_comparison_result AS
SELECT
  s.query_po_no,
  s.candidate_po_no,
  s.rank,
  -- 품목 비교
  CASE WHEN q.item_code = c.item_code THEN '동일' 
       WHEN q.sg_code = c.sg_code THEN '유사' 
       ELSE '상이' END AS item_diff,
  -- 공급사 비교
  CASE WHEN q.supplier_name = c.supplier_name THEN '동일' ELSE '상이' END AS supplier_diff,
  -- 가격 차이
  CONCAT(
    CASE WHEN q.unit_price > c.unit_price THEN '+' ELSE '' END,
    CAST(ROUND((q.unit_price - c.unit_price) / NULLIF(c.unit_price, 0) * 100, 1) AS STRING),
    '%'
  ) AS price_diff_desc,
  -- 품질 비교
  CASE WHEN q.quality_grade = c.quality_grade THEN '동일' ELSE CONCAT(q.quality_grade, ' vs ', c.quality_grade) END AS quality_diff,
  -- 납기 비교
  CONCAT(CAST(DATEDIFF(q.promised_date, c.promised_date) AS STRING), '일 차이') AS delivery_diff,
  -- AI 비교 설명
  ai_query('databricks-meta-llama-3-3-70b-instruct',
    CONCAT(
      'Compare these two purchase orders briefly in Korean (2 sentences):\n',
      'PO1: ', q.line_desc, ', supplier: ', q.supplier_name, ', price: ', CAST(q.unit_price AS STRING), ' ', q.currency, '\n',
      'PO2: ', c.line_desc, ', supplier: ', c.supplier_name, ', price: ', CAST(c.unit_price AS STRING), ' ', c.currency
    )
  ) AS comparison_explanation,
  -- 추가 컨텍스트
  q.line_desc AS query_desc,
  c.line_desc AS candidate_desc,
  q.supplier_name AS query_supplier,
  c.supplier_name AS candidate_supplier,
  q.unit_price AS query_price,
  c.unit_price AS candidate_price,
  q.currency AS query_currency,
  c.currency AS candidate_currency,
  q.quality_grade AS query_quality,
  c.quality_grade AS candidate_quality,
  q.promised_date AS query_date,
  c.promised_date AS candidate_date,
  q.project_name AS query_project,
  c.project_name AS candidate_project,
  q.sg_name AS query_sg,
  c.sg_name AS candidate_sg,
  q.purchase_dept AS query_dept,
  c.purchase_dept AS candidate_dept,
  s.total_score,
  s.mps_pdf_score,
  v.avg_cosine AS vector_similarity
FROM workspace.gold.similar_purchase_score s
JOIN workspace.silver.erp_po_line q ON s.query_po_no = q.po_no
JOIN workspace.silver.erp_po_line c ON s.candidate_po_no = c.po_no
LEFT JOIN workspace.gold.mps_vector_similarity v 
  ON s.query_po_no = v.query_po AND s.candidate_po_no = v.candidate_po
WHERE s.rank <= 3
""")

print("비교분석 생성 완료")
spark.table("workspace.gold.purchase_comparison_result").select(
    "query_po_no", "candidate_po_no", "rank", "item_diff", "supplier_diff", "price_diff_desc"
).show()

# COMMAND ----------

# DBTITLE 1,Step 4: Demo 마스킹 View 갱신
# ============================================================
# Step 4: Demo 마스킹 View 갱신
# ============================================================

# v_demo_scoring 갱신
spark.sql("""
CREATE OR REPLACE VIEW workspace.gold.v_demo_scoring AS
SELECT
  CASE query_po_no 
    WHEN '2025001968' THEN 'PO-A' WHEN '2025001969' THEN 'PO-B'
    WHEN '2025017983' THEN 'PO-C' WHEN '2023013435' THEN 'PO-D'
    ELSE 'PO-X' END AS query_po,
  CASE candidate_po_no 
    WHEN '2025001968' THEN 'PO-A' WHEN '2025001969' THEN 'PO-B'
    WHEN '2025017983' THEN 'PO-C' WHEN '2023013435' THEN 'PO-D'
    ELSE 'PO-X' END AS candidate_po,
  rank, total_score, item_score, desc_score, mps_pdf_score,
  dept_score, quality_score, recency_score, score_reason
FROM workspace.gold.similar_purchase_score
""")

# v_demo_comparison 갱신
spark.sql("""
CREATE OR REPLACE VIEW workspace.gold.v_demo_comparison AS
SELECT
  CASE query_po_no WHEN '2025001968' THEN 'PO-A' WHEN '2025001969' THEN 'PO-B'
    WHEN '2025017983' THEN 'PO-C' WHEN '2023013435' THEN 'PO-D'
    ELSE 'PO-X' END AS query_po,
  CASE candidate_po_no WHEN '2025001968' THEN 'PO-A' WHEN '2025001969' THEN 'PO-B'
    WHEN '2025017983' THEN 'PO-C' WHEN '2023013435' THEN 'PO-D'
    ELSE 'PO-X' END AS candidate_po,
  rank, item_diff,
  CASE WHEN supplier_diff = '동일' THEN '동일' ELSE '상이' END AS supplier_diff,
  price_diff_desc, quality_diff, delivery_diff, comparison_explanation
FROM workspace.gold.purchase_comparison_result
""")

print("✓ Demo 마스킹 View 갱신 완료")
print("✓ Scoring 갱신 파이프라인 전체 완료")
