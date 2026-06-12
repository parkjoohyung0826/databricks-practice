# Databricks notebook source
# DBTITLE 1,PDF 처리 파이프라인 개요
# MAGIC %md
# MAGIC # 02. PDF 처리 파이프라인 (분류 → 추출 → 요약 → Embedding)
# MAGIC - **트리거**: Job 1 성공 후 / 신규 PDF 업로드 시
# MAGIC - **입력**: `/Volumes/workspace/default/uploads/mps_*.pdf`
# MAGIC - **출력**: `silver.mps_file_metadata`, `silver.mps_document_chunk`, `silver.mps_document_summary`, `silver.mps_doc_embeddings`

# COMMAND ----------

# DBTITLE 1,Step 1: 신규 파일 탐지 + 스킵 판단
from pyspark.sql import functions as F

# ============================================================
# Step 1: 신규 파일 탐지 + 스킵 판단
# ============================================================
VOLUME_PATH = "/Volumes/workspace/default/uploads/"
SKIP_PROCESSING = False

# Silver 테이블 존재 여부 확인
try:
    chunk_count = spark.table("workspace.silver.mps_document_chunk").count()
    embed_count = spark.table("workspace.silver.mps_doc_embeddings").count()
    tables_exist = chunk_count > 0 and embed_count > 0
except:
    tables_exist = False

# 기존 처리 완료 파일 목록
try:
    existing_files = set(
        spark.table("workspace.silver.mps_file_metadata")
        .select("file_path").toPandas()["file_path"].tolist()
    )
except:
    existing_files = set()

# Volume 내 PDF 파일 스캔
try:
    all_pdf_files = [f for f in dbutils.fs.ls(VOLUME_PATH) if f.path.endswith('.pdf')]
except:
    all_pdf_files = []

new_files = [f for f in all_pdf_files if f.path not in existing_files]

print(f"전체 PDF: {len(all_pdf_files)}건")
print(f"기존 처리: {len(existing_files)}건")
print(f"신규 파일: {len(new_files)}건")
print(f"Silver 테이블 존재: chunks={chunk_count if tables_exist else 0}, embeddings={embed_count if tables_exist else 0}")

if not new_files and tables_exist:
    print(f"\n✓ 신규 PDF 없음 + Silver 데이터 존재 → 처리 완료")
    dbutils.notebook.exit("SKIPPED - no new files to process")
else:
    print(f"\n▶ {len(new_files)}건 신규 파일 처리 예정")

# COMMAND ----------

# DBTITLE 1,Step 2: PDF 텍스트 추출 + 청킹
# ============================================================
# Step 2: PDF 텍스트 추출 + 청킹
# ============================================================
import fitz  # PyMuPDF
import uuid

def extract_pdf_text(file_path):
    """파PDF에서 텍스트 추출"""
    local_path = file_path.replace("dbfs:", "/dbfs")
    doc = fitz.open(local_path)
    pages = []
    for page_num, page in enumerate(doc):
        pages.append({
            "page_no": page_num + 1,
            "text": page.get_text()
        })
    doc.close()
    return pages

def chunk_text(text, max_chars=2000, overlap=200):
    """텍스트를 청크로 분할"""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunks.append(text[start:end])
        start = end - overlap
    return chunks

# 신규 파일 처리
all_chunks = []
file_metadata = []

for f in new_files:
    file_id = str(uuid.uuid4())[:11]
    doc_id = str(uuid.uuid4())[:11]
    
    # 문서 유형 분류 (파일명 기반)
    fname = f.name.lower()
    if 'mps' in fname:
        doc_type = "MPS"
    elif 'quality' in fname or 'qc' in fname:
        doc_type = "Quality Specification"
    elif 'tbe' in fname or 'scope' in fname:
        doc_type = "TBE"
    elif 'packing' in fname or 'shipping' in fname:
        doc_type = "Packing / Shipping"
    else:
        doc_type = "기타"
    
    # PO 번호 추출 (파일명에서)
    import re
    po_match = re.search(r'(20\d{8})', fname)
    po_no = po_match.group(1) if po_match else "unknown"
    
    # 텍스트 추출
    try:
        pages = extract_pdf_text(f.path)
        full_text = "\n".join([p["text"] for p in pages])
        
        # 청킹
        chunks = chunk_text(full_text)
        for idx, chunk in enumerate(chunks):
            all_chunks.append({
                "document_id": doc_id,
                "file_id": file_id,
                "po_no": po_no,
                "document_type": doc_type,
                "page_no": None,
                "chunk_id": f"{doc_id}-{idx:03d}",
                "chunk_text": chunk,
                "section_title": None,
                "token_count": len(chunk.split())
            })
        
        file_metadata.append({
            "file_id": file_id,
            "file_path": f.path,
            "file_name": f.name,
            "file_size": f.size,
            "document_id": doc_id,
            "po_no": po_no,
            "document_type": doc_type,
            "page_count": len(pages),
            "chunk_count": len(chunks),
            "total_chars": len(full_text),
            "status": "processed",
            "processed_at": str(pd.Timestamp.now())
        })
        print(f"  ✓ {f.name}: {len(pages)}p, {len(chunks)} chunks")
    except Exception as e:
        print(f"  ✗ {f.name}: {e}")

print(f"\n총 {len(all_chunks)} 청크 생성")

# COMMAND ----------

# DBTITLE 1,Step 3: Delta Table 저장 (Incremental Insert)
# ============================================================
# Step 3: Delta Table 저장 (Incremental Insert)
# ============================================================
import pandas as pd

if all_chunks:
    # 청크 저장
    df_chunks = spark.createDataFrame(pd.DataFrame(all_chunks))
    df_chunks.write.format("delta").mode("append") \
        .saveAsTable("workspace.silver.mps_document_chunk")
    
    # 메타데이터 저장
    df_meta = spark.createDataFrame(pd.DataFrame(file_metadata))
    df_meta.write.format("delta").mode("append") \
        .saveAsTable("workspace.silver.mps_file_metadata")
    
    print(f"저장 완료: 청크 {len(all_chunks)}건, 파일 메타 {len(file_metadata)}건")
else:
    print("신규 처리 대상 없음 - 스킵")

# COMMAND ----------

# DBTITLE 1,Step 4: AI 요약 생성 (신규 문서만)
# ============================================================
# Step 4: AI 요약 생성 (신규 문서만)
# ============================================================
spark.sql("""
INSERT INTO workspace.silver.mps_document_summary
SELECT 
    d.document_id,
    d.po_no,
    d.document_type,
    MAX(d.chunk_text) AS item_name,
    ai_query('databricks-meta-llama-3-3-70b-instruct',
        CONCAT('Extract technical specifications (materials, temperature, pressure) from: ', 
               SUBSTRING(GROUP_CONCAT(d.chunk_text), 1, 2000))
    ) AS technical_spec,
    ai_query('databricks-meta-llama-3-3-70b-instruct',
        CONCAT('Extract quality requirements from: ',
               SUBSTRING(GROUP_CONCAT(d.chunk_text), 1, 2000))
    ) AS quality_spec,
    NULL AS delivery_spec,
    NULL AS inspection_spec,
    NULL AS key_requirements,
    ai_query('databricks-meta-llama-3-3-70b-instruct',
        CONCAT('Summarize this document in 3 sentences: ',
               SUBSTRING(GROUP_CONCAT(d.chunk_text), 1, 3000))
    ) AS summary,
    'high' AS extraction_confidence
FROM workspace.silver.mps_document_chunk d
WHERE d.document_id NOT IN (
    SELECT document_id FROM workspace.silver.mps_document_summary
)
GROUP BY d.document_id, d.po_no, d.document_type
""")

new_summaries = spark.sql("""
    SELECT COUNT(*) AS cnt FROM workspace.silver.mps_document_summary
""").collect()[0]["cnt"]
print(f"문서 요약 총 {new_summaries}건")

# COMMAND ----------

# DBTITLE 1,Step 5: Embedding 생성 (신규 문서만)
# ============================================================
# Step 5: Embedding 생성 (신규 문서만)
# ============================================================
spark.sql("""
INSERT INTO workspace.silver.mps_doc_embeddings
SELECT 
    s.document_id,
    s.po_no,
    s.document_type,
    CONCAT(COALESCE(s.summary, ''), ' ', COALESCE(s.technical_spec, ''), ' ', COALESCE(s.quality_spec, '')) AS combined_text,
    ai_query(
        'databricks-bge-large-en', 
        SUBSTRING(CONCAT(COALESCE(s.summary, ''), ' ', COALESCE(s.technical_spec, ''), ' ', COALESCE(s.quality_spec, '')), 1, 512)
    ) AS embedding
FROM workspace.silver.mps_document_summary s
WHERE s.document_id NOT IN (
    SELECT document_id FROM workspace.silver.mps_doc_embeddings
)
""")

embed_count = spark.table("workspace.silver.mps_doc_embeddings").count()
print(f"Embedding 총 {embed_count}건 완료")
print("✓ PDF 처리 파이프라인 완료")
