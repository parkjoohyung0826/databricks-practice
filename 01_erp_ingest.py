# Databricks notebook source
# DBTITLE 1,ERP 적재 파이프라인 개요
# MAGIC %md
# MAGIC # 01. ERP 적재 파이프라인 (Bronze → Silver)
# MAGIC - **트리거**: Daily 06:00 KST / 수동
# MAGIC - **입력**: `/Volumes/workspace/default/uploads/` ERP Excel 파일
# MAGIC - **출력**: `workspace.bronze.erp_po_raw` → `workspace.silver.erp_po_line`

# COMMAND ----------

# DBTITLE 1,Bronze 적재: ERP 엑셀 → Delta Table
import re
from pyspark.sql import functions as F
import pandas as pd

# ============================================================
# Bronze 적재: ERP 엑셀 → Delta Table
# Guard: Silver 테이블이 이미 존재하면 Bronze 덮어쓰기 스킵
# ============================================================
VOLUME_PATH = "/Volumes/workspace/default/uploads/"

# Silver 테이블 존재 여부 확인
try:
    silver_count = spark.table("workspace.silver.erp_po_line").count()
    silver_exists = silver_count > 0
except:
    silver_exists = False

if silver_exists:
    print(f"✓ Silver 테이블 이미 존재 ({silver_count}행) - Bronze 적재 스킵")
    print("  (신규 ERP 파일 강제 적재 시 silver_exists = False로 변경 후 재실행)")
else:
    # 엑셀 파일 읽기
    pdf_files = [f.path for f in dbutils.fs.ls(VOLUME_PATH) if f.path.endswith(('.xlsx', '.xls'))]
    print(f"발견된 ERP 파일: {len(pdf_files)}건")

    if pdf_files:
        pandas_dfs = []
        for fpath in pdf_files:
            local_path = fpath.replace("dbfs:", "/dbfs")
            pdf = pd.read_excel(local_path)
            pandas_dfs.append(pdf)
        
        combined_pdf = pd.concat(pandas_dfs, ignore_index=True)
        df_raw = spark.createDataFrame(combined_pdf)
        
        # 컬럼명 정제 (특수문자 제거, 공백→언더스코어)
        for col in df_raw.columns:
            clean = re.sub(r'[^a-zA-Z0-9\uac00-\ud7a3_]', '_', col).strip('_')
            if not clean:
                clean = 'col_unnamed'
            df_raw = df_raw.withColumnRenamed(col, clean)
        
        # Bronze 적재
        df_raw.write.format("delta").mode("overwrite") \
            .option("overwriteSchema", "true") \
            .saveAsTable("workspace.bronze.erp_po_raw")
        
        print(f"Bronze 적재 완료: {df_raw.count()}행, {len(df_raw.columns)}컬럼")
    else:
        print("처리할 ERP 파일 없음 - 스킵")

# COMMAND ----------

# DBTITLE 1,Silver 변환: 필요 컨럼 추출 + 타입 캐스팅
# ============================================================
# Silver 변환: 필요 컨럼 추출 + 타입 캐스팅
# Guard: 이미 존재하면 스킵
# ============================================================
if silver_exists:
    print(f"✓ Silver 테이블 이미 정상 ({silver_count}행) - 변환 스킵")
else:
    # Bronze 테이블의 실제 컬럼명 확인 후 매핑
    bronze_cols = [c.name for c in spark.table("workspace.bronze.erp_po_raw").schema]
    print(f"Bronze 컬럼 수: {len(bronze_cols)}")
    print(f"샘플 컬럼: {bronze_cols[:10]}")
    
    # 컬럼명에 'po_no'가 있으면 직접 사용, 없으면 매핑 필요
    if 'po_no' in bronze_cols:
        spark.sql("""
        CREATE OR REPLACE TABLE workspace.silver.erp_po_line AS
        SELECT 
            CAST(po_no AS STRING) AS po_no,
            CAST(po_line AS INT) AS po_line,
            CAST(po_status AS STRING) AS po_status,
            CAST(item_code AS STRING) AS item_code,
            CAST(line_desc AS STRING) AS line_desc,
            CAST(category_name AS STRING) AS category_name,
            CAST(sg_code AS STRING) AS sg_code,
            CAST(sg_name AS STRING) AS sg_name,
            CAST(supplier_name AS STRING) AS supplier_name,
            CAST(manufacturer AS STRING) AS manufacturer,
            CAST(country_name AS STRING) AS country_name,
            CAST(buyer AS STRING) AS buyer,
            CAST(purchase_dept AS STRING) AS purchase_dept,
            CAST(sourcing_type AS STRING) AS sourcing_type,
            CAST(contract_type AS STRING) AS contract_type,
            CAST(unit_price AS DOUBLE) AS unit_price,
            CAST(currency AS STRING) AS currency,
            CAST(po_line_amount AS DOUBLE) AS po_line_amount,
            CAST(po_line_amount_krw AS BIGINT) AS po_line_amount_krw,
            CAST(received_amount_krw AS BIGINT) AS received_amount_krw,
            CAST(quality_grade AS STRING) AS quality_grade,
            CAST(inspection_type AS STRING) AS inspection_type,
            CAST(project_no AS STRING) AS project_no,
            CAST(project_name AS STRING) AS project_name,
            CAST(task_name AS STRING) AS task_name,
            CAST(promised_date AS DATE) AS promised_date,
            CAST(need_by_date AS DATE) AS need_by_date
        FROM workspace.bronze.erp_po_raw
        WHERE po_no IS NOT NULL
        """)
    else:
        print("⚠ Bronze 컬럼명이 예상과 다릅니다. 컬럼 매핑이 필요합니다.")
        print(f"  실제 컬럼: {bronze_cols[:20]}")
        raise ValueError("Bronze 테이블 컬럼 매핑 필요 - 수동 확인 후 재실행")
    
    row_count = spark.table("workspace.silver.erp_po_line").count()
    print(f"Silver 변환 완료: {row_count}행")

# COMMAND ----------

# DBTITLE 1,데이터 품질 검증
# ============================================================
# 검증: 데이터 품질 확인
# ============================================================
df = spark.table("workspace.silver.erp_po_line")

print("=== 데이터 품질 검증 ===")
print(f"총 행 수: {df.count()}")
print(f"고유 PO 수: {df.select('po_no').distinct().count()}")
print(f"NULL po_no: {df.filter(F.col('po_no').isNull()).count()}")
print(f"NULL supplier: {df.filter(F.col('supplier_name').isNull()).count()}")
print(f"\n프로젝트별 분포:")
df.groupBy("project_name").count().show()
