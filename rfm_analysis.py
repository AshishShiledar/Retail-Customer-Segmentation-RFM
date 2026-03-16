# Retail Customer Segmentation using RFM Analysis
# Author: Ashish

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# -----------------------------
# Step 1: Create Sample Dataset
# -----------------------------
np.random.seed(42)

n = 1000

data = pd.DataFrame({
    "order_id": np.arange(1, n+1),
    "customer_id": np.random.randint(1, 201, n),
    "order_date": [datetime.today() - timedelta(days=np.random.randint(1, 365)) for _ in range(n)],
    "sales_amount": np.random.randint(100, 5000, n)
})

data.to_csv("sales_data.csv", index=False)

print("Dataset created")

# -----------------------------
# Step 2: Load Dataset
# -----------------------------
df = pd.read_csv("sales_data.csv")
df['order_date'] = pd.to_datetime(df['order_date'])

# -----------------------------
# Step 3: RFM Calculation
# -----------------------------
today = datetime.today()

rfm = df.groupby("customer_id").agg({
    "order_date": lambda x: (today - x.max()).days,
    "order_id": "count",
    "sales_amount": "sum"
})

rfm.columns = ["Recency", "Frequency", "Monetary"]

# -----------------------------
# Step 4: RFM Scoring
# -----------------------------
rfm["R_score"] = pd.qcut(rfm["Recency"], 5, labels=[5,4,3,2,1])
rfm["F_score"] = pd.qcut(rfm["Frequency"].rank(method="first"), 5, labels=[1,2,3,4,5])
rfm["M_score"] = pd.qcut(rfm["Monetary"], 5, labels=[1,2,3,4,5])

rfm["RFM_Score"] = rfm["R_score"].astype(str) + rfm["F_score"].astype(str) + rfm["M_score"].astype(str)

# -----------------------------
# Step 5: Customer Segmentation
# -----------------------------
def segment(row):
    if row["RFM_Score"] == "555":
        return "Champion"
    elif int(row["R_score"]) >= 4 and int(row["F_score"]) >= 4:
        return "Loyal"
    elif int(row["R_score"]) <= 2:
        return "At Risk"
    else:
        return "Regular"

rfm["Segment"] = rfm.apply(segment, axis=1)

rfm.to_csv("rfm_final.csv")

print("RFM Segmentation completed")

# -----------------------------
# Step 6: Cohort Analysis
# -----------------------------
df['InvoiceMonth'] = df['order_date'].dt.to_period('M')

df['CohortMonth'] = df.groupby('customer_id')['order_date'] \
                     .transform('min') \
                     .dt.to_period('M')

cohort_data = df.groupby(['CohortMonth','InvoiceMonth']) \
                .agg({'customer_id':'nunique'}) \
                .reset_index()

cohort_data.to_csv("cohort_analysis.csv", index=False)

print("Cohort analysis completed")
