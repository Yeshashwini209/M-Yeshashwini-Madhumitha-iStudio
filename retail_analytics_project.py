# ===============================
# 📦 IMPORT LIBRARIES
# ===============================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ===============================
# 📂 LOAD DATA
# ===============================
transactions = pd.read_csv("Retail_Data_Transactions.csv")
responses = pd.read_csv("Retail_Data_Response.csv")

# ===============================
# 🧹 DATA CLEANING
# ===============================
transactions.dropna(inplace=True)
transactions.drop_duplicates(inplace=True)

# Fix date format
transactions['trans_date'] = pd.to_datetime(
    transactions['trans_date'],
    dayfirst=True
)

# ===============================
# ⚙️ DATA PREPARATION
# ===============================
transactions['year'] = transactions['trans_date'].dt.year
transactions['month'] = transactions['trans_date'].dt.month
transactions['month_year'] = transactions['trans_date'].dt.to_period('M')

# ===============================
# 📊 KPI CALCULATIONS
# ===============================
total_revenue = transactions['tran_amount'].sum()
avg_transaction = transactions['tran_amount'].mean()
total_customers = transactions['customer_id'].nunique()
response_rate = responses['response'].mean() * 100

print("\n📊 KPIs")
print(f"Total Revenue: ${total_revenue:,.2f}")
print(f"Avg Transaction: ${avg_transaction:.2f}")
print(f"Total Customers: {total_customers}")
print(f"Response Rate: {response_rate:.2f}%")

# ===============================
# 📈 REVENUE TREND
# ===============================
monthly_revenue = transactions.groupby('month_year')['tran_amount'].sum()

plt.figure()
monthly_revenue.plot()
plt.title("Monthly Revenue Trend")
plt.xlabel("Month-Year")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("monthly_revenue.png")
plt.show()

# ===============================
# 🧠 RFM ANALYSIS
# ===============================
snapshot_date = transactions['trans_date'].max()

rfm = transactions.groupby('customer_id').agg({
    'trans_date': lambda x: (snapshot_date - x.max()).days,
    'customer_id': 'count',
    'tran_amount': 'sum'
})

rfm.columns = ['Recency', 'Frequency', 'Monetary']

# RFM scoring
rfm['R_score'] = pd.qcut(rfm['Recency'], 4, labels=[4,3,2,1])
rfm['F_score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 4, labels=[1,2,3,4])
rfm['M_score'] = pd.qcut(rfm['Monetary'], 4, labels=[1,2,3,4])

rfm['RFM_Score'] = (
    rfm['R_score'].astype(str) +
    rfm['F_score'].astype(str) +
    rfm['M_score'].astype(str)
)

# Segment customers
def segment(row):
    if row['RFM_Score'] >= '444':
        return 'Champions'
    elif row['RFM_Score'] >= '344':
        return 'Loyal'
    elif row['RFM_Score'] >= '244':
        return 'At Risk'
    else:
        return 'Lost'

rfm['Segment'] = rfm.apply(segment, axis=1)

print("\n🧠 RFM Segments:\n")
print(rfm['Segment'].value_counts())

# RFM Graph
plt.figure()
rfm['Segment'].value_counts().plot(kind='bar')
plt.title("Customer Segments (RFM)")
plt.xlabel("Segment")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("rfm_segments.png")
plt.show()

# ===============================
# 👥 COHORT ANALYSIS
# ===============================
transactions['cohort_month'] = transactions.groupby('customer_id')['trans_date'] \
    .transform('min').dt.to_period('M')

transactions['invoice_month'] = transactions['trans_date'].dt.to_period('M')

transactions['cohort_index'] = (
    (transactions['invoice_month'] - transactions['cohort_month'])
    .apply(lambda x: x.n)
)

cohort_data = transactions.groupby(['cohort_month', 'cohort_index'])['customer_id'] \
    .nunique().reset_index()

cohort_pivot = cohort_data.pivot(
    index='cohort_month',
    columns='cohort_index',
    values='customer_id'
)

cohort_size = cohort_pivot.iloc[:, 0]
retention = cohort_pivot.divide(cohort_size, axis=0)

print("\n👥 Cohort Retention:\n")
print(retention.head())

# Cohort Heatmap
plt.figure(figsize=(12,6))
sns.heatmap(retention, cmap="coolwarm")
plt.title("Cohort Retention Heatmap")
plt.xlabel("Months Since First Purchase")
plt.ylabel("Cohort Month")
plt.tight_layout()
plt.savefig("cohort_heatmap.png")
plt.show()

# ===============================
# 📢 RESPONSE ANALYSIS
# ===============================
response_summary = responses['response'].value_counts()

print("\n📢 Response Summary:\n")
print(response_summary)

# Response Graph
plt.figure()
responses['response'].value_counts().plot(kind='bar')
plt.title("Campaign Response")
plt.xlabel("Response (0=No, 1=Yes)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("response_chart.png")
plt.show()

# ===============================
# 📤 EXPORT FILES
# ===============================
transactions.to_excel("Cleaned_Data.xlsx", index=False)
rfm.to_excel("RFM_Segments.xlsx")
retention.to_excel("Cohort_Retention.xlsx")

print("\n✅ FULL PROJECT COMPLETED WITH GRAPHS!")