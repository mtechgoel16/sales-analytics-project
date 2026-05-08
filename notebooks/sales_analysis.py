# ── STEP 1: Import Libraries ──
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# ── STEP 2: Load the Data ──
df = pd.read_csv('../data/sales_data.csv', parse_dates=['Order_Date'])

# ── STEP 3: First Look ──
print("Shape:", df.shape)          # rows × columns
print("\nColumns:\n", df.columns.tolist())
print("\nFirst 5 rows:\n", df.head())
print("\nData Types:\n", df.dtypes)
print("\nMissing Values:\n", df.isnull().sum())
print("\nBasic Stats:\n", df[['Sales','Profit','Quantity','Discount']].describe().round(2))

# ── PHASE 2: DATA CLEANING ──

# STEP 1: Add two new useful columns
df['Profit_Margin'] = (df['Profit'] / df['Sales']).round(4)      # profit % per order
df['Revenue_per_Unit'] = (df['Sales'] / df['Quantity']).round(2) # avg price per unit sold

print("✅ New columns added: Profit_Margin, Revenue_per_Unit")
print(df[['Sales', 'Profit', 'Profit_Margin', 'Revenue_per_Unit']].head())

# STEP 2: Detect Outliers using IQR method
print("\n--- Outlier Detection ---")
for col in ['Sales', 'Profit']:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = df[(df[col] < lower) | (df[col] > upper)]
    print(f"{col}: {len(outliers)} outliers found (below {lower:.2f} or above {upper:.2f})")

# STEP 3: Remove Outliers
df_clean = df.copy()
for col in ['Sales', 'Profit']:
    Q1 = df_clean[col].quantile(0.25)
    Q3 = df_clean[col].quantile(0.75)
    IQR = Q3 - Q1
    df_clean = df_clean[(df_clean[col] >= Q1 - 1.5*IQR) & (df_clean[col] <= Q3 + 1.5*IQR)]

print(f"\n✅ Rows before cleaning : {len(df)}")
print(f"✅ Rows after cleaning  : {len(df_clean)}")
print(f"✅ Outliers removed     : {len(df) - len(df_clean)}")

# STEP 4: Final summary
print("\n--- Clean Data Stats ---")
print(df_clean[['Sales', 'Profit', 'Profit_Margin']].describe().round(2))

# ── PHASE 3: VISUALIZATIONS ──

import os
os.makedirs('../outputs', exist_ok=True)  # creates outputs folder automatically

# ── CHART 1: Sales Distribution ──
plt.figure(figsize=(8, 5))
plt.hist(df_clean['Sales'], bins=40, color='steelblue', edgecolor='white')
plt.title('Distribution of Sales')
plt.xlabel('Sales Amount (₹)')
plt.ylabel('Number of Orders')
plt.tight_layout()
plt.savefig('../outputs/chart1_sales_distribution.png')
plt.show()
print("✅ Chart 1 saved")

# ── CHART 2: Sales by Category ──
plt.figure(figsize=(8, 5))
cat_sales = df_clean.groupby('Category')['Sales'].sum().sort_values(ascending=True)
cat_sales.plot(kind='barh', color='coral', edgecolor='white')
plt.title('Total Sales by Category')
plt.xlabel('Total Sales (₹)')
plt.tight_layout()
plt.savefig('../outputs/chart2_sales_by_category.png')
plt.show()
print("✅ Chart 2 saved")

# ── CHART 3: Monthly Sales Trend ──
plt.figure(figsize=(10, 5))
monthly = df_clean.groupby(['Year', 'Month'])['Sales'].sum().reset_index()
for year in [2021, 2022, 2023]:
    data = monthly[monthly['Year'] == year]
    plt.plot(data['Month'], data['Sales'], marker='o', label=str(year), linewidth=2)
plt.title('Monthly Sales Trend (2021-2023)')
plt.xlabel('Month')
plt.ylabel('Total Sales (₹)')
plt.xticks(range(1, 13))
plt.legend()
plt.tight_layout()
plt.savefig('../outputs/chart3_monthly_trend.png')
plt.show()
print("✅ Chart 3 saved")

# ── PHASE 4: BUSINESS INSIGHTS ──

# ── CHART 4: Profit by Region ──
plt.figure(figsize=(8, 5))
region_profit = df_clean.groupby('Region')['Profit'].sum().sort_values(ascending=True)
region_profit.plot(kind='barh', color='mediumseagreen', edgecolor='white')
plt.title('Total Profit by Region')
plt.xlabel('Total Profit (₹)')
plt.tight_layout()
plt.savefig('../outputs/chart4_profit_by_region.png')
plt.show()
print("✅ Chart 4 saved")

# ── CHART 5: Discount vs Profit ──
plt.figure(figsize=(8, 5))
plt.scatter(df_clean['Discount'], df_clean['Profit'], alpha=0.3, color='tomato', s=15)
plt.axhline(0, color='black', linestyle='--', linewidth=1.5, label='Break-even')
plt.title('Discount vs Profit')
plt.xlabel('Discount Given')
plt.ylabel('Profit Earned (₹)')
plt.legend()
plt.tight_layout()
plt.savefig('../outputs/chart5_discount_vs_profit.png')
plt.show()
print("✅ Chart 5 saved")

# ── CHART 6: Top 10 Sales Reps ──
plt.figure(figsize=(8, 5))
top_reps = df_clean.groupby('Sales_Rep')['Sales'].sum().nlargest(10).sort_values()
top_reps.plot(kind='barh', color='steelblue', edgecolor='white')
plt.title('Top 10 Sales Representatives')
plt.xlabel('Total Sales (₹)')
plt.tight_layout()
plt.savefig('../outputs/chart6_top_sales_reps.png')
plt.show()
print("✅ Chart 6 saved")

# ── CHART 7: Return Rate by Category ──
plt.figure(figsize=(8, 5))
return_rate = df_clean.groupby('Category')['Returns'].mean() * 100
return_rate.sort_values(ascending=True).plot(kind='barh', color='salmon', edgecolor='white')
plt.title('Return Rate by Category (%)')
plt.xlabel('Return Rate (%)')
plt.axvline(return_rate.mean(), color='black', linestyle='--', label=f'Avg: {return_rate.mean():.1f}%')
plt.legend()
plt.tight_layout()
plt.savefig('../outputs/chart7_return_rate.png')
plt.show()
print("✅ Chart 7 saved")

# ── PRINT KEY BUSINESS METRICS ──
print("\n📌 KEY BUSINESS METRICS:")
print(f"   Total Revenue     : ₹{df_clean['Sales'].sum():,.2f}")
print(f"   Total Profit      : ₹{df_clean['Profit'].sum():,.2f}")
print(f"   Avg Profit Margin : {df_clean['Profit_Margin'].mean()*100:.1f}%")
print(f"   Avg Discount      : {df_clean['Discount'].mean()*100:.1f}%")
print(f"   Return Rate       : {df_clean['Returns'].mean()*100:.1f}%")
print(f"   Unique Customers  : {df_clean['Customer_ID'].nunique():,}")

# ── PHASE 5: FEATURE ENGINEERING ──
from sklearn.preprocessing import LabelEncoder

df_ml = df_clean.copy()  # always work on a copy

# ── NEW FEATURE 1: Cyclical Month Encoding ──
# Why? Month 12 and Month 1 are close in time but far in numbers
# Sin/Cos encoding fixes this
df_ml['Month_Sin'] = np.sin(2 * np.pi * df_ml['Month'] / 12)
df_ml['Month_Cos'] = np.cos(2 * np.pi * df_ml['Month'] / 12)

# ── NEW FEATURE 2: Season Flags ──
df_ml['Is_Q4']      = (df_ml['Quarter'] == 4).astype(int)  # festive season
df_ml['Is_Weekend'] = df_ml['Order_Date'].dt.dayofweek.isin([5, 6]).astype(int)

# ── NEW FEATURE 3: High Discount Flag ──
df_ml['High_Discount'] = (df_ml['Discount'] >= 0.2).astype(int)

# ── NEW FEATURE 4: Customer Purchase Frequency ──
cust_freq = df_ml.groupby('Customer_ID')['Order_ID'].count().rename('Cust_Freq')
df_ml = df_ml.merge(cust_freq, on='Customer_ID', how='left')

# ── NEW FEATURE 5: Label Encode Text Columns ──
# Why? ML models only understand numbers, not text like "North" or "Electronics"
le = LabelEncoder()
text_cols = ['Region', 'Category', 'Sub_Category', 'Segment', 'Ship_Mode']
for col in text_cols:
    df_ml[col + '_enc'] = le.fit_transform(df_ml[col])

# ── VERIFY ──
new_features = ['Month_Sin', 'Month_Cos', 'Is_Q4', 'Is_Weekend',
                'High_Discount', 'Cust_Freq', 'Region_enc',
                'Category_enc', 'Segment_enc']

print("✅ Feature Engineering Done!")
print(f"   Total columns now : {df_ml.shape[1]}")
print(f"\n--- Sample of New Features ---")
print(df_ml[new_features].head())

# ── PHASE 6: SALES PREDICTION (REGRESSION) ──
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── STEP 1: Select Features & Target ──
features = ['Unit_Price', 'Quantity', 'Discount', 'Month', 'Quarter', 'Year',
            'Month_Sin', 'Month_Cos', 'Is_Q4', 'Cust_Freq', 'High_Discount',
            'Region_enc', 'Category_enc', 'Segment_enc']

X = df_ml[features]   # input  (what we know)
y = df_ml['Sales']    # target (what we want to predict)

# ── STEP 2: Split Data ──
# 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"✅ Train size : {X_train.shape[0]} rows")
print(f"✅ Test size  : {X_test.shape[0]} rows")

# ── STEP 3: Train 3 Models ──
models = {
    'Linear Regression'  : LinearRegression(),
    'Random Forest'      : RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting'  : GradientBoostingRegressor(n_estimators=100, random_state=42)
}

print(f"\n{'Model':<25} {'MAE':>10} {'RMSE':>10} {'R² Score':>10}")
print("-" * 58)

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)               # train
    preds = model.predict(X_test)             # predict
    mae  = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2   = r2_score(y_test, preds)
    results[name] = {'preds': preds, 'r2': r2, 'model': model}
    print(f"{name:<25} {mae:>10.2f} {rmse:>10.2f} {r2:>10.4f}")

# ── STEP 4: Plot Best Model (Random Forest) ──
best_preds = results['Random Forest']['preds']

plt.figure(figsize=(8, 5))
plt.scatter(y_test[:300], best_preds[:300], alpha=0.5, color='steelblue', s=20)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
plt.title('Actual vs Predicted Sales (Random Forest)')
plt.xlabel('Actual Sales (₹)')
plt.ylabel('Predicted Sales (₹)')
plt.legend()
plt.tight_layout()
plt.savefig('../outputs/chart8_actual_vs_predicted.png')
plt.show()
print("✅ Chart 8 saved")

# ── STEP 5: Feature Importance ──
rf_model = results['Random Forest']['model']
importance = pd.Series(rf_model.feature_importances_, index=features).sort_values(ascending=True)

plt.figure(figsize=(8, 6))
importance.plot(kind='barh', color='steelblue', edgecolor='white')
plt.title('Feature Importance — What Drives Sales?')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('../outputs/chart9_feature_importance.png')
plt.show()
print("✅ Chart 9 saved")

# ── PHASE 7: RETURN PREDICTION (CLASSIFICATION) ──
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve)

# ── STEP 1: Features & Target ──
clf_features = ['Unit_Price', 'Quantity', 'Discount', 'Month', 'Quarter',
                'Month_Sin', 'Is_Q4', 'High_Discount', 'Cust_Freq',
                'Region_enc', 'Category_enc', 'Segment_enc', 'Ship_Mode_enc']

X_clf = df_ml[clf_features]
y_clf = df_ml['Returns']   # 0 = not returned, 1 = returned

# ── STEP 2: Split ──
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf)

# ── STEP 3: Scale for Logistic Regression ──
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train_c)
X_test_sc  = scaler.transform(X_test_c)

# ── STEP 4: Train Models ──
print(f"\n{'Model':<25} {'Accuracy':>10} {'ROC-AUC':>10}")
print("-" * 48)

clf_results = {}
# Logistic Regression
lr = LogisticRegression(class_weight='balanced', max_iter=500)
lr.fit(X_train_sc, y_train_c)
lr_preds = lr.predict(X_test_sc)
lr_proba = lr.predict_proba(X_test_sc)[:, 1]
lr_acc   = (lr_preds == y_test_c).mean()
lr_auc   = roc_auc_score(y_test_c, lr_proba)
clf_results['Logistic Regression'] = {'proba': lr_proba, 'auc': lr_auc}
print(f"{'Logistic Regression':<25} {lr_acc:>10.4f} {lr_auc:>10.4f}")

# Random Forest
rf_c = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
rf_c.fit(X_train_c, y_train_c)
rf_preds = rf_c.predict(X_test_c)
rf_proba = rf_c.predict_proba(X_test_c)[:, 1]
rf_acc   = (rf_preds == y_test_c).mean()
rf_auc   = roc_auc_score(y_test_c, rf_proba)
clf_results['Random Forest'] = {'proba': rf_proba, 'auc': rf_auc}
print(f"{'Random Forest':<25} {rf_acc:>10.4f} {rf_auc:>10.4f}")

# ── STEP 5: Confusion Matrix ──
plt.figure(figsize=(6, 5))
cm = confusion_matrix(y_test_c, rf_preds)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Return', 'Return'],
            yticklabels=['No Return', 'Return'])
plt.title('Confusion Matrix — Return Prediction')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('../outputs/chart10_confusion_matrix.png')
plt.show()
print("✅ Chart 10 saved")

# ── STEP 6: ROC Curve ──
plt.figure(figsize=(7, 5))
fpr, tpr, _ = roc_curve(y_test_c, rf_proba)
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC AUC = {rf_auc:.3f}')
plt.plot([0, 1], [0, 1], 'k--', lw=1)
plt.title('ROC Curve — Return Prediction')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.tight_layout()
plt.savefig('../outputs/chart11_roc_curve.png')
plt.show()
print("✅ Chart 11 saved")

# ── STEP 7: Classification Report ──
print("\n--- Classification Report (Random Forest) ---")
print(classification_report(y_test_c, rf_preds,
      target_names=['No Return', 'Return']))

# ── PHASE 8: CUSTOMER SEGMENTATION (K-MEANS) ──
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ── STEP 1: Build RFM Table ──
# RFM = Recency, Frequency, Monetary
# This is a classic marketing technique to segment customers

snapshot_date = df_ml['Order_Date'].max()  # most recent date in dataset

rfm = df_ml.groupby('Customer_ID').agg(
    Recency   = ('Order_Date',  lambda x: (snapshot_date - x.max()).days),
    Frequency = ('Order_ID',    'count'),
    Monetary  = ('Sales',       'sum'),
    Avg_Profit= ('Profit',      'mean')
).reset_index()

print("✅ RFM Table Created:")
print(f"   Customers : {rfm.shape[0]}")
print(rfm.head())

# ── STEP 2: Scale the Data ──
scaler3 = StandardScaler()
rfm_scaled = scaler3.fit_transform(rfm[['Recency', 'Frequency', 'Monetary', 'Avg_Profit']])

# ── STEP 3: Find Best K using Elbow Method ──
inertias = []
K_range = range(2, 9)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(rfm_scaled)
    inertias.append(km.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(K_range, inertias, 'bo-', markersize=8, linewidth=2)
plt.axvline(4, color='red', linestyle='--', label='Best K = 4')
plt.title('Elbow Method — Finding Optimal K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia')
plt.legend()
plt.tight_layout()
plt.savefig('../outputs/chart12_elbow.png')
plt.show()
print("✅ Chart 12 saved")

# ── STEP 4: Train Final K-Means with K=4 ──
km_final = KMeans(n_clusters=4, random_state=42, n_init=10)
rfm['Cluster'] = km_final.fit_predict(rfm_scaled)

# ── STEP 5: Label the Clusters ──
cluster_names = {0: 'Champions', 1: 'At Risk', 2: 'Potential', 3: 'New Customers'}
rfm['Segment'] = rfm['Cluster'].map(cluster_names)

# ── STEP 6: Analyse Segments ──
print("\n📊 Customer Segments Summary:")
summary = rfm.groupby('Segment').agg(
    Count       = ('Customer_ID', 'count'),
    Avg_Recency = ('Recency',     'mean'),
    Avg_Orders  = ('Frequency',   'mean'),
    Avg_Revenue = ('Monetary',    'mean')
).round(1)
print(summary)

# ── STEP 7: Visualise with PCA ──
pca = PCA(n_components=2, random_state=42)
rfm_2d = pca.fit_transform(rfm_scaled)

colors = ['#e74c3c', '#2ecc71', '#3498db', '#f39c12']
plt.figure(figsize=(9, 6))
for i, (label, color) in enumerate(zip(cluster_names.values(), colors)):
    mask = rfm['Cluster'] == i
    plt.scatter(rfm_2d[mask, 0], rfm_2d[mask, 1],
                c=color, label=label, alpha=0.6, s=40)
plt.title('Customer Segments — PCA Visualization')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.legend()
plt.tight_layout()
plt.savefig('../outputs/chart13_customer_segments.png')
plt.show()
print("✅ Chart 13 saved")

# ── PHASE 9: FINAL EXECUTIVE DASHBOARD ──

fig = plt.figure(figsize=(20, 12))
fig.patch.set_facecolor('#1a1a2e')
gs = fig.add_gridspec(3, 4, hspace=0.5, wspace=0.4)

# ── KPI CARDS (Row 1) ──
kpis = [
    ('Total Revenue',  f"₹{df_clean['Sales'].sum()/1e6:.2f}M",  '#2ecc71'),
    ('Total Profit',   f"₹{df_clean['Profit'].sum()/1e6:.2f}M", '#3498db'),
    ('Avg Margin',     f"{df_clean['Profit_Margin'].mean()*100:.1f}%", '#9b59b6'),
    ('Return Rate',    f"{df_clean['Returns'].mean()*100:.1f}%", '#e74c3c'),
]
for idx, (label, val, color) in enumerate(kpis):
    ax = fig.add_subplot(gs[0, idx])
    ax.set_facecolor('#16213e')
    ax.text(0.5, 0.65, val, transform=ax.transAxes,
            ha='center', fontsize=22, fontweight='bold', color=color)
    ax.text(0.5, 0.2, label, transform=ax.transAxes,
            ha='center', fontsize=10, color='white')
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(color); spine.set_linewidth(2)

# ── MONTHLY TREND (Row 2, Left) ──
ax1 = fig.add_subplot(gs[1, :2])
ax1.set_facecolor('#16213e')
colors_yr = {2021: '#3498db', 2022: '#2ecc71', 2023: '#e74c3c'}
for year, grp in monthly.groupby('Year'):
    ax1.plot(grp['Month'], grp['Sales'], marker='o',
             label=str(year), color=colors_yr[year], linewidth=2)
ax1.set_title('Monthly Sales Trend', color='white', fontweight='bold')
ax1.tick_params(colors='white')
ax1.legend(labelcolor='white', facecolor='#16213e')
ax1.set_xlabel('Month', color='white')
ax1.set_ylabel('Sales (₹)', color='white')
for spine in ax1.spines.values(): spine.set_edgecolor('#444')

# ── PROFIT BY CATEGORY (Row 2, Right) ──
ax2 = fig.add_subplot(gs[1, 2:])
ax2.set_facecolor('#16213e')
cat_p = df_clean.groupby('Category')['Profit'].sum().sort_values()
bar_colors = ['#e74c3c','#e67e22','#f1c40f','#2ecc71','#3498db']
ax2.barh(cat_p.index, cat_p.values, color=bar_colors)
ax2.set_title('Profit by Category', color='white', fontweight='bold')
ax2.tick_params(colors='white')
for spine in ax2.spines.values(): spine.set_edgecolor('#444')

# ── CUSTOMER SEGMENTS DONUT (Row 3, Left) ──
ax3 = fig.add_subplot(gs[2, :2])
ax3.set_facecolor('#16213e')
seg_counts = rfm['Segment'].value_counts()
donut_colors = ['#e74c3c','#2ecc71','#3498db','#f39c12']
wedges, texts, autotexts = ax3.pie(
    seg_counts, labels=seg_counts.index,
    autopct='%1.0f%%', colors=donut_colors,
    pctdistance=0.75, startangle=90,
    wedgeprops=dict(width=0.5))
for t in texts: t.set_color('white')
for at in autotexts: at.set_color('white')
ax3.set_title('Customer Segments', color='white', fontweight='bold')

# ── TOP 5 SALES REPS (Row 3, Right) ──
ax4 = fig.add_subplot(gs[2, 2:])
ax4.set_facecolor('#16213e')
top5 = df_clean.groupby('Sales_Rep')['Sales'].sum().nlargest(5).sort_values()
ax4.barh(top5.index, top5.values, color='#3498db')
ax4.set_title('Top 5 Sales Reps', color='white', fontweight='bold')
ax4.tick_params(colors='white')
for spine in ax4.spines.values(): spine.set_edgecolor('#444')

# ── MAIN TITLE ──
fig.suptitle('SALES ANALYTICS DASHBOARD  |  2021–2023',
             fontsize=18, fontweight='bold', color='white', y=1.01)

plt.savefig('../outputs/chart14_final_dashboard.png',
            bbox_inches='tight', facecolor='#1a1a2e', dpi=150)
plt.show()
print("✅ Final Dashboard saved!")