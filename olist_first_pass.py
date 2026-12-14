"""Olist first-pass analysis.
Usage: python olist_first_pass.py <folder with the 9 Olist CSVs> [output folder]
Produces printed summary tables, CSVs, and PNG charts in the output folder.
"""
import sys, os
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

data = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else "olist_output"
os.makedirs(out, exist_ok=True)
FOLLOW_UP_DAYS = 90
MIN_SELLER_ORDERS = 30

def rd(name, **kw):
    return pd.read_csv(os.path.join(data, name), **kw)

ts = ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
      "order_delivered_customer_date", "order_estimated_delivery_date"]
orders = rd("olist_orders_dataset.csv", parse_dates=ts)
customers = rd("olist_customers_dataset.csv")
items = rd("olist_order_items_dataset.csv")
reviews = rd("olist_order_reviews_dataset.csv")
products = rd("olist_products_dataset.csv")
trans = rd("product_category_name_translation.csv")
sellers = rd("olist_sellers_dataset.csv")

print("== 1. Row counts and date range ==")
for n, df in [("orders", orders), ("customers", customers), ("order_items", items),
              ("reviews", reviews), ("products", products), ("sellers", sellers)]:
    print(f"{n:12s} {len(df):>8,}")
print("Purchase dates:", orders.order_purchase_timestamp.min().date(), "to", orders.order_purchase_timestamp.max().date())
print("\nOrder status counts:\n", orders.order_status.value_counts().to_string())

# ---- order-level table (aggregate before joining) ----
item_agg = items.groupby("order_id").agg(items=("order_item_id", "count"),
                                         merch_value=("price", "sum"),
                                         freight=("freight_value", "sum"),
                                         n_sellers=("seller_id", "nunique")).reset_index()
rev_agg = reviews.groupby("order_id").agg(review_score=("review_score", "mean"),
                                          n_reviews=("review_id", "count")).reset_index()
o = (orders.merge(customers[["customer_id", "customer_unique_id", "customer_state"]], on="customer_id", how="left")
           .merge(item_agg, on="order_id", how="left")
           .merge(rev_agg, on="order_id", how="left"))
assert o.order_id.is_unique, "order_id duplicated after joins"
print("\nOrder rows before/after joins:", len(orders), len(o))
print("Merchandise value before/after:", round(items.price.sum(), 2), round(o.merch_value.sum(), 2))

# ---- delivered subset and delay measures ----
d = o[(o.order_status == "delivered") &
      o.order_delivered_customer_date.notna() & o.order_estimated_delivery_date.notna()].copy()
print(f"\nDelivered orders with both dates: {len(d):,} of {len(o):,} ({len(d)/len(o):.1%})")
d["deliv_date"] = d.order_delivered_customer_date.dt.normalize()
d["est_date"] = d.order_estimated_delivery_date.dt.normalize()
d["days_late"] = (d.deliv_date - d.est_date).dt.days.clip(lower=0)
d["late"] = d.deliv_date > d.est_date
d["delivery_days"] = (d.order_delivered_customer_date - d.order_purchase_timestamp).dt.total_seconds() / 86400
d["low_review"] = d.review_score <= 2

print("\n== 2. KPI baseline ==")
print(f"On-time delivery rate: {1 - d.late.mean():.1%}")
print(f"Median delivery days: {d.delivery_days.median():.1f} | mean {d.delivery_days.mean():.1f}")
print(f"Average review score: {d.review_score.mean():.2f} | low-review share (1-2): {d.low_review.mean():.1%}")
aov = d.merch_value.sum() / d.order_id.nunique()
print(f"Average order value (items only): {aov:.2f} | avg freight per order: {d.freight.mean():.2f}")

# ---- reviews vs delivery ----
print("\n== 3. Review score: on-time vs late ==")
g = d.dropna(subset=["review_score"]).groupby("late").review_score.agg(["count", "mean", "median"])
g.index = g.index.map({False: "on time", True: "late"})
print(g.round(3).to_string())
a = d[(~d.late) & d.review_score.notna()].review_score
b = d[d.late & d.review_score.notna()].review_score
if len(a) > 1 and len(b) > 1:
    u = stats.mannwhitneyu(a, b, alternative="two-sided")
    print(f"Mann-Whitney U p-value: {u.pvalue:.3g}")
bins = [-1, 0, 3, 7, 10**6]
labels = ["on time", "1-3 days late", "4-7 days late", ">7 days late"]
d["delay_group"] = pd.cut(d.days_late.where(d.late, 0), bins=bins, labels=labels)
dg = d.groupby("delay_group", observed=True).agg(orders=("order_id", "count"),
                                                avg_review=("review_score", "mean"),
                                                low_review_share=("low_review", "mean"))
print("\nBy delay size:\n", dg.round(3).to_string())
dg.to_csv(os.path.join(out, "review_by_delay_group.csv"))
print("\nCorrelation (Pearson) days_late vs review_score:",
      round(d[["days_late", "review_score"]].dropna().corr().iloc[0, 1], 3))

# ---- repeat purchase (customer_unique_id) ----
print("\n== 4. Repeat purchase (customer_unique_id), %d-day window ==" % FOLLOW_UP_DAYS)
allo = o.dropna(subset=["customer_unique_id"]).sort_values("order_purchase_timestamp")
cnt = allo.groupby("customer_unique_id").order_id.nunique()
print(f"Customers: {len(cnt):,} | with 2+ orders: {(cnt>1).sum():,} ({(cnt>1).mean():.1%})")
first = allo.groupby("customer_unique_id").head(1).set_index("customer_unique_id")
second = allo.groupby("customer_unique_id").nth(1).set_index("customer_unique_id")
first["next_purchase"] = second.order_purchase_timestamp
first["repeat_window"] = ((first.next_purchase - first.order_purchase_timestamp).dt.days <= FOLLOW_UP_DAYS) & first.next_purchase.notna()
cutoff = o.order_purchase_timestamp.max() - pd.Timedelta(days=FOLLOW_UP_DAYS)
f = first[(first.order_status == "delivered") & (first.order_purchase_timestamp <= cutoff) &
          first.order_delivered_customer_date.notna() & first.order_estimated_delivery_date.notna()].copy()
f["late"] = f.order_delivered_customer_date.dt.normalize() > f.order_estimated_delivery_date.dt.normalize()
r = f.groupby("late").agg(customers=("repeat_window", "size"), repeat_rate=("repeat_window", "mean"))
r.index = r.index.map({False: "first order on time", True: "first order late"})
print(r.round(4).to_string())
print(f"Overall repeat rate within {FOLLOW_UP_DAYS} days: {f.repeat_window.mean():.2%}")
if f.late.nunique() == 2:
    tab = pd.crosstab(f.late, f.repeat_window)
    chi = stats.chi2_contingency(tab)
    print(f"Chi-square p-value (late vs repeat): {chi[1]:.3g}")
r.to_csv(os.path.join(out, "repeat_by_first_delivery.csv"))

# ---- sellers ----
print("\n== 5. Seller scorecard (min %d delivered orders) ==" % MIN_SELLER_ORDERS)
si = items.merge(d[["order_id", "late", "review_score", "low_review"]], on="order_id")
sc = si.drop_duplicates(["order_id", "seller_id"]).groupby("seller_id").agg(
    orders=("order_id", "nunique"), on_time_rate=("late", lambda s: 1 - s.mean()),
    avg_review=("review_score", "mean"), low_review_share=("low_review", "mean"))
rev_by_seller = items.groupby("seller_id").price.sum().rename("merch_value")
sc = sc.join(rev_by_seller).join(sellers.set_index("seller_id")[["seller_state"]])
sc = sc[sc.orders >= MIN_SELLER_ORDERS].sort_values("orders", ascending=False)
print(f"Sellers meeting threshold: {len(sc)} of {items.seller_id.nunique()}")
print(sc.head(10).round(3).to_string())
sc.to_csv(os.path.join(out, "seller_scorecard.csv"))

# ---- categories and states ----
print("\n== 6. Top categories and states ==")
cat = (items.merge(products[["product_id", "product_category_name"]], on="product_id", how="left")
            .merge(trans, on="product_category_name", how="left"))
cat["category"] = cat.product_category_name_english.fillna(cat.product_category_name)
ct = cat.groupby("category").agg(orders=("order_id", "nunique"), merch_value=("price", "sum")).sort_values("merch_value", ascending=False)
ct["share"] = ct.merch_value / ct.merch_value.sum()
print(ct.head(10).round(3).to_string())
st = d.groupby("customer_state").agg(orders=("order_id", "count"), on_time_rate=("late", lambda s: 1 - s.mean()),
                                     avg_review=("review_score", "mean")).sort_values("orders", ascending=False)
print("\nBy customer state (top 10):\n", st.head(10).round(3).to_string())
ct.to_csv(os.path.join(out, "categories.csv")); st.to_csv(os.path.join(out, "states.csv"))

# ---- charts ----
m = o[o.order_status != "canceled"].set_index("order_purchase_timestamp").resample("MS").order_id.count()
fig, ax = plt.subplots(figsize=(8, 3.5)); m.plot(ax=ax); ax.set_title("Orders per month (check partial months at the ends)")
ax.set_xlabel(""); fig.tight_layout(); fig.savefig(os.path.join(out, "orders_per_month.png"), dpi=150); plt.close(fig)
fig, ax = plt.subplots(figsize=(6, 3.5)); dg.avg_review.plot.bar(ax=ax); ax.set_ylabel("Average review score")
ax.set_title("Review score by delivery delay"); ax.set_xlabel(""); plt.xticks(rotation=0); fig.tight_layout()
fig.savefig(os.path.join(out, "review_by_delay.png"), dpi=150); plt.close(fig)
print("\nSaved CSVs and charts to", out)

