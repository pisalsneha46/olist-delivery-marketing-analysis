"""Olist step 2: regression controlling for confounders + review-text themes.
Usage: python olist_regression_text.py <folder with the 9 Olist CSVs> [output folder]
Needs: pandas numpy scipy statsmodels matplotlib
"""
import sys, os, re, unicodedata
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

data = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else "olist_output2"
os.makedirs(out, exist_ok=True)
FOLLOW_UP_DAYS = 90
rd = lambda n, **k: pd.read_csv(os.path.join(data, n), **k)

ts = ["order_purchase_timestamp", "order_delivered_customer_date", "order_estimated_delivery_date"]
orders = rd("olist_orders_dataset.csv", parse_dates=ts)
customers = rd("olist_customers_dataset.csv")
items = rd("olist_order_items_dataset.csv")
reviews = rd("olist_order_reviews_dataset.csv")
products = rd("olist_products_dataset.csv")
trans = rd("product_category_name_translation.csv")
sellers = rd("olist_sellers_dataset.csv")
geo = rd("olist_geolocation_dataset.csv")

# ---------- build order-level table ----------
geo_p = geo.groupby("geolocation_zip_code_prefix").agg(lat=("geolocation_lat", "mean"), lng=("geolocation_lng", "mean"))
def km(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lng2-lng1)/2)**2
    return 6371 * 2 * np.arcsin(np.sqrt(a))

first_item = items.sort_values(["order_id", "order_item_id"]).groupby("order_id").head(1)
first_item = (first_item.merge(sellers[["seller_id", "seller_zip_code_prefix", "seller_state"]], on="seller_id", how="left")
              .merge(products[["product_id", "product_category_name"]], on="product_id", how="left")
              .merge(trans, on="product_category_name", how="left"))
first_item["category"] = first_item.product_category_name_english.fillna(first_item.product_category_name).fillna("unknown")
agg = items.groupby("order_id").agg(n_items=("order_item_id", "count"), price=("price", "sum"), freight=("freight_value", "sum")).reset_index()
rev = reviews.groupby("order_id").review_score.mean().rename("review_score").reset_index()

o = (orders.merge(customers, on="customer_id", how="left").merge(agg, on="order_id", how="left")
     .merge(first_item[["order_id", "seller_zip_code_prefix", "seller_state", "category"]], on="order_id", how="left")
     .merge(rev, on="order_id", how="left"))
o = o.merge(geo_p.add_prefix("c_"), left_on="customer_zip_code_prefix", right_index=True, how="left")
o = o.merge(geo_p.add_prefix("s_"), left_on="seller_zip_code_prefix", right_index=True, how="left")
o["distance_km"] = km(o.c_lat, o.c_lng, o.s_lat, o.s_lng)
assert o.order_id.is_unique

d = o[(o.order_status == "delivered") & o.order_delivered_customer_date.notna() & o.order_estimated_delivery_date.notna()
      & o.review_score.notna() & o.price.notna() & o.distance_km.notna()].copy()
dd = d.order_delivered_customer_date.dt.normalize(); ed = d.order_estimated_delivery_date.dt.normalize()
d["late"] = (dd > ed).astype(int)
d["days_late"] = (dd - ed).dt.days.clip(lower=0)
d["promised_days"] = (ed - d.order_purchase_timestamp.dt.normalize()).dt.days
d["same_state"] = (d.customer_state == d.seller_state).astype(int)
d["log_price"] = np.log1p(d.price); d["log_freight"] = np.log1p(d.freight)
d["log_distance"] = np.log1p(d.distance_km)
d["quarter"] = d.order_purchase_timestamp.dt.to_period("Q").astype(str)
top = d.category.value_counts().head(12).index
d["category"] = d.category.where(d.category.isin(top), "other")
d["low_review"] = (d.review_score <= 2).astype(int)
print(f"Regression sample: {len(d):,} delivered orders with review, price and distance")

def show(model, names, title):
    ci = model.conf_int()
    print(f"\n{title}")
    for n in names:
        print(f"  {n:14s} coef={model.params[n]:8.4f}  95% CI [{ci.loc[n,0]:.4f}, {ci.loc[n,1]:.4f}]  p={model.pvalues[n]:.3g}")
    print(f"  n={int(model.nobs):,}  R2/pseudoR2={getattr(model,'rsquared',getattr(model,'prsquared',float('nan'))):.3f}")

def build_controls(df):
    cols = ["log_price", "log_freight", "n_items", "log_distance", "same_state", "promised_days"]
    cats = ["category", "customer_state", "quarter"]
    parts = [c for c in cols if df[c].nunique() > 1] + [f"C({c})" for c in cats if df[c].nunique() > 1]
    return " + ".join(parts)
controls = build_controls(d)
print("\n==== A. Review score (OLS, robust SE) ====")
m0 = smf.ols("review_score ~ late", d).fit(cov_type="HC1")
m1 = smf.ols(f"review_score ~ late + {controls}", d).fit(cov_type="HC1")
show(m0, ["late"], "A1 raw difference (no controls)")
show(m1, ["late"], "A2 late, controlling for price, freight, distance, category, state, quarter, promised time")
m2 = smf.ols(f"review_score ~ days_late + {controls}", d).fit(cov_type="HC1")
show(m2, ["days_late"], "A3 each extra day late (controlled)")
print("  Reading: compare A1 and A2. If the 'late' coefficient stays large and significant after controls,")
print("  the delay effect is not just explained by distance or product mix. It is still observational.")

print("\n==== B. Low review (1-2 stars), logistic ====")
l1 = smf.logit(f"low_review ~ late + {controls}", d).fit(disp=0, cov_type="HC1")
ci = l1.conf_int().loc["late"]
print(f"  odds ratio for late = {np.exp(l1.params['late']):.2f}  (95% CI {np.exp(ci[0]):.2f} to {np.exp(ci[1]):.2f}), p={l1.pvalues['late']:.3g}")
d["pred_low"] = l1.predict(d)
print("  Average predicted P(low review): on time = %.3f, late = %.3f" % (d.loc[d.late == 0, "pred_low"].mean(), d.loc[d.late == 1, "pred_low"].mean()))

print("\n==== C. Repeat purchase within %d days (first orders), logistic ====" % FOLLOW_UP_DAYS)
allo = o.dropna(subset=["customer_unique_id"]).sort_values("order_purchase_timestamp")
first = allo.groupby("customer_unique_id").head(1).set_index("customer_unique_id")
second = allo.groupby("customer_unique_id").nth(1).set_index("customer_unique_id")
first["nxt"] = second.order_purchase_timestamp
first["repeat"] = (((first.nxt - first.order_purchase_timestamp).dt.days <= FOLLOW_UP_DAYS) & first.nxt.notna()).astype(int)
cutoff = o.order_purchase_timestamp.max() - pd.Timedelta(days=FOLLOW_UP_DAYS)
f = first[(first.order_status == "delivered") & (first.order_purchase_timestamp <= cutoff) &
          first.order_delivered_customer_date.notna() & first.order_estimated_delivery_date.notna() &
          first.price.notna() & first.distance_km.notna()].copy()
fd = f.order_delivered_customer_date.dt.normalize(); fe = f.order_estimated_delivery_date.dt.normalize()
f["late"] = (fd > fe).astype(int)
f["log_price"] = np.log1p(f.price); f["log_freight"] = np.log1p(f.freight); f["log_distance"] = np.log1p(f.distance_km)
f["quarter"] = f.order_purchase_timestamp.dt.to_period("Q").astype(str)
f["category"] = f.category.where(f.category.isin(top), "other")
print(f"  eligible first orders: {len(f):,}, repeaters: {int(f.repeat.sum()):,} ({f.repeat.mean():.2%}), late first orders: {int(f.late.sum()):,}")
r1 = smf.logit("repeat ~ late + " + " + ".join([c for c in ["log_price","log_freight","log_distance"] if f[c].nunique()>1] + [f"C({c})" for c in ["category","customer_state","quarter"] if f[c].nunique()>1]), f).fit(disp=0, cov_type="HC1")
ci = r1.conf_int().loc["late"]
print(f"  odds ratio for late first order = {np.exp(r1.params['late']):.2f}  (95% CI {np.exp(ci[0]):.2f} to {np.exp(ci[1]):.2f}), p={r1.pvalues['late']:.3g}")
print("  If the CI includes 1.0, there is no reliable evidence that late first deliveries reduce repeat buying.")

summary = pd.DataFrame({
    "model": ["A1 raw", "A2 controlled", "A3 per day late", "B odds ratio low review", "C odds ratio repeat"],
    "estimate": [m0.params["late"], m1.params["late"], m2.params["days_late"], np.exp(l1.params["late"]), np.exp(r1.params["late"])],
    "p_value": [m0.pvalues["late"], m1.pvalues["late"], m2.pvalues["days_late"], l1.pvalues["late"], r1.pvalues["late"]]})
summary.to_csv(os.path.join(out, "regression_summary.csv"), index=False)

# ---------- review text themes ----------
print("\n==== D. Review text themes (keyword method, Portuguese) ====")
def norm(s):
    s = unicodedata.normalize("NFKD", str(s).lower())
    return "".join(c for c in s if not unicodedata.combining(c))
themes = {
 "delivery delay": r"atras|demor|fora do prazo|alem do prazo|depois do prazo|nao chegou|ainda nao|nao recebi|nunca chegou|aguardando",
 "wrong/missing item": r"errad|faltand|faltou|veio outro|diferente|incompleto|so veio",
 "defect/damage/quality": r"defeito|quebrad|danific|qualidade|nao funciona|ruim|pessim",
 "seller/service": r"vendedor|atendimento|resposta|contato|loja",
 "refund/return": r"reembolso|devolu|estorno|devolver|cancel",
 "positive": r"otimo|excelente|recomend|perfeito|satisfeit|bom|chegou antes|rapido|ate antes",
}
txt = reviews.dropna(subset=["review_comment_message"]).copy()
txt["clean"] = txt.review_comment_message.map(norm)
txt = txt.merge(d[["order_id", "late", "days_late"]], on="order_id", how="inner")
txt["group"] = np.where(txt.late == 1, "late", "on time")
txt["rating_group"] = pd.cut(txt.review_score, [0, 2, 3, 5], labels=["1-2 stars", "3 stars", "4-5 stars"])
print(f"  reviews with comments among regression sample: {len(txt):,} of {len(d):,} ({len(txt)/len(d):.1%})")
for k, p in themes.items():
    txt[k] = txt.clean.str.contains(p, regex=True)
by_group = txt.groupby("group")[list(themes)].mean().T
by_rating = txt.groupby("rating_group", observed=True)[list(themes)].mean().T
print("\n  Share of commented reviews mentioning each theme, by delivery status:\n", by_group.round(3).to_string())
print("\n  Same, by star rating:\n", by_rating.round(3).to_string())
by_group.to_csv(os.path.join(out, "themes_by_delivery.csv")); by_rating.to_csv(os.path.join(out, "themes_by_rating.csv"))
fig, ax = plt.subplots(figsize=(8, 4)); by_group.plot.barh(ax=ax); ax.set_xlabel("Share of commented reviews"); ax.set_title("Review themes: late vs on-time orders")
fig.tight_layout(); fig.savefig(os.path.join(out, "themes_by_delivery.png"), dpi=150); plt.close(fig)
print("\n  Sample of 1-2 star comments on LATE orders (read these to check the keyword themes):")
for c in txt[(txt.late == 1) & (txt.review_score <= 2)].review_comment_message.sample(min(8, ((txt.late == 1) & (txt.review_score <= 2)).sum()), random_state=1):
    print("   -", str(c)[:160].replace("\n", " "))
print("\nSaved to", out)

