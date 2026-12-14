# olist-delivery-marketing-analysis
Analysis of 99,441 Olist e-commerce orders (2016–2018) showing how late deliveries relate to customer reviews, repeat purchases and seller performance, plus a GA4 measurement plan. Python, pandas, statsmodels.

# From Late Deliveries to Loyal Customers

An analytics roadmap for Olist, a Brazilian platform that helps small
businesses sell across major marketplaces through a single account.

This is a first-pass analysis of the public Olist e-commerce dataset
(99,441 orders, September 2016 to October 2018). It studies how
delivery performance and seller service relate to customer
satisfaction and repeat purchases, then proposes improvements,
experiments and a GA4 measurement plan.

## Key findings
- 96,470 delivered orders; 93.2% arrived on time.
- Late orders (6.8%) averaged 2.27 stars versus 4.29 for on-time orders.
- The gap stays about the same after controlling for price, freight,
  distance, category, state, quarter and promised delivery time
  (-2.02 stars raw, -1.99 adjusted).
- Late orders have about 17 times the odds of a 1-2 star review.
- Repeat purchases are rare (about 2.2% within 90 days). There is no
  statistically reliable link between a late first delivery and
  repeat buying (odds ratio 0.86, 95% CI 0.71 to 1.05).
- Performance varies by seller and region: of 627 sellers with at
  least 30 orders, the median on-time rate is 94.5% and the weakest
  is about 67%.
- Half of written comments on late orders mention delay, but delay
  accounts for only about 31% of low-rated comments.

## Methods
Order-level table built by aggregating before joining; OLS with
robust (HC1) standard errors; logistic regression (odds ratios);
Portuguese keyword matching for review themes; seller scorecard.

## Recommendations
Weekly Green/Amber/Red seller scorecard, realistic delivery estimates
with early delay alerts, post-purchase messaging tests, and GA4
tracking of merchant onboarding.

## Limitations
Observational data, keyword-based text analysis, and incomplete
logistic-model convergence. Third-party traffic figures (Similarweb)
are estimates.

## Data
Brazilian E-Commerce Public Dataset by Olist (Kaggle):
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
The raw CSVs are not included. Download them and unzip into `olist/`.

## Run it
    pip install pandas numpy scipy statsmodels matplotlib
    python src/olist_first_pass.py olist results
    python src/olist_regression_text.py olist results2

## AI use
AI helped generate the descriptive and text-analysis code. The code
was reviewed and run by the authors, who ran the regressions and
verified the findings.
