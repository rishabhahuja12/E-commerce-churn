-- Canonical PostgreSQL RFM query. Bind snapshot date as the first parameter.
WITH customer_rfm AS (
    SELECT c.customer_id,
           GREATEST(0, FLOOR(EXTRACT(EPOCH FROM (%s::timestamp - MAX(t.transaction_date))) / 86400))::int AS recency,
           COUNT(DISTINCT t.transaction_id) AS frequency,
           SUM(t.order_amount)::numeric(12,2) AS monetary
    FROM customers c JOIN raw_transactions t USING (customer_id)
    GROUP BY c.customer_id
), scored AS (
    SELECT *, NTILE(5) OVER (ORDER BY recency ASC, customer_id ASC) AS r_score,
              NTILE(5) OVER (ORDER BY frequency DESC, customer_id ASC) AS f_score,
              NTILE(5) OVER (ORDER BY monetary DESC, customer_id ASC) AS m_score
    FROM customer_rfm
)
SELECT *,
       CONCAT(r_score, f_score, m_score) AS rfm_score,
       CASE
         WHEN r_score >= 4 AND f_score >= 4 THEN 'Champions'
         WHEN r_score BETWEEN 3 AND 5 AND f_score BETWEEN 3 AND 5 THEN 'Loyal Customers'
         WHEN r_score >= 4 AND f_score <= 2 THEN 'Promising / New'
         WHEN r_score = 3 AND f_score = 3 THEN 'Needs Attention'
         WHEN r_score <= 2 AND f_score >= 4 THEN 'Can''t Lose Them'
         WHEN r_score <= 2 AND f_score = 3 THEN 'At Risk'
         ELSE 'Hibernating / Lost'
       END AS rfm_segment,
       (frequency >= 2 AND recency >= 90) AS churn_event
FROM scored;

-- Cohort retention
WITH first_purchase AS (
    SELECT customer_id, DATE_TRUNC('month', MIN(transaction_date)) AS cohort_month
    FROM raw_transactions GROUP BY customer_id
), activity AS (
    SELECT t.customer_id, f.cohort_month, DATE_TRUNC('month', t.transaction_date) AS activity_month
    FROM raw_transactions t JOIN first_purchase f USING (customer_id)
), indexed AS (
    SELECT *, ((EXTRACT(YEAR FROM activity_month)-EXTRACT(YEAR FROM cohort_month))*12
             + EXTRACT(MONTH FROM activity_month)-EXTRACT(MONTH FROM cohort_month))::int AS month_index
    FROM activity
), counts AS (
    SELECT cohort_month, month_index, COUNT(DISTINCT customer_id) AS active_customers
    FROM indexed GROUP BY cohort_month, month_index
), sizes AS (
    SELECT cohort_month, COUNT(DISTINCT customer_id) AS cohort_size
    FROM first_purchase GROUP BY cohort_month
)
SELECT c.*, s.cohort_size,
       c.active_customers::numeric / NULLIF(s.cohort_size,0) AS retention_rate
FROM counts c JOIN sizes s USING (cohort_month)
ORDER BY cohort_month, month_index;


