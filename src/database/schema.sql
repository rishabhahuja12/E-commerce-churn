-- Database schema for E-Commerce Customer Retention & Churn Risk analytics

-- Drop tables if they exist to start fresh
DROP TABLE IF EXISTS customer_analytics CASCADE;
DROP TABLE IF EXISTS raw_transactions CASCADE;
DROP TABLE IF EXISTS customers CASCADE;

-- 1. Customers Table
CREATE TABLE customers (
    customer_id INT PRIMARY KEY, -- Using explicit customer IDs from generated list
    name VARCHAR(100) NOT NULL,
    email VARCHAR(150) UNIQUE NOT NULL,
    signup_date TIMESTAMP NOT NULL,
    country VARCHAR(100) NOT NULL
);

-- 2. Raw Transactions Table (Loads the cleaned transactions)
CREATE TABLE raw_transactions (
    transaction_id INT PRIMARY KEY, -- Using explicit transaction IDs from generator
    customer_id INT REFERENCES customers(customer_id) ON DELETE CASCADE,
    transaction_date TIMESTAMP NOT NULL,
    order_amount DECIMAL(10, 2) NOT NULL CHECK (order_amount > 0),
    item_count INT NOT NULL CHECK (item_count > 0),
    category VARCHAR(50) NOT NULL
);

-- 3. Customer Analytics Table (For RFM scoring & Churn probability write-backs)
CREATE TABLE customer_analytics (
    customer_id INT PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
    recency INT NOT NULL,                  -- Days since last transaction
    frequency INT NOT NULL,                -- Total count of transactions
    monetary DECIMAL(12, 2) NOT NULL,       -- Sum of all order amounts
    rfm_score VARCHAR(10) NOT NULL,        -- Concatenated string score (e.g. '555')
    rfm_segment VARCHAR(50) NOT NULL,      -- Classified cohort name
    churn_probability DECIMAL(5, 4),       -- ML probability of churn (0.0000 to 1.0000)
    risk_tier VARCHAR(20),                 -- Low, Medium, High Risk
    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Analytics query indexes. Transaction rows remain the read-only source for pipelines.
CREATE INDEX IF NOT EXISTS idx_raw_transactions_customer_date
    ON raw_transactions (customer_id, transaction_date DESC);
CREATE INDEX IF NOT EXISTS idx_customer_analytics_segment
    ON customer_analytics (rfm_segment);
CREATE INDEX IF NOT EXISTS idx_customer_analytics_risk
    ON customer_analytics (risk_tier);
