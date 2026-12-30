#!/usr/bin/env python
"""
Script to generate synthetic customer transactions with behavioral archetypes
and intentional data flaws (messiness) for data wrangling practice.
"""

import os
import random
import numpy as np
import pandas as pd
from faker import Faker

def generate_data(n_customers=2000, snapshot_date_str="2026-06-18", seed=42, write_files=True):
    # Set seeds for reproducibility
    np.random.seed(seed)
    random.seed(seed)
    Faker.seed(seed)
    faker = Faker()

    snapshot_date = pd.Timestamp(snapshot_date_str)
    
    # 1. Define customer archetypes and their profile characteristics
    # Structure: (recency_range, frequency_range, mean_order_amount, std_order_amount, signup_range_days)
    archetype_configs = {
        'champion': {
            'recency_range': (1, 14),
            'frequency_range': (12, 25),
            'mean_amount': 180.0,
            'std_amount': 40.0,
            'signup_days_ago': (180, 540)
        },
        'loyal': {
            'recency_range': (15, 45),
            'frequency_range': (8, 15),
            'mean_amount': 110.0,
            'std_amount': 25.0,
            'signup_days_ago': (180, 540)
        },
        'promising': {
            'recency_range': (1, 30),
            'frequency_range': (1, 2),
            'mean_amount': 70.0,
            'std_amount': 15.0,
            'signup_days_ago': (1, 45)
        },
        'needs_attention': {
            'recency_range': (46, 90),
            'frequency_range': (4, 7),
            'mean_amount': 85.0,
            'std_amount': 20.0,
            'signup_days_ago': (90, 360)
        },
        'at_risk': {
            'recency_range': (91, 180),
            'frequency_range': (3, 6),
            'mean_amount': 75.0,
            'std_amount': 20.0,
            'signup_days_ago': (120, 540)
        },
        'cant_lose_them': {
            'recency_range': (91, 180),
            'frequency_range': (8, 15),
            'mean_amount': 160.0,
            'std_amount': 35.0,
            'signup_days_ago': (180, 540)
        },
        'hibernating': {
            'recency_range': (181, 360),
            'frequency_range': (1, 2),
            'mean_amount': 45.0,
            'std_amount': 15.0,
            'signup_days_ago': (200, 540)
        },
        'one_time': {
            'recency_range': (90, 540), # recency is exactly the time since signup for 1 order
            'frequency_range': (1, 1),
            'mean_amount': 35.0,
            'std_amount': 10.0,
            'signup_days_ago': (90, 540)
        }
    }
    
    archetypes = list(archetype_configs.keys())
    # Probabilities matching the catalog/requirements
    probabilities = [0.10, 0.15, 0.10, 0.10, 0.15, 0.05, 0.15, 0.20]  # Sums to 1.0
    
    # 2. Generate Customer Master List
    countries = ['United States', 'United Kingdom', 'Canada', 'Germany', 'France', 'Australia']
    country_probs = [0.45, 0.20, 0.12, 0.10, 0.08, 0.05]
    
    customers_data = []
    transactions_data = []
    transaction_id_counter = 100001
    
    for customer_id in range(1001, 1001 + n_customers):
        # Choose archetype
        archetype = np.random.choice(archetypes, p=probabilities)
        config = archetype_configs[archetype]
        
        # Customer Profile details
        name = faker.name()
        first_name = name.split()[0].lower()
        last_name = name.split()[-1].lower()
        email = f"{first_name}.{last_name}{np.random.randint(10, 999)}@example.com"
        
        # Signup Date
        signup_min, signup_max = config['signup_days_ago']
        signup_days_ago = np.random.randint(signup_min, signup_max + 1)
        signup_date = snapshot_date - pd.Timedelta(days=signup_days_ago)
        
        country = np.random.choice(countries, p=country_probs)
        
        # Store in Customer Master List
        customers_data.append({
            'customer_id': customer_id,
            'name': name,
            'email': email,
            'signup_date': signup_date.strftime('%Y-%m-%d %H:%M:%S'),
            'country': country,
            'archetype': archetype # hidden column we'll drop or keep in a separate file
        })
        
        # 3. Generate Transactions for this customer
        # Determine frequency (number of purchases)
        freq_min, freq_max = config['frequency_range']
        frequency = np.random.randint(freq_min, freq_max + 1)
        
        # Determine last purchase date (recency constraint)
        rec_min, rec_max = config['recency_range']
        
        if archetype == 'one_time':
            # One-time buyer: transaction is exactly at signup_date
            transaction_dates = [signup_date]
        else:
            recency_days = np.random.randint(rec_min, rec_max + 1)
            # Ensure last purchase date is after signup_date
            last_purchase_date = snapshot_date - pd.Timedelta(days=recency_days)
            if last_purchase_date < signup_date:
                last_purchase_date = signup_date + pd.Timedelta(days=1)
            
            # Generate intermediate transaction dates
            if frequency == 1:
                transaction_dates = [last_purchase_date]
            else:
                # Distribute other dates between signup_date and last_purchase_date
                time_span_days = (last_purchase_date - signup_date).days
                if time_span_days <= 0:
                    transaction_dates = [signup_date] * frequency
                else:
                    # Choose random offsets
                    offsets = np.random.randint(0, time_span_days + 1, size=frequency - 1)
                    offsets = sorted(offsets)
                    transaction_dates = [signup_date + pd.Timedelta(days=int(offset)) for offset in offsets]
                    # Append the final verified purchase to meet the recency constraint
                    transaction_dates.append(last_purchase_date)
                    transaction_dates = sorted(transaction_dates)
        
        # Generate details for each transaction
        categories = ['Apparel', 'Electronics', 'Home & Kitchen', 'Books', 'Beauty']
        category_probs = [0.35, 0.25, 0.15, 0.15, 0.10]
        
        for t_date in transaction_dates:
            # Add random hour, minute, second to make it realistic
            hour = np.random.randint(8, 23)
            minute = np.random.randint(0, 60)
            second = np.random.randint(0, 60)
            t_datetime = pd.Timestamp(t_date.year, t_date.month, t_date.day, hour, minute, second)
            
            # Generate Order Amount
            mean_amt = config['mean_amount']
            std_amt = config['std_amount']
            order_amount = max(5.0, np.random.normal(loc=mean_amt, scale=std_amt))
            order_amount = round(order_amount, 2)
            
            # Generate Item Count (somewhat correlated with order amount)
            # Base items count on order amount, but add some random variation
            base_items = max(1, int(order_amount / 35.0))
            item_count = base_items + np.random.randint(-1, 3)
            item_count = max(1, item_count)
            
            # Product Category
            category = np.random.choice(categories, p=category_probs)
            
            transactions_data.append({
                'transaction_id': transaction_id_counter,
                'customer_id': customer_id,
                'transaction_date': t_datetime,
                'order_amount': order_amount,
                'item_count': item_count,
                'category': category
            })
            transaction_id_counter += 1

    df_customers = pd.DataFrame(customers_data)
    df_transactions = pd.DataFrame(transactions_data)
    
    # 4. Inject controlled messiness (~2-5% of rows)
    
    # Flaw A: Duplicate rows (~3% of rows)
    # We will duplicate both transaction_id and contents
    n_dups = int(len(df_transactions) * 0.03)
    dup_indices = np.random.choice(df_transactions.index, size=n_dups, replace=False)
    dups_df = df_transactions.loc[dup_indices].copy()
    # To simulate duplicate transactions, we append them
    df_transactions = pd.concat([df_transactions, dups_df], ignore_index=True)
    
    # Flaw B: Invalid order_amount values (~1% of rows <= 0 or negative)
    n_invalid = int(len(df_transactions) * 0.01)
    invalid_indices = np.random.choice(df_transactions.index, size=n_invalid, replace=False)
    for idx in invalid_indices:
        # 80% negative, 20% zero
        if np.random.rand() < 0.8:
            df_transactions.loc[idx, 'order_amount'] = -1 * abs(df_transactions.loc[idx, 'order_amount'])
        else:
            df_transactions.loc[idx, 'order_amount'] = 0.00
            
    # Flaw C: Mixed transaction_date formats/strings (~3% of rows)
    # We convert the timestamps to varying string formats for date parsing practice in Excel/SQL
    df_transactions['transaction_date_str'] = df_transactions['transaction_date'].dt.strftime('%Y-%m-%d %H:%M:%S')
    n_date_mix = int(len(df_transactions) * 0.03)
    date_mix_indices = np.random.choice(df_transactions.index, size=n_date_mix, replace=False)
    
    for idx in date_mix_indices:
        dt_val = df_transactions.loc[idx, 'transaction_date']
        rand_type = np.random.randint(0, 3)
        if rand_type == 0:
            # e.g., "03/14/2026"
            df_transactions.loc[idx, 'transaction_date_str'] = dt_val.strftime('%m/%d/%Y')
        elif rand_type == 1:
            # e.g., "14-Mar-2026"
            df_transactions.loc[idx, 'transaction_date_str'] = dt_val.strftime('%d-%b-%Y')
        else:
            # e.g., "2026/03/14"
            df_transactions.loc[idx, 'transaction_date_str'] = dt_val.strftime('%Y/%m/%d')
            
    # Replace the transaction_date column with the string-mixed representation
    df_transactions['transaction_date'] = df_transactions['transaction_date_str']
    df_transactions.drop(columns=['transaction_date_str'], inplace=True)
    
    # Flaw D: Blank/Missing Category values (~1% of rows)
    n_missing_cat = int(len(df_transactions) * 0.01)
    missing_cat_indices = np.random.choice(df_transactions.index, size=n_missing_cat, replace=False)
    df_transactions.loc[missing_cat_indices, 'category'] = None
    
    # 5. Shuffle rows (to avoid order by customer_id)
    df_transactions = df_transactions.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df_customers = df_customers.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    
    if not write_files:
        return df_customers, df_transactions

    # Resolve output paths from the repository, not the caller working directory.
    root = __import__('pathlib').Path(__file__).resolve().parents[2]
    data_dir = root / 'data'
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # 6. Write files
    # We output raw_transactions.csv
    df_transactions.to_csv(data_dir / 'raw_transactions.csv', index=False)
    # We output raw_customers.csv for Excel XLOOKUP/VLOOKUP joins
    df_customers.to_csv(data_dir / 'raw_customers.csv', index=False)
    
    print(f"Successfully generated datasets:")
    print(f" - Customers: {len(df_customers)} rows written to 'data/raw_customers.csv'")
    print(f" - Transactions: {len(df_transactions)} rows written to 'data/raw_transactions.csv'")
    
    # Basic statistics to confirm rules
    n_neg = (df_transactions['order_amount'] < 0).sum()
    n_zero = (df_transactions['order_amount'] == 0).sum()
    n_null_cat = df_transactions['category'].isna().sum()
    print(f"Verification Check:")
    print(f" - Negative order amounts: {n_neg}")
    print(f" - Zero order amounts: {n_zero}")
    print(f" - Missing categories: {n_null_cat}")
    return df_customers, df_transactions

if __name__ == '__main__':
    generate_data()

