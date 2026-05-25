"""Generate 11 synthetic datasets mimicking common real-world Kaggle retail
schemas, then run the diagnose script on every one. Useful for demonstrating
the pipeline's robustness on data shapes the developer didn't manually try.

Run it directly:
    python tests/stress_test_datasets.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "tests" / "_stress_data"
OUT.mkdir(exist_ok=True)
np.random.seed(42)


def weekly(n: int, base: float, amp: float = 0.3) -> np.ndarray:
    t = np.arange(n)
    return np.maximum(0, base * (1 + amp * np.sin(t * 2*np.pi/7)) *
                       (1 + 0.15 * np.sin(t * 2*np.pi/365)) *
                       np.random.normal(1, 0.1, n))


def gen_all() -> list[Path]:
    """Generate the 11 stress-test datasets. Returns the file paths."""

    # 1. Superstore style — orders with date, region, sales, profit
    n = 3000
    dates = pd.to_datetime(np.random.choice(pd.date_range('2022-01-01', periods=730), n))
    pd.DataFrame({
        'Order Date': dates,
        'Region': np.random.choice(['East','West','Central','South'], n),
        'Category': np.random.choice(['Furniture','Office','Tech'], n),
        'Sales': np.random.exponential(200, n),
        'Profit': np.random.normal(30, 50, n),
        'Quantity': np.random.randint(1, 10, n),
    }).to_csv(OUT / '01_superstore_style.csv', index=False)

    # 2. M5 long-format
    rows = []
    for s in [f'STORE_{i:02d}' for i in range(10)]:
        base = np.random.uniform(20, 80)
        for it in [f'ITEM_{i:03d}' for i in range(30)]:
            sales = weekly(200, base * np.random.uniform(0.5, 2), 0.4)
            rows.extend({'date': d, 'item_id': it, 'store_id': s, 'sold': int(v)}
                        for d, v in zip(pd.date_range('2024-01-01', periods=200), sales))
    pd.DataFrame(rows).to_csv(OUT / '02_m5_style.csv', index=False)

    # 3. Olist Brazilian
    n = 5000
    dates = pd.to_datetime(pd.date_range('2023-01-01', periods=730).repeat(7))[:n]
    pd.DataFrame({
        'order_id': [f'O{i:06d}' for i in range(n)],
        'order_purchase_timestamp': dates,
        'customer_state': np.random.choice(['SP','RJ','MG','BA','RS','PR','SC'], n),
        'product_category_name': np.random.choice(['electronics','furniture','toys','health'], n),
        'price': np.random.exponential(80, n),
        'freight_value': np.random.uniform(5, 30, n),
        'payment_installments': np.random.choice([1,2,3,6,12], n),
    }).to_csv(OUT / '03_olist_brazilian.csv', index=False)

    # 4. Indian e-commerce
    n = 4000
    dates = pd.to_datetime(np.random.choice(pd.date_range('2023-04-01', periods=730), n))
    pd.DataFrame({
        'Order ID': [f'171-{np.random.randint(1000000,9999999)}-{np.random.randint(1000000,9999999)}' for _ in range(n)],
        'Date': dates,
        'Status': np.random.choice(['Shipped','Cancelled','Pending'], n),
        'Qty': np.random.randint(1, 5, n),
        'currency': 'INR',
        'Amount': np.random.uniform(200, 2000, n),
        'ship-state': np.random.choice(['MAHARASHTRA','KARNATAKA','TELANGANA','TAMIL NADU','UTTAR PRADESH'], n),
        'Category': np.random.choice(['kurta','set','top','western dress'], n),
    }).to_csv(OUT / '04_indian_ecom.csv', index=False)

    # 5. Grocery daily
    rows = []
    for p in ['Milk','Bread','Eggs','Cheese','Apple','Banana','Coffee','Tea','Rice','Pasta']:
        sales = weekly(400, np.random.uniform(30, 200), 0.3)
        rows.extend({'date': d, 'product': p, 'units_sold': int(v),
                     'price_per_unit': round(np.random.uniform(2, 10), 2)}
                    for d, v in zip(pd.date_range('2023-01-01', periods=400), sales))
    pd.DataFrame(rows).to_csv(OUT / '05_grocery_daily.csv', index=False)

    # 6. POS minimal
    n = 2000
    pd.DataFrame({
        'transaction_date': pd.date_range('2024-01-01', periods=n // 2).repeat(2)[:n],
        'transaction_total': np.random.exponential(45, n).round(2),
    }).to_csv(OUT / '06_pos_minimal.csv', index=False)

    # 7. Currency strings
    n = 1500
    pd.DataFrame({
        'Date': pd.date_range('2023-06-01', periods=n // 3).repeat(3)[:n],
        'Store': np.random.choice(['Downtown','Uptown','Mall','Airport','Suburb'], n),
        'Revenue': [f'${v:,.2f}' for v in np.random.uniform(50, 800, n)],
        'Cost': [f'${v:,.2f}' for v in np.random.uniform(20, 400, n)],
    }).to_csv(OUT / '07_currency_strings.csv', index=False)

    # 8. Excel artifacts (blank rows at top)
    n = 800
    df = pd.DataFrame({
        'Period': pd.date_range('2024-01-01', periods=n // 4).repeat(4)[:n],
        'Branch': np.random.choice(['B01','B02','B03','B04'], n),
        'Net Sales': np.random.uniform(1000, 5000, n),
        'Units': np.random.randint(10, 100, n),
    })
    blank = pd.DataFrame({c: [None]*5 for c in df.columns})
    pd.concat([blank, df], ignore_index=True).to_csv(OUT / '08_excel_artifacts.csv', index=False)

    # 9. Rossmann clone
    rows = []
    for s in range(50):
        base = np.random.uniform(2000, 9000)
        sales = weekly(365, base, 0.25)
        promo = np.random.choice([0, 1], 365, p=[0.7, 0.3])
        sales = sales * (1 + 0.4 * promo)
        rows.extend({'Store': s+1, 'DayOfWeek': d.dayofweek+1, 'Date': d,
                     'Sales': int(sa), 'Customers': int(sa/12), 'Open': 1,
                     'Promo': pr, 'StateHoliday': '0', 'SchoolHoliday': 0}
                    for d, sa, pr in zip(pd.date_range('2024-01-01', periods=365), sales, promo))
    pd.DataFrame(rows).to_csv(OUT / '09_rossmann_clone.csv', index=False)

    # 10. Restaurant chain
    n = 6000
    dates = pd.date_range('2024-01-01', periods=300).repeat(20)[:n]
    pd.DataFrame({
        'order_datetime': dates,
        'location_name': np.random.choice(['Times Sq','Soho','Brooklyn','Queens','Bronx','Midtown'], n),
        'meal_type': np.random.choice(['Breakfast','Lunch','Dinner','Snack'], n),
        'order_total_usd': np.random.exponential(35, n).round(2),
        'num_items': np.random.randint(1, 8, n),
        'staff_count': np.random.randint(3, 12, n),
    }).to_csv(OUT / '10_restaurant_chain.csv', index=False)

    # 11. SaaS subscriptions
    rows = []
    for c in range(200):
        plan = np.random.choice(['Basic','Pro','Enterprise'], p=[0.5, 0.35, 0.15])
        mrr = {'Basic': 29, 'Pro': 99, 'Enterprise': 499}[plan]
        start = np.random.randint(0, 18)
        for m in range(start, 24):
            rows.append({
                'month': pd.date_range('2023-01-01', periods=24, freq='MS')[m],
                'customer_id': f'CUST_{c:04d}',
                'plan_tier': plan,
                'mrr_usd': mrr,
            })
    pd.DataFrame(rows).to_csv(OUT / '11_saas_subscriptions.csv', index=False)

    return sorted(OUT.glob('*.csv'))


def main() -> int:
    print("Generating 11 synthetic datasets mimicking real-world Kaggle retail schemas…")
    files = gen_all()
    print(f"Generated in {OUT}\n")

    print(f"Running diagnose on each — this validates all 13 pipeline stages.\n")
    print(f"  {'Dataset':<32}  {'Status':<8}")
    print(f"  {'-'*32}  {'-'*8}")

    results = []
    for f in files:
        out = subprocess.run(
            ['python3', str(REPO / 'diagnose.py'), str(f)],
            capture_output=True, text=True, timeout=240,
        )
        # Look for the success line in the summary section
        passed = 'stages passed in' in out.stdout and '✗' not in out.stdout
        results.append((f.name, passed))
        icon = '✅ PASS' if passed else '❌ FAIL'
        label = f.name.replace('.csv','').replace('_',' ').title()
        print(f"  {label:<32}  {icon}")

    n_pass = sum(p for _,p in results)
    print(f"\n  Total: {n_pass}/{len(results)} passed all 13 pipeline stages end-to-end\n")
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
