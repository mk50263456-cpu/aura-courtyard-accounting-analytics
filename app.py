import io
import os
import sqlite3
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Aura Courtyard — Real Estate & Apartment Management",
    page_icon="🏢",
    layout="wide",
)

DB_PATH = os.getenv("AURA_DB_PATH", "aura_courtyard_residency_2026.db")


def get_credential(key: str, default: str) -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.getenv(key, default)


# Login Credentials (Email/Username + Passcode via st.secrets / env with fallback)
ACCESS_USERNAME = get_credential("AURA_USERNAME", "hassan@auracourtyard.pk")
ACCESS_PASSCODE = get_credential("AURA_PASSCODE", "600619")

# Locked Owner Details
OWNER_NAME = "Hassan Wahla"
OWNER_PHONE = "+92 300 4519820"
OWNER_EMAIL = "hassan@auracourtyard.pk"

# Locked Brand Title & Subtitle
BRAND_NAME = "Aura Courtyard"
SUB_TITLE = "Real Estate & Apartment Management • 1 Jan 2026 – 31 Mar 2026"

# Aesthetic Pista Color Theme + Crisp Typography
st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(165deg, #f2faf3 0%, #e3f4e6 50%, #f5fbf6 100%);
            color: #14281d;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #d8eedc 0%, #c8e6ce 100%);
            border-right: 1px solid #a8d5b2;
        }
        [data-testid="stSidebar"] * {
            color: #14281d;
        }
        h1, h2, h3, h4, p, label, span, div {
            color: #14281d;
        }
        .aura-banner {
            position: relative;
            overflow: hidden;
            border-radius: 22px;
            padding: 30px 36px 40px 36px;
            margin-bottom: 18px;
            background: linear-gradient(135deg, #1b4d3e 0%, #2d6a4f 55%, #52b788 100%);
            box-shadow: 0 14px 32px rgba(27, 77, 62, 0.20);
        }
        .aura-banner::before {
            content: "";
            position: absolute;
            right: 28px;
            bottom: 0;
            width: 260px;
            height: 160px;
            background:
                linear-gradient(to top, rgba(255,255,255,0.22), rgba(255,255,255,0.03)) 0% 100% / 54px 118px no-repeat,
                linear-gradient(to top, rgba(255,255,255,0.28), rgba(255,255,255,0.04)) 33% 100% / 68px 152px no-repeat,
                linear-gradient(to top, rgba(255,255,255,0.18), rgba(255,255,255,0.02)) 68% 100% / 50px 102px no-repeat,
                linear-gradient(to top, rgba(255,255,255,0.24), rgba(255,255,255,0.03)) 98% 100% / 48px 130px no-repeat;
            opacity: 0.55;
            pointer-events: none;
        }
        .aura-title {
            position: relative;
            z-index: 2;
            font-size: 2.4rem;
            font-weight: 800;
            letter-spacing: 0.8px;
            margin: 0;
            color: #ffffff !important;
        }
        .aura-reflection {
            position: relative;
            z-index: 2;
            font-size: 1.75rem;
            font-weight: 700;
            letter-spacing: 0.8px;
            margin-top: 2px;
            color: rgba(255, 255, 255, 0.22) !important;
            transform: scaleY(-1);
            filter: blur(0.9px);
            user-select: none;
            pointer-events: none;
        }
        .aura-sub {
            position: relative;
            z-index: 2;
            margin-top: 6px;
            font-size: 1.0rem;
            font-weight: 500;
            color: #e8f8ed !important;
        }
        .welcome-box {
            background: rgba(255, 255, 255, 0.90);
            border-left: 5px solid #2d6a4f;
            border-top: 1px solid #b7e0c0;
            border-right: 1px solid #b7e0c0;
            border-bottom: 1px solid #b7e0c0;
            border-radius: 14px;
            padding: 16px 20px;
            margin-bottom: 16px;
            box-shadow: 0 6px 18px rgba(45, 106, 79, 0.08);
        }
        .owner-card, .ledger-card, .notice-box {
            background: rgba(255, 255, 255, 0.88);
            border: 1px solid #b7e0c0;
            border-radius: 16px;
            padding: 15px 18px;
            margin-bottom: 14px;
            box-shadow: 0 6px 18px rgba(45, 106, 79, 0.06);
        }
        [data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.88);
            border: 1px solid #b7e0c0;
            border-radius: 14px;
            padding: 12px 16px;
            box-shadow: 0 4px 12px rgba(45, 106, 79, 0.05);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

DEFAULT_ACCOUNTS = [
    ("Cash", "Asset", "L-01"),
    ("Residents Receivable", "Asset", "L-02"),
    ("Building Supplies", "Asset", "L-03"),
    ("Prepaid Expenses", "Asset", "L-04"),
    ("Apartment Property & Equipment", "Asset", "L-05"),
    ("Accumulated Depreciation - Property", "Asset", "L-06"),
    ("Accounts Payable", "Liability", "L-07"),
    ("Resident Security Deposits", "Liability", "L-08"),
    ("Lift & Maintenance Fund", "Liability", "L-09"),
    ("Outstanding Expenses", "Liability", "L-10"),
    ("Advance Rent from Residents", "Liability", "L-11"),
    ("Capital", "Equity", "L-12"),
    ("Drawings", "Equity", "L-13"),
    ("Apartment Rental Income", "Revenue", "L-14"),
    ("Resident Amenity & Parking Income", "Revenue", "L-15"),
    ("Direct Building & Resident Services Cost", "Expense", "L-16"),
    ("Manager & Staff Salaries Expense", "Expense", "L-17"),
    ("Lift & Common Area Maintenance Expense", "Expense", "L-18"),
    ("Utilities Expense", "Expense", "L-19"),
    ("Depreciation Expense", "Expense", "L-20"),
    ("Bad Debts Expense", "Expense", "L-21"),
    ("Miscellaneous Expense", "Expense", "L-22"),
    ("Income Summary", "Equity", "L-23"),
]

# Ordered Chronological Sequence (Jan -> Feb -> Mar 2026)
SAMPLE_24_TRANSACTIONS = [
    ("2026-01-02", "Flat A-1 — Owner initial capital deposited into residency cash", "Cash", "Capital", 950000.0, "Normal"),
    ("2026-01-04", "Lobby & Gate — Installed CCTV cameras, intercom & reception desk on credit", "Apartment Property & Equipment", "Accounts Payable", 165000.0, "Normal"),
    ("2026-01-06", "Flat A-1 — Resident Ayesha Siddiqui paid refundable security deposit", "Cash", "Resident Security Deposits", 55000.0, "Normal"),
    ("2026-01-08", "Flat A-1 — Received January apartment rent from Ayesha Siddiqui", "Cash", "Apartment Rental Income", 45000.0, "Normal"),
    ("2026-01-10", "Flat B-2 — Resident Bilal Mahmood moved in; January rent billed on credit", "Residents Receivable", "Apartment Rental Income", 48000.0, "Normal"),
    ("2026-01-13", "Flat C-1 — Resident Sana Raza paid January apartment rent in cash", "Cash", "Apartment Rental Income", 42000.0, "Normal"),
    ("2026-01-15", "Lift & Stairs — Collected January lift & maintenance fund from 3 flats", "Cash", "Lift & Maintenance Fund", 18000.0, "Normal"),
    ("2026-01-18", "Courtyard — Bought cleaning chemicals, mops & bulb stock in cash", "Building Supplies", "Cash", 14000.0, "Normal"),
    ("2026-01-30", "Staff Payroll — Paid January salaries to watchman, cleaner & caretaker", "Manager & Staff Salaries Expense", "Cash", 62000.0, "Normal"),
    ("2026-02-02", "Flat B-2 — Collected January due rent from Resident Bilal Mahmood", "Cash", "Residents Receivable", 48000.0, "Normal"),
    ("2026-02-05", "Flat A-1 — Received February apartment rent from Ayesha Siddiqui", "Cash", "Apartment Rental Income", 45000.0, "Normal"),
    ("2026-02-08", "Flat B-2 — Received February apartment rent from Bilal Mahmood", "Cash", "Apartment Rental Income", 48000.0, "Normal"),
    ("2026-02-11", "Flat C-1 — Received February apartment rent from Sana Raza", "Cash", "Apartment Rental Income", 42000.0, "Normal"),
    ("2026-02-14", "Lift & Stairs — Collected February lift & maintenance fund from residents", "Cash", "Lift & Maintenance Fund", 18000.0, "Normal"),
    ("2026-02-17", "Lift Servicing — Paid monthly lift greasing, cable check & corridor lights", "Lift & Common Area Maintenance Expense", "Cash", 15000.0, "Normal"),
    ("2026-02-20", "Building Cover — Paid prepaid property & fire insurance policy", "Prepaid Expenses", "Cash", 22000.0, "Normal"),
    ("2026-02-23", "Parking Lot — Collected resident car parking & rooftop amenity charges", "Cash", "Resident Amenity & Parking Income", 16000.0, "Normal"),
    ("2026-02-26", "Owner Draw — Owner withdrew cash for personal family expense", "Drawings", "Cash", 18000.0, "Normal"),
    ("2026-02-28", "Staff Payroll — Paid February salaries to watchman, cleaner & caretaker", "Manager & Staff Salaries Expense", "Cash", 62000.0, "Normal"),
    ("2026-03-03", "Flat D-1 — New resident Usman Tariq paid advance rent for April", "Cash", "Advance Rent from Residents", 46000.0, "Normal"),
    ("2026-03-07", "Flat A-1 — Received March apartment rent from Ayesha Siddiqui", "Cash", "Apartment Rental Income", 45000.0, "Normal"),
    ("2026-03-10", "Flat B-2 — Received March apartment rent from Bilal Mahmood", "Cash", "Apartment Rental Income", 48000.0, "Normal"),
    ("2026-03-16", "Utilities — Paid common-area electricity, water motor & gas bills", "Utilities Expense", "Cash", 24000.0, "Normal"),
    ("2026-03-31", "Staff Payroll — Paid March salaries to watchman, cleaner & caretaker", "Manager & Staff Salaries Expense", "Cash", 62000.0, "Normal"),
]


def get_conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_db():
    try:
        conn = get_conn()
        cur = conn.cursor()

        cur.execute("""
            CREATE TABLE IF NOT EXISTS accounts_master (
                account_name TEXT PRIMARY KEY,
                category TEXT CHECK(category IN ('Asset', 'Liability', 'Equity', 'Revenue', 'Expense')),
                page_no TEXT DEFAULT 'L-99'
            )
        """)

        cols = [r[1] for r in cur.execute("PRAGMA table_info(accounts_master)").fetchall()]
        if "page_no" not in cols:
            cur.execute("ALTER TABLE accounts_master ADD COLUMN page_no TEXT DEFAULT 'L-99'")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS journal_entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                entry_date TEXT,
                description TEXT,
                debit_account TEXT,
                credit_account TEXT,
                amount REAL,
                entry_type TEXT DEFAULT 'Normal'
            )
        """)

        for acc, cat, pno in DEFAULT_ACCOUNTS:
            cur.execute(
                "INSERT OR IGNORE INTO accounts_master (account_name, category, page_no) VALUES (?, ?, ?)",
                (acc, cat, pno),
            )
            cur.execute(
                "UPDATE accounts_master SET page_no = ? WHERE account_name = ? AND (page_no IS NULL OR page_no = '')",
                (pno, acc),
            )

        cur.execute("SELECT COUNT(*) FROM journal_entries WHERE entry_type = 'Normal'")
        if cur.fetchone()[0] == 0:
            cur.executemany(
                """
                INSERT INTO journal_entries (entry_date, description, debit_account, credit_account, amount, entry_type)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                SAMPLE_24_TRANSACTIONS,
            )

        conn.commit()
        conn.close()
    except Exception as exc:
        st.error(f"Database initialization notice: {exc}")


def load_accounts():
    try:
        conn = get_conn()
        df = pd.read_sql(
            "SELECT account_name, category, page_no FROM accounts_master ORDER BY page_no ASC, account_name ASC",
            conn,
        )
        conn.close()
        return df
    except Exception:
        return pd.DataFrame(columns=["account_name", "category", "page_no"])


def add_account(name, category, page_no):
    try:
        conn = get_conn()
        conn.execute(
            "INSERT OR REPLACE INTO accounts_master (account_name, category, page_no) VALUES (?, ?, ?)",
            (name.strip(), category, page_no.strip() or "L-99"),
        )
        conn.commit()
        conn.close()
        return True, "Account saved!"
    except Exception as exc:
        return False, f"Could not save account: {exc}"


def load_entries(include_adjusting=True, include_closing=False):
    try:
        conn = get_conn()
        types = ["Normal"]
        if include_adjusting:
            types.append("Adjusting")
        if include_closing:
            types.append("Closing")
        placeholders = ",".join(["?"] * len(types))
        df = pd.read_sql(
            f"SELECT * FROM journal_entries WHERE entry_type IN ({placeholders}) ORDER BY entry_date ASC, id ASC",
            conn,
            params=types,
        )
        conn.close()
        return df
    except Exception:
        return pd.DataFrame(columns=["id", "entry_date", "description", "debit_account", "credit_account", "amount", "entry_type"])


def add_entry(entry_date, description, debit_acc, credit_acc, amount, entry_type="Normal"):
    try:
        conn = get_conn()
        conn.execute(
            """
            INSERT INTO journal_entries (entry_date, description, debit_account, credit_account, amount, entry_type)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (str(entry_date), description.strip(), debit_acc, credit_acc, float(amount), entry_type),
        )
        conn.commit()
        conn.close()
        return True, "Entry recorded successfully!"
    except Exception as exc:
        return False, f"Could not save entry: {exc}"


def add_compound_entries(rows_list):
    conn = None
    try:
        conn = get_conn()
        conn.executemany(
            """
            INSERT INTO journal_entries (entry_date, description, debit_account, credit_account, amount, entry_type)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows_list,
        )
        conn.commit()
        conn.close()
        return True, "Compound entry saved atomically!"
    except Exception as exc:
        if conn is not None:
            try:
                conn.rollback()
                conn.close()
            except Exception:
                pass
        return False, f"Compound entry rolled back due to error: {exc}"


def update_entry(entry_id, entry_date, description, debit_acc, credit_acc, amount, entry_type):
    try:
        conn = get_conn()
        conn.execute(
            """
            UPDATE journal_entries
            SET entry_date = ?, description = ?, debit_account = ?, credit_account = ?, amount = ?, entry_type = ?
            WHERE id = ?
            """,
            (str(entry_date), description.strip(), debit_acc, credit_acc, float(amount), entry_type, int(entry_id)),
        )
        conn.commit()
        conn.close()
        return True, f"Entry #{entry_id} updated!"
    except Exception as exc:
        return False, f"Update failed: {exc}"


def delete_entry(entry_id):
    try:
        conn = get_conn()
        conn.execute("DELETE FROM journal_entries WHERE id = ?", (int(entry_id),))
        conn.commit()
        conn.close()
        return True, f"Entry #{entry_id} deleted!"
    except Exception as exc:
        return False, f"Delete failed: {exc}"


def reset_sample_24():
    conn = None
    try:
        conn = get_conn()
        conn.execute("DELETE FROM journal_entries")
        conn.executemany(
            """
            INSERT INTO journal_entries (entry_date, description, debit_account, credit_account, amount, entry_type)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            SAMPLE_24_TRANSACTIONS,
        )
        conn.commit()
        conn.close()
        return True, "Ordered 24 residency entries restored!"
    except Exception as exc:
        if conn is not None:
            try:
                conn.rollback()
                conn.close()
            except Exception:
                pass
        return False, f"Reset failed: {exc}"


def build_individual_ledger(acc_name, entries_df):
    rows = []
    running = 0.0
    if entries_df.empty:
        return pd.DataFrame(columns=["Date", "Particulars", "J.R. (Page No.)", "Dr", "Cr", "Balance"]), 0.0

    for _, r in entries_df.sort_values(["entry_date", "id"]).iterrows():
        dr = float(r["amount"]) if r["debit_account"] == acc_name else 0.0
        cr = float(r["amount"]) if r["credit_account"] == acc_name else 0.0
        if dr > 0 or cr > 0:
            running += (dr - cr)
            side = "Dr" if running >= 0 else "Cr"
            rows.append(
                {
                    "Date": r["entry_date"],
                    "Particulars": r["description"],
                    "J.R. (Page No.)": f"J-{int(r['id']):02d}",
                    "Dr": dr,
                    "Cr": cr,
                    "Balance": f"{abs(running):,.2f} {side}",
                }
            )
    return pd.DataFrame(rows), running


def compute_trial_balance(entries_df, accounts_df, include_zero=False):
    cat_map = dict(zip(accounts_df["account_name"], accounts_df["category"]))
    page_map = dict(zip(accounts_df["account_name"], accounts_df["page_no"]))
    all_accs = sorted(
        set(accounts_df["account_name"]).union(entries_df["debit_account"]).union(entries_df["credit_account"]),
        key=lambda a: (page_map.get(a, "L-99"), a),
    )

    rows = []
    sr = 1
    for acc in all_accs:
        deb = float(entries_df.loc[entries_df["debit_account"] == acc, "amount"].sum()) if not entries_df.empty else 0.0
        cred = float(entries_df.loc[entries_df["credit_account"] == acc, "amount"].sum()) if not entries_df.empty else 0.0
        net_dr = deb - cred
        if abs(net_dr) > 1e-9 or (include_zero and (deb > 0 or cred > 0)):
            rows.append(
                {
                    "Sr.": sr,
                    "L.F. (Page No.)": page_map.get(acc, "L-99"),
                    "Account": acc,
                    "Category": cat_map.get(acc, "Asset"),
                    "Debit": round(net_dr, 2) if net_dr > 0 else 0.0,
                    "Credit": round(abs(net_dr), 2) if net_dr < 0 else 0.0,
                }
            )
            sr += 1

    return pd.DataFrame(rows, columns=["Sr.", "L.F. (Page No.)", "Account", "Category", "Debit", "Credit"])


def compute_financials(tb_df):
    if tb_df.empty:
        return {
            "total_revenue": 0.0,
            "direct_cost": 0.0,
            "gross_profit": 0.0,
            "total_operating_exp": 0.0,
            "net_income": 0.0,
            "total_assets": 0.0,
            "total_liabilities": 0.0,
            "capital_net": 0.0,
            "drawings_net": 0.0,
            "ending_equity": 0.0,
            "lift_fund_bal": 0.0,
            "lift_spent": 0.0,
            "security_deposits": 0.0,
        }

    rev_df = tb_df[tb_df["Category"] == "Revenue"]
    exp_df = tb_df[tb_df["Category"] == "Expense"]
    asset_df = tb_df[tb_df["Category"] == "Asset"]
    liab_df = tb_df[tb_df["Category"] == "Liability"]
    eq_df = tb_df[tb_df["Category"] == "Equity"]

    total_revenue = float((rev_df["Credit"] - rev_df["Debit"]).sum())
    direct_cost = float(tb_df.loc[tb_df["Account"] == "Direct Building & Resident Services Cost", "Debit"].sum())
    gross_profit = total_revenue - direct_cost

    other_exp_df = exp_df[exp_df["Account"] != "Direct Building & Resident Services Cost"]
    total_operating_exp = float((other_exp_df["Debit"] - other_exp_df["Credit"]).sum())
    net_income = gross_profit - total_operating_exp

    total_assets = float((asset_df["Debit"] - asset_df["Credit"]).sum())
    total_liabilities = float((liab_df["Credit"] - liab_df["Debit"]).sum())

    capital_net = float(
        eq_df.loc[eq_df["Account"] == "Capital", "Credit"].sum()
        - eq_df.loc[eq_df["Account"] == "Capital", "Debit"].sum()
    )
    drawings_net = float(
        eq_df.loc[eq_df["Account"] == "Drawings", "Debit"].sum()
        - eq_df.loc[eq_df["Account"] == "Drawings", "Credit"].sum()
    )
    other_eq = float(
        (
            eq_df[~eq_df["Account"].isin(["Capital", "Drawings", "Income Summary"])]["Credit"]
            - eq_df[~eq_df["Account"].isin(["Capital", "Drawings", "Income Summary"])]["Debit"]
        ).sum()
    )

    ending_equity = capital_net + other_eq + net_income - drawings_net

    lift_fund_bal = float(
        tb_df.loc[tb_df["Account"] == "Lift & Maintenance Fund", "Credit"].sum()
        - tb_df.loc[tb_df["Account"] == "Lift & Maintenance Fund", "Debit"].sum()
    )
    lift_spent = float(
        tb_df.loc[tb_df["Account"] == "Lift & Common Area Maintenance Expense", "Debit"].sum()
        - tb_df.loc[tb_df["Account"] == "Lift & Common Area Maintenance Expense", "Credit"].sum()
    )
    security_deposits = float(
        tb_df.loc[tb_df["Account"] == "Resident Security Deposits", "Credit"].sum()
        - tb_df.loc[tb_df["Account"] == "Resident Security Deposits", "Debit"].sum()
    )

    return {
        "total_revenue": total_revenue,
        "direct_cost": direct_cost,
        "gross_profit": gross_profit,
        "total_operating_exp": total_operating_exp,
        "net_income": net_income,
        "total_assets": total_assets,
        "total_liabilities": total_liabilities,
        "capital_net": capital_net,
        "drawings_net": drawings_net,
        "ending_equity": ending_equity,
        "lift_fund_bal": lift_fund_bal,
        "lift_spent": lift_spent,
        "security_deposits": security_deposits,
    }


def generate_closing_entries(tb_df, fin, close_date="2026-03-31"):
    entries = []
    if tb_df.empty:
        return entries

    for _, r in tb_df[tb_df["Category"] == "Revenue"].iterrows():
        bal = r["Credit"] - r["Debit"]
        if bal > 0:
            entries.append((close_date, f"Close {r['Account']} to Income Summary", r["Account"], "Income Summary", round(bal, 2), "Closing"))

    for _, r in tb_df[tb_df["Category"] == "Expense"].iterrows():
        bal = r["Debit"] - r["Credit"]
        if bal > 0:
            entries.append((close_date, f"Close {r['Account']} to Income Summary", "Income Summary", r["Account"], round(bal, 2), "Closing"))

    net_inc = fin["net_income"]
    if net_inc > 0:
        entries.append((close_date, "Transfer Net Profit from Income Summary to Capital", "Income Summary", "Capital", round(net_inc, 2), "Closing"))
    elif net_inc < 0:
        entries.append((close_date, "Transfer Net Loss from Income Summary to Capital", "Capital", "Income Summary", round(abs(net_inc), 2), "Closing"))

    if fin["drawings_net"] > 0:
        entries.append((close_date, "Close Drawings to Capital", "Capital", "Drawings", round(fin["drawings_net"], 2), "Closing"))

    return entries


init_db()

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

# Login Gate with Welcome Statement + Email & Password
if not st.session_state.authenticated:
    st.markdown(
        f"""
        <div class="aura-banner">
            <div class="aura-title">🏢 {BRAND_NAME}</div>
            <div class="aura-reflection">🏢 {BRAND_NAME}</div>
            <div class="aura-sub">Real Estate & Apartment Management • Protected Owner Portal</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, mid_col, _ = st.columns([1, 1.4, 1])
    with mid_col:
        st.markdown(
            f"""
            <div class="welcome-box">
                <h4 style="margin:0 0 6px 0; color:#1b4d3e;">✨ Welcome to {BRAND_NAME}</h4>
                <p style="margin:0; font-size:0.95rem;">
                    Manage your residential apartments, resident rent histories, security deposits, and financial ledgers in one secure place.
                    Please sign in with your authorized owner credentials to continue.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("### 🔐 Owner Sign In")
        st.caption(f"Authorized Owner: **{OWNER_NAME}**")
        with st.form("login_form"):
            u_in = st.text_input("Owner Email / Login ID", placeholder="hassan@auracourtyard.pk")
            p_in = st.text_input("Password", type="password", placeholder="Enter your passcode")
            login_btn = st.form_submit_button("Sign In to Aura Courtyard", use_container_width=True)
            if login_btn:
                if u_in.strip().lower() == ACCESS_USERNAME.lower() and p_in == ACCESS_PASSCODE:
                    st.session_state.authenticated = True
                    st.rerun()
                else:
                    st.error("Invalid login ID or password. Please enter the correct owner email and password.")
    st.stop()

accounts_df = load_accounts()
account_names = accounts_df["account_name"].tolist() if not accounts_df.empty else ["Cash", "Capital"]

with st.sidebar:
    st.markdown(f"### 🏢 {BRAND_NAME}")
    st.caption("Real Estate & Apartment Management")
    st.info("Period: 1 Jan 2026 – 31 Mar 2026")

    st.markdown(
        f"""
        <div class="owner-card">
            <b>Owner Profile (Locked)</b><br>
            Name: {OWNER_NAME}<br>
            Phone: {OWNER_PHONE}<br>
            Email: {OWNER_EMAIL}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("🔒 Lock / Logout", use_container_width=True):
        st.session_state.authenticated = False
        st.rerun()

    st.divider()
    st.markdown("#### Add Ledger Account")
    new_acc_name = st.text_input("Account Title")
    new_acc_cat = st.selectbox("Account Group", ["Asset", "Liability", "Equity", "Revenue", "Expense"])
    new_acc_page = st.text_input("Ledger Page No. (L.F.)", value="L-24")
    if st.button("Save Account", use_container_width=True):
        if not new_acc_name.strip():
            st.warning("Please enter an account title.")
        else:
            ok, msg = add_account(new_acc_name, new_acc_cat, new_acc_page)
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

    st.divider()
    if st.button("Reset Sample 24 Entries", use_container_width=True):
        ok, msg = reset_sample_24()
        if ok:
            st.success(msg)
            st.rerun()
        else:
            st.error(msg)

st.markdown(
    f"""
    <div class="aura-banner">
        <div class="aura-title">🏢 {BRAND_NAME}</div>
        <div class="aura-reflection">🏢 {BRAND_NAME}</div>
        <div class="aura-sub">{SUB_TITLE}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

normal_adj_df = load_entries(include_adjusting=True, include_closing=False)
tb_unadj = compute_trial_balance(load_entries(include_adjusting=False, include_closing=False), accounts_df)
tb_adj = compute_trial_balance(normal_adj_df, accounts_df)
fin = compute_financials(tb_adj)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Income", f"{fin['total_revenue']:,.2f}")
m2.metric("Total Expenses", f"{fin['total_operating_exp'] + fin['direct_cost']:,.2f}")
m3.metric("Net Profit", f"{fin['net_income']:,.2f}")
m4.metric("Total Assets", f"{fin['total_assets']:,.2f}")

st.markdown(
    f"""
    <div class="notice-box">
        <b>Residency Desk Status:</b> &nbsp;
        Lift & Maintenance Fund Balance: <b>{fin['lift_fund_bal']:,.2f}</b> &nbsp;|&nbsp;
        Lift & Upkeep Spent: <b>{fin['lift_spent']:,.2f}</b> &nbsp;|&nbsp;
        Held Security Deposits: <b>{fin['security_deposits']:,.2f}</b>
    </div>
    """,
    unsafe_allow_html=True,
)

tabs = st.tabs(
    [
        "Overview & Analytics",
        "Resident Search & History",
        "Journal & Compound Entries",
        "Individual Ledgers",
        "Trial Balance & Statements",
        "Closing & Post-Closing",
    ]
)

with tabs[0]:
    st.subheader("Monthly Income vs. Expenses")
    if not normal_adj_df.empty:
        df_plot = normal_adj_df.sort_values(["entry_date", "id"]).copy()
        df_plot["Month"] = pd.to_datetime(df_plot["entry_date"], errors="coerce").dt.strftime("%b %Y")
        rev_accs = set(accounts_df[accounts_df["category"] == "Revenue"]["account_name"]) if not accounts_df.empty else set()
        exp_accs = set(accounts_df[accounts_df["category"] == "Expense"]["account_name"]) if not accounts_df.empty else set()

        df_plot["Income"] = np.where(df_plot["credit_account"].isin(rev_accs), df_plot["amount"], 0.0) - np.where(
            df_plot["debit_account"].isin(rev_accs), df_plot["amount"], 0.0
        )
        df_plot["Expense"] = np.where(df_plot["debit_account"].isin(exp_accs), df_plot["amount"], 0.0) - np.where(
            df_plot["credit_account"].isin(exp_accs), df_plot["amount"], 0.0
        )

        monthly = df_plot.groupby("Month", sort=False, as_index=False)[["Income", "Expense"]].sum()

        g1, g2 = st.columns(2)
        with g1:
            fig_bar = px.bar(
                monthly.melt(id_vars="Month", value_vars=["Income", "Expense"], var_name="Type", value_name="Amount"),
                x="Month",
                y="Amount",
                color="Type",
                barmode="group",
                color_discrete_map={"Income": "#2d6a4f", "Expense": "#74c69d"},
                text_auto=",.0f",
                title="Income vs. Expense by Month",
            )
            fig_bar.update_layout(paper_bgcolor="rgba(255,255,255,0.82)", plot_bgcolor="rgba(255,255,255,0.5)")
            st.plotly_chart(fig_bar, use_container_width=True)

        with g2:
            exp_tb = tb_adj[tb_adj["Category"] == "Expense"].copy()
            exp_tb["Net"] = exp_tb["Debit"] - exp_tb["Credit"]
            exp_tb = exp_tb[exp_tb["Net"] > 0]
            if not exp_tb.empty:
                fig_pie = px.pie(
                    exp_tb,
                    names="Account",
                    values="Net",
                    hole=0.45,
                    color_discrete_sequence=["#1b4d3e", "#2d6a4f", "#52b788", "#95d5b2"],
                    title="Where Expenses Go",
                )
                fig_pie.update_layout(paper_bgcolor="rgba(255,255,255,0.82)")
                st.plotly_chart(fig_pie, use_container_width=True)
    else:
        st.info("No transactions recorded yet.")

with tabs[1]:
    st.subheader("🔍 Resident Rent & Payment History Lookup")
    st.caption("Search any resident name or flat number (e.g., Ayesha, Bilal, Sana, Usman, or Flat A-1) to view their full payment history.")

    search_q = st.text_input("Enter Resident Name or Flat Number", placeholder="Type resident name or flat number...")

    if search_q.strip():
        q_clean = search_q.strip()
        if normal_adj_df.empty:
            st.warning(f"No records exist yet, so '{q_clean}' is not in the list.")
        else:
            matches = normal_adj_df[
                normal_adj_df["description"].str.contains(q_clean, case=False, na=False, regex=False)
            ].copy()

            if matches.empty:
                st.error(f"❌ '{q_clean}' is not registered in Aura Courtyard's resident list or payment records.")
            else:
                st.success(f"✅ Found {len(matches)} record(s) for '{q_clean}':")

                rent_paid = float(
                    matches.loc[
                        (matches["debit_account"] == "Cash") & (matches["credit_account"] == "Apartment Rental Income"),
                        "amount",
                    ].sum()
                )
                rent_billed_credit = float(
                    matches.loc[
                        (matches["debit_account"] == "Residents Receivable") & (matches["credit_account"] == "Apartment Rental Income"),
                        "amount",
                    ].sum()
                )
                receivable_cleared = float(
                    matches.loc[
                        (matches["debit_account"] == "Cash") & (matches["credit_account"] == "Residents Receivable"),
                        "amount",
                    ].sum()
                )
                total_rent_received = rent_paid + receivable_cleared
                pending_rent = max(0.0, rent_billed_credit - receivable_cleared)

                sec_dep = float(
                    matches.loc[matches["credit_account"] == "Resident Security Deposits", "amount"].sum()
                    - matches.loc[matches["debit_account"] == "Resident Security Deposits", "amount"].sum()
                )
                adv_rent = float(
                    matches.loc[matches["credit_account"] == "Advance Rent from Residents", "amount"].sum()
                    - matches.loc[matches["debit_account"] == "Advance Rent from Residents", "amount"].sum()
                )

                r_c1, r_c2, r_c3, r_c4 = st.columns(4)
                r_c1.metric("Total Rent Paid", f"{total_rent_received:,.2f}")
                r_c2.metric("Pending Rent Due", f"{pending_rent:,.2f}")
                r_c3.metric("Security Deposit Held", f"{sec_dep:,.2f}")
                r_c4.metric("Advance Rent Paid", f"{adv_rent:,.2f}")

                hist_view = matches[["id", "entry_date", "description", "debit_account", "credit_account", "amount", "entry_type"]].rename(
                    columns={
                        "id": "Voucher #",
                        "entry_date": "Date",
                        "description": "Payment / Activity Details",
                        "debit_account": "Debit (Dr)",
                        "credit_account": "Credit (Cr)",
                        "amount": "Amount",
                        "entry_type": "Type",
                    }
                )
                st.dataframe(hist_view, use_container_width=True, hide_index=True)
    else:
        st.info("Active Residents in Current Records: **Ayesha Siddiqui (Flat A-1)**, **Bilal Mahmood (Flat B-2)**, **Sana Raza (Flat C-1)**, **Usman Tariq (Flat D-1)**. Type any name above to view their full history.")

with tabs[2]:
    entry_mode = st.radio("Journal Entry Mode", ["Simple Entry (1 Dr / 1 Cr)", "Compound Entry (Multiple Dr or Cr)"], horizontal=True)

    if entry_mode == "Simple Entry (1 Dr / 1 Cr)":
        st.subheader("Record Simple Journal Entry")
        with st.form("add_entry_form", clear_on_submit=True):
            c1, c2, c3 = st.columns(3)
            t_date = c1.date_input("Date", value=pd.to_datetime("2026-03-31"))
            t_type = c2.selectbox("Type", ["Normal", "Adjusting"])
            t_amt = c3.number_input("Amount (Dr = Cr)", min_value=0.0, step=100.0)

            c4, c5 = st.columns(2)
            d_acc = c4.selectbox("Debit (Dr) Account", account_names, key="dr_new")
            c_acc = c5.selectbox("Credit (Cr) Account", account_names, index=min(1, len(account_names) - 1), key="cr_new")
            t_desc = st.text_input("Particulars / Narration (e.g., Flat A-1 — Monthly rent)")

            if st.form_submit_button("Save Entry"):
                if not t_desc.strip():
                    st.error("Please enter particulars.")
                elif d_acc == c_acc:
                    st.error("Debit and Credit accounts must be different.")
                elif t_amt <= 0:
                    st.error("Amount must be greater than zero.")
                else:
                    ok, msg = add_entry(t_date, t_desc, d_acc, c_acc, t_amt, t_type)
                    if ok:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)
    else:
        st.subheader("Record Compound Journal Entry (Book Format)")
        comp_kind = st.selectbox(
            "Compound Structure",
            [
                "Two Debits & One Credit (e.g., Salaries + Maintenance Dr / Cash Cr)",
                "One Debit & Two Credits (e.g., Cash Dr / Rent + Parking Cr)",
            ],
        )
        with st.form("compound_entry_form", clear_on_submit=True):
            cc1, cc2 = st.columns(2)
            c_date = cc1.date_input("Date", value=pd.to_datetime("2026-03-31"), key="comp_date")
            c_type = cc2.selectbox("Type", ["Normal", "Adjusting"], key="comp_type")
            c_desc = st.text_input("Compound Narration (e.g., Paid monthly salaries & lift maintenance in cash)")

            if comp_kind.startswith("Two Debits"):
                d1_col, d1_amt_col = st.columns([2, 1])
                dr1_acc = d1_col.selectbox("First Debit (Dr) Account", account_names, key="cdr1")
                dr1_amt = d1_amt_col.number_input("First Debit Amount", min_value=0.0, step=100.0, key="cdr1_amt")

                d2_col, d2_amt_col = st.columns([2, 1])
                dr2_acc = d2_col.selectbox("Second Debit (Dr) Account", account_names, index=min(1, len(account_names) - 1), key="cdr2")
                dr2_amt = d2_amt_col.number_input("Second Debit Amount", min_value=0.0, step=100.0, key="cdr2_amt")

                cr_single = st.selectbox("Credit (Cr) Account (Total = Dr 1 + Dr 2)", account_names, key="ccr_tot")

                if st.form_submit_button("Save Compound Entry"):
                    if not c_desc.strip():
                        st.error("Please enter narration.")
                    elif dr1_amt <= 0 or dr2_amt <= 0:
                        st.error("Both debit amounts must be greater than zero.")
                    elif len({dr1_acc, dr2_acc, cr_single}) < 3:
                        st.error("All three accounts in a compound entry must be distinct.")
                    else:
                        batch = [
                            (str(c_date), f"[Compound 1/2] {c_desc.strip()}", dr1_acc, cr_single, float(dr1_amt), c_type),
                            (str(c_date), f"[Compound 2/2] {c_desc.strip()}", dr2_acc, cr_single, float(dr2_amt), c_type),
                        ]
                        ok, msg = add_compound_entries(batch)
                        if ok:
                            st.success(f"{msg} Total Dr = Total Cr = {dr1_amt + dr2_amt:,.2f}")
                            st.rerun()
                        else:
                            st.error(msg)
            else:
                dr_single = st.selectbox("Debit (Dr) Account (Total = Cr 1 + Cr 2)", account_names, key="cdr_tot")

                c1_col, c1_amt_col = st.columns([2, 1])
                cr1_acc = c1_col.selectbox("First Credit (Cr) Account", account_names, index=min(1, len(account_names) - 1), key="ccr1")
                cr1_amt = c1_amt_col.number_input("First Credit Amount", min_value=0.0, step=100.0, key="ccr1_amt")

                c2_col, c2_amt_col = st.columns([2, 1])
                cr2_acc = c2_col.selectbox("Second Credit (Cr) Account", account_names, index=min(2, len(account_names) - 1), key="ccr2")
                cr2_amt = c2_amt_col.number_input("Second Credit Amount", min_value=0.0, step=100.0, key="ccr2_amt")

                if st.form_submit_button("Save Compound Entry"):
                    if not c_desc.strip():
                        st.error("Please enter narration.")
                    elif cr1_amt <= 0 or cr2_amt <= 0:
                        st.error("Both credit amounts must be greater than zero.")
                    elif len({dr_single, cr1_acc, cr2_acc}) < 3:
                        st.error("All three accounts in a compound entry must be distinct.")
                    else:
                        batch = [
                            (str(c_date), f"[Compound 1/2] {c_desc.strip()}", dr_single, cr1_acc, float(cr1_amt), c_type),
                            (str(c_date), f"[Compound 2/2] {c_desc.strip()}", dr_single, cr2_acc, float(cr2_amt), c_type),
                        ]
                        ok, msg = add_compound_entries(batch)
                        if ok:
                            st.success(f"{msg} Total Dr = Total Cr = {cr1_amt + cr2_amt:,.2f}")
                            st.rerun()
                        else:
                            st.error(msg)

    st.markdown("### 💸 Lift Fund & Resident Refund Quick Voucher")
    with st.form("lift_refund_form", clear_on_submit=True):
        r1, r2, r3 = st.columns(3)
        v_mode = r1.selectbox(
            "Voucher Type",
            [
                "Collect Lift & Maintenance Fund",
                "Pay Lift & Common Area Maintenance",
                "Refund Security Deposit to Resident",
                "Refund Excess Rent / Advance to Resident",
            ],
        )
        v_unit = r2.text_input("Flat / Resident (e.g., Flat A-1 — Ayesha Siddiqui)")
        v_amt = r3.number_input("Voucher Amount", min_value=0.0, step=500.0, key="v_amt")
        v_date = st.date_input("Voucher Date", value=pd.to_datetime("2026-03-31"), key="v_date")

        if st.form_submit_button("Post Lift / Refund Voucher"):
            if not v_unit.strip():
                st.error("Please enter the flat or resident name.")
            elif v_amt <= 0:
                st.error("Voucher amount must be greater than zero.")
            else:
                if v_mode == "Collect Lift & Maintenance Fund":
                    dr_a, cr_a, desc_a = "Cash", "Lift & Maintenance Fund", f"{v_unit.strip()} — Lift & maintenance fund collected"
                elif v_mode == "Pay Lift & Common Area Maintenance":
                    dr_a, cr_a, desc_a = "Lift & Common Area Maintenance Expense", "Cash", f"{v_unit.strip()} — Lift & maintenance expense paid"
                elif v_mode == "Refund Security Deposit to Resident":
                    dr_a, cr_a, desc_a = "Resident Security Deposits", "Cash", f"{v_unit.strip()} — Security deposit refunded"
                else:
                    dr_a, cr_a, desc_a = "Advance Rent from Residents", "Cash", f"{v_unit.strip()} — Excess advance/rent refunded"

                ok, msg = add_entry(v_date, desc_a, dr_a, cr_a, v_amt, "Normal")
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    st.divider()
    st.subheader(f"General Journal ({len(normal_adj_df)} Entries)")
    page_lookup = dict(zip(accounts_df["account_name"], accounts_df["page_no"])) if not accounts_df.empty else {}
    journal_view = normal_adj_df.copy()
    if not journal_view.empty:
        journal_view["Dr L.F."] = journal_view["debit_account"].map(lambda a: page_lookup.get(a, "L-99"))
        journal_view["Cr L.F."] = journal_view["credit_account"].map(lambda a: page_lookup.get(a, "L-99"))
    st.dataframe(journal_view, use_container_width=True, hide_index=True)

    if not normal_adj_df.empty:
        st.markdown("### Edit or Delete Entry")
        ids = normal_adj_df["id"].tolist()
        sel_id = st.selectbox(
            "Choose Entry",
            ids,
            format_func=lambda x: f"#{x} | {normal_adj_df.loc[normal_adj_df['id'] == x, 'entry_date'].values[0]} — {normal_adj_df.loc[normal_adj_df['id'] == x, 'description'].values[0]}",
        )
        row_curr = normal_adj_df[normal_adj_df["id"] == sel_id].iloc[0]

        with st.form("edit_entry_form"):
            e1, e2, e3 = st.columns(3)
            ed_date = e1.date_input("Date", value=pd.to_datetime(row_curr["entry_date"]))
            ed_type = e2.selectbox("Type", ["Normal", "Adjusting"], index=0 if row_curr["entry_type"] == "Normal" else 1)
            ed_amt = e3.number_input("Amount", min_value=0.0, value=float(row_curr["amount"]), step=100.0)

            e4, e5 = st.columns(2)
            d_i = account_names.index(row_curr["debit_account"]) if row_curr["debit_account"] in account_names else 0
            c_i = account_names.index(row_curr["credit_account"]) if row_curr["credit_account"] in account_names else 0
            ed_dr = e4.selectbox("Debit (Dr) Account", account_names, index=d_i)
            ed_cr = e5.selectbox("Credit (Cr) Account", account_names, index=c_i)
            ed_desc = st.text_input("Particulars / Narration", value=row_curr["description"])

            b1, b2 = st.columns(2)
            save_ed = b1.form_submit_button("Update Entry")
            del_ed = b2.form_submit_button("Delete Entry")

            if save_ed:
                if not ed_desc.strip():
                    st.error("Particulars cannot be empty.")
                elif ed_dr == ed_cr:
                    st.error("Debit and Credit accounts must be different.")
                elif ed_amt <= 0:
                    st.error("Amount must be greater than zero.")
                else:
                    ok, msg = update_entry(sel_id, ed_date, ed_desc, ed_dr, ed_cr, ed_amt, ed_type)
                    if ok:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)

            if del_ed:
                ok, msg = delete_entry(sel_id)
                if ok:
                    st.warning(msg)
                    st.rerun()
                else:
                    st.error(msg)

with tabs[3]:
    st.subheader("Individual Account Ledgers (Self-Balancing Running Form)")
    view_mode = st.radio("View Mode", ["All Accounts (Individual Sheets)", "Single Account"], horizontal=True)
    page_map = dict(zip(accounts_df["account_name"], accounts_df["page_no"])) if not accounts_df.empty else {}
    active_accs = (
        sorted(
            set(normal_adj_df["debit_account"]).union(normal_adj_df["credit_account"]),
            key=lambda a: (page_map.get(a, "L-99"), a),
        )
        if not normal_adj_df.empty
        else []
    )

    if view_mode == "Single Account" and active_accs:
        target_accs = [st.selectbox("Select Account", active_accs)]
    else:
        target_accs = active_accs

    any_shown = False
    for acc in target_accs:
        led_df, final_bal = build_individual_ledger(acc, normal_adj_df)
        if not led_df.empty:
            any_shown = True
            side_lbl = "Dr" if final_bal >= 0 else "Cr"
            st.markdown(
                f'<div class="ledger-card"><b>Account No. {page_map.get(acc, "L-99")} — {acc}</b> '
                f'<span style="float:right;"><b>Closing Balance: {abs(final_bal):,.2f} {side_lbl}</b></span></div>',
                unsafe_allow_html=True,
            )
            st.dataframe(led_df, use_container_width=True, hide_index=True)

    if not any_shown:
        st.info("No ledger entries available to display.")

with tabs[4]:
    st.subheader("Trial Balance")
    tb_c1, tb_c2 = st.columns([2, 1])
    tb_choice = tb_c1.radio("Trial Balance Stage", ["Unadjusted", "Adjusted"], horizontal=True)
    show_zero = tb_c2.checkbox("Show Zero-Balance Accounts", value=False)

    base_entries_tb = load_entries(include_adjusting=False, include_closing=False) if tb_choice == "Unadjusted" else normal_adj_df
    active_tb = compute_trial_balance(base_entries_tb, accounts_df, include_zero=show_zero)

    st.dataframe(active_tb[["Sr.", "L.F. (Page No.)", "Account", "Category", "Debit", "Credit"]], use_container_width=True, hide_index=True)
    tot_dr = float(active_tb["Debit"].sum()) if not active_tb.empty else 0.0
    tot_cr = float(active_tb["Credit"].sum()) if not active_tb.empty else 0.0
    st.markdown(
        f"**Total Dr:** {tot_dr:,.2f} &nbsp;|&nbsp; **Total Cr:** {tot_cr:,.2f} &nbsp;|&nbsp; "
        f"**Status:** {'Balanced ✅' if round(tot_dr, 2) == round(tot_cr, 2) else 'Difference ⚠️'}"
    )

    st.divider()
    st.subheader("Financial Statements")
    s1, s2 = st.columns(2)

    with s1:
        st.markdown("#### Income Statement")
        inc_tbl = pd.DataFrame(
            {
                "Particulars": ["Total Income", "Direct Cost", "Operating Expenses", "Net Profit / (Loss)"],
                "Amount": [fin["total_revenue"], fin["direct_cost"], fin["total_operating_exp"], fin["net_income"]],
            }
        )
        st.dataframe(inc_tbl, use_container_width=True, hide_index=True)

    with s2:
        st.markdown("#### Balance Sheet Summary")
        bs_tbl = pd.DataFrame(
            {
                "Particulars": ["Total Assets", "Total Liabilities", "Ending Capital / Equity", "Total Liabilities + Equity"],
                "Amount": [fin["total_assets"], fin["total_liabilities"], fin["ending_equity"], fin["total_liabilities"] + fin["ending_equity"]],
            }
        )
        st.dataframe(bs_tbl, use_container_width=True, hide_index=True)

    try:
        excel_buf = io.BytesIO()
        with pd.ExcelWriter(excel_buf, engine="openpyxl") as writer:
            journal_view.to_excel(writer, sheet_name="Journal", index=False)
            active_tb.to_excel(writer, sheet_name="Trial_Balance", index=False)
            inc_tbl.to_excel(writer, sheet_name="Income_Statement", index=False)
            bs_tbl.to_excel(writer, sheet_name="Balance_Sheet", index=False)

        st.download_button(
            "Download Excel Sheet",
            data=excel_buf.getvalue(),
            file_name="aura_courtyard_accounts.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    except Exception as exc:
        st.warning(f"Excel export note: {exc}")

with tabs[5]:
    st.subheader("Closing Entries & Post-Closing Trial Balance")
    closing_rows = generate_closing_entries(tb_adj, fin)
    closing_df = pd.DataFrame(
        closing_rows,
        columns=["Date", "Particulars", "Dr Account", "Cr Account", "Amount", "Type"],
    )
    st.dataframe(closing_df, use_container_width=True, hide_index=True)

    st.markdown("#### Post-Closing Trial Balance (Permanent Accounts Only)")
    if not normal_adj_df.empty and closing_rows:
        close_sim_df = pd.DataFrame(
            [
                {
                    "id": 9000 + i,
                    "entry_date": r[0],
                    "description": r[1],
                    "debit_account": r[2],
                    "credit_account": r[3],
                    "amount": r[4],
                    "entry_type": r[5],
                }
                for i, r in enumerate(closing_rows, start=1)
            ]
        )
        combined_post = pd.concat([normal_adj_df, close_sim_df], ignore_index=True)
        post_tb = compute_trial_balance(combined_post, accounts_df, include_zero=False)
        st.dataframe(post_tb[["Sr.", "L.F. (Page No.)", "Account", "Category", "Debit", "Credit"]], use_container_width=True, hide_index=True)
        p_dr = float(post_tb["Debit"].sum()) if not post_tb.empty else 0.0
        p_cr = float(post_tb["Credit"].sum()) if not post_tb.empty else 0.0
        st.markdown(f"**Post-Closing Total Dr:** {p_dr:,.2f} &nbsp;|&nbsp; **Post-Closing Total Cr:** {p_cr:,.2f} &nbsp;|&nbsp; **Status:** {'Balanced ✅' if round(p_dr, 2) == round(p_cr, 2) else 'Difference ⚠️'}")

    st.divider()
    st.subheader("ML Analytics Model (PCA & Logistic Regression)")
    up_csv = st.file_uploader("Upload CSV Dataset (optional)", type=["csv"])
    if up_csv is not None:
        try:
            m_df = pd.read_csv(up_csv)
        except Exception as exc:
            st.error(f"Could not read uploaded CSV: {exc}")
            m_df = pd.DataFrame()
    else:
        rng = np.random.default_rng(42)
        rent_k = rng.normal(150, 20, 120).round(2)
        staff_k = rng.normal(65, 10, 120).round(2)
        occ_ratio = np.clip(rng.normal(0.88, 0.07, 120), 0.65, 1.0).round(3)
        net_k = (rent_k - staff_k + (occ_ratio - 0.85) * 90 + rng.normal(0, 6, 120)).round(2)
        high_occ = ((occ_ratio >= 0.88) & (net_k >= 75)).astype(int)
        m_df = pd.DataFrame(
            {
                "rent_income_k": rent_k,
                "staff_expense_k": staff_k,
                "occupancy_ratio": occ_ratio,
                "net_profit_k": net_k,
                "high_occupancy": high_occ,
            }
        )

    if not m_df.empty:
        st.dataframe(m_df.head(8), use_container_width=True, hide_index=True)
        num_cols = m_df.select_dtypes(include=[np.number]).columns.tolist()
        bin_cols = [c for c in num_cols if m_df[c].dropna().nunique() == 2]

        if bin_cols:
            target_col = st.selectbox("Binary Target Column", bin_cols)
            candidate_feats = [c for c in num_cols if c != target_col]
        else:
            target_col = None
            candidate_feats = num_cols

        if len(candidate_feats) >= 2:
            feats = st.multiselect(
                "Input Features (Target automatically excluded)",
                candidate_feats,
                default=candidate_feats[: min(4, len(candidate_feats))],
            )
            iters = st.number_input("Max Iterations", min_value=100, max_value=3000, value=500, step=100)
            if st.button("Run PCA & Train Model"):
                if len(feats) < 2:
                    st.warning("Please select at least 2 numeric input features.")
                else:
                    try:
                        cols_needed = feats + ([target_col] if target_col else [])
                        clean_df = m_df[cols_needed].dropna()
                        if len(clean_df) < 10:
                            st.warning("Not enough valid rows after dropping missing values (need at least 10).")
                        else:
                            X = clean_df[feats].to_numpy()
                            if target_col:
                                y = clean_df[target_col].astype(int).to_numpy()
                                X_tr, X_te, y_tr, y_te = train_test_split(
                                    X, y, test_size=0.25, random_state=42, stratify=y if len(np.unique(y)) > 1 and np.min(np.bincount(y)) >= 2 else None
                                )
                                scaler = StandardScaler()
                                X_tr_sc = scaler.fit_transform(X_tr)
                                X_te_sc = scaler.transform(X_te)

                                pca = PCA(n_components=min(2, X_tr_sc.shape[1]))
                                pca.fit(X_tr_sc)
                                comps_all = pca.transform(scaler.transform(X))
                                st.write("Explained Variance Ratio:", [round(float(v), 4) for v in pca.explained_variance_ratio_])

                                clf = LogisticRegression(max_iter=int(iters), random_state=42)
                                clf.fit(X_tr_sc, y_tr)
                                tr_acc = clf.score(X_tr_sc, y_tr)
                                te_acc = clf.score(X_te_sc, y_te)
                                st.success(f"Logistic Regression ({target_col}) — Train Acc: {tr_acc:.2%} | Test Acc: {te_acc:.2%}")

                                plot_df = pd.DataFrame(
                                    {
                                        "PC1": comps_all[:, 0],
                                        "PC2": comps_all[:, 1] if comps_all.shape[1] > 1 else np.zeros(len(comps_all)),
                                        "Class": y.astype(str),
                                    }
                                )
                                st.plotly_chart(
                                    px.scatter(
                                        plot_df,
                                        x="PC1",
                                        y="PC2",
                                        color="Class",
                                        color_discrete_sequence=["#1b4d3e", "#52b788"],
                                        title="PCA Scatter (Scaled Features)",
                                    ),
                                    use_container_width=True,
                                )
                            else:
                                X_sc = StandardScaler().fit_transform(X)
                                pca = PCA(n_components=min(2, X_sc.shape[1]))
                                comps_all = pca.fit_transform(X_sc)
                                st.write("Explained Variance Ratio:", [round(float(v), 4) for v in pca.explained_variance_ratio_])
                                plot_df = pd.DataFrame(
                                    {
                                        "PC1": comps_all[:, 0],
                                        "PC2": comps_all[:, 1] if comps_all.shape[1] > 1 else np.zeros(len(comps_all)),
                                    }
                                )
                                st.plotly_chart(
                                    px.scatter(plot_df, x="PC1", y="PC2", title="PCA Scatter"),
                                    use_container_width=True,
                                )
                    except Exception as exc:
                        st.error(f"Model execution error: {exc}")
        else:
            st.info("Upload a dataset with at least 2 numeric input features to run PCA.")
