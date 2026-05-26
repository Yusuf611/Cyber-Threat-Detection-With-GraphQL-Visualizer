import sqlite3
import pandas as pd
from datetime import datetime

def init_db(db_path):
    """Create the history table if it doesn't exist."""
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS scans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            input_type TEXT,
            input_text TEXT,
            verdict TEXT,
            confidence REAL
        )
    ''')
    conn.commit()
    conn.close()

def save_scan(db_path, input_type, input_text, verdict, confidence):
    """Insert a new scan result."""
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    timestamp = datetime.now().isoformat()
    c.execute('''
        INSERT INTO scans (timestamp, input_type, input_text, verdict, confidence)
        VALUES (?, ?, ?, ?, ?)
    ''', (timestamp, input_type, input_text, verdict, confidence))
    conn.commit()
    conn.close()

def get_all_scans(db_path):
    """Return all scans as a pandas DataFrame."""
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("SELECT * FROM scans ORDER BY timestamp DESC", conn)
    conn.close()
    return df

def get_stats(db_path):
    """Return summary statistics."""
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM scans")
    total = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM scans WHERE verdict LIKE '%MALICIOUS%' OR verdict LIKE '%⚠️%'")
    malicious = c.fetchone()[0]
    conn.close()
    return total, malicious