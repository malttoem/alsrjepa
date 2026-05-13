import sqlite3
import json
from datetime import datetime

class SpaceTimeMemory:
    def __init__(self, db_path='memory.db'):
        self.conn = sqlite3.connect(db_path)
        self.create_table()

    def create_table(self):
        self.conn.execute('''
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY,
                timestamp TEXT,
                latent_state TEXT,
                context TEXT,
                changes TEXT
            )
        ''')

    def store(self, latent_state, context, changes):
        timestamp = datetime.now().isoformat()
        self.conn.execute('''
            INSERT INTO history (timestamp, latent_state, context, changes)
            VALUES (?, ?, ?, ?)
        ''', (timestamp, json.dumps(latent_state.tolist()), json.dumps(context), json.dumps(changes)))
        self.conn.commit()

    def retrieve(self, limit=10):
        cursor = self.conn.execute('SELECT * FROM history ORDER BY id DESC LIMIT ?', (limit,))
        return cursor.fetchall()