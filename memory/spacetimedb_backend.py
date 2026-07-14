import os
import sqlite3
import json
import warnings
from datetime import datetime

try:
    import requests
except ImportError:
    requests = None

class SpaceTimeDBBackend:
    """SpaceTimeDB-inspired backend for latent history storage."""

    def __init__(self, db_path='memory.db', remote_url: str | None = None, use_remote_http: bool | None = None):
        self.db_path = db_path
        self.remote_url = remote_url or os.getenv('ALSRJEPA_SPACETIME_DB_URL')
        self.use_remote = bool(self.remote_url)
        self.use_remote_http = bool(
            use_remote_http
            if isinstance(use_remote_http, bool)
            else os.getenv('ALSRJEPA_SPACETIME_DB_HTTP', 'false').lower() in ('1', 'true', 'yes')
        )
        self.storage = []
        self.remote_storage = []
        self.conn = None

        if self.use_remote:
            if self.use_remote_http and requests is None:
                warnings.warn(
                    'Remote SpaceTimeDB HTTP configured but requests is not installed. Falling back to local stub mode.'
                )
                self.backend_type = 'remote_stub'
            elif self.use_remote_http:
                warnings.warn('Remote SpaceTimeDB HTTP enabled. Using remote HTTP mode.')
                self.backend_type = 'remote_http'
            else:
                warnings.warn('Remote SpaceTimeDB URL configured. Using local stub mode for remote storage.')
                self.backend_type = 'remote_stub'
        else:
            self.backend_type = 'sqlite'

            # Attempt to connect to sqlite DB. If the file exists but is not a valid sqlite database
            # (for example, a placeholder file), handle the DatabaseError by backing up the invalid file
            # and creating a new empty database so tests and runtime can proceed.
            try:
                self.conn = sqlite3.connect(db_path)
                self.create_table()
            except sqlite3.DatabaseError as e:
                warnings.warn(f"SQLite DatabaseError when opening {db_path}: {e}. Recreating a fresh database.")
                # Backup corrupt file if it exists
                try:
                    if os.path.exists(db_path):
                        corrupt_path = f"{db_path}.corrupt"
                        os.replace(db_path, corrupt_path)
                        warnings.warn(f"Backed up corrupt DB to {corrupt_path}")
                except Exception as backup_err:
                    warnings.warn(f"Failed to backup corrupt DB file: {backup_err}")
                # Try to create a fresh database (this will create the file)
                try:
                    self.conn = sqlite3.connect(db_path)
                    self.create_table()
                except Exception as create_err:
                    warnings.warn(f"Failed to create new SQLite DB at {db_path}: {create_err}. Falling back to in-memory DB.")
                    self.conn = sqlite3.connect(':memory:')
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
        self.conn.commit()

    def _send_remote(self, endpoint: str, payload: dict):
        if requests is None:
            warnings.warn('Unable to call remote SpaceTimeDB: requests library not installed.')
            return None

        try:
            url = self.remote_url.rstrip('/') + '/' + endpoint.lstrip('/')
            response = requests.post(url, json=payload, timeout=5)
            response.raise_for_status()
            return response.json()
        except Exception as error:
            warnings.warn(
                f'Failed to reach remote SpaceTimeDB at {self.remote_url}: {error}. Falling back to local stub.'
            )
            return None

    def store(self, latent_state, context, changes):
        timestamp = datetime.now().isoformat()
        payload = {
            'timestamp': timestamp,
            'latent_state': latent_state.tolist() if hasattr(latent_state, 'tolist') else latent_state,
            'context': context,
            'changes': changes,
            'provider': self.remote_url if self.use_remote else 'local'
        }

        if self.use_remote:
            if self.backend_type == 'remote_http':
                remote_response = self._send_remote('store', payload)
                if remote_response is not None:
                    return remote_response
            self.remote_storage.append(payload)
            return payload

        self.conn.execute('''
            INSERT INTO history (timestamp, latent_state, context, changes)
            VALUES (?, ?, ?, ?)
        ''', (
            timestamp,
            json.dumps(payload['latent_state']),
            json.dumps(context),
            json.dumps(changes)
        ))
        self.conn.commit()
        return payload

    def retrieve_recent(self, limit=10):
        if self.use_remote:
            if self.backend_type == 'remote_http':
                remote_response = self._send_remote('recent', {'limit': limit})
                if isinstance(remote_response, list):
                    return remote_response
            return list(reversed(self.remote_storage[-limit:]))

        cursor = self.conn.execute(
            'SELECT id, timestamp, latent_state, context, changes FROM history ORDER BY id DESC LIMIT ?',
            (limit,)
        )
        return cursor.fetchall()

    def query_by_context(self, keyword: str):
        if self.use_remote:
            if self.backend_type == 'remote_http':
                remote_response = self._send_remote('query', {'keyword': keyword})
                if isinstance(remote_response, list):
                    return remote_response
            return [
                entry for entry in self.remote_storage
                if keyword in json.dumps(entry.get('context', ''))
            ]

        cursor = self.conn.execute('SELECT * FROM history WHERE context LIKE ?', (f'%{keyword}%',))
        return cursor.fetchall()
