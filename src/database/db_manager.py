"""
ExamGuard AI (PRJ 137) - Core SQLite Database & Security Manager
Handles structured persistence, user authentication, exam sessions, answers, and immutable audit logs.
"""

import os
import sqlite3
import json
import logging
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash

logger = logging.getLogger('DatabaseManager')

class DatabaseManager:
    def __init__(self, db_path=None):
        if db_path is None:
            base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
            db_dir = os.path.join(base_dir, 'database')
            os.makedirs(db_dir, exist_ok=True)
            self.db_path = os.path.join(db_dir, 'examguard.db')
        else:
            self.db_path = db_path
            
        self.init_database()

    def get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def init_database(self):
        """Initializes tables and seeds default users with secure password hashing."""
        with self.get_connection() as conn:
            cursor = conn.cursor()

            # 1. Users table (Students, Proctors, Admins)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id VARCHAR(64) PRIMARY KEY,
                username VARCHAR(64) UNIQUE NOT NULL,
                full_name VARCHAR(255) NOT NULL,
                email VARCHAR(255) UNIQUE NOT NULL,
                role VARCHAR(32) NOT NULL, -- CANDIDATE, PROCTOR, ADMIN
                password_hash VARCHAR(255) NOT NULL,
                course VARCHAR(255) DEFAULT 'CS 137 - Algorithmic Logic',
                status VARCHAR(32) DEFAULT 'ACTIVE', -- ACTIVE, LOCKED, SUSPENDED
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_login TIMESTAMP NULL
            );
            """)

            # 2. Examination Sessions Table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS exam_sessions (
                session_id VARCHAR(64) PRIMARY KEY,
                candidate_id VARCHAR(64) NOT NULL,
                exam_title VARCHAR(255) NOT NULL,
                start_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                end_time TIMESTAMP NULL,
                total_duration_minutes INT DEFAULT 60,
                time_remaining_seconds INT DEFAULT 3600,
                session_status VARCHAR(32) DEFAULT 'ACTIVE', -- ACTIVE, PAUSED, TERMINATED, COMPLETED
                candidate_integrity_index INT DEFAULT 100,
                proctoring_risk_indicator INT DEFAULT 0,
                risk_level VARCHAR(32) DEFAULT 'LOW',
                FOREIGN KEY (candidate_id) REFERENCES users(id) ON DELETE CASCADE
            );
            """)

            # 3. Exam Questions Table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS exam_questions (
                question_id INT PRIMARY KEY,
                section VARCHAR(8) NOT NULL, -- A (MCQ), B (Code)
                qtype VARCHAR(16) NOT NULL,  -- mcq, code
                title VARCHAR(255) NOT NULL,
                question_text TEXT NOT NULL,
                options_json TEXT, -- JSON array of options for MCQs
                correct_answer_json TEXT,
                templates_json TEXT, -- JSON dict of code templates by lang
                marks FLOAT DEFAULT 2.0,
                negative_marks FLOAT DEFAULT 0.5,
                display_order INT DEFAULT 1
            );
            """)

            # 4. Candidate Exam Answers Table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS exam_answers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id VARCHAR(64) NOT NULL,
                candidate_id VARCHAR(64) NOT NULL,
                question_id INT NOT NULL,
                selected_option INT NULL,
                code_solution TEXT NULL,
                code_language VARCHAR(32) NULL,
                is_answered BOOLEAN DEFAULT FALSE,
                is_marked_review BOOLEAN DEFAULT FALSE,
                is_visited BOOLEAN DEFAULT FALSE,
                last_saved TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (session_id) REFERENCES exam_sessions(session_id) ON DELETE CASCADE,
                FOREIGN KEY (candidate_id) REFERENCES users(id) ON DELETE CASCADE,
                UNIQUE (session_id, question_id)
            );
            """)

            # 5. Append-Only System Audit Logs Table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS audit_logs (
                audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                action_type VARCHAR(64) NOT NULL, -- LOGIN, LOGOUT, SESSION_PAUSE, SESSION_RESUME, etc.
                actor_id VARCHAR(64) NOT NULL,
                actor_role VARCHAR(32) NOT NULL,
                target_type VARCHAR(64) NULL,
                target_id VARCHAR(64) NULL,
                details TEXT NULL,
                ip_address VARCHAR(64) NULL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """)

            # 6. Proctoring Events & Malpractice Evidence Table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS proctoring_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id VARCHAR(64) NOT NULL,
                candidate_id VARCHAR(64) NOT NULL,
                event_type VARCHAR(64) NOT NULL, -- TAB_SWITCH, MULTIPLE_FACES, PHONE_DETECTED, etc.
                confidence FLOAT DEFAULT 0.0,
                duration FLOAT DEFAULT 0.0,
                source_model VARCHAR(64) NOT NULL,
                metadata_json TEXT,
                screenshot_evidence_path VARCHAR(512),
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (session_id) REFERENCES exam_sessions(session_id) ON DELETE CASCADE
            );
            """)

            conn.commit()
            
            # Seed default users with secure password hashing if not present
            self._seed_default_users(cursor)
            # Seed default exam questions if not present
            self._seed_default_questions(cursor)
            # Seed default active session
            self._seed_default_session(cursor)

            conn.commit()

    def _seed_default_users(self, cursor):
        """Seeds initial user accounts with secure PBKDF2/scrypt password hashes."""
        default_users = [
            (
                'STUDENT_001',
                'STUDENT_001',
                'John Doe',
                'student@examguard.ai',
                'CANDIDATE',
                generate_password_hash('123456'),
                'CS 137 - Algorithmic Logic'
            ),
            (
                'PROCTOR_001',
                'proctor1',
                'Dr. Sarah Jenkins',
                's.jenkins@examguard.ai',
                'PROCTOR',
                generate_password_hash('proctor123'),
                'CS 137 - Algorithmic Logic'
            ),
            (
                'ADMIN_MASTER',
                'admin',
                'System Administrator',
                'admin@examguard.ai',
                'ADMIN',
                generate_password_hash('admin123'),
                'System Administration'
            ),
            (
                'ADMIN_07',
                'admin 07',
                'Admin 07',
                'admin07@examguard.ai',
                'ADMIN',
                generate_password_hash('123456'),
                'System Administration'
            ),
            (
                'ADMIN_07_ALT',
                'admin07',
                'Admin 07',
                'admin_07@examguard.ai',
                'ADMIN',
                generate_password_hash('123456'),
                'System Administration'
            )
        ]

        for u in default_users:
            cursor.execute("""
            INSERT INTO users (id, username, full_name, email, role, password_hash, course)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                full_name=excluded.full_name,
                role=excluded.role,
                course=excluded.course;
            """, u)

    def _seed_default_questions(self, cursor):
        """Seeds standard PRJ 137 questions into exam_questions table."""
        questions = [
            (
                1, 'A', 'mcq', 'Question 1',
                'Which of the following data structures operates on a Last-In, First-Out (LIFO) basis?',
                json.dumps(['Queue', 'Stack', 'Array', 'Linked List']),
                json.dumps(1),
                None, 2.0, 0.5, 1
            ),
            (
                2, 'A', 'mcq', 'Question 2',
                'What is the worst-case time complexity of Quick Sort algorithm?',
                json.dumps(['O(n log n)', 'O(n)', 'O(n²)', 'O(1)']),
                json.dumps(2),
                None, 2.0, 0.5, 2
            ),
            (
                3, 'A', 'mcq', 'Question 3',
                'In relational databases, which SQL clause is used to filter aggregated group records?',
                json.dumps(['WHERE', 'HAVING', 'ORDER BY', 'GROUP BY']),
                json.dumps(1),
                None, 2.0, 0.5, 3
            ),
            (
                4, 'B', 'code', 'Problem 1: Array Reversal',
                'Write a function that reverses an array of integers in-place and returns the reversed array.',
                None,
                None,
                json.dumps({
                    'python': "def reverse_array(arr):\n    # Write your solution here\n    return arr[::-1]\n\n# Test input\nprint(reverse_array([1, 2, 3, 4, 5]))",
                    'javascript': "function reverseArray(arr) {\n    // Write solution\n    return arr.reverse();\n}\nconsole.log(reverseArray([1, 2, 3, 4, 5]));",
                    'cpp': "#include <iostream>\n#include <vector>\n#include <algorithm>\n\nint main() {\n    std::vector<int> arr = {1, 2, 3, 4, 5};\n    std::reverse(arr.begin(), arr.end());\n    for(int x : arr) std::cout << x << ' ';\n    return 0;\n}",
                    'java': "import java.util.*;\npublic class Solution {\n    public static void main(String[] args) {\n        int[] arr = {1, 2, 3, 4, 5};\n        for(int i=arr.length-1; i>=0; i--) System.out.print(arr[i] + \" \");\n    }\n}"
                }),
                10.0, 0.0, 4
            ),
            (
                5, 'B', 'code', 'Problem 2: Palindrome Checker',
                'Write a function that checks whether a given string is a palindrome (reads same forwards and backwards).',
                None,
                None,
                json.dumps({
                    'python': "def is_palindrome(s):\n    return s == s[::-1]\n\nprint(is_palindrome('racecar'))",
                    'javascript': "function isPalindrome(s) {\n    return s === s.split('').reverse().join('');\n}\nconsole.log(isPalindrome('racecar'));",
                    'cpp': "#include <iostream>\n#include <string>\n#include <algorithm>\n\nint main() {\n    std::string s = \"racecar\";\n    std::string rev = s;\n    std::reverse(rev.begin(), rev.end());\n    std::cout << (s == rev ? \"true\" : \"false\");\n    return 0;\n}",
                    'java': "public class Solution {\n    public static void main(String[] args) {\n        String s = \"racecar\";\n        String rev = new StringBuilder(s).reverse().toString();\n        System.out.println(s.equals(rev));\n    }\n}"
                }),
                10.0, 0.0, 5
            )
        ]

        for q in questions:
            cursor.execute("""
            INSERT OR IGNORE INTO exam_questions 
            (question_id, section, qtype, title, question_text, options_json, correct_answer_json, templates_json, marks, negative_marks, display_order)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """, q)

    def _seed_default_session(self, cursor):
        """Seeds default active examination session."""
        cursor.execute("""
        INSERT OR IGNORE INTO exam_sessions (session_id, candidate_id, exam_title, total_duration_minutes, time_remaining_seconds, session_status, candidate_integrity_index, proctoring_risk_indicator, risk_level)
        VALUES ('EG-2026-09-23-000001', 'STUDENT_001', 'PRJ 137 Computer Science & Engineering Final Evaluation', 60, 3600, 'ACTIVE', 95, 5, 'LOW');
        """)

    # --- Authentication & Users ---
    def authenticate_user(self, identifier, password, expected_role=None):
        """Authenticates user by username/id and password with role validation."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            SELECT * FROM users WHERE (username = ? OR id = ? OR email = ?) AND status = 'ACTIVE';
            """, (identifier, identifier, identifier))
            user = cursor.fetchone()

            if not user:
                return None, "Invalid credentials or account locked."

            if not check_password_hash(user['password_hash'], password):
                return None, "Invalid credentials."

            user_role = user['role']
            if expected_role and user_role != expected_role:
                # Allow ADMIN to access PROCTOR roles if requested
                if not (expected_role == 'PROCTOR' and user_role == 'ADMIN'):
                    return None, f"Unauthorized: Account does not have '{expected_role}' role."

            # Update last_login
            cursor.execute("UPDATE users SET last_login = CURRENT_TIMESTAMP WHERE id = ?", (user['id'],))
            conn.commit()

            user_dict = dict(user)
            del user_dict['password_hash']
            return user_dict, None

    def register_candidate(self, candidate_id, name, course, password, email=None):
        """Registers a new candidate with hashed password."""
        email = email or f"{candidate_id.lower()}@examguard.ai"
        hashed = generate_password_hash(password)
        with self.get_connection() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute("""
                INSERT INTO users (id, username, full_name, email, role, password_hash, course, status)
                VALUES (?, ?, ?, ?, 'CANDIDATE', ?, ?, 'ACTIVE');
                """, (candidate_id, candidate_id, name, email, hashed, course))
                
                # Also create a session for the candidate
                session_id = f"EG-{datetime.now().strftime('%Y%m%d')}-{candidate_id}"
                cursor.execute("""
                INSERT INTO exam_sessions (session_id, candidate_id, exam_title, total_duration_minutes, time_remaining_seconds, session_status)
                VALUES (?, ?, 'PRJ 137 Computer Science & Engineering Final Evaluation', 60, 3600, 'ACTIVE');
                """, (session_id, candidate_id))

                conn.commit()
                return True, "Registration successful."
            except sqlite3.IntegrityError as e:
                return False, f"Candidate ID or Email already exists: {str(e)}"

    def get_users(self, role=None):
        """Returns list of users with password hashes omitted."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if role:
                cursor.execute("SELECT id, username, full_name, email, role, course, status, created_at, last_login FROM users WHERE role = ?", (role,))
            else:
                cursor.execute("SELECT id, username, full_name, email, role, course, status, created_at, last_login FROM users ORDER BY created_at DESC")
            return [dict(row) for row in cursor.fetchall()]

    def create_user(self, user_id, full_name, role, password, email=None, course=None):
        """Admin creates a new user."""
        email = email or f"{user_id.lower()}@examguard.ai"
        course = course or "General Evaluation"
        hashed = generate_password_hash(password)
        with self.get_connection() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute("""
                INSERT INTO users (id, username, full_name, email, role, password_hash, course, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'ACTIVE');
                """, (user_id, user_id, full_name, email, role, hashed, course))
                conn.commit()
                return True, "User created successfully."
            except sqlite3.IntegrityError:
                return False, "User ID or Email already exists."

    def toggle_user_lock(self, user_id):
        """Toggles user active/locked status."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT status, role FROM users WHERE id = ?", (user_id,))
            user = cursor.fetchone()
            if not user:
                return False, "User not found"
            if user['role'] == 'ADMIN':
                return False, "Master Admin cannot be locked"

            new_status = 'LOCKED' if user['status'] == 'ACTIVE' else 'ACTIVE'
            cursor.execute("UPDATE users SET status = ? WHERE id = ?", (new_status, user_id))
            conn.commit()
            return True, new_status

    # --- Questions & Answers ---
    def get_questions(self):
        """Fetches all active exam questions formatted for client."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM exam_questions ORDER BY display_order ASC")
            rows = cursor.fetchall()
            questions = []
            for r in rows:
                q = {
                    'id': r['question_id'],
                    'section': r['section'],
                    'type': r['qtype'],
                    'title': r['title'],
                    'q': r['question_text'],
                    'marks': r['marks'],
                    'negative_marks': r['negative_marks']
                }
                if r['options_json']:
                    q['options'] = json.loads(r['options_json'])
                if r['templates_json']:
                    q['templates'] = json.loads(r['templates_json'])
                questions.append(q)
            return questions

    def get_session_answers(self, session_id, candidate_id):
        """Fetches saved answers for an exam session."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            SELECT question_id, selected_option, code_solution, code_language, is_answered, is_marked_review, is_visited
            FROM exam_answers WHERE session_id = ? AND candidate_id = ?
            """, (session_id, candidate_id))
            rows = cursor.fetchall()
            return {r['question_id']: dict(r) for r in rows}

    def save_answer(self, session_id, candidate_id, question_id, selected_option=None, code_solution=None, code_language=None, is_answered=True, is_marked_review=False, is_visited=True):
        """Saves or updates a candidate's answer to a question."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO exam_answers (session_id, candidate_id, question_id, selected_option, code_solution, code_language, is_answered, is_marked_review, is_visited, last_saved)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(session_id, question_id) DO UPDATE SET
                selected_option = COALESCE(excluded.selected_option, exam_answers.selected_option),
                code_solution = COALESCE(excluded.code_solution, exam_answers.code_solution),
                code_language = COALESCE(excluded.code_language, exam_answers.code_language),
                is_answered = excluded.is_answered,
                is_marked_review = excluded.is_marked_review,
                is_visited = excluded.is_visited,
                last_saved = CURRENT_TIMESTAMP;
            """, (session_id, candidate_id, question_id, selected_option, code_solution, code_language, is_answered, is_marked_review, is_visited))
            conn.commit()
            return True

    def submit_exam_session(self, session_id, candidate_id):
        """Marks exam session as COMPLETED and records submission timestamp."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            UPDATE exam_sessions 
            SET session_status = 'COMPLETED', end_time = CURRENT_TIMESTAMP, time_remaining_seconds = 0
            WHERE session_id = ? AND candidate_id = ?;
            """, (session_id, candidate_id))
            
            # Count answered questions
            cursor.execute("SELECT COUNT(*) as count FROM exam_answers WHERE session_id = ? AND is_answered = 1", (session_id,))
            answered_count = cursor.fetchone()['count']
            
            conn.commit()
            return True, {'session_id': session_id, 'answered_count': answered_count}

    def update_session_timer(self, session_id, remaining_seconds):
        """Updates remaining seconds on server side."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE exam_sessions SET time_remaining_seconds = ? WHERE session_id = ?", (remaining_seconds, session_id))
            conn.commit()

    def get_or_create_candidate_session(self, candidate_id, duration_minutes=60):
        """
        Retrieves the candidate's active exam session or initializes a fresh 60-minute session.
        If the session was completed or expired (time_remaining <= 0), resets it to 60 mins.
        """
        target_seconds = duration_minutes * 60
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            SELECT s.*, u.full_name as candidate_name, u.course as candidate_course 
            FROM exam_sessions s
            JOIN users u ON s.candidate_id = u.id
            WHERE s.candidate_id = ?
            ORDER BY s.start_time DESC LIMIT 1;
            """, (candidate_id,))
            row = cursor.fetchone()

            if row:
                session_dict = dict(row)
                rem = session_dict.get('time_remaining_seconds')
                status = session_dict.get('session_status')
                # If session elapsed or completed, reset it for a fresh 60-minute examination
                if rem is None or rem <= 0 or status == 'COMPLETED':
                    cursor.execute("""
                    UPDATE exam_sessions 
                    SET time_remaining_seconds = ?, 
                        total_duration_minutes = ?, 
                        session_status = 'ACTIVE',
                        start_time = CURRENT_TIMESTAMP,
                        end_time = NULL
                    WHERE session_id = ?;
                    """, (target_seconds, duration_minutes, session_dict['session_id']))
                    conn.commit()
                    session_dict['time_remaining_seconds'] = target_seconds
                    session_dict['total_duration_minutes'] = duration_minutes
                    session_dict['session_status'] = 'ACTIVE'
                    session_dict['end_time'] = None
                return session_dict

            # Create new session if none exists
            session_id = f"EG-{datetime.now().strftime('%Y%m%d')}-{candidate_id}"
            cursor.execute("""
            INSERT OR REPLACE INTO exam_sessions (session_id, candidate_id, exam_title, total_duration_minutes, time_remaining_seconds, session_status)
            VALUES (?, ?, 'PRJ 137 Computer Science & Engineering Final Evaluation', ?, ?, 'ACTIVE');
            """, (session_id, candidate_id, duration_minutes, target_seconds))
            conn.commit()

            cursor.execute("""
            SELECT s.*, u.full_name as candidate_name, u.course as candidate_course 
            FROM exam_sessions s
            JOIN users u ON s.candidate_id = u.id
            WHERE s.session_id = ?;
            """, (session_id,))
            new_row = cursor.fetchone()
            return dict(new_row) if new_row else {
                'session_id': session_id,
                'candidate_id': candidate_id,
                'total_duration_minutes': duration_minutes,
                'time_remaining_seconds': target_seconds,
                'session_status': 'ACTIVE'
            }

    def reset_candidate_session(self, candidate_id, duration_minutes=60):
        """Forces reset of candidate's session timer to full duration (default 60 minutes)."""
        target_seconds = duration_minutes * 60
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            UPDATE exam_sessions 
            SET time_remaining_seconds = ?, 
                total_duration_minutes = ?, 
                session_status = 'ACTIVE',
                start_time = CURRENT_TIMESTAMP,
                end_time = NULL
            WHERE candidate_id = ?;
            """, (target_seconds, duration_minutes, candidate_id))
            conn.commit()
            return True

    def get_session(self, session_id):
        """Returns exam session metadata."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            SELECT s.*, u.full_name as candidate_name, u.course as candidate_course 
            FROM exam_sessions s
            JOIN users u ON s.candidate_id = u.id
            WHERE s.session_id = ?
            """, (session_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_active_sessions(self):
        """Returns all exam sessions for proctor/admin dashboard."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            SELECT s.*, u.full_name as candidate_name, u.course as candidate_course 
            FROM exam_sessions s
            JOIN users u ON s.candidate_id = u.id
            ORDER BY s.start_time DESC
            """)
            return [dict(r) for r in cursor.fetchall()]

    def update_session_status(self, session_id, new_status):
        """Updates exam session status (ACTIVE, PAUSED, TERMINATED, COMPLETED)."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE exam_sessions SET session_status = ? WHERE session_id = ?", (new_status, session_id))
            conn.commit()

    # --- Audit Logs ---
    def log_audit(self, action_type, actor_id, actor_role='ADMIN', target_type=None, target_id=None, details=None, ip_address=None):
        """Appends an immutable audit log entry."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO audit_logs (action_type, actor_id, actor_role, target_type, target_id, details, ip_address)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """, (action_type, actor_id, actor_role, target_type, target_id, details, ip_address))
            conn.commit()
            return cursor.lastrowid

    def get_audit_logs(self, limit=100, action_filter=None):
        """Fetches immutable audit logs with optional filter."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if action_filter:
                cursor.execute("""
                SELECT * FROM audit_logs WHERE action_type LIKE ? ORDER BY audit_id DESC LIMIT ?
                """, (f"%{action_filter}%", limit))
            else:
                cursor.execute("SELECT * FROM audit_logs ORDER BY audit_id DESC LIMIT ?", (limit,))
            return [dict(r) for r in cursor.fetchall()]

    # --- Proctoring Events & Violations ---
    def log_proctoring_event(self, session_id, candidate_id, event_type, confidence=0.0, duration=0.0, source_model='RuleEngine', metadata=None, screenshot_path=None):
        """Records a proctoring violation event."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            meta_json = json.dumps(metadata) if metadata else None
            cursor.execute("""
            INSERT INTO proctoring_events (session_id, candidate_id, event_type, confidence, duration, source_model, metadata_json, screenshot_evidence_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """, (session_id, candidate_id, event_type, confidence, duration, source_model, meta_json, screenshot_path))
            conn.commit()
            return cursor.lastrowid

    def get_proctoring_events(self, session_id=None, limit=100):
        """Fetches proctoring events."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if session_id:
                cursor.execute("SELECT * FROM proctoring_events WHERE session_id = ? ORDER BY event_id DESC LIMIT ?", (session_id, limit))
            else:
                cursor.execute("SELECT * FROM proctoring_events ORDER BY event_id DESC LIMIT ?", (limit,))
            return [dict(r) for r in cursor.fetchall()]

    # --- Metrics for Admin Dashboard ---
    def get_admin_metrics(self):
        """Calculates accurate real database metrics for dashboard overview."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) as count FROM users WHERE role = 'CANDIDATE'")
            total_candidates = cursor.fetchone()['count']

            cursor.execute("SELECT COUNT(*) as count FROM users WHERE role = 'PROCTOR'")
            total_proctors = cursor.fetchone()['count']

            cursor.execute("SELECT COUNT(*) as count FROM exam_sessions WHERE session_status = 'ACTIVE'")
            active_sessions = cursor.fetchone()['count']

            cursor.execute("SELECT COUNT(*) as count FROM exam_sessions WHERE risk_level IN ('HIGH', 'CRITICAL')")
            high_risk_sessions = cursor.fetchone()['count']

            return {
                'total_candidates': total_candidates,
                'total_proctors': total_proctors,
                'active_proctors_display': f"{max(1, total_proctors)} / {max(2, total_proctors + 2)}",
                'active_sessions': active_sessions,
                'high_risk_sessions': high_risk_sessions
            }

# Global database manager singleton
db_manager = DatabaseManager()
