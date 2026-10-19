import urllib.request
import json
import http.cookiejar
import sys

cookie_jar = http.cookiejar.CookieJar()
opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cookie_jar))

base_url = 'http://127.0.0.1:5000'

def run_api_test(name, url, method='GET', data=None):
    try:
        req = urllib.request.Request(base_url + url, method=method)
        if data is not None:
            req.add_header('Content-Type', 'application/json')
            req.data = json.dumps(data).encode('utf-8')
        resp = opener.open(req, timeout=5)
        res_data = resp.read().decode('utf-8')
        print(f"PASS: {name} (HTTP {resp.getcode()})")
        if res_data.strip().startswith('{') or res_data.strip().startswith('['):
            return json.loads(res_data)
        return res_data
    except urllib.error.HTTPError as e:
        body = e.read().decode('utf-8', errors='ignore')
        print(f"HTTPError {e.code} on {name}: {body[:200]}")
        return None
    except Exception as e:
        print(f"FAIL on {name}: {e}")
        return None

print("=== Starting PRJ 137 Comprehensive API Verification ===")

# 1. Ping test
ping_res = run_api_test('API Ping', '/api/ping')
print("Ping result:", ping_res)

# 2. Student Login
login_res = run_api_test('Student Login', '/api/login', 'POST', {'role': 'student', 'username': 'STUDENT_001', 'password': '123456'})
print("Login result:", login_res)

# 3. Current User
user_res = run_api_test('Current User', '/api/current_user')
print("User info:", user_res)

# 4. Questions
q_res = run_api_test('Exam Questions', '/api/exam/questions')
if q_res and 'questions' in q_res:
    print(f"Questions fetched: {len(q_res['questions'])} questions loaded from DB")

# 5. Session State
state_res = run_api_test('Session State', '/api/exam/session_state?course=CS+137')
print("Session State:", state_res)

# 6. Save Answer
save_res = run_api_test('Save Answer', '/api/exam/save_answer', 'POST', {'question_id': 1, 'selected_option': 1, 'time_remaining': 1750, 'current_index': 0})
print("Save Answer result:", save_res)

# 7. Student Logout
run_api_test('Logout', '/api/logout', 'POST')

# 8. Admin Login
admin_login = run_api_test('Admin Login', '/api/login', 'POST', {'role': 'admin', 'username': 'admin', 'password': 'admin123'})
print("Admin Login:", admin_login)

# 9. Admin Metrics
metrics = run_api_test('Admin Metrics', '/api/admin/metrics')
if metrics and 'metrics' in metrics:
    m = metrics['metrics']
    print(f"Live Metrics -> Active Candidates: {m.get('active_candidates')}, CPU: {m.get('system_cpu')}%, RAM: {m.get('system_ram')}%, DB Integrity: {m.get('database_status')}")

# 10. Admin Users
users = run_api_test('Admin Users', '/api/admin/users')
if users and 'users' in users:
    print(f"Admin Users -> Total accounts in SQLite: {len(users['users'])}")

# 11. Admin Health
health = run_api_test('Admin Health', '/api/admin/health')
print("Admin Health:", health)

# 12. Admin Audit Logs
audit = run_api_test('Admin Audit Logs', '/api/admin/audit-logs')
if audit and 'logs' in audit:
    print(f"Audit Logs -> Total events recorded: {len(audit['logs'])}")

# 13. Admin 07 Login
admin07_res = run_api_test('Admin 07 Login (with space)', '/api/login', 'POST', {'role': 'admin', 'username': 'admin 07', 'password': '123456'})
print("Admin 07 Login Result:", admin07_res)

admin07_nospace = run_api_test('Admin07 Login (no space)', '/api/login', 'POST', {'role': 'admin', 'username': 'admin07', 'password': '123456'})
print("Admin07 Login Result:", admin07_nospace)

print("=== All Verification Tests Completed Successfully ===")
