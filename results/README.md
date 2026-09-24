# PRJ 137 — AI Online Proctoring System: Screenshot Results

This folder contains live screenshots of the running system captured on **24-Sep-2026**.

---

## 📸 Result Screenshots

### 1. `result_01_student_exam_interface_mcq_ai_proctor_active.jpg`
> **Student Exam Interface — MCQ Section with AI Proctor Active**

- Student: **John Doe (STUDENT_001)**
- Exam: CS-137 Computer Science & Engineering Final Evaluation
- Shows **Section A: Multiple Choice Questions** in progress
- AI Proctor panel visible (top-right) showing **INTEGRITY: 95%**
- Live webcam feed, gaze tracking, tab switch / copy block / screenshot counters
- Risk level shown as **CRITICAL** (face detection active)

---

### 2. `result_02_admin_dashboard_overview.png`
> **Admin Control Center — Dashboard Overview**

- Engine Health: **100% ONLINE**
- Total Candidates: **124** | Active Proctors: **8 / 10**
- Active Sessions: **12** | High-Risk Sessions: **2**
- Infrastructure: Flask WSGI, PyTorch MTCNN, YOLOv8n, SQLite — all operational
- CPU: 14%, RAM: 3.2 GB, DB: SQLite Ready

---

### 3. `result_03_admin_proctor_workload_tracker.png`
> **Admin Control Center — Proctor Workload Tracker**

- **Dr. Sarah Jenkins (Proctor 001):** BUSY — 5/10 capacity
- **Prof. Marcus Vance (Proctor 002):** AVAILABLE — 2/10 capacity
- Live workload bars showing proctor assignment levels

---

### 4. `result_04_admin_user_rbac_management.png`
> **Admin Control Center — User Account & RBAC Management**

- Full Role-Based Access Control panel
- Users visible: STUDENT_001 (John Doe / CANDIDATE), PROCTOR_001 (Dr. Sarah Jenkins / PROCTOR), ADMIN_MASTER (System Administrator / ADMIN)
- Actions: View Malpractice Report, Edit, Lock per user

---

### 5. `result_05_admin_live_session_remote_controls.png`
> **Admin Control Center — Live Session Remote Controls**

- **Candidate: John Doe (STUDENT_001)** — Session ID: EG-2026-09-23-000001 — Status: ACTIVE
- Proctor controls: **View Malpractice Report | Send Warning | Pause Session | Resume Session | +10m Extra Time | Terminate Exam**
- Full remote session management from Admin panel
