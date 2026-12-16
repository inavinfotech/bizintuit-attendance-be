# BizIntuit Attendance Management Backend (Python / FastAPI)

Dedicated attendance microservice that manages attendance directly in Supabase PostgreSQL (`pgvector`) and `bizintuit-private` storage.

## API Sets
1. **Basic Attendance Management (`/api/v1/attendance`)**:
   - Workspace attendance settings (`GET/PUT /settings`)
   - Shifts & assignments (`GET/POST /shifts`, `PATCH /shifts/{id}`, `POST /shifts/assign`)
   - Daily muster roll & raw punch logs (`GET /my/daily`, `GET /my/logs`, `GET /daily`, `GET /logs`)
   - HR manual attendance marking (`POST /hr/manual-mark`)
   - Regularizations (`POST /regularizations`, `GET /regularizations`, `POST /regularizations/{id}/decide`)
   - Monthly payroll summary (`GET /payroll-summary`)
2. **Face-Based Attendance & Kiosk (`/api/v1/face`)**:
   - HR tablet unlock (`POST /hr-login`) & staff list (`GET /members`)
   - Face registration with consent (`POST /enroll`) & revocation (`DELETE /revoke/{member_id}`)
   - Kiosk device pairing & revocation (`POST /kiosks`, `GET /kiosks`, `DELETE /kiosks/{id}`)
   - Entrance tablet punch (`GET /kiosk/me`, `POST /kiosk-punch` via `X-Kiosk-Token`)
   - Borderline match review queue (`GET /review-queue`, `POST /review-queue/{log_id}/resolve`)

## Local Setup

```bash
cd attendance/backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Fill SUPABASE_URL, SUPABASE_ANON_KEY, SUPABASE_SERVICE_ROLE_KEY in .env
uvicorn app.main:app --reload --port 8000
```

Interactive OpenAPI docs: `http://localhost:8000/docs`
