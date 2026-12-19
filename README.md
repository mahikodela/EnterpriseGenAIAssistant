# EnterpriseGenAIAssistant

## How to run

1. Activate the virtual environment and ensure `.env` is configured (copy from `.env.example`, setting `GEMINI_API_KEY`, model names, and a 32+ character `AUTH_SECRET`):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Run ingestion (if not already indexed):
   ```powershell
   python -m src.ingest.pipeline --full
   ```
3. Start the FastAPI backend:
   ```powershell
   uvicorn src.api.main:app
   ```
4. In a separate terminal, start the Streamlit UI:
   ```powershell
   streamlit run ui/app.py
   ```

## Demo accounts

> **Warning:** The credentials below are **fake and for local demo only**. Change or remove `demo_users` in `corpus.yaml` before any non-local or production deployment.

| Username | Password | Role | Access Levels |
| --- | --- | --- | --- |
| `employee_demo` | `Employee@123` | `employee` | `public`, `internal` |
| `manager_demo` | `Manager@123` | `manager` | `public`, `internal` |
| `hr_demo` | `HrAdmin@123` | `hr_admin` | `public`, `internal`, `confidential` |

- Requests without an `Authorization: Bearer <token>` header default to the lowest-privilege role defined in `corpus.yaml` (`employee`).
