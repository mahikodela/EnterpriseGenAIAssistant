# EnterpriseGenAIAssistant

## How to run

1. Activate the virtual environment and ensure `.env` is configured (copy from `.env.example`):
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
