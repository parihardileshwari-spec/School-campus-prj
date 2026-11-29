import json
import os
import tempfile
from typing import Optional
from urllib.parse import quote_plus

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from pydantic import BaseModel

app = FastAPI(title="StudyFlow Backend", version="1.0.0")

# Frontend origin(s) - set ALLOWED_ORIGINS in Render env (e.g. "https://your-app.vercel.app")
allowed_origins_env = os.getenv("ALLOWED_ORIGINS", "*")
origins = [o.strip() for o in allowed_origins_env.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins if origins else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

PRIMARY_MODEL = os.getenv("PRIMARY_AI_MODEL", "gemini-4-hydrogen")
FALLBACK_MODEL = os.getenv("FALLBACK_AI_MODEL", "gemini-3.1-flash-lite")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
DRIVE_FOLDER_ID = os.getenv("GOOGLE_DRIVE_FOLDER_ID", "")
DRIVE_SERVICE_ACCOUNT_JSON = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "")

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB safety cap for mobile/free-tier requests


class AskRequest(BaseModel):
    question: str
    school_context: Optional[str] = ""
    subject: Optional[str] = ""
    class_name: Optional[str] = ""
    role: Optional[str] = "student"


def get_gemini_client() -> genai.Client:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not configured")
    return genai.Client(api_key=GEMINI_API_KEY)


def get_drive_service():
    if not DRIVE_SERVICE_ACCOUNT_JSON:
        raise RuntimeError("GOOGLE_SERVICE_ACCOUNT_JSON is not configured")
    info = json.loads(DRIVE_SERVICE_ACCOUNT_JSON)
    creds = service_account.Credentials.from_service_account_info(
        info,
        scopes=["https://www.googleapis.com/auth/drive.file"],
    )
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def build_backup_links(question: str) -> dict:
    encoded_q = quote_plus(question[:240])
    return {
        "google_ai": f"https://www.google.com/search?q={encoded_q}",
        "gemini": "https://gemini.google.com/app",
        "chatgpt": "https://chatgpt.com/",
    }


def is_quota_or_transient_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    markers = [
        "429",
        "resource_exhausted",
        "quota",
        "rate limit",
        "503",
        "500",
        "timeout",
        "deadline",
        "unavailable",
        "overloaded",
    ]
    return any(m in msg for m in markers)


@app.get("/")
def health_check():
    return {
        "status": "ok",
        "service": "StudyFlow API",
        "primary_model": PRIMARY_MODEL,
        "fallback_model": FALLBACK_MODEL,
        "drive_configured": bool(DRIVE_FOLDER_ID and DRIVE_SERVICE_ACCOUNT_JSON),
    }


@app.post("/api/ask")
def ask_study_ai(payload: AskRequest):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    system_prompt = (
        "You are StudyFlow AI, a reliable school study assistant. "
        "Be clear, accurate, concise, and helpful. "
        "For school rules, timings, dates, or notices, rely strictly on the provided School Context; "
        "if not present in School Context, say clearly that it is not in the school record instead of guessing."
    )

    context_parts = []
    if payload.class_name:
        context_parts.append(f"Class: {payload.class_name}")
    if payload.subject:
        context_parts.append(f"Subject: {payload.subject}")
    if payload.school_context:
        context_parts.append(f"School Context:\n{payload.school_context[:4000]}")

    user_prompt = question
    if context_parts:
        user_prompt = "\n\n".join(context_parts) + f"\n\nStudent/User Question:\n{question}"

    try:
        client = get_gemini_client()
    except Exception:
        return {
            "ok": False,
            "answer": None,
            "model_used": None,
            "reason": "AI service is not configured right now.",
            "fallback_links": build_backup_links(question),
        }

    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=0.3,
    )

    models_to_try = [PRIMARY_MODEL, FALLBACK_MODEL]
    last_error = ""

    for idx, model_name in enumerate(models_to_try):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=config,
            )
            answer_text = (response.text or "").strip()
            if answer_text:
                return {
                    "ok": True,
                    "answer": answer_text,
                    "model_used": model_name,
                    "fallback_used": idx > 0,
                    "fallback_links": build_backup_links(question),
                }
            last_error = "Empty response from model"
        except Exception as exc:
            last_error = str(exc)
            if idx == 0 and is_quota_or_transient_error(exc):
                continue
            if idx == 0:
                continue

    return {
        "ok": False,
        "answer": None,
        "model_used": None,
        "reason": "AI models are busy or quota limit reached right now. You can still use School Details or open an external AI backup.",
        "error_detail": last_error[:200],
        "fallback_links": build_backup_links(question),
    }


@app.post("/api/upload-drive")
async def upload_to_drive(
    file: UploadFile = File(...),
    title: str = Form(""),
    class_name: str = Form(""),
    subject: str = Form(""),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 25 MB limit")

    if not DRIVE_FOLDER_ID or not DRIVE_SERVICE_ACCOUNT_JSON:
        raise HTTPException(
            status_code=503,
            detail="Google Drive storage is not configured on backend",
        )

    suffix = os.path.splitext(file.filename)[1]
    clean_name = title.strip() or file.filename
    if suffix and not clean_name.lower().endswith(suffix.lower()):
        upload_name = f"{clean_name}{suffix}"
    else:
        upload_name = clean_name

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        drive_service = get_drive_service()
        metadata = {
            "name": upload_name,
            "parents": [DRIVE_FOLDER_ID],
            "description": f"Class: {class_name} | Subject: {subject}".strip(" |"),
        }
        mime_type = file.content_type or "application/octet-stream"
        media = MediaFileUpload(tmp_path, mimetype=mime_type, resumable=False)

        created = (
            drive_service.files()
            .create(body=metadata, media_body=media, fields="id, name, mimeType, webViewLink")
            .execute()
        )
        file_id = created.get("id")
        if not file_id:
            raise RuntimeError("Drive did not return a file ID")

        # Allow anyone with the link to view/preview inside the app
        drive_service.permissions().create(
            fileId=file_id,
            body={"type": "anyone", "role": "reader"},
        ).execute()

        return {
            "ok": True,
            "drive_file_id": file_id,
            "file_name": created.get("name", upload_name),
            "mime_type": created.get("mimeType", mime_type),
            "preview_url": f"https://drive.google.com/file/d/{file_id}/preview",
            "view_url": created.get("webViewLink") or f"https://drive.google.com/file/d/{file_id}/view",
            "download_url": f"https://drive.google.com/uc?export=download&id={file_id}",
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Drive upload failed: {str(exc)[:220]}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
