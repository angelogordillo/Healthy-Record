from pathlib import Path
from datetime import datetime, timedelta, date, timezone
import os
import base64
import csv
import io
import json
import secrets
import hmac
import hashlib
import time
import re
import asyncio
import smtplib
import anyio
import psycopg2
from email.message import EmailMessage
from PIL import Image, ImageOps, ImageFilter
import pytesseract
from fastapi import FastAPI, HTTPException, Request, Depends, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, EmailStr
from passlib.context import CryptContext
from dotenv import load_dotenv

load_dotenv()

def clean_email_env(value: str | None, fallback: str) -> str:
    if not value:
        return fallback
    cleaned = value.strip().strip("\"'").strip()
    if "=" in cleaned:
        left, right = cleaned.split("=", 1)
        if "@" not in left and "@" in right:
            cleaned = right.strip().strip("\"'").strip()
    return cleaned or fallback

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "crear_mi_registro")
DB_USER = os.getenv("DB_USER", "agordillo")
DB_PASSWORD = os.getenv("DB_PASSWORD", "1234567890")
ADMIN_USER = os.getenv("ADMIN_USER", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")
ARMONIA_USER = os.getenv("ARMONIA_USER", ADMIN_USER).strip() or ADMIN_USER
ARMONIA_PASSWORD = os.getenv("ARMONIA_PASSWORD", ADMIN_PASSWORD)
DATABASE_URL = os.getenv("DATABASE_URL")
APP_SECRET = os.getenv("APP_SECRET", "dev-secret")
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", Path(__file__).parent / "uploads"))
COMPANY_LEAD_TO = clean_email_env(
    os.getenv("COMPANY_LEAD_TO", os.getenv("OWL_LEAD_TO", "angelo@healthyrecord.org")),
    "angelo@healthyrecord.org",
)
SMTP_HOST = os.getenv("SMTP_HOST", "")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
SMTP_FROM = os.getenv("SMTP_FROM", SMTP_USER or "no-reply@theowl.solutions")
SMTP_STARTTLS = os.getenv("SMTP_STARTTLS", "true").lower() in {"1", "true", "yes", "on"}

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"] ,
    allow_headers=["*"],
)

static_dir = Path(__file__).parent
app.mount("/static", StaticFiles(directory=static_dir), name="static")

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALIMENTACION_SCORES = {
    "Balanceada (3 comidas + snacks saludables)": 1.0,
    "Regular (2-3 comidas, pocos snacks)": 0.7,
    "Irregular (saltas comidas)": 0.4,
    "Alta en ultraprocesados": 0.2,
}
HIDRATACION_SCORES = {
    "2 litros o más": 1.0,
    "1.5 a 2 litros": 0.7,
    "1 a 1.5 litros": 0.5,
    "Menos de 1 litro": 0.2,
}
HIDRATACION_LITROS = {
    "2 litros o más": 2.0,
    "1.5 a 2 litros": 1.75,
    "1 a 1.5 litros": 1.25,
    "Menos de 1 litro": 0.75,
}
SUENO_HORAS_SCORES = {
    "7-8 horas": 1.0,
    "6-7 horas": 0.7,
    "Menos de 6 horas": 0.3,
    "Más de 8 horas": 0.8,
}
SUENO_HORAS_VAL = {
    "7-8 horas": 7.5,
    "6-7 horas": 6.5,
    "Menos de 6 horas": 5.5,
    "Más de 8 horas": 8.5,
}
SUENO_CALIDAD_SCORES = {
    "Buena (descanso continuo)": 1.0,
    "Regular (algunos despertares)": 0.7,
    "Baja (despertares frecuentes)": 0.3,
}
ACTIVIDAD_SCORES = {
    "3+ días (30-60 min)": 1.0,
    "1-2 días (30-60 min)": 0.7,
    "Solo caminatas ligeras": 0.4,
    "No realizo actividad física": 0.1,
}
PASOS_META = 7000
HIDRATACION_META = 2.0
SUENO_META = 7.0


def simulate_biometrics():
    return {
        "peso_kg": 87.5,
        "pasos_hoy": 6800,
        "pasos_meta": PASOS_META,
        "bmi": 27.0,
        "body_score": 64,
        "body_fat_rate": 30.7,
        "visceral_fat_grade": 11,
        "bmr_kcal": 1678,
        "fat_free_weight": 60.8,
        "subcutaneous_fat": 21.9,
        "smi": 8.3,
        "body_age": 51,
        "whr": 0.91,
        "target_weight": 71.4,
        "grasa": {
            "brazo_izq": 261.6,
            "brazo_der": 261.9,
            "pierna_izq": 227.6,
            "pierna_der": 226.8,
            "tronco": 315.6,
        },
        "musculo": {
            "brazo_izq": 93.9,
            "brazo_der": 94.2,
            "pierna_izq": 99.7,
            "pierna_der": 99.6,
            "tronco": 91.9,
        },
    }


def extract_section(text: str, start_label: str, end_label: str | None = None):
    lower = text.lower()
    start = lower.find(start_label.lower())
    if start == -1:
        return ""
    end = lower.find(end_label.lower(), start) if end_label else -1
    if end == -1:
        return text[start:]
    return text[start:end]


def extract_number(patterns: list[str], text: str):
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                continue
    return None


def normalize_ocr_text(text: str):
    text = re.sub(r"(\d),(\d)", r"\1.\2", text)
    return text


def normalize_keyword_line(line: str):
    line = line.replace("B", "8")
    line = re.sub(r"(\d{2})\s+(\d)", r"\1.\2", line)
    return line


def adjust_ocr_number(value: float):
    if 300 <= value <= 999:
        return value / 10
    return value


def extract_number_near_keywords(text: str, keywords: list[str], min_value: float, max_value: float):
    for line in text.splitlines():
        lower = line.lower()
        if any(keyword.lower() in lower for keyword in keywords):
            normalized = normalize_keyword_line(line)
            numbers = re.findall(r"([0-9]+(?:\.[0-9]+)?)", normalized)
            for raw in numbers:
                try:
                    value = float(raw)
                except ValueError:
                    continue
                value = adjust_ocr_number(value)
                if min_value <= value <= max_value:
                    return value
    return None


def clamp_value(value: float | None, min_value: float, max_value: float):
    if value is None:
        return None
    if value < min_value or value > max_value:
        return None
    return value


def extract_percent_by_label(text: str, label: str):
    for line in text.splitlines():
        if label.lower() in line.lower():
            numbers = re.findall(r"([0-9]+(?:\.[0-9]+)?)", line)
            if numbers:
                return float(numbers[-1])
    return None


def extract_percent_by_keywords(text: str, keywords: list[str]):
    for line in text.splitlines():
        lower = line.lower()
        if all(keyword.lower() in lower for keyword in keywords):
            numbers = re.findall(r"([0-9]+(?:\.[0-9]+)?)", line)
            if numbers:
                return float(numbers[-1])
    return None


def parse_inbody_text(text: str):
    text = normalize_ocr_text(text)
    body_fat_rate = extract_number_near_keywords(text, ["PGC", "Grasa Corporal"], 5, 80) or extract_number(
        [
            r"Body fat rate\s*([0-9]+(?:\.[0-9]+)?)",
            r"Body fat rate\(\%\)\s*([0-9]+(?:\.[0-9]+)?)",
            r"\bPGC\b\s*([0-9]+(?:\.[0-9]+)?)",
            r"Grasa Corporal\s*\(?%\)?\s*([0-9]+(?:\.[0-9]+)?)",
        ],
        text,
    )
    bmi = extract_number_near_keywords(text, ["IMC", "BMI"], 10, 80) or extract_number(
        [r"\bBMI\b\s*([0-9]+(?:\.[0-9]+)?)", r"\bIMC\b\s*([0-9]+(?:\.[0-9]+)?)"],
        text,
    )
    weight = extract_number_near_keywords(text, ["Peso"], 30, 250) or extract_number(
        [
            r"Weight\(kg\)\s*([0-9]+(?:\.[0-9]+)?)",
            r"Weight\s*([0-9]+(?:\.[0-9]+)?)",
            r"\bPeso\b\s*\(kg\)\s*([0-9]+(?:\.[0-9]+)?)",
            r"\bPeso\b\s*([0-9]+(?:\.[0-9]+)?)",
        ],
        text,
    )
    muscle_total_pct = extract_number(
        [r"\bMuscle\b\s+[0-9]+(?:\.[0-9]+)?\s*\([^\)]+\)\s*([0-9]+(?:\.[0-9]+)?)"],
        text,
    )

    fat_section = extract_section(text, "Segmental fat analysis", "Muscle balance")
    if not fat_section:
        fat_section = extract_section(text, "Análisis de Grasa Segmental", "Historial")
    muscle_section = extract_section(text, "Muscle balance", "Bioelectrical impedance")
    if not muscle_section:
        muscle_section = extract_section(text, "Análisis de Masa Magra Segmental", "Análisis de Grasa Segmental")

    fat = {
        "brazo_izq": extract_percent_by_label(fat_section, "Left Arm")
        or extract_percent_by_keywords(fat_section, ["Brazo", "Izquierdo"])
        or extract_percent_by_keywords(fat_section, ["Izquierdo"]),
        "brazo_der": extract_percent_by_label(fat_section, "Right Arm")
        or extract_percent_by_keywords(fat_section, ["Brazo", "Derecho"])
        or extract_percent_by_keywords(fat_section, ["Derecho"]),
        "pierna_izq": extract_percent_by_label(fat_section, "Left Leg")
        or extract_percent_by_keywords(fat_section, ["Pierna", "Izquierdo"]),
        "pierna_der": extract_percent_by_label(fat_section, "Right Leg")
        or extract_percent_by_keywords(fat_section, ["Pierna", "Derecho"]),
        "tronco": extract_percent_by_label(fat_section, "Trunk") or extract_percent_by_keywords(fat_section, ["Tronco"]),
    }
    muscle = {
        "brazo_izq": extract_percent_by_label(muscle_section, "Left Arm")
        or extract_percent_by_keywords(muscle_section, ["Brazo", "Izquierdo"])
        or extract_percent_by_keywords(muscle_section, ["Izquierdo"]),
        "brazo_der": extract_percent_by_label(muscle_section, "Right Arm")
        or extract_percent_by_keywords(muscle_section, ["Brazo", "Derecho"])
        or extract_percent_by_keywords(muscle_section, ["Derecho"]),
        "pierna_izq": extract_percent_by_label(muscle_section, "Left Leg")
        or extract_percent_by_keywords(muscle_section, ["Pierna", "Izquierdo"]),
        "pierna_der": extract_percent_by_label(muscle_section, "Right Leg")
        or extract_percent_by_keywords(muscle_section, ["Pierna", "Derecho"]),
        "tronco": extract_percent_by_label(muscle_section, "Trunk") or extract_percent_by_keywords(muscle_section, ["Tronco"]),
    }

    return {
        "weight": clamp_value(weight, 30, 250),
        "bmi": clamp_value(bmi, 10, 80),
        "body_fat_rate": clamp_value(body_fat_rate, 5, 80),
        "muscle_total_pct": muscle_total_pct,
        "fat": fat,
        "muscle": muscle,
    }


def preprocess_ocr_image(image: Image.Image):
    image = ImageOps.exif_transpose(image)
    image = image.convert("L")
    image = ImageOps.autocontrast(image)
    image = image.filter(ImageFilter.MedianFilter(size=3))
    width, height = image.size
    image = image.resize((width * 3, height * 3), Image.Resampling.LANCZOS)
    image = image.point(lambda x: 0 if x < 165 else 255, "1")
    return image

def safe_avg(values: list[float]):
    return sum(values) / len(values) if values else None


def percent(value: float | None):
    if value is None:
        return None
    return round(value * 100)


def build_panel_data():
    now = datetime.now(timezone.utc)
    since_30 = now - timedelta(days=30)
    since_7 = now - timedelta(days=7)
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM habit_registrations;")
            total_registrations = cur.fetchone()[0]
            cur.execute(
                """
                SELECT alimentacion, sueno_horas, sueno_calidad, hidratacion, ejercicio, created_at
                FROM habit_registrations
                WHERE created_at >= %s
                ORDER BY created_at DESC;
                """,
                (since_30,),
            )
            rows = cur.fetchall()

    alimentacion_scores = []
    hidratacion_scores = []
    sueno_scores = []
    actividad_scores = []
    hidratacion_litros = []
    sueno_horas_vals = []
    week_rows = []

    for row in rows:
        alimentacion, sueno_horas, sueno_calidad, hidratacion, ejercicio, created_at = row

        if created_at >= since_7:
            week_rows.append(row)

        if alimentacion in ALIMENTACION_SCORES:
            alimentacion_scores.append(ALIMENTACION_SCORES[alimentacion])
        if hidratacion in HIDRATACION_SCORES:
            hidratacion_scores.append(HIDRATACION_SCORES[hidratacion])
            hidratacion_litros.append(HIDRATACION_LITROS[hidratacion])
        if sueno_horas in SUENO_HORAS_SCORES or sueno_calidad in SUENO_CALIDAD_SCORES:
            horas_score = SUENO_HORAS_SCORES.get(sueno_horas)
            calidad_score = SUENO_CALIDAD_SCORES.get(sueno_calidad)
            scores = [val for val in [horas_score, calidad_score] if val is not None]
            if scores:
                sueno_scores.append(sum(scores) / len(scores))
        if sueno_horas in SUENO_HORAS_VAL:
            sueno_horas_vals.append(SUENO_HORAS_VAL[sueno_horas])
        if ejercicio in ACTIVIDAD_SCORES:
            actividad_scores.append(ACTIVIDAD_SCORES[ejercicio])

    alimentacion_pct = percent(safe_avg(alimentacion_scores))
    hidratacion_pct = percent(safe_avg(hidratacion_scores))
    sueno_pct = percent(safe_avg(sueno_scores))
    actividad_pct = percent(safe_avg(actividad_scores))
    hidratacion_l_prom = safe_avg(hidratacion_litros)
    sueno_h_prom = safe_avg(sueno_horas_vals)
    biometrics = simulate_biometrics()

    week_scores = {}
    hydration_by_day = {}
    sleep_by_day = {}
    activity_by_day = {}

    for row in week_rows:
        alimentacion, sueno_horas, sueno_calidad, hidratacion, ejercicio, created_at = row
        day_key = created_at.date()
        week_scores.setdefault(day_key, [])
        hydration_by_day.setdefault(day_key, [])
        sleep_by_day.setdefault(day_key, [])
        activity_by_day.setdefault(day_key, [])

        scores = []
        if alimentacion in ALIMENTACION_SCORES:
            scores.append(ALIMENTACION_SCORES[alimentacion])
        if hidratacion in HIDRATACION_SCORES:
            scores.append(HIDRATACION_SCORES[hidratacion])
            hydration_by_day[day_key].append(HIDRATACION_SCORES[hidratacion])
        if ejercicio in ACTIVIDAD_SCORES:
            scores.append(ACTIVIDAD_SCORES[ejercicio])
            activity_by_day[day_key].append(ACTIVIDAD_SCORES[ejercicio])

        horas_score = SUENO_HORAS_SCORES.get(sueno_horas)
        calidad_score = SUENO_CALIDAD_SCORES.get(sueno_calidad)
        sleep_scores = [val for val in [horas_score, calidad_score] if val is not None]
        if sleep_scores:
            sleep_value = sum(sleep_scores) / len(sleep_scores)
            scores.append(sleep_value)
            sleep_by_day[day_key].append(sleep_value)

        if scores:
            week_scores[day_key].append(sum(scores) / len(scores))

    week_series = []
    for offset in range(6, -1, -1):
        day = (now.date() - timedelta(days=offset))
        day_scores = week_scores.get(day, [])
        day_avg = safe_avg(day_scores)
        week_series.append(
            {
                "day": day.isoformat(),
                "score": percent(day_avg) if day_avg is not None else 0,
            }
        )

    low_hydration_days = len(
        [day for day, values in hydration_by_day.items() if safe_avg(values) is not None and safe_avg(values) < 0.7]
    )
    low_sleep_days = len(
        [day for day, values in sleep_by_day.items() if safe_avg(values) is not None and safe_avg(values) < 0.7]
    )
    low_activity_days = len(
        [day for day, values in activity_by_day.items() if safe_avg(values) is not None and safe_avg(values) < 0.7]
    )

    alerts = []
    if low_hydration_days >= 2:
        alerts.append(
            {
                "title": "Hidratacion baja",
                "detail": f"{low_hydration_days} dias por debajo de la meta",
                "tag": "Prioritario",
            }
        )
    if low_sleep_days >= 2:
        alerts.append(
            {
                "title": "Sueno irregular",
                "detail": f"{low_sleep_days} dias con sueno bajo",
                "tag": "Seguimiento",
            }
        )
    if low_activity_days >= 3:
        alerts.append(
            {
                "title": "Actividad limitada",
                "detail": f"{low_activity_days} dias con poca actividad",
                "tag": "Seguimiento",
            }
        )
    if not alerts:
        alerts.append(
            {
                "title": "Sin alertas criticas",
                "detail": "Los habitos se mantienen estables",
                "tag": "Ok",
            }
        )

    pasos_pct = (
        round(min(100, (biometrics["pasos_hoy"] / PASOS_META) * 100))
        if PASOS_META
        else None
    )

    return {
        "updated_at": now.isoformat() + "Z",
        "totals": {"registrations": total_registrations},
        "metrics": {
            "alimentacion_pct": alimentacion_pct,
            "hidratacion_pct": hidratacion_pct,
            "sueno_pct": sueno_pct,
            "actividad_pct": pasos_pct if pasos_pct is not None else actividad_pct,
        },
        "detail": {
            "hidratacion_litros": round(hidratacion_l_prom, 1) if hidratacion_l_prom is not None else None,
            "sueno_horas": round(sueno_h_prom, 1) if sueno_h_prom is not None else None,
            "pasos_hoy": biometrics["pasos_hoy"],
            "pasos_meta": PASOS_META,
            "peso_kg": biometrics["peso_kg"],
            "bmi": biometrics["bmi"],
            "body_score": biometrics["body_score"],
            "body_fat_rate": biometrics["body_fat_rate"],
            "visceral_fat_grade": biometrics["visceral_fat_grade"],
            "bmr_kcal": biometrics["bmr_kcal"],
            "fat_free_weight": biometrics["fat_free_weight"],
            "subcutaneous_fat": biometrics["subcutaneous_fat"],
            "smi": biometrics["smi"],
            "body_age": biometrics["body_age"],
            "whr": biometrics["whr"],
            "target_weight": biometrics["target_weight"],
        },
        "biometrics": {
            "grasa": biometrics["grasa"],
            "musculo": biometrics["musculo"],
        },
        "week": week_series,
        "alerts": alerts,
    }

class HabitRegistration(BaseModel):
    nombre: str
    email: EmailStr | None = None
    whatsapp: str | None = None
    alimentacion: str
    sueno_horas: str
    sueno_calidad: str
    hidratacion: str
    ejercicio: str
    password: str | None = None


class HabitLogin(BaseModel):
    email: EmailStr
    password: str


class PersonAccessRegistration(BaseModel):
    nombre: str
    apellido: str
    email: EmailStr
    password: str


class DailyEntry(BaseModel):
    entry_date: date | None = None
    ejercicio: int
    agua: int
    stress: int
    calidad_sueno: int
    horas_sueno: float


class MonthlyInbodyEntry(BaseModel):
    entry_month: date


class ManualInbodyEntry(BaseModel):
    entry_month: date
    weight: float | None = None
    bmi: float | None = None
    body_fat_rate: float | None = None
    muscle_total_pct: float | None = None
    fat_brazo_izq: float | None = None
    fat_brazo_der: float | None = None
    fat_pierna_izq: float | None = None
    fat_pierna_der: float | None = None
    fat_tronco: float | None = None
    muscle_brazo_izq: float | None = None
    muscle_brazo_der: float | None = None
    muscle_pierna_izq: float | None = None
    muscle_pierna_der: float | None = None
    muscle_tronco: float | None = None


class CompanyRegistration(BaseModel):
    empresa_nombre: str
    empresa_web: str | None = None
    colaboradores_rango: str
    contacto_nombre: str
    telefono_movil: str
    email_corporativo: EmailStr
    password: str | None = None


class SleepHabitEntry(BaseModel):
    entry_date: date | None = None
    horas_cama: float
    despertares: int
    energia_despertar: int


class QuestionnaireEntry(BaseModel):
    entry_date: date | None = None
    alimentacion: str
    sueno_horas: str
    sueno_calidad: str
    hidratacion: str
    ejercicio: str
    valoracion_general: str


def get_conn():
    if DATABASE_URL:
        return psycopg2.connect(DATABASE_URL)
    return psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
    )


def require_credentials(request: Request, username_expected: str, password_expected: str):
    auth = request.headers.get("Authorization")
    if not auth or not auth.startswith("Basic "):
        raise HTTPException(
            status_code=401,
            headers={"WWW-Authenticate": "Basic"},
            detail="Unauthorized",
        )
    try:
        decoded = base64.b64decode(auth.split(" ", 1)[1]).decode("utf-8")
    except Exception:
        raise HTTPException(
            status_code=401,
            headers={"WWW-Authenticate": "Basic"},
            detail="Unauthorized",
        )
    username, _, password = decoded.partition(":")
    if not username or not secrets.compare_digest(username, username_expected):
        raise HTTPException(
            status_code=401,
            headers={"WWW-Authenticate": "Basic"},
            detail="Unauthorized",
        )
    if not secrets.compare_digest(password, password_expected):
        raise HTTPException(
            status_code=401,
            headers={"WWW-Authenticate": "Basic"},
            detail="Unauthorized",
        )
    return True


def require_basic_auth(request: Request):
    return require_credentials(request, ADMIN_USER, ADMIN_PASSWORD)


def require_armonia_auth(request: Request):
    return require_credentials(request, ARMONIA_USER, ARMONIA_PASSWORD)


def create_token(email: str, expires_in: int = 60 * 60 * 2):
    payload = {"email": email, "exp": int(time.time()) + expires_in}
    payload_bytes = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    signature = hmac.new(APP_SECRET.encode("utf-8"), payload_bytes, hashlib.sha256).hexdigest()
    token = base64.urlsafe_b64encode(payload_bytes).decode("utf-8").rstrip("=")
    return f"{token}.{signature}"


def verify_token(token: str):
    try:
        encoded_payload, signature = token.split(".", 1)
        padding = "=" * (-len(encoded_payload) % 4)
        payload_bytes = base64.urlsafe_b64decode(encoded_payload + padding)
        expected = hmac.new(APP_SECRET.encode("utf-8"), payload_bytes, hashlib.sha256).hexdigest()
        if not secrets.compare_digest(signature, expected):
            return None
        payload = json.loads(payload_bytes.decode("utf-8"))
        if payload.get("exp", 0) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


def send_company_lead_email(
    nombre: str,
    apellido: str,
    empresa: str,
    pagina_web: str | None,
    correo_corporativo: str,
    telefono: str,
    whatsapp: str,
):
    if not SMTP_HOST:
        raise RuntimeError("SMTP is not configured")

    msg = EmailMessage()
    msg["Subject"] = f"Nueva solicitud Healthy Record: {nombre} {apellido} - {empresa}"
    msg["From"] = SMTP_FROM
    msg["To"] = COMPANY_LEAD_TO
    msg["Reply-To"] = correo_corporativo

    body = (
        "Nueva solicitud desde formulario Healthy Record\n\n"
        f"Nombre: {nombre}\n"
        f"Apellido: {apellido}\n"
        f"Empresa: {empresa}\n"
        f"Pagina web: {pagina_web or '-'}\n"
        f"Correo corporativo: {correo_corporativo}\n"
        f"Telefono: {telefono}\n"
        f"WhatsApp: {whatsapp}\n"
        f"Fecha UTC: {datetime.now(timezone.utc).isoformat()}\n"
    )
    msg.set_content(body)

    effective_starttls = SMTP_STARTTLS or SMTP_PORT == 587
    attempts: list[tuple[str, bool, bool]] = []
    if SMTP_PORT == 465:
        attempts.append(("ssl", True, False))
    if effective_starttls:
        attempts.append(("starttls", False, True))
    if SMTP_PORT != 587 and not effective_starttls:
        attempts.append(("plain", False, False))

    last_error: Exception | None = None
    for _, use_ssl, use_starttls in attempts:
        try:
            if use_ssl:
                with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, timeout=20) as smtp:
                    if SMTP_USER and SMTP_PASSWORD:
                        smtp.login(SMTP_USER, SMTP_PASSWORD)
                    smtp.send_message(msg)
            else:
                with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=20) as smtp:
                    smtp.ehlo()
                    if use_starttls:
                        smtp.starttls()
                        smtp.ehlo()
                    if SMTP_USER and SMTP_PASSWORD:
                        smtp.login(SMTP_USER, SMTP_PASSWORD)
                    smtp.send_message(msg)
            return
        except Exception as exc:
            last_error = exc
            continue

    if last_error:
        raise RuntimeError(f"SMTP send failed: {last_error}")
    raise RuntimeError("SMTP send failed")


def require_panel_auth(request: Request):
    auth = request.headers.get("Authorization", "")
    token = None
    if auth.startswith("Bearer "):
        token = auth.split(" ", 1)[1].strip()
    if not token:
        token = request.query_params.get("token")
    payload = verify_token(token) if token else None
    if not payload:
        raise HTTPException(status_code=401, detail="Unauthorized")
    return payload


@app.get("/")
def index(request: Request):
    host = (request.headers.get("host") or "").lower()

    # Subdominio de sueño → servir SueñoPlus
    if host.startswith("sueno.healthyrecord.org"):
        suenoplus_path = Path(__file__).parent / "suenoplus" / "index.html"
        if suenoplus_path.exists():
            return FileResponse(suenoplus_path)

    # Sitio principal normal
    index_path = Path(__file__).parent / "index.html"
    return FileResponse(index_path)

@app.get("/en")
@app.get("/en/")
def index_en():
    en_path = Path(__file__).parent / "en.html"
    return FileResponse(en_path)

@app.get("/portento")
def portento():
    portento_path = Path(__file__).parent / "portento-cdmx" / "index.html"
    return FileResponse(portento_path)

@app.get("/armonia")
@app.get("/armonia/")
def armonia(_: bool = Depends(require_armonia_auth)):
    armonia_path = Path(__file__).parent / "armonia.html"
    return FileResponse(armonia_path)

@app.get("/forotp")
def forotp():
    forotp_path = Path(__file__).parent / "forotp.html"
    return FileResponse(forotp_path)

@app.get("/owl-latam")
def owl_latam():
    owl_path = Path(__file__).parent / "owl-latam.html"
    return FileResponse(owl_path)

@app.get("/fva")
def fva_page():
    fva_path = Path(__file__).parent / "fva.html"
    return FileResponse(fva_path)

@app.get("/admin")
def admin(_: bool = Depends(require_basic_auth)):
    admin_path = Path(__file__).parent / "admin.html"
    return FileResponse(admin_path)

@app.get("/accesogeneral")
def acceso_general(_: bool = Depends(require_basic_auth)):
    admin_path = Path(__file__).parent / "admin.html"
    return FileResponse(admin_path)

@app.get("/panel")
def panel():
    cuestionario_path = Path(__file__).parent / "cuestionario.html"
    return FileResponse(cuestionario_path)

@app.get("/cuestionario")
def cuestionario():
    cuestionario_path = Path(__file__).parent / "cuestionario.html"
    return FileResponse(cuestionario_path)

@app.get("/sueno")
@app.get("/sueño")
def modulo_sueno():
    sueno_path = Path(__file__).parent / "sueno.html"
    return FileResponse(sueno_path)

@app.get("/caso")
def caso():
    caso_path = Path(__file__).parent / "caso.html"
    return FileResponse(caso_path)

@app.get("/casoind")
def caso_individual():
    casoind_path = Path(__file__).parent / "casoind.html"
    return FileResponse(casoind_path)

@app.get("/social")
def social():
    social_path = Path(__file__).parent / "social.html"
    return FileResponse(social_path)

@app.get("/stress")
@app.get("/estres")
def modulo_estres():
    estres_path = Path(__file__).parent / "estres.html"
    return FileResponse(estres_path)


@app.get("/pausas")
@app.get("/pausas-activas")
def modulo_pausas_activas():
    pausas_path = Path(__file__).parent / "pausas.html"
    return FileResponse(pausas_path)

@app.get("/ia")
@app.get("/ia-salud")
def modulo_ia_salud():
    ia_path = Path(__file__).parent / "ia-salud.html"
    return FileResponse(ia_path)

@app.get("/cansancio-silencioso")
def landing_cansancio_silencioso():
    landing_path = Path(__file__).parent / "hr-cansancio.html"
    return FileResponse(landing_path)

@app.get("/healthy-record-logo.png")
def healthy_record_logo():
    logo_path = Path(__file__).parent / "healthy-record-logo.png"
    return FileResponse(logo_path)

@app.get("/api/panel")
def panel_snapshot(_: bool = Depends(require_panel_auth)):
    try:
        return build_panel_data()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/panel/stream")
async def panel_stream(_: dict = Depends(require_panel_auth)):
    async def event_generator():
        while True:
            data = await anyio.to_thread.run_sync(build_panel_data)
            yield f"event: panel\ndata: {json.dumps(data)}\n\n"
            await asyncio.sleep(5)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/api/panel/entries")
def create_daily_entry(payload: DailyEntry, auth: dict = Depends(require_panel_auth)):
    try:
        entry_date = payload.entry_date or datetime.now(timezone.utc).date()
        if entry_date > datetime.now(timezone.utc).date():
            raise HTTPException(status_code=400, detail="Invalid date")
        if not all(1 <= value <= 7 for value in [payload.ejercicio, payload.agua, payload.stress, payload.calidad_sueno]):
            raise HTTPException(status_code=400, detail="Values must be between 1 and 7")
        if payload.horas_sueno <= 0 or payload.horas_sueno > 24:
            raise HTTPException(status_code=400, detail="Invalid sleep hours")

        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO user_daily_entries
                      (email, entry_date, ejercicio, agua, stress, calidad_sueno, horas_sueno)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (email, entry_date) DO NOTHING
                    RETURNING id;
                    """,
                    (
                        auth["email"],
                        entry_date,
                        payload.ejercicio,
                        payload.agua,
                        payload.stress,
                        payload.calidad_sueno,
                        payload.horas_sueno,
                    ),
                )
                new_id = cur.fetchone()
        if not new_id:
            raise HTTPException(status_code=409, detail="Entry already exists")
        return {"ok": True, "date": entry_date.isoformat()}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/panel/entries")
def list_daily_entries(days: int = 90, auth: dict = Depends(require_panel_auth)):
    try:
        safe_days = max(7, min(days, 365))
        since = datetime.now(timezone.utc).date() - timedelta(days=safe_days - 1)
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT entry_date, ejercicio, agua, stress, calidad_sueno, horas_sueno
                    FROM user_daily_entries
                    WHERE email = %s AND entry_date >= %s
                    ORDER BY entry_date ASC;
                    """,
                    (auth["email"], since),
                )
                rows = cur.fetchall()
        entries = [
            {
                "date": row[0].isoformat(),
                "ejercicio": row[1],
                "agua": row[2],
                "stress": row[3],
                "calidad_sueno": row[4],
                "horas_sueno": float(row[5]),
            }
            for row in rows
        ]
        return {"entries": entries}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/panel/inbody")
def upload_inbody_report(
    month: str | None = None,
    file: UploadFile = File(...),
    auth: dict = Depends(require_panel_auth),
):
    try:
        allowed_types = ["application/pdf", "image/jpeg", "image/jpg", "image/heic", "image/heif", "image/png"]
        filename = (file.filename or "").lower()
        if file.content_type not in allowed_types and not (
            filename.endswith(".pdf")
            or filename.endswith(".jpg")
            or filename.endswith(".jpeg")
            or filename.endswith(".heic")
            or filename.endswith(".heif")
            or filename.endswith(".png")
        ):
            raise HTTPException(status_code=400, detail="Invalid file type")
        if month:
            try:
                entry_month = datetime.strptime(month, "%Y-%m").date().replace(day=1)
            except ValueError:
                raise HTTPException(status_code=400, detail="Invalid month format")
        else:
            entry_month = datetime.now(timezone.utc).date().replace(day=1)

        contents = file.file.read()
        if filename.endswith(".pdf") or file.content_type == "application/pdf":
            ext = "pdf"
        elif filename.endswith(".heic") or filename.endswith(".heif") or file.content_type in ["image/heic", "image/heif"]:
            ext = "heic"
        elif filename.endswith(".png") or file.content_type == "image/png":
            ext = "png"
        else:
            ext = "jpg"
        filename = f"inbody_{auth['email'].replace('@', '_')}_{entry_month.isoformat()}.{ext}"
        save_path = UPLOAD_DIR / filename
        with open(save_path, "wb") as out_file:
            out_file.write(contents)

        try:
            from PyPDF2 import PdfReader
        except Exception:
            raise HTTPException(status_code=500, detail="PDF parser not available")

        text = ""
        if ext == "pdf":
            reader = PdfReader(io.BytesIO(contents))
            for page in reader.pages:
                text += (page.extract_text() or "") + "\n"
        else:
            if ext == "heic":
                try:
                    import pillow_heif
                except Exception:
                    raise HTTPException(status_code=500, detail="HEIC parser not available")
                pillow_heif.register_heif_opener()
            image = Image.open(io.BytesIO(contents))
            image = preprocess_ocr_image(image)
            text = pytesseract.image_to_string(image, lang="eng+spa", config="--psm 6")
            parsed = parse_inbody_text(text)
            if parsed["weight"] is None or parsed["bmi"] is None or parsed["body_fat_rate"] is None:
                text_alt = pytesseract.image_to_string(image, lang="eng+spa", config="--psm 4")
                text = text + "\n" + text_alt
        parsed = parse_inbody_text(text)

        parsed = parse_inbody_text(text)
        if parsed["weight"] is None or parsed["bmi"] is None or parsed["body_fat_rate"] is None:
            return JSONResponse(
                status_code=422,
                content={
                    "detail": "Unable to extract required values",
                    "extracted": parsed,
                    "ocr_text": text[:2000],
                },
            )

        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO inbody_monthly_entries
                      (email, entry_month, weight, bmi, body_fat_rate, muscle_total_pct,
                       fat_brazo_izq, fat_brazo_der, fat_pierna_izq, fat_pierna_der, fat_tronco,
                       muscle_brazo_izq, muscle_brazo_der, muscle_pierna_izq, muscle_pierna_der, muscle_tronco,
                       file_path, extracted_json)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (email, entry_month) DO NOTHING
                    RETURNING id;
                    """,
                    (
                        auth["email"],
                        entry_month,
                        parsed["weight"],
                        parsed["bmi"],
                        parsed["body_fat_rate"],
                        parsed["muscle_total_pct"],
                        parsed["fat"]["brazo_izq"],
                        parsed["fat"]["brazo_der"],
                        parsed["fat"]["pierna_izq"],
                        parsed["fat"]["pierna_der"],
                        parsed["fat"]["tronco"],
                        parsed["muscle"]["brazo_izq"],
                        parsed["muscle"]["brazo_der"],
                        parsed["muscle"]["pierna_izq"],
                        parsed["muscle"]["pierna_der"],
                        parsed["muscle"]["tronco"],
                        str(save_path),
                        json.dumps(parsed),
                    ),
                )
                new_id = cur.fetchone()
        if not new_id:
            raise HTTPException(status_code=409, detail="Entry already exists")
        return {"ok": True, "month": entry_month.isoformat()}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/panel/inbody/manual")
def create_inbody_manual(payload: ManualInbodyEntry, auth: dict = Depends(require_panel_auth)):
    try:
        entry_month = payload.entry_month.replace(day=1)
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO inbody_monthly_entries
                      (email, entry_month, weight, bmi, body_fat_rate, muscle_total_pct,
                       fat_brazo_izq, fat_brazo_der, fat_pierna_izq, fat_pierna_der, fat_tronco,
                       muscle_brazo_izq, muscle_brazo_der, muscle_pierna_izq, muscle_pierna_der, muscle_tronco,
                       file_path, extracted_json)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (email, entry_month) DO NOTHING
                    RETURNING id;
                    """,
                    (
                        auth["email"],
                        entry_month,
                        payload.weight,
                        payload.bmi,
                        payload.body_fat_rate,
                        payload.muscle_total_pct,
                        payload.fat_brazo_izq,
                        payload.fat_brazo_der,
                        payload.fat_pierna_izq,
                        payload.fat_pierna_der,
                        payload.fat_tronco,
                        payload.muscle_brazo_izq,
                        payload.muscle_brazo_der,
                        payload.muscle_pierna_izq,
                        payload.muscle_pierna_der,
                        payload.muscle_tronco,
                        None,
                        json.dumps(payload.dict()),
                    ),
                )
                new_id = cur.fetchone()
        if not new_id:
            raise HTTPException(status_code=409, detail="Entry already exists")
        return {"ok": True, "month": entry_month.isoformat()}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/panel/inbody")
def list_inbody_reports(months: int = 12, auth: dict = Depends(require_panel_auth)):
    try:
        safe_months = max(1, min(months, 36))
        since = (datetime.now(timezone.utc).date().replace(day=1) - timedelta(days=31 * (safe_months - 1)))
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT entry_month, weight, bmi, body_fat_rate, muscle_total_pct,
                           fat_brazo_izq, fat_brazo_der, fat_pierna_izq, fat_pierna_der, fat_tronco,
                           muscle_brazo_izq, muscle_brazo_der, muscle_pierna_izq, muscle_pierna_der, muscle_tronco
                    FROM inbody_monthly_entries
                    WHERE email = %s AND entry_month >= %s
                    ORDER BY entry_month ASC;
                    """,
                    (auth["email"], since),
                )
                rows = cur.fetchall()
        entries = [
            {
                "month": row[0].isoformat(),
                "weight": row[1],
                "bmi": row[2],
                "body_fat_rate": row[3],
                "muscle_total_pct": row[4],
                "fat_brazo_izq": row[5],
                "fat_brazo_der": row[6],
                "fat_pierna_izq": row[7],
                "fat_pierna_der": row[8],
                "fat_tronco": row[9],
                "muscle_brazo_izq": row[10],
                "muscle_brazo_der": row[11],
                "muscle_pierna_izq": row[12],
                "muscle_pierna_der": row[13],
                "muscle_tronco": row[14],
            }
            for row in rows
        ]
        return {"entries": entries}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/register")
def register(payload: HabitRegistration):
    try:
        safe_email = str(payload.email) if payload.email else f"registro-{int(time.time() * 1000)}@healthyrecord.org"
        safe_whatsapp = payload.whatsapp or "N/A"
        raw_password = payload.password or secrets.token_urlsafe(12)
        if len(raw_password) < 6:
            raise HTTPException(status_code=400, detail="Password too short")
        password_hash = pwd_context.hash(raw_password)
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SAVEPOINT register_insert")
                try:
                    cur.execute(
                        """
                        INSERT INTO habit_registrations
                          (nombre, email, whatsapp, alimentacion, sueno_horas, sueno_calidad, hidratacion, ejercicio, password_hash)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        RETURNING id;
                        """,
                        (
                            payload.nombre,
                            safe_email,
                            safe_whatsapp,
                            payload.alimentacion,
                            payload.sueno_horas,
                            payload.sueno_calidad,
                            payload.hidratacion,
                            payload.ejercicio,
                            password_hash,
                        ),
                    )
                except Exception as exc:
                    if "password_hash" not in str(exc):
                        raise
                    cur.execute("ROLLBACK TO SAVEPOINT register_insert")
                    cur.execute(
                        """
                        INSERT INTO habit_registrations
                          (nombre, email, whatsapp, alimentacion, sueno_horas, sueno_calidad, hidratacion, ejercicio)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        RETURNING id;
                        """,
                        (
                            payload.nombre,
                            safe_email,
                            safe_whatsapp,
                            payload.alimentacion,
                            payload.sueno_horas,
                            payload.sueno_calidad,
                            payload.hidratacion,
                            payload.ejercicio,
                        ),
                    )
                new_id = cur.fetchone()[0]
        return {"ok": True, "id": new_id}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/person-register")
def person_register(payload: PersonAccessRegistration):
    try:
        if not payload.password or len(payload.password) < 6:
            raise HTTPException(status_code=400, detail="Password too short")

        password_hash = pwd_context.hash(payload.password)
        nombre = payload.nombre.strip()
        apellido = payload.apellido.strip()
        if not nombre or not apellido:
            raise HTTPException(status_code=400, detail="Nombre y apellido son requeridos")
        full_name = f"{nombre} {apellido}".strip()

        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SAVEPOINT person_register_insert")
                try:
                    cur.execute(
                        """
                        INSERT INTO habit_registrations
                          (nombre, email, whatsapp, alimentacion, sueno_horas, sueno_calidad, hidratacion, ejercicio, password_hash)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        RETURNING id;
                        """,
                        (
                            full_name,
                            payload.email,
                            "N/A",
                            "Regular (2-3 comidas, pocos snacks)",
                            "6-7 horas",
                            "Regular (algunos despertares)",
                            "1.5 a 2 litros",
                            "1-2 días (30-60 min)",
                            password_hash,
                        ),
                    )
                except Exception as exc:
                    if "password_hash" not in str(exc):
                        raise
                    cur.execute("ROLLBACK TO SAVEPOINT person_register_insert")
                    cur.execute(
                        """
                        INSERT INTO habit_registrations
                          (nombre, email, whatsapp, alimentacion, sueno_horas, sueno_calidad, hidratacion, ejercicio)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        RETURNING id;
                        """,
                        (
                            full_name,
                            payload.email,
                            "N/A",
                            "Regular (2-3 comidas, pocos snacks)",
                            "6-7 horas",
                            "Regular (algunos despertares)",
                            "1.5 a 2 litros",
                            "1-2 días (30-60 min)",
                        ),
                    )
                new_id = cur.fetchone()[0]
        return {"ok": True, "id": new_id, "nombre": full_name}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/panel-login")
def panel_login(payload: HabitLogin):
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT password_hash
                    FROM habit_registrations
                    WHERE email = %s
                    ORDER BY created_at DESC
                    LIMIT 1;
                    """,
                    (payload.email,),
                )
                row = cur.fetchone()
        if not row or not row[0]:
            raise HTTPException(status_code=401, detail="Unauthorized")
        if not pwd_context.verify(payload.password, row[0]):
            raise HTTPException(status_code=401, detail="Unauthorized")
        token = create_token(payload.email)
        return {"ok": True, "token": token}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/panel/me")
def panel_me(auth: dict = Depends(require_panel_auth)):
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT nombre
                    FROM habit_registrations
                    WHERE email = %s
                    ORDER BY created_at DESC
                    LIMIT 1;
                    """,
                    (auth["email"],),
                )
                row = cur.fetchone()
        nombre = row[0] if row and row[0] else auth["email"].split("@", 1)[0]
        return {"email": auth["email"], "nombre": nombre}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/sueno/micro-habito")
def create_sleep_habit_entry(payload: SleepHabitEntry, auth: dict = Depends(require_panel_auth)):
    try:
        entry_date = payload.entry_date or datetime.now(timezone.utc).date()
        if entry_date > datetime.now(timezone.utc).date():
            raise HTTPException(status_code=400, detail="Invalid date")
        if payload.horas_cama <= 0 or payload.horas_cama > 24:
            raise HTTPException(status_code=400, detail="Horas de cama fuera de rango")
        if payload.despertares < 0 or payload.despertares > 20:
            raise HTTPException(status_code=400, detail="Despertares fuera de rango")
        if payload.energia_despertar < 1 or payload.energia_despertar > 10:
            raise HTTPException(status_code=400, detail="Energia fuera de rango")

        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO user_sleep_habit_entries
                      (email, entry_date, horas_cama, despertares, energia_despertar)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (email, entry_date) DO UPDATE
                    SET horas_cama = EXCLUDED.horas_cama,
                        despertares = EXCLUDED.despertares,
                        energia_despertar = EXCLUDED.energia_despertar
                    RETURNING id;
                    """,
                    (
                        auth["email"],
                        entry_date,
                        payload.horas_cama,
                        payload.despertares,
                        payload.energia_despertar,
                    ),
                )
                cur.fetchone()
        return {"ok": True, "date": entry_date.isoformat()}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/sueno/micro-habito")
def list_sleep_habit_entries(days: int = 14, auth: dict = Depends(require_panel_auth)):
    try:
        safe_days = max(7, min(days, 60))
        since = datetime.now(timezone.utc).date() - timedelta(days=safe_days - 1)
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT entry_date, horas_cama, despertares, energia_despertar
                    FROM user_sleep_habit_entries
                    WHERE email = %s AND entry_date >= %s
                    ORDER BY entry_date ASC;
                    """,
                    (auth["email"], since),
                )
                rows = cur.fetchall()
        entries = [
            {
                "date": row[0].isoformat(),
                "horas_cama": float(row[1]),
                "despertares": row[2],
                "energia_despertar": row[3],
            }
            for row in rows
        ]
        return {"entries": entries}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/questionnaire/entries")
def create_questionnaire_entry(payload: QuestionnaireEntry, auth: dict = Depends(require_panel_auth)):
    try:
        entry_date = payload.entry_date or datetime.now(timezone.utc).date()
        if entry_date > datetime.now(timezone.utc).date():
            raise HTTPException(status_code=400, detail="Invalid date")

        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO user_questionnaire_entries
                      (email, entry_date, alimentacion, sueno_horas, sueno_calidad, hidratacion, ejercicio, valoracion_general)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (email, entry_date) DO UPDATE
                    SET alimentacion = EXCLUDED.alimentacion,
                        sueno_horas = EXCLUDED.sueno_horas,
                        sueno_calidad = EXCLUDED.sueno_calidad,
                        hidratacion = EXCLUDED.hidratacion,
                        ejercicio = EXCLUDED.ejercicio,
                        valoracion_general = EXCLUDED.valoracion_general
                    RETURNING id;
                    """,
                    (
                        auth["email"],
                        entry_date,
                        payload.alimentacion,
                        payload.sueno_horas,
                        payload.sueno_calidad,
                        payload.hidratacion,
                        payload.ejercicio,
                        payload.valoracion_general,
                    ),
                )
                cur.fetchone()
        return {"ok": True, "date": entry_date.isoformat()}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/questionnaire/entries")
def list_questionnaire_entries(days: int = 90, auth: dict = Depends(require_panel_auth)):
    try:
        safe_days = max(7, min(days, 365))
        since = datetime.now(timezone.utc).date() - timedelta(days=safe_days - 1)
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT entry_date, alimentacion, sueno_horas, sueno_calidad, hidratacion, ejercicio, valoracion_general
                    FROM user_questionnaire_entries
                    WHERE email = %s AND entry_date >= %s
                    ORDER BY entry_date ASC;
                    """,
                    (auth["email"], since),
                )
                rows = cur.fetchall()
        entries = [
            {
                "date": row[0].isoformat(),
                "alimentacion": row[1],
                "sueno_horas": row[2],
                "sueno_calidad": row[3],
                "hidratacion": row[4],
                "ejercicio": row[5],
                "valoracion_general": row[6],
            }
            for row in rows
        ]
        return {"entries": entries}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/company-register")
def company_register(payload: CompanyRegistration):
    try:
        raw_password = payload.password.strip() if payload.password else secrets.token_urlsafe(16)
        password_hash = pwd_context.hash(raw_password)
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO company_registrations
                      (empresa_nombre, empresa_web, colaboradores_rango, contacto_nombre, telefono_movil, email_corporativo, password_hash)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    RETURNING id;
                    """,
                    (
                        payload.empresa_nombre,
                        payload.empresa_web,
                        payload.colaboradores_rango,
                        payload.contacto_nombre,
                        payload.telefono_movil,
                        payload.email_corporativo,
                        password_hash,
                    ),
                )
                new_id = cur.fetchone()[0]
        try:
            contact_parts = payload.contacto_nombre.strip().split()
            nombre = contact_parts[0] if contact_parts else payload.contacto_nombre.strip()
            apellido = " ".join(contact_parts[1:]) if len(contact_parts) > 1 else "-"
            send_company_lead_email(
                nombre=nombre,
                apellido=apellido,
                empresa=payload.empresa_nombre.strip(),
                pagina_web=(payload.empresa_web or "").strip() or None,
                correo_corporativo=str(payload.email_corporativo).strip(),
                telefono=payload.telefono_movil.strip(),
                whatsapp=payload.telefono_movil.strip(),
            )
        except Exception as exc:
            print(f"[company-register] email send failed for id={new_id}: {exc}")
        return {"ok": True, "id": new_id}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/owl-latam/lead")
def submit_owl_latam_lead(
    nombre: str = Form(...),
    apellido: str = Form(...),
    empresa: str = Form(...),
    web: str = Form(""),
    correo: EmailStr = Form(...),
    telefono: str = Form(...),
    whatsapp: str = Form(...),
):
    try:
        send_company_lead_email(
            nombre=nombre.strip(),
            apellido=apellido.strip(),
            empresa=empresa.strip(),
            pagina_web=web.strip() or None,
            correo_corporativo=str(correo).strip(),
            telefono=telefono.strip(),
            whatsapp=whatsapp.strip(),
        )
        return {"ok": True, "message": "Registro enviado correctamente."}
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Email send failed: {exc}")


def build_filters(
    nombre: str | None,
    email: str | None,
    whatsapp: str | None,
    alimentacion: str | None,
    sueno_horas: str | None,
    sueno_calidad: str | None,
    hidratacion: str | None,
    ejercicio: str | None,
    date_from: str | None,
    date_to: str | None,
):
    conditions = []
    values: list[str] = []

    if nombre:
        conditions.append("LOWER(nombre) LIKE LOWER(%s)")
        values.append(f"%{nombre}%")
    if email:
        conditions.append("LOWER(email) LIKE LOWER(%s)")
        values.append(f"%{email}%")
    if whatsapp:
        conditions.append("whatsapp LIKE %s")
        values.append(f"%{whatsapp}%")
    if alimentacion:
        conditions.append("alimentacion = %s")
        values.append(alimentacion)
    if sueno_horas:
        conditions.append("sueno_horas = %s")
        values.append(sueno_horas)
    if sueno_calidad:
        conditions.append("sueno_calidad = %s")
        values.append(sueno_calidad)
    if hidratacion:
        conditions.append("hidratacion = %s")
        values.append(hidratacion)
    if ejercicio:
        conditions.append("ejercicio = %s")
        values.append(ejercicio)
    if date_from:
        conditions.append("created_at >= %s")
        values.append(date_from)
    if date_to:
        conditions.append("created_at <= %s")
        values.append(date_to)

    where_clause = ""
    if conditions:
        where_clause = "WHERE " + " AND ".join(conditions)
    return where_clause, values


def fetch_registrations(where_clause: str, values: list[str], limit: int):
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT nombre, email, whatsapp, alimentacion, sueno_horas, sueno_calidad, hidratacion, ejercicio, created_at
                FROM habit_registrations
                {where_clause}
                ORDER BY created_at DESC
                LIMIT %s;
                """,
                (*values, limit),
            )
            return cur.fetchall()

@app.get("/api/registrations")
def list_registrations(
    nombre: str | None = None,
    email: str | None = None,
    whatsapp: str | None = None,
    alimentacion: str | None = None,
    sueno_horas: str | None = None,
    sueno_calidad: str | None = None,
    hidratacion: str | None = None,
    ejercicio: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = 200,
    _: bool = Depends(require_basic_auth),
):
    try:
        safe_limit = max(1, min(limit, 1000))
        where_clause, values = build_filters(
            nombre,
            email,
            whatsapp,
            alimentacion,
            sueno_horas,
            sueno_calidad,
            hidratacion,
            ejercicio,
            date_from,
            date_to,
        )
        rows = fetch_registrations(where_clause, values, safe_limit)
        return [
            {
                "nombre": row[0],
                "email": row[1],
                "whatsapp": row[2],
                "alimentacion": row[3],
                "sueno_horas": row[4],
                "sueno_calidad": row[5],
                "hidratacion": row[6],
                "ejercicio": row[7],
                "created_at": row[8].isoformat(),
            }
            for row in rows
        ]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/admin/data")
def admin_data(
    registrations_limit: int = 200,
    companies_limit: int = 200,
    _: bool = Depends(require_basic_auth),
):
    try:
        safe_registrations_limit = max(1, min(registrations_limit, 1000))
        safe_companies_limit = max(1, min(companies_limit, 1000))

        registration_rows = fetch_registrations("", [], safe_registrations_limit)
        registrations = [
            {
                "nombre": row[0],
                "email": row[1],
                "whatsapp": row[2],
                "alimentacion": row[3],
                "sueno_horas": row[4],
                "sueno_calidad": row[5],
                "hidratacion": row[6],
                "ejercicio": row[7],
                "created_at": row[8].isoformat(),
            }
            for row in registration_rows
        ]

        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT empresa_nombre, empresa_web, colaboradores_rango, contacto_nombre, telefono_movil,
                           email_corporativo, created_at
                    FROM company_registrations
                    ORDER BY created_at DESC
                    LIMIT %s;
                    """,
                    (safe_companies_limit,),
                )
                company_rows = cur.fetchall()
        companies = [
            {
                "empresa_nombre": row[0],
                "empresa_web": row[1],
                "colaboradores_rango": row[2],
                "contacto_nombre": row[3],
                "telefono_movil": row[4],
                "email_corporativo": row[5],
                "created_at": row[6].isoformat(),
            }
            for row in company_rows
        ]

        return {
            "ok": True,
            "counts": {
                "registrations": len(registrations),
                "companies": len(companies),
            },
            "registrations": registrations,
            "companies": companies,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/registrations.csv")
def export_registrations_csv(
    nombre: str | None = None,
    email: str | None = None,
    whatsapp: str | None = None,
    alimentacion: str | None = None,
    sueno_horas: str | None = None,
    sueno_calidad: str | None = None,
    hidratacion: str | None = None,
    ejercicio: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = 1000,
    _: bool = Depends(require_basic_auth),
):
    try:
        safe_limit = max(1, min(limit, 5000))
        where_clause, values = build_filters(
            nombre,
            email,
            whatsapp,
            alimentacion,
            sueno_horas,
            sueno_calidad,
            hidratacion,
            ejercicio,
            date_from,
            date_to,
        )
        rows = fetch_registrations(where_clause, values, safe_limit)
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(
            [
                "nombre",
                "email",
                "whatsapp",
                "alimentacion",
                "sueno_horas",
                "sueno_calidad",
                "hidratacion",
                "ejercicio",
                "created_at",
            ]
        )
        for row in rows:
            row = list(row)
            # Force Excel to treat certain fields as text
            row[2] = f"\t{row[2]}"  # colaboradores_rango
            row[4] = f"\t{row[4]}"  # telefono_movil
            writer.writerow(row)
        csv_data = output.getvalue()
        return Response(
            content=csv_data,
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=registros.csv"},
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/companies")
def list_companies(_: bool = Depends(require_basic_auth)):
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT empresa_nombre, empresa_web, colaboradores_rango, contacto_nombre, telefono_movil,
                           email_corporativo, created_at
                    FROM company_registrations
                    ORDER BY created_at DESC
                    LIMIT 200;
                    """
                )
                rows = cur.fetchall()
        return [
            {
                "empresa_nombre": row[0],
                "empresa_web": row[1],
                "colaboradores_rango": row[2],
                "contacto_nombre": row[3],
                "telefono_movil": row[4],
                "email_corporativo": row[5],
                "created_at": row[6].isoformat(),
            }
            for row in rows
        ]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/companies.csv")
def export_companies_csv(_: bool = Depends(require_basic_auth)):
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT empresa_nombre, empresa_web, colaboradores_rango, contacto_nombre, telefono_movil,
                           email_corporativo, created_at
                    FROM company_registrations
                    ORDER BY created_at DESC
                    LIMIT 2000;
                    """
                )
                rows = cur.fetchall()
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(
            [
                "empresa_nombre",
                "empresa_web",
                "colaboradores_rango",
                "contacto_nombre",
                "telefono_movil",
                "email_corporativo",
                "created_at",
            ]
        )
        for row in rows:
            writer.writerow(row)
        csv_data = output.getvalue()
        return Response(
            content=csv_data,
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=empresas.csv"},
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

