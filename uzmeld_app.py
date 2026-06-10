import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import time
import requests
from PIL import Image

# ═══════════════════════════════════════════════════════════════
# MODEL YUKLASH
# ═══════════════════════════════════════════════════════════════
BASE        = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE, "dataset")

def load_model_file(filename):
    for folder in [BASE, DATASET_DIR]:
        path = os.path.join(folder, filename)
        if os.path.exists(path):
            return joblib.load(path)
    raise FileNotFoundError(
        f"{filename} topilmadi!\n"
        f"Faylni quyidagi joyga qo'ying:\n  {BASE}\n  yoki {DATASET_DIR}"
    )

model          = load_model_file("xgboost_model.pkl")
scaler         = load_model_file("scaler.pkl")
label_encoders = load_model_file("label_encoders.pkl")

# ═══════════════════════════════════════════════════════════════
# GEMINI API
# ═══════════════════════════════════════════════════════════════
GEMINI_API_KEY = "AIzaSyB1JpvXEKz45R3MZju9BRXK2ZBcLtDVi3I"
GEMINI_URL     = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-2.0-flash:generateContent?key=" + GEMINI_API_KEY
)

def call_gemini(prompt: str) -> str:
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 1500},
    }
    for attempt in range(3):
        try:
            resp = requests.post(GEMINI_URL, json=payload, timeout=40)
            if resp.status_code == 429:
                time.sleep(15 * (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            return data["candidates"][0]["content"]["parts"][0]["text"]
        except requests.exceptions.Timeout:
            return "Xatolik: So'rov vaqti tugadi. Qayta urinib ko'ring."
        except requests.exceptions.ConnectionError:
            return "Xatolik: Internet aloqasi yo'q."
        except Exception as e:
            if "429" in str(e):
                time.sleep(15 * (attempt + 1))
                continue
            return "Gemini API xatoligi: " + str(e)
    return "API limiti oshdi. 1 daqiqa kuting va qayta bosing."

def api_ready():
    return GEMINI_API_KEY not in ("", "YOUR_GEMINI_API_KEY_HERE")

# ═══════════════════════════════════════════════════════════════
# PROMPT BUILDERS
# ═══════════════════════════════════════════════════════════════
def build_advice_prompt(pat, outcome_label, p_c, p_cl, p_d):
    jins    = "Ayol" if pat["sex"] == "F" else "Erkak"
    asc     = "Bor"    if pat["ascites"]      == "Y" else "Yo'q"
    hep     = "Bor"    if pat["hepatomegaly"] == "Y" else "Yo'q"
    spi     = "Bor"    if pat["spiders"]       == "Y" else "Yo'q"
    edm_map = {"N": "Yo'q", "S": "Ba'zida", "Y": "Doimiy"}
    edm     = edm_map.get(pat["edema"], pat["edema"])
    lines = [
        "Sen tajribali hepatolog va klinik qarorlar yordamchi tizimisin.",
        "Bemor ma'lumotlari asosida O'ZBEK TILIDA batafsil tibbiy tavsiya ber.",
        "",
        "BEMOR:",
        "  Yosh: " + str(pat["age"]) + " yil | Jins: " + jins + " | Bosqich: " + str(pat["stage"]) + "/4",
        "  Kuzatuv: " + str(pat["n_days"]) + " kun | Dori: " + pat["drug"],
        "  Ascites: " + asc + " | Hepatomegaliya: " + hep + " | Spider: " + spi + " | Edema: " + edm,
        "",
        "LABORATORIYA:",
        "  Bilirubin: " + str(pat["bilirubin"]) + " mg/dL (norma 0.2-1.2)",
        "  Albumin: " + str(pat["albumin"]) + " g/dL (norma 3.5-5.0)",
        "  Xolesterin: " + str(pat["cholesterol"]) + " mg/dL (norma 125-200)",
        "  SGOT/AST: " + str(pat["sgot"]) + " U/L (norma 10-40)",
        "  Alk.Fosfataza: " + str(pat["alk_phos"]) + " U/L (norma 44-147)",
        "  Mis: " + str(pat["copper"]) + " mcg/dL (norma 70-140)",
        "  Triglitserid: " + str(pat["tryglicerides"]) + " mg/dL (norma 50-150)",
        "  Trombotsit: " + str(pat["platelets"]) + " ming/mm3 (norma 150-400)",
        "  Protrombin: " + str(pat["prothrombin"]) + "% (norma 9.5-13.5)",
        "  Kreatinin: " + str(pat["creatinine"]) + " mg/dL (norma 0.7-1.3)",
        "",
        "AI BASHORAT:",
        "  Natija: " + outcome_label,
        "  Sog'lom(C): " + str(round(p_c*100,1)) + "% | Transplant(CL): " + str(round(p_cl*100,1)) + "% | Kritik(D): " + str(round(p_d*100,1)) + "%",
        "",
        "Quyidagi bo'limlar bo'yicha yoz:",
        "1. LABORATORIYA TAHLILI - anormal ko'rsatkichlarni izohlash",
        "2. DAVOLASH TAVSIYALARI - asosiy yo'nalishlar va dorilar",
        "3. XAVF OMILLARI - eng xavfli belgilar va asoratlar",
        "4. KUZATUV REJASI - qancha vaqtda tekshiruv, qo'shimcha testlar",
        "5. SHOSHILINCH BELGILAR - qachon darhol kasalxonaga murojaat",
        "6. PARHEZ VA TURMUSH TARZI - oziqlanish, faollik, tavsiyalar",
        "",
        "Har bir bo'limni emoji va sarlavha bilan ajrat. Aniq va amaliy yoz.",
    ]
    return "\n".join(lines)

def build_chat_prompt(pat, outcome_label, history, question):
    jins = "Ayol" if pat["sex"] == "F" else "Erkak"
    hist_text = ""
    for m in history[-6:]:
        role = "Shifokor" if m["role"] == "user" else "AI"
        hist_text += role + ": " + m["content"] + "\n\n"
    lines = [
        "Sen jigar kasalliklari bo'yicha AI tibbiy yordamchisan.",
        "Quyidagi bemor haqida shifokorning savoliga O'ZBEK TILIDA qisqa va aniq javob ber.",
        "",
        "BEMOR: " + str(pat["age"]) + " yoshli " + jins + ", bosqich " + str(pat["stage"]) + ", natija: " + outcome_label,
        "Bilirubin:" + str(pat["bilirubin"]) + " | Albumin:" + str(pat["albumin"]) + " | SGOT:" + str(pat["sgot"]) + " | Trombotsit:" + str(pat["platelets"]),
        "",
        "OLDINGI SUHBAT:",
        hist_text,
        "SAVOL: " + question,
        "",
        "3-5 gap aniq javob ber. Tibbiy atamalarni oddiy tilda ham izohlashga harakat qil.",
    ]
    return "\n".join(lines)

# ═══════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════
REFERENCE = {
    "Bilirubin":     (0.2,  1.2,  "mg/dL"),
    "Albumin":       (3.5,  5.0,  "g/dL"),
    "Copper":        (70,   140,  "mcg/dL"),
    "Alk_Phos":      (44,   147,  "U/L"),
    "SGOT":          (10,   40,   "U/L"),
    "Tryglicerides": (50,   150,  "mg/dL"),
    "Platelets":     (150,  400,  "ming/mm3"),
    "Prothrombin":   (9.5,  13.5, "%"),
    "Cholesterol":   (125,  200,  "mg/dL"),
}

def get_flag(col, val):
    if col not in REFERENCE:
        return "#10b981", "#d1fae5", "NORMAL"
    lo, hi, _ = REFERENCE[col]
    if val < lo: return "#f59e0b", "#fef3c7", "PAST"
    if val > hi: return "#ef4444", "#fee2e2", "YUQORI"
    return "#10b981", "#d1fae5", "NORMAL"

def calc_meld(bili, pt, creat=1.0):
    inr   = max(pt / 11.0, 1.0)
    bili  = max(bili, 1.0)
    creat = max(min(creat, 4.0), 1.0)
    return max(int(round(3.78*np.log(bili) + 11.2*np.log(inr) + 9.57*np.log(creat) + 6.43)), 6)

def meld_info(score):
    if score < 10:
        return "Past xavf",  "#10b981", "#d1fae5", "Jigar holati nisbatan barqaror. Muntazam kuzatuv yetarli.", ">95%"
    if score < 20:
        return "O'rta xavf", "#f59e0b", "#fef3c7", "Jigar funksiyasi buzilmoqda. Intensiv nazorat zarur.", "80-95%"
    if score < 30:
        return "Yuqori xavf","#ef4444", "#fee2e2", "Transplantatsiya ro'yxatiga kiritishni ko'rib chiqing.", "52-80%"
    return "Kritik holat",   "#7f1d1d", "#fecaca", "Zudlik bilan transplantatsiya baholash majburiy!", "<52%"

def pbar(label, prob, color, icon):
    pct = str(round(prob*100, 1)) + "%"
    w   = max(prob * 100, 4)
    return (
        '<div style="margin:12px 0;">'
        '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:7px;">'
        '<span style="font-size:0.82rem;font-weight:600;color:#334155;">' + icon + ' ' + label + '</span>'
        '<span style="font-size:0.82rem;font-weight:700;color:#0f172a;background:#f1f5f9;'
        'padding:2px 10px;border-radius:20px;">' + pct + '</span></div>'
        '<div style="background:#e2e8f0;border-radius:999px;height:10px;overflow:hidden;">'
        '<div style="width:' + str(round(w,1)) + '%;height:100%;background:' + color + ';'
        'border-radius:999px;transition:width 0.8s ease;"></div></div></div>'
    )

# ═══════════════════════════════════════════════════════════════
# SESSION STATE
# ═══════════════════════════════════════════════════════════════
for key, default in [
    ("chat_history",  []),
    ("ai_advice",     None),
    ("last_patient",  None),
    ("pred_done",     False),
    ("outcome_label", ""),
    ("outcome_icon",  ""),
    ("active_tab",    "dashboard"),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ═══════════════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="CirrhosisAI · Hospital Dashboard",
    layout="wide",
    page_icon="🏥",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════
# CSS - HOSPITAL DASHBOARD STYLE
# ═══════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

*, html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif !important;
    box-sizing: border-box;
}

/* ── APP BACKGROUND ── */
.stApp {
    background: #f0f4f8 !important;
}
#MainMenu, footer, header { visibility: hidden; }

/* ── SIDEBAR ── */
[data-testid="stSidebar"] {
    background: #0c1e3c !important;
    border-right: none !important;
    box-shadow: 4px 0 24px rgba(0,0,0,0.18) !important;
    min-width: 260px !important;
}
[data-testid="stSidebar"] * { color: #cbd5e1 !important; }
[data-testid="stSidebar"] label {
    font-size: 0.68rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    color: #64748b !important;
}
[data-testid="stSidebar"] .stSlider > div > div > div > div {
    background: #3b82f6 !important;
}
[data-testid="stSidebar"] input[type="number"] {
    color: #0f172a !important;
    -webkit-text-fill-color: #0f172a !important;
    background: rgba(255,255,255,0.9) !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    border: 1px solid rgba(255,255,255,0.2) !important;
}
[data-testid="stSidebar"] .stNumberInput > div > div {
    background: rgba(255,255,255,0.9) !important;
    border-radius: 8px !important;
}
[data-testid="stSidebar"] .stSelectbox > div > div {
    background: rgba(255,255,255,0.12) !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    border-radius: 8px !important;
    color: white !important;
}
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label {
    background: rgba(255,255,255,0.07) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    border-radius: 8px !important;
    padding: 5px 12px !important;
    margin: 3px 0 !important;
    font-size: 0.82rem !important;
    text-transform: none !important;
    font-weight: 500 !important;
    transition: all 0.2s !important;
}
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label:hover {
    background: rgba(59,130,246,0.2) !important;
}

/* ── CARDS ── */
.card {
    background: white;
    border-radius: 16px;
    padding: 20px 22px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06), 0 4px 16px rgba(0,0,0,0.04);
    margin-bottom: 16px;
    border: 1px solid #e2e8f0;
}
.card-sm {
    background: white;
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    border: 1px solid #e2e8f0;
}

/* ── STAT CARDS ── */
.stat-card {
    background: white;
    border-radius: 16px;
    padding: 20px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    position: relative;
    overflow: hidden;
    transition: transform 0.2s, box-shadow 0.2s;
}
.stat-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(0,0,0,0.1);
}
.stat-card .sc-accent {
    position: absolute; top: 0; right: 0;
    width: 80px; height: 80px;
    border-radius: 0 16px 0 80px;
    opacity: 0.12;
}
.stat-card .sc-icon {
    width: 44px; height: 44px;
    border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.3rem; margin-bottom: 14px;
}
.stat-card .sc-val {
    font-size: 1.8rem; font-weight: 700; color: #0f172a; line-height: 1;
    font-family: 'DM Mono', monospace !important;
}
.stat-card .sc-lbl {
    font-size: 0.72rem; font-weight: 600; color: #64748b;
    text-transform: uppercase; letter-spacing: 0.08em; margin-top: 4px;
}
.stat-card .sc-badge {
    display: inline-flex; align-items: center; gap: 3px;
    border-radius: 20px; padding: 3px 8px;
    font-size: 0.68rem; font-weight: 700;
    margin-top: 10px;
}

/* ── SECTION HEADER ── */
.sec-hdr {
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 14px;
}
.sec-hdr h3 {
    font-size: 0.78rem; font-weight: 700;
    color: #64748b; text-transform: uppercase;
    letter-spacing: 0.1em; margin: 0;
}
.sec-hdr span {
    font-size: 0.72rem; color: #94a3b8; font-weight: 500;
}

/* ── LAB GRID ── */
.lab-tile {
    background: #f8fafc;
    border-radius: 12px;
    padding: 12px 10px;
    text-align: center;
    border: 1px solid #e2e8f0;
    transition: all 0.2s;
    min-height: 90px;
}
.lab-tile:hover {
    background: white;
    box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    transform: translateY(-2px);
}
.lt-name { font-size: 0.6rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: #94a3b8; margin-bottom: 6px; }
.lt-val  { font-size: 1.3rem; font-weight: 700; color: #0f172a; line-height: 1; font-family: 'DM Mono', monospace; }
.lt-unit { font-size: 0.58rem; color: #94a3b8; margin-top: 3px; }
.lt-badge { display: inline-block; font-size: 0.58rem; font-weight: 700; border-radius: 4px; padding: 2px 7px; margin-top: 5px; }

/* ── OUTCOME CARD ── */
.outcome-banner {
    border-radius: 16px;
    padding: 24px 26px;
    border: 1px solid;
    position: relative;
    overflow: hidden;
    margin-bottom: 14px;
}
.outcome-banner::before {
    content: '';
    position: absolute; top: -30px; right: -30px;
    width: 120px; height: 120px;
    border-radius: 50%;
    opacity: 0.08;
    background: currentColor;
}

/* ── MELD SCORE ── */
.meld-ring {
    width: 80px; height: 80px;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    flex-direction: column;
    border: 3px solid;
    flex-shrink: 0;
}

/* ── RISK BADGE ── */
.risk-item {
    display: flex; align-items: flex-start; gap: 10px;
    padding: 11px 0;
    border-bottom: 1px solid #f1f5f9;
}
.risk-item:last-child { border-bottom: none; }
.risk-dot {
    width: 8px; height: 8px;
    border-radius: 50%; flex-shrink: 0; margin-top: 5px;
}
.risk-title { font-size: 0.82rem; font-weight: 600; color: #0f172a; margin-bottom: 2px; }
.risk-sub { font-size: 0.72rem; color: #64748b; line-height: 1.5; }

/* ── AI ADVICE CARD ── */
.ai-advice-card {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #1d4ed8 100%);
    border-radius: 16px;
    padding: 24px 26px;
    color: white;
    position: relative;
    overflow: hidden;
    margin-bottom: 14px;
}
.ai-advice-card::before {
    content: '';
    position: absolute; top: -60px; right: -60px;
    width: 200px; height: 200px;
    background: rgba(255,255,255,0.04);
    border-radius: 50%;
}
.ai-advice-card::after {
    content: '';
    position: absolute; bottom: -40px; left: -40px;
    width: 150px; height: 150px;
    background: rgba(255,255,255,0.03);
    border-radius: 50%;
}
.ai-pill {
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.2);
    border-radius: 20px;
    padding: 4px 12px;
    font-size: 0.68rem; font-weight: 700;
    letter-spacing: 0.1em; text-transform: uppercase;
    margin-bottom: 14px;
}
.ai-text {
    font-size: 0.88rem; line-height: 1.8;
    color: rgba(255,255,255,0.88);
    white-space: pre-wrap;
    position: relative; z-index: 1;
}

/* ── CHAT BUBBLES ── */
.chat-wrap { max-height: 420px; overflow-y: auto; padding: 8px 0; }
.bubble-user {
    background: linear-gradient(135deg,#2563eb,#3b82f6);
    color: white; border-radius: 16px 16px 4px 16px;
    padding: 10px 14px; margin: 6px 0 6px 15%;
    font-size: 0.85rem; line-height: 1.6;
    box-shadow: 0 4px 12px rgba(37,99,235,0.25);
}
.bubble-ai {
    background: #f8fafc; color: #0f172a;
    border-radius: 16px 16px 16px 4px;
    padding: 10px 14px; margin: 6px 15% 6px 0;
    font-size: 0.85rem; line-height: 1.6;
    border: 1px solid #e2e8f0;
    border-left: 3px solid #3b82f6;
}
.chat-label { font-size: 0.62rem; font-weight: 700; letter-spacing: 0.08em; margin: 2px 2px; }

/* ── PROBABILITY BAR ── */
.prob-row { margin: 12px 0; }

/* ── BUTTONS ── */
.stButton > button {
    background: linear-gradient(135deg,#2563eb,#3b82f6) !important;
    color: white !important; border: none !important;
    border-radius: 10px !important;
    padding: 11px 24px !important;
    font-size: 0.9rem !important; font-weight: 600 !important;
    width: 100% !important;
    box-shadow: 0 4px 14px rgba(37,99,235,0.3) !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    opacity: 0.9 !important;
    transform: translateY(-1px) !important;
}

/* ── FORM INPUTS ── */
.stNumberInput > div > div input {
    border-radius: 8px !important;
    border: 1.5px solid #e2e8f0 !important;
    font-size: 0.9rem !important;
    background: #f8fafc !important;
}
.stNumberInput > div > div input:focus {
    border-color: #3b82f6 !important;
    background: white !important;
}
.stTextInput > div > div input {
    border-radius: 10px !important;
    border: 1.5px solid #e2e8f0 !important;
    background: #f8fafc !important;
    padding: 10px 14px !important;
}
.stTextInput > div > div input:focus {
    border-color: #3b82f6 !important;
    background: white !important;
}

/* ── STATUS DOTS ── */
.dot { width:8px; height:8px; border-radius:50%; display:inline-block; }

/* ── TABLE STYLE ── */
.summary-grid {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px;
}
.sg-cell {
    background: #f8fafc; border-radius: 10px; padding: 10px;
    text-align: center; border: 1px solid #e2e8f0;
}
.sg-v { font-size: 1.1rem; font-weight: 700; color: #0f172a; font-family: 'DM Mono', monospace; }
.sg-l { font-size: 0.6rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; margin-top: 2px; }

/* ── DISCLAIMER ── */
.disclaimer {
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    border-left: 4px solid #3b82f6;
    border-radius: 10px;
    padding: 12px 16px;
    font-size: 0.8rem; color: #1d4ed8; line-height: 1.7;
}

/* ── EMPTY STATE ── */
.empty-hero {
    background: white;
    border-radius: 20px;
    padding: 64px 48px;
    text-align: center;
    border: 2px dashed #e2e8f0;
}

/* ── NAVIGATION MENU ── */
.nav-item {
    display: flex; align-items: center; gap: 10px;
    padding: 9px 14px; border-radius: 10px;
    font-size: 0.85rem; font-weight: 500;
    cursor: pointer; margin-bottom: 3px;
    transition: all 0.2s;
}
.nav-item.active {
    background: rgba(59,130,246,0.15) !important;
    color: #60a5fa !important;
    border-left: 3px solid #3b82f6;
}
.nav-item:not(.active):hover {
    background: rgba(255,255,255,0.07) !important;
}

/* ── TOPBAR ── */
.topbar {
    background: white;
    border-radius: 16px;
    padding: 14px 22px;
    display: flex; align-items: center; justify-content: space-between;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    border: 1px solid #e2e8f0;
    margin-bottom: 20px;
}

/* ── INLINE STATUS CHIP ── */
.chip {
    display: inline-flex; align-items: center; gap: 5px;
    border-radius: 20px; padding: 4px 12px;
    font-size: 0.72rem; font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

# ═══════════════════════════════════════════════════════════════
# SVGs
# ═══════════════════════════════════════════════════════════════
LIVER_SVG = (
    '<svg viewBox="0 0 200 150" xmlns="http://www.w3.org/2000/svg" style="width:100%;max-width:180px;">'
    '<defs>'
    '<radialGradient id="lg2" cx="45%" cy="38%">'
    '<stop offset="0%" stop-color="#fca5a5"/>'
    '<stop offset="100%" stop-color="#dc2626"/>'
    '</radialGradient>'
    '</defs>'
    '<ellipse cx="98" cy="72" rx="82" ry="52" fill="url(#lg2)" opacity="0.92"/>'
    '<ellipse cx="58" cy="62" rx="42" ry="32" fill="#b91c1c" opacity="0.55"/>'
    '<path d="M38 78 Q68 118 118 108 Q158 98 168 73" stroke="#7f1d1d" stroke-width="1.5" fill="none" opacity="0.45"/>'
    '<path d="M52 53 Q78 88 128 83" stroke="#f87171" stroke-width="2.5" fill="none" opacity="0.65"/>'
    '<path d="M70 40 Q90 58 110 52 Q130 46 145 60" stroke="#fca5a5" stroke-width="1.5" fill="none" opacity="0.5"/>'
    '<circle cx="93" cy="116" r="10" fill="#2563eb" opacity="0.85"/>'
    '<rect x="89" y="116" width="7" height="22" fill="#2563eb" opacity="0.85"/>'
    '<text x="98" y="146" text-anchor="middle" font-size="8.5" fill="#1e40af" font-weight="700" font-family="DM Sans, sans-serif">Jigar (Liver)</text>'
    '</svg>'
)

STAGES_SVG = (
    '<svg viewBox="0 0 280 110" xmlns="http://www.w3.org/2000/svg" style="width:100%;max-width:280px;">'
    '<defs>'
    '<linearGradient id="g1" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#86efac"/><stop offset="100%" stop-color="#16a34a"/></linearGradient>'
    '<linearGradient id="g2" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#fde68a"/><stop offset="100%" stop-color="#d97706"/></linearGradient>'
    '<linearGradient id="g3" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#fdba74"/><stop offset="100%" stop-color="#ea580c"/></linearGradient>'
    '<linearGradient id="g4" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#fca5a5"/><stop offset="100%" stop-color="#dc2626"/></linearGradient>'
    '</defs>'
    '<rect x="4"   y="55" width="52" height="42" rx="8" fill="url(#g1)"/>'
    '<rect x="66"  y="40" width="52" height="57" rx="8" fill="url(#g2)"/>'
    '<rect x="128" y="25" width="52" height="72" rx="8" fill="url(#g3)"/>'
    '<rect x="190" y="8"  width="52" height="89" rx="8" fill="url(#g4)"/>'
    '<text x="30"  y="90" text-anchor="middle" font-size="9" font-weight="700" fill="white" font-family="DM Sans">I</text>'
    '<text x="92"  y="90" text-anchor="middle" font-size="9" font-weight="700" fill="white" font-family="DM Sans">II</text>'
    '<text x="154" y="90" text-anchor="middle" font-size="9" font-weight="700" fill="white" font-family="DM Sans">III</text>'
    '<text x="216" y="90" text-anchor="middle" font-size="9" font-weight="700" fill="white" font-family="DM Sans">IV</text>'
    '<text x="140" y="107" text-anchor="middle" font-size="7.5" fill="#94a3b8" font-family="DM Sans">Kasallik bosqichlari (1→4)</text>'
    '</svg>'
)

# ═══════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════
with st.sidebar:
    # Logo / Brand
    st.markdown(
        '<div style="padding:18px 16px 10px;">'
        '<div style="display:flex;align-items:center;gap:10px;margin-bottom:20px;">'
        '<div style="width:38px;height:38px;background:linear-gradient(135deg,#2563eb,#60a5fa);'
        'border-radius:10px;display:flex;align-items:center;justify-content:center;'
        'font-size:1.2rem;flex-shrink:0;">🏥</div>'
        '<div>'
        '<div style="font-size:1.1rem;font-weight:700;color:white;line-height:1;">CirrhosisAI</div>'
        '<div style="font-size:0.68rem;color:#64748b;margin-top:1px;">Sirroz Bashorat Tizimi</div>'
        '</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Nav items
    nav_items = [
        ("🏠", "Bosh sahifa", "dashboard"),
        ("📋", "Bemor tarixi", "history"),
        ("📈", "Statistika", "stats"),
        ("⚙️", "Sozlamalar", "settings"),
    ]
    for icon, label, key in nav_items:
        is_active = st.session_state.active_tab == key
        active_cls = "active" if is_active else ""
        border_style = "border-left:3px solid #3b82f6;" if is_active else "border-left:3px solid transparent;"
        bg = "background:rgba(59,130,246,0.15);" if is_active else ""
        color = "color:#60a5fa !important;" if is_active else "color:#94a3b8 !important;"
        st.markdown(
            f'<div class="nav-item {active_cls}" style="{bg}{border_style}">'
            f'<span style="font-size:1rem;">{icon}</span>'
            f'<span style="font-size:0.85rem;font-weight:{"600" if is_active else "500"};{color}">{label}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<hr style="border:none;border-top:1px solid rgba(255,255,255,0.08);margin:14px 0;">', unsafe_allow_html=True)

    # Patient form
    st.markdown(
        '<div style="font-size:0.65rem;font-weight:700;letter-spacing:0.1em;text-transform:uppercase;'
        'color:#475569;margin-bottom:10px;padding:0 4px;">Bemor ma\'lumotlari</div>',
        unsafe_allow_html=True,
    )

    age = st.slider("Yosh (yil)", 0, 100, 45)

    st.markdown(
        '<div style="font-size:0.68rem;font-weight:600;letter-spacing:0.06em;text-transform:uppercase;'
        'color:#475569;margin-bottom:4px;margin-top:8px;">Kuzatuv muddati (kun)</div>',
        unsafe_allow_html=True,
    )
    n_days = st.number_input("kun", 0, 10000, 1800, label_visibility="collapsed")

    sex  = st.radio("Jinsi",     ["F - Ayol", "M - Erkak"])
    drug = st.selectbox("Dori turi", ["D-penicillamine", "Placebo"])

    st.markdown('<hr style="border:none;border-top:1px solid rgba(255,255,255,0.08);margin:10px 0;">', unsafe_allow_html=True)
    st.markdown(
        '<div style="font-size:0.65rem;font-weight:700;letter-spacing:0.1em;text-transform:uppercase;'
        'color:#475569;margin-bottom:10px;padding:0 4px;">Klinik belgilar</div>',
        unsafe_allow_html=True,
    )

    ascites      = st.radio("Ascites",        ["N - Yoq", "Y - Bor"])
    hepatomegaly = st.radio("Hepatomegaliya", ["N - Yoq", "Y - Bor"])
    spiders      = st.radio("Spider angioma", ["N - Yoq", "Y - Bor"])
    edema        = st.selectbox("Shish (Edema)", ["N - Yoq", "S - Bazida", "Y - Doimiy"])
    stage        = st.selectbox("Kasallik bosqichi", [1, 2, 3, 4], index=2)

    st.markdown('<br>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
# TOP HEADER BAR
# ═══════════════════════════════════════════════════════════════
st.markdown(
    '<div class="topbar">'
    '<div style="display:flex;align-items:center;gap:14px;">'
    '<div>'
    '<div style="font-size:1.1rem;font-weight:700;color:#0f172a;line-height:1.2;">🫀 Jigar Sirrozi Tahlil Tizimi</div>'
    '<div style="font-size:0.75rem;color:#94a3b8;margin-top:2px;">Sun\'iy intellekt yordamida klinik qarorlarni qo\'llab-quvvatlash</div>'
    '</div></div>'
    '<div style="display:flex;align-items:center;gap:8px;">'
    '<div class="chip" style="background:#eff6ff;color:#2563eb;border:1px solid #bfdbfe;">'
    '<span style="width:6px;height:6px;border-radius:50%;background:#22c55e;display:inline-block;"></span>'
    'Tizim faol</div>'
    '<div class="chip" style="background:#fef3c7;color:#b45309;border:1px solid #fde68a;">📋 Yangi bemor</div>'
    '</div></div>',
    unsafe_allow_html=True,
)

# ═══════════════════════════════════════════════════════════════
# OVERVIEW STAT CARDS
# ═══════════════════════════════════════════════════════════════
sc1, sc2, sc3, sc4 = st.columns(4)

cards_data = [
    ("📊", "Bosqich", str(stage) + " / 4", "Kasallik holati", "#3b82f6", "+0"),
    ("📅", "Kuzatuv", str(n_days), "Kun",              "#8b5cf6", ""),
    ("👤", "Yosh",    str(age),    "Yil",              "#f59e0b", ""),
    ("💊", "Dori",    drug[:14],   "Qabul turi",       "#10b981", ""),
]

for col, (icon, lbl, val, sub, color, badge) in zip([sc1, sc2, sc3, sc4], cards_data):
    with col:
        st.markdown(
            f'<div class="stat-card">'
            f'<div class="sc-accent" style="background:{color};"></div>'
            f'<div class="sc-icon" style="background:{color}18;">{icon}</div>'
            f'<div class="sc-val">{val}</div>'
            f'<div class="sc-lbl">{lbl}</div>'
            f'<div style="font-size:0.68rem;color:#94a3b8;margin-top:3px;">{sub}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

st.markdown("<br>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
# VISUALS + LAB FORM
# ═══════════════════════════════════════════════════════════════
vis_col, form_col = st.columns([1, 2])

with vis_col:
    st.markdown(
        '<div class="sec-hdr"><h3>Tibbiy tasvirlar</h3></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="card" style="text-align:center;padding:20px 14px;">'
        '<div style="font-size:0.62rem;font-weight:700;text-transform:uppercase;'
        'letter-spacing:0.1em;color:#94a3b8;margin-bottom:10px;">Jigar anatomiyasi</div>'
        + LIVER_SVG +
        '<div style="font-size:0.72rem;color:#64748b;margin-top:8px;line-height:1.6;">'
        'Sirroz — jigar to\'qimasining<br>fibrozli almashtirilishi.</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="card" style="text-align:center;padding:16px 14px;">'
        '<div style="font-size:0.62rem;font-weight:700;text-transform:uppercase;'
        'letter-spacing:0.1em;color:#94a3b8;margin-bottom:10px;">Kasallik bosqichlari</div>'
        + STAGES_SVG + '</div>',
        unsafe_allow_html=True,
    )

with form_col:
    st.markdown(
        '<div class="sec-hdr"><h3>Laboratoriya ko\'rsatkichlari</h3></div>',
        unsafe_allow_html=True,
    )
    with st.form("lab_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            bilirubin     = st.number_input("Bilirubin (mg/dL)",     0.0,  20.0,   0.5,  step=0.1)
            cholesterol   = st.number_input("Xolesterin (mg/dL)",    100.0,800.0, 300.0, step=10.0)
            albumin       = st.number_input("Albumin (g/dL)",        2.0,   6.0,   4.0,  step=0.1)
        with c2:
            copper        = st.number_input("Mis (mcg/dL)",          0.0,  800.0,  50.0, step=1.0)
            alk_phos      = st.number_input("Alk. Fosfataza (U/L)",  50.0,3000.0,1000.0, step=10.0)
            sgot          = st.number_input("SGOT/AST (U/L)",        10.0, 500.0, 120.0, step=1.0)
        with c3:
            tryglicerides = st.number_input("Triglitserid (mg/dL)",  30.0, 500.0, 150.0, step=1.0)
            platelets     = st.number_input("Trombotsit (ming/mm3)", 50.0,1000.0, 250.0, step=1.0)
            prothrombin   = st.number_input("Protrombin vaqti (%)",   5.0,  20.0,  10.0, step=0.1)
            creatinine    = st.number_input("Kreatinin (mg/dL)",      0.5,  15.0,   1.0, step=0.1)
        st.markdown("<br>", unsafe_allow_html=True)
        submitted = st.form_submit_button("🔍  Bashoratni ko'rish")

st.markdown("<br>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
# LAB STATUS TILES
# ═══════════════════════════════════════════════════════════════
st.markdown(
    '<div class="sec-hdr"><h3>Ko\'rsatkichlar holati</h3>'
    '<span>Norma chegarasi bilan solishtirilgan</span></div>',
    unsafe_allow_html=True,
)
lab_items = [
    ("Bilirubin",    bilirubin,     "mg/dL",    "Bilirubin"),
    ("Albumin",      albumin,       "g/dL",     "Albumin"),
    ("Xolesterin",   cholesterol,   "mg/dL",    "Cholesterol"),
    ("SGOT",         sgot,          "U/L",      "SGOT"),
    ("Alk.Fosf.",    alk_phos,      "U/L",      "Alk_Phos"),
    ("Mis",          copper,        "mcg/dL",   "Copper"),
    ("Triglitserid", tryglicerides, "mg/dL",    "Tryglicerides"),
    ("Trombotsit",   platelets,     "ming/mm3", "Platelets"),
    ("Protrombin",   prothrombin,   "%",        "Prothrombin"),
]
lab_cols = st.columns(9)
for i, (name, val, unit, ref_key) in enumerate(lab_items):
    color, bg, status = get_flag(ref_key, val)
    badge_colors = {
        "#10b981": ("background:#d1fae5;color:#065f46;", "✓"),
        "#f59e0b": ("background:#fef3c7;color:#92400e;", "↓"),
        "#ef4444": ("background:#fee2e2;color:#991b1b;", "↑"),
    }
    bc, arrow = badge_colors.get(color, ("background:#f1f5f9;color:#475569;", "–"))
    with lab_cols[i]:
        st.markdown(
            f'<div class="lab-tile" style="border-top:3px solid {color};">'
            f'<div class="lt-name">{name}</div>'
            f'<div class="lt-val">{val}</div>'
            f'<div class="lt-unit">{unit}</div>'
            f'<div class="lt-badge" style="{bc}">{arrow} {status}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

st.markdown("<br>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
# CHARTS ROW
# ═══════════════════════════════════════════════════════════════
st.markdown(
    '<div class="sec-hdr"><h3>Tahlil diagrammalari</h3>'
    '<span>Vizual ko\'rsatkichlar</span></div>',
    unsafe_allow_html=True,
)
ch1, ch2, ch3 = st.columns(3)

if HAS_MPL:
    with ch1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div style="font-size:0.7rem;font-weight:700;color:#64748b;text-transform:uppercase;'
                    'letter-spacing:0.08em;margin-bottom:12px;">Ko\'rsatkichlar radari</div>', unsafe_allow_html=True)
        labels2  = ["Bilirubin","Albumin","SGOT","Protrombin","Trombotsit","Mis"]
        rvals    = [bilirubin, albumin, sgot, prothrombin, platelets/10, copper/10]
        nmaxs    = [20, 6, 500, 20, 100, 80]
        vn       = [min(v/m, 1.0) for v, m in zip(rvals, nmaxs)]
        vn      += vn[:1]
        angles   = np.linspace(0, 2*np.pi, len(labels2), endpoint=False).tolist() + [0]
        fig, ax  = plt.subplots(figsize=(3.5, 3.5), subplot_kw=dict(polar=True))
        ax.set_facecolor("#f8fafc"); fig.patch.set_facecolor("white")
        ax.plot(angles, vn, "o-", linewidth=2, color="#2563eb")
        ax.fill(angles, vn, alpha=0.2, color="#60a5fa")
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels2, size=7, color="#64748b", fontweight="bold")
        ax.set_yticklabels([]); ax.grid(color="#e2e8f0", linewidth=0.8)
        ax.spines["polar"].set_color("#e2e8f0")
        plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()
        st.markdown('</div>', unsafe_allow_html=True)

    with ch2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div style="font-size:0.7rem;font-weight:700;color:#64748b;text-transform:uppercase;'
                    'letter-spacing:0.08em;margin-bottom:12px;">Normal chegaraga nisbatan</div>', unsafe_allow_html=True)
        items2  = [("Bilirubin",bilirubin,1.2),("Albumin",albumin,5.0),
                   ("SGOT",sgot,40.0),("Protrombin",prothrombin,13.5),("Mis",copper,140.0)]
        names2  = [x[0] for x in items2]
        ratios2 = [min(x[1]/x[2], 2.5) for x in items2]
        clrs2   = ["#10b981" if r<=1.0 else "#ef4444" for r in ratios2]
        fig2, ax2 = plt.subplots(figsize=(3.8, 3.0))
        fig2.patch.set_facecolor("white"); ax2.set_facecolor("#f8fafc")
        bars2 = ax2.barh(names2, ratios2, color=clrs2, height=0.45, edgecolor="white", linewidth=1.5)
        ax2.axvline(x=1.0, color="#2563eb", linewidth=2, linestyle="--", alpha=0.6)
        ax2.set_xlabel("Normal chegaraga nisbat", fontsize=7, color="#64748b")
        ax2.tick_params(labelsize=7, colors="#64748b")
        ax2.spines[["top","right","left"]].set_visible(False)
        ax2.spines["bottom"].set_color("#e2e8f0"); ax2.set_xlim(0, 2.6)
        for bar, ratio in zip(bars2, ratios2):
            ax2.text(bar.get_width()+0.05, bar.get_y()+bar.get_height()/2,
                     str(round(ratio,1))+"x", va="center", fontsize=7, fontweight="bold", color="#2563eb")
        plt.tight_layout(); st.pyplot(fig2, use_container_width=True); plt.close()
        st.markdown('</div>', unsafe_allow_html=True)

    with ch3:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div style="font-size:0.7rem;font-weight:700;color:#64748b;text-transform:uppercase;'
                    'letter-spacing:0.08em;margin-bottom:12px;">Klinik belgilar holati</div>', unsafe_allow_html=True)
        asc_v  = 1 if ascites[0]      == "Y" else 0
        hep_v  = 1 if hepatomegaly[0] == "Y" else 0
        spi_v  = 1 if spiders[0]      == "Y" else 0
        ede_v  = 0 if edema[0] == "N" else (1 if edema[0] == "S" else 2)
        total_risk = asc_v + hep_v + spi_v + ede_v
        fig3, ax3  = plt.subplots(figsize=(3.5, 3.0))
        fig3.patch.set_facecolor("white"); ax3.set_facecolor("white")
        sv = [asc_v, hep_v, spi_v, ede_v, max(6-total_risk,0)]
        sn = ["Ascites","Hepatomegaliya","Spider","Edema","Normal"]
        sc_c = ["#ef4444","#f59e0b","#f97316","#dc2626","#10b981"]
        nz = [(n,v,c) for n,v,c in zip(sn,sv,sc_c) if v>0]
        if nz:
            ld=[x[0] for x in nz]; sd=[x[1] for x in nz]; cd=[x[2] for x in nz]
            w3,_ = ax3.pie(sd, colors=cd, startangle=90, wedgeprops=dict(width=0.5,edgecolor="white",linewidth=2))
            ax3.legend(w3, ld, loc="lower center", bbox_to_anchor=(0.5,-0.12), ncol=3, fontsize=6.5, frameon=False)
            ax3.text(0, 0, str(total_risk), ha="center", va="center", fontsize=20, fontweight="bold", color="#2563eb")
        else:
            ax3.text(0, 0, "Belgi\nyoq", ha="center", va="center", fontsize=14, fontweight="bold", color="#10b981")
        ax3.set_title("Simptomlar", fontsize=8, color="#64748b", pad=4)
        plt.tight_layout(); st.pyplot(fig3, use_container_width=True); plt.close()
        st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
# PREDICTION
# ═══════════════════════════════════════════════════════════════
if submitted:
    sex_c = sex[0]
    asc_c = ascites[0]
    hep_c = hepatomegaly[0]
    spi_c = spiders[0]
    edm_c = edema[0]

    df = pd.DataFrame([{
        "N_Days": n_days, "Drug": drug, "Age": age * 365,
        "Sex": sex_c, "Ascites": asc_c, "Hepatomegaly": hep_c,
        "Spiders": spi_c, "Edema": edm_c, "Bilirubin": bilirubin,
        "Cholesterol": cholesterol, "Albumin": albumin, "Copper": copper,
        "Alk_Phos": alk_phos, "SGOT": sgot, "Tryglicerides": tryglicerides,
        "Platelets": platelets, "Prothrombin": prothrombin, "Stage": stage,
    }])
    for col in label_encoders:
        if col in df.columns:
            df[col] = label_encoders[col].transform(df[col].astype(str))
    df[scaler.feature_names_in_] = scaler.transform(df[scaler.feature_names_in_])
    df = df[["N_Days","Drug","Age","Sex","Ascites","Hepatomegaly","Spiders","Edema",
             "Bilirubin","Cholesterol","Albumin","Copper","Alk_Phos","SGOT",
             "Tryglicerides","Platelets","Prothrombin","Stage"]]

    probs    = model.predict_proba(df)[0]
    p_c      = float(probs[0])
    p_cl     = float(probs[1])
    p_d      = float(probs[2])
    dom_idx  = int(np.argmax(probs))
    dom_prob = max(p_c, p_cl, p_d)

    outcomes = [
        {"label": "Sog'lom — Kuzatuvda",     "icon": "✅",
         "bg": "#f0fdf4", "border": "#22c55e", "text": "#14532d", "accent": "#16a34a",
         "badge_bg": "#dcfce7", "badge_c": "#14532d",
         "advice": "Bemor kuzatuv davomida sog'lom holda qolishi kutilmoqda. Muntazam nazorat va davolashni davom ettiring."},
        {"label": "Tirik — Transplantatsiya", "icon": "⚠️",
         "bg": "#fffbeb", "border": "#f59e0b", "text": "#78350f", "accent": "#d97706",
         "badge_bg": "#fef3c7", "badge_c": "#92400e",
         "advice": "Jigar transplantatsiyasi tavsiya etiladi. Shoshilinch baholash zarur."},
        {"label": "Yuqori O'lim Xavfi",       "icon": "❌",
         "bg": "#fff1f2", "border": "#ef4444", "text": "#7f1d1d", "accent": "#dc2626",
         "badge_bg": "#fee2e2", "badge_c": "#991b1b",
         "advice": "O'lim ehtimoli yuqori. Zudlik bilan intensiv davolash va transplantatsiya baholash kerak."},
    ]
    d = outcomes[dom_idx]

    meld_score = calc_meld(bilirubin, prothrombin, creatinine)
    meld_label, meld_col, meld_bg, meld_interp, meld_3mo = meld_info(meld_score)

    pat = {
        "age": age, "sex": sex_c, "n_days": n_days, "drug": drug,
        "stage": stage, "ascites": asc_c, "hepatomegaly": hep_c,
        "spiders": spi_c, "edema": edm_c,
        "bilirubin": bilirubin, "albumin": albumin, "cholesterol": cholesterol,
        "copper": copper, "alk_phos": alk_phos, "sgot": sgot,
        "tryglicerides": tryglicerides, "platelets": platelets,
        "prothrombin": prothrombin, "creatinine": creatinine,
    }
    st.session_state.last_patient  = pat
    st.session_state.pred_done     = True
    st.session_state.outcome_label = d["label"]
    st.session_state.outcome_icon  = d["icon"]
    st.session_state.ai_advice     = None
    st.session_state.chat_history  = []

    # ── RESULTS HEADER ──
    st.markdown(
        '<div class="sec-hdr"><h3>📊 Bashorat natijasi</h3>'
        '<span>XGBoost model · ' + str(round(dom_prob*100,1)) + '% ishonch</span></div>',
        unsafe_allow_html=True,
    )

    rl, rr = st.columns([3, 2])

    with rl:
        # ── OUTCOME BANNER ──
        st.markdown(
            f'<div class="outcome-banner" style="background:{d["bg"]};border-color:{d["border"]};">'
            f'<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:12px;">'
            f'<div class="chip" style="background:{d["badge_bg"]};color:{d["badge_c"]};'
            f'border:1px solid {d["border"]}44;">Asosiy natija</div>'
            f'<div style="font-size:0.78rem;font-weight:700;color:{d["accent"]};">'
            f'{str(round(dom_prob*100,1))}% ishonch</div>'
            f'</div>'
            f'<div style="font-size:1.7rem;font-weight:700;color:{d["text"]};line-height:1.2;margin-bottom:12px;">'
            f'{d["icon"]} {d["label"]}</div>'
            f'<div style="font-size:0.85rem;color:{d["text"]};opacity:0.85;line-height:1.7;">'
            f'{d["advice"]}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # ── MELD CARD ──
        st.markdown(
            f'<div class="card">'
            f'<div class="sec-hdr" style="margin-bottom:12px;">'
            f'<h3>📊 MELD Balli</h3><span>Jigar Yetishmovchilik Indeksi</span></div>'
            f'<div style="display:flex;align-items:center;gap:16px;margin-bottom:14px;">'
            f'<div class="meld-ring" style="border-color:{meld_col};background:{meld_bg};">'
            f'<div style="font-size:1.6rem;font-weight:700;color:{meld_col};font-family:DM Mono,monospace;">{meld_score}</div>'
            f'<div style="font-size:0.5rem;color:{meld_col};opacity:0.7;">/40</div>'
            f'</div>'
            f'<div>'
            f'<div class="chip" style="background:{meld_bg};color:{meld_col};border:1px solid {meld_col}44;'
            f'margin-bottom:6px;">{meld_label}</div>'
            f'<div style="font-size:0.78rem;color:#475569;line-height:1.6;">{meld_interp}</div>'
            f'</div></div>'
            f'<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:10px;">'
            f'<div class="sg-cell"><div class="sg-v">{bilirubin}</div><div class="sg-l">Bilirubin<br>mg/dL</div></div>'
            f'<div class="sg-cell"><div class="sg-v">{prothrombin}</div><div class="sg-l">Protrombin<br>%</div></div>'
            f'<div class="sg-cell"><div class="sg-v">{creatinine}</div><div class="sg-l">Kreatinin<br>mg/dL</div></div>'
            f'</div>'
            f'<div style="background:#f8fafc;border-radius:8px;padding:9px 14px;'
            f'display:flex;justify-content:space-between;align-items:center;border:1px solid #e2e8f0;">'
            f'<span style="font-size:0.72rem;color:#64748b;">3 oylik omon qolish ehtimoli</span>'
            f'<span style="font-size:0.9rem;font-weight:700;color:{meld_col};">{meld_3mo}</span>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

        # ── RISK FACTORS ──
        risks = []
        if bilirubin > 3:
            risks.append(("Yuqori bilirubin", str(bilirubin)+" mg/dL (norma: 0.2-1.2)",
                "Jigar hujayralari shikastlangan yoki safro yo'llari tiqilgan.", "#ef4444", "KRITIK"))
        elif bilirubin > 1.2:
            risks.append(("Bilirubin oshgan", str(bilirubin)+" mg/dL",
                "Jigar funksiyasi biroz buzilgan. Kuzatuvni kuchaytiring.", "#f59e0b", "DIQQAT"))
        if albumin < 3.0:
            risks.append(("Past albumin", str(albumin)+" g/dL (norma: 3.5-5.0)",
                "Jigarning oqsil sintezi qobiliyati jiddiy yomonlashgan.", "#ef4444", "KRITIK"))
        elif albumin < 3.5:
            risks.append(("Albumin chegarada", str(albumin)+" g/dL",
                "Jigar sintez funksiyasi biroz pasaygan.", "#f59e0b", "DIQQAT"))
        if prothrombin > 13.5:
            risks.append(("Protrombin uzaygan", str(prothrombin)+"% (norma: 9.5-13.5)",
                "Qon ivishi buzilgan - qon ketish xavfi yuqori.", "#ef4444", "KRITIK"))
        if stage >= 3:
            risks.append(("Ilgor bosqich", "Bosqich "+str(stage)+"/4",
                "Kasallik kech bosqichida - intensiv davolash zarur.", "#ef4444", "KRITIK"))
        if asc_c == "Y":
            risks.append(("Ascites mavjud", "Qorin bo'shlig'ida suyuqlik",
                "Portal gipertenziya asorati. Diuretik terapiya zarur.", "#ef4444", "KRITIK"))
        if platelets < 100:
            risks.append(("Past trombotsit", str(platelets)+" ming/mm3",
                "Portal gipertenziya va splenomegaliya ehtimoli yuqori.", "#ef4444", "KRITIK"))
        if sgot > 100:
            risks.append(("Yuqori SGOT/AST", str(sgot)+" U/L (norma: 10-40)",
                "Faol jigar hujayralari nekrozi yoki yallig'lanish jarayoni.", "#ef4444", "KRITIK"))
        if meld_score >= 20:
            risks.append(("Yuqori MELD ball", "MELD: "+str(meld_score),
                "Jigar transplantatsiyasi ro'yxatiga kiritish ko'rib chiqilsin.", "#ef4444", "KRITIK"))

        if risks:
            n_k = sum(1 for r in risks if r[4] == "KRITIK")
            n_d = sum(1 for r in risks if r[4] == "DIQQAT")
            rh  = (
                '<div class="card">'
                '<div class="sec-hdr" style="margin-bottom:10px;">'
                '<h3>⚠️ Xavf omillari</h3>'
                '<div style="display:flex;gap:6px;">'
                '<span class="chip" style="background:#fee2e2;color:#b91c1c;border:none;font-size:0.68rem;">🔴 Kritik: ' + str(n_k) + '</span>'
                '<span class="chip" style="background:#fef3c7;color:#92400e;border:none;font-size:0.68rem;">🟡 Diqqat: ' + str(n_d) + '</span>'
                '</div></div>'
            )
            for r in risks:
                dot_c = r[3]
                badge_bg = "#fee2e2" if r[4]=="KRITIK" else "#fef3c7"
                badge_c  = "#991b1b" if r[4]=="KRITIK" else "#92400e"
                rh += (
                    '<div class="risk-item">'
                    '<div class="risk-dot" style="background:' + dot_c + ';margin-top:5px;"></div>'
                    '<div style="flex:1;">'
                    '<div style="display:flex;align-items:center;justify-content:space-between;">'
                    '<div class="risk-title">' + r[0] + ' · <span style="font-weight:500;color:#64748b;">' + r[1] + '</span></div>'
                    '<span class="chip" style="background:' + badge_bg + ';color:' + badge_c + ';border:none;font-size:0.62rem;padding:2px 8px;">' + r[4] + '</span>'
                    '</div>'
                    '<div class="risk-sub">' + r[2] + '</div>'
                    '</div></div>'
                )
            rh += '</div>'
            st.markdown(rh, unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="card" style="text-align:center;padding:24px;">'
                '<div style="font-size:2rem;margin-bottom:8px;">✅</div>'
                '<div style="font-size:0.9rem;font-weight:600;color:#14532d;">Kritik xavf omillari aniqlanmadi</div>'
                '<div style="font-size:0.78rem;color:#64748b;margin-top:4px;">'
                "Barcha ko'rsatkichlar normal yoki maqbul chegarada</div></div>",
                unsafe_allow_html=True,
            )

    with rr:
        # ── PROBABILITY BARS ──
        prob_html = (
            '<div class="card">'
            '<div class="sec-hdr" style="margin-bottom:4px;"><h3>Ehtimollik taqsimoti</h3></div>'
            + pbar("Sog'lom (C)",          p_c,  "linear-gradient(90deg,#10b981,#34d399)", "✅")
            + pbar("Transplantatsiya (CL)",p_cl, "linear-gradient(90deg,#f59e0b,#fbbf24)", "⚠️")
            + pbar("Kritik holat (D)",      p_d,  "linear-gradient(90deg,#ef4444,#f87171)", "❌")
            + '<div style="margin-top:18px;background:#f8fafc;border-radius:12px;'
            'padding:16px;text-align:center;border:1px solid #e2e8f0;">'
            '<div style="font-size:0.62rem;font-weight:700;color:#94a3b8;text-transform:uppercase;'
            'letter-spacing:0.1em;margin-bottom:6px;">Asosiy ehtimollik</div>'
            '<div style="font-size:2.2rem;font-weight:700;color:#0f172a;font-family:DM Mono,monospace;">'
            + str(round(dom_prob*100,1)) + '%</div>'
            '<div style="font-size:0.78rem;color:#64748b;margin-top:3px;">' + d["label"] + '</div>'
            '</div></div>'
        )
        st.markdown(prob_html, unsafe_allow_html=True)

        # Donut chart
        if HAS_MPL:
            fig_p, ax_p = plt.subplots(figsize=(4, 3))
            fig_p.patch.set_facecolor("white"); ax_p.set_facecolor("white")
            wp, _ = ax_p.pie([p_c, p_cl, p_d],
                              colors=["#10b981","#f59e0b","#ef4444"],
                              startangle=90,
                              wedgeprops=dict(width=0.52,edgecolor="white",linewidth=2))
            ax_p.text(0, 0, str(round(dom_prob*100))+'%', ha="center", va="center",
                      fontsize=17, fontweight="bold", color="#0f172a")
            ax_p.legend(wp, ["Sog'lom","Transplant","Kritik"],
                        loc="lower center", bbox_to_anchor=(0.5,-0.06), ncol=3,
                        fontsize=7.5, frameon=False)
            ax_p.set_title("Natijalar taqsimoti", fontsize=9, color="#64748b", pad=8, fontweight="bold")
            plt.tight_layout(); st.pyplot(fig_p, use_container_width=True); plt.close()

        # Patient summary grid
        jins_disp = "Ayol" if sex_c == "F" else "Erkak"
        asc_disp  = "Bor" if asc_c=="Y" else "Yo'q"
        edm_disp  = {"N":"Yo'q","S":"Ba'zan","Y":"Doimiy"}.get(edm_c, edm_c)
        st.markdown(
            '<div class="card">'
            '<div class="sec-hdr" style="margin-bottom:10px;"><h3>Bemor xulosasi</h3></div>'
            '<div class="summary-grid">'
            f'<div class="sg-cell"><div class="sg-v">{age}</div><div class="sg-l">Yosh</div></div>'
            f'<div class="sg-cell"><div class="sg-v">{jins_disp}</div><div class="sg-l">Jins</div></div>'
            f'<div class="sg-cell"><div class="sg-v">{stage}</div><div class="sg-l">Bosqich</div></div>'
            f'<div class="sg-cell"><div class="sg-v">{meld_score}</div><div class="sg-l">MELD</div></div>'
            f'<div class="sg-cell"><div class="sg-v">{asc_disp}</div><div class="sg-l">Ascites</div></div>'
            f'<div class="sg-cell"><div class="sg-v">{edm_disp}</div><div class="sg-l">Edema</div></div>'
            '</div></div>',
            unsafe_allow_html=True,
        )

    # ── AI ADVICE ──
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-hdr"><h3>🤖 AI Tibbiy Tavsiya</h3>'
        '<span>Sun\'iy intellekt tahlili</span></div>',
        unsafe_allow_html=True,
    )

    if api_ready():
        c1_, c2_, c3_ = st.columns([1, 2, 1])
        with c2_:
            if st.button("🤖  AI Tibbiy Tavsiya Olish", key="get_advice"):
                with st.spinner("AI tahlil qilmoqda... (10-20 soniya)"):
                    prompt     = build_advice_prompt(pat, d["label"], p_c, p_cl, p_d)
                    advice_txt = call_gemini(prompt)
                    st.session_state.ai_advice = advice_txt
                st.rerun()
    else:
        st.markdown(
            '<div class="card" style="text-align:center;border:2px dashed #fde68a;">'
            '<div style="font-size:1.5rem;margin-bottom:8px;">🔑</div>'
            '<div style="font-size:1rem;font-weight:700;color:#b45309;margin-bottom:6px;">'
            'Gemini API kaliti kiritilmagan</div>'
            '<div style="font-size:0.82rem;color:#92400e;">'
            'uzmeld_app.py faylidagi <b>GEMINI_API_KEY</b> ga kalitingizni kiriting.<br>'
            '<b>aistudio.google.com</b> dan bepul olishingiz mumkin.</div></div>',
            unsafe_allow_html=True,
        )

    if st.session_state.ai_advice:
        st.markdown(
            '<div class="ai-advice-card">'
            '<div class="ai-pill">🤖 GEMINI AI &nbsp;·&nbsp; TIBBIY TAVSIYA</div>'
            '<div style="font-size:0.95rem;font-weight:600;color:white;margin-bottom:14px;position:relative;z-index:1;">'
            + st.session_state.outcome_icon + " " + st.session_state.outcome_label +
            " — Mutaxassis xulosasi</div>"
            '<div class="ai-text">' + st.session_state.ai_advice + '</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        col_r1, col_r2, col_r3 = st.columns([1,1,1])
        with col_r2:
            if st.button("🔄 Yangi tavsiya", key="refresh_advice"):
                st.session_state.ai_advice = None
                st.rerun()

    st.markdown(
        '<div class="disclaimer">💡 <strong>Muhim eslatma:</strong> '
        "Ushbu tizim sun'iy intellekt asosida ishlaydi va faqat "
        '<em>yordamchi vosita</em> sifatida mo\'ljallangan. '
        'Aniq tashxis va davolash uchun malakali shifokorga murojaat qilish <strong>shart</strong>.</div>',
        unsafe_allow_html=True,
    )

# ═══════════════════════════════════════════════════════════════
# AI CHAT
# ═══════════════════════════════════════════════════════════════
if st.session_state.pred_done and st.session_state.last_patient:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-hdr"><h3>💬 AI Tibbiy Yordamchi</h3>'
        '<span>Savol-Javob rejimi</span></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="card">'
        '<div style="background:linear-gradient(135deg,#eff6ff,#f0fdf4);border-radius:10px;'
        'padding:10px 14px;margin-bottom:14px;display:flex;align-items:center;gap:8px;">'
        '<span style="font-size:1rem;">🤖</span>'
        '<div>'
        '<div style="font-size:0.75rem;font-weight:700;color:#2563eb;">AI Yordamchi tayyor</div>'
        '<div style="font-size:0.72rem;color:#64748b;margin-top:1px;">'
        "Bemor holati haqida istalgan savolni bering.</div>"
        '</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="chat-wrap">', unsafe_allow_html=True)
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(
                '<div class="chat-label" style="text-align:right;color:#2563eb;">SHIFOKOR</div>'
                '<div class="bubble-user">' + msg["content"] + '</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="chat-label" style="color:#94a3b8;">🤖 AI MUTAXASSIS</div>'
                '<div class="bubble-ai">' + msg["content"] + '</div>',
                unsafe_allow_html=True,
            )
    st.markdown('</div>', unsafe_allow_html=True)

    # Quick questions
    st.markdown(
        '<div style="margin:10px 0 6px;font-size:0.72rem;font-weight:700;color:#94a3b8;'
        'text-transform:uppercase;letter-spacing:0.08em;">Tez savollar</div>',
        unsafe_allow_html=True,
    )
    qq_list = ["Parhez tavsiyalari?", "MELD ball nima?",
               "Qanday testlar kerak?", "Transplantatsiya mezonlari?", "Shoshilinch belgilar?"]
    qq_cols = st.columns(len(qq_list))
    selected_qq = None
    for i, (qcol, qq) in enumerate(zip(qq_cols, qq_list)):
        with qcol:
            if st.button(qq, key="qq_" + str(i)):
                selected_qq = qq

    inp_c, btn_c = st.columns([4, 1])
    with inp_c:
        user_q = st.text_input("Savol", key="chat_input",
                                label_visibility="collapsed",
                                placeholder="Savolingizni yozing...")
    with btn_c:
        send_btn = st.button("📨 Yuborish", key="send_btn")

    st.markdown('</div>', unsafe_allow_html=True)

    question = selected_qq or (user_q.strip() if send_btn and user_q.strip() else None)

    if question:
        if api_ready():
            st.session_state.chat_history.append({"role": "user", "content": question})
            with st.spinner("Javob tayyorlanmoqda..."):
                time.sleep(2)
                reply = call_gemini(build_chat_prompt(
                    st.session_state.last_patient,
                    st.session_state.outcome_label,
                    st.session_state.chat_history[:-1],
                    question,
                ))
            st.session_state.chat_history.append({"role": "assistant", "content": reply})
            st.rerun()
        else:
            st.warning("Chat uchun Gemini API kaliti kerak. uzmeld_app.py fayliga kiriting.")

# ═══════════════════════════════════════════════════════════════
# EMPTY STATE
# ═══════════════════════════════════════════════════════════════
if not submitted and not st.session_state.pred_done:
    st.markdown(
        '<div class="empty-hero">'
        '<div style="font-size:3rem;margin-bottom:16px;">🩺</div>'
        '<div style="font-size:1.3rem;font-weight:700;color:#0f172a;margin-bottom:8px;">'
        "Bashorat natijasi bu yerda ko'rinadi</div>"
        '<div style="font-size:0.88rem;color:#94a3b8;max-width:380px;margin:0 auto;line-height:1.8;">'
        "Chap paneldagi laboratoriya ko'rsatkichlarini kiriting va "
        "<strong style=\"color:#2563eb;\">'Bashoratni ko'rish'</strong> tugmasini bosing.</div>"
        '<div style="margin-top:24px;display:flex;justify-content:center;gap:10px;flex-wrap:wrap;">'
        '<div class="chip" style="background:#dcfce7;color:#14532d;border:1px solid #86efac;">✅ Sog\'lom</div>'
        '<div class="chip" style="background:#fef3c7;color:#78350f;border:1px solid #fde68a;">⚠️ Transplantatsiya</div>'
        '<div class="chip" style="background:#fee2e2;color:#7f1d1d;border:1px solid #fca5a5;">❌ O\'lim xavfi</div>'
        '<div class="chip" style="background:#eff6ff;color:#1d4ed8;border:1px solid #bfdbfe;">📊 MELD ball</div>'
        '</div></div>',
        unsafe_allow_html=True,
    )

# ═══════════════════════════════════════════════════════════════
# FOOTER
# ═══════════════════════════════════════════════════════════════
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    '<div style="background:white;border-radius:12px;padding:12px 22px;'
    'box-shadow:0 1px 3px rgba(0,0,0,0.06);border:1px solid #e2e8f0;'
    'display:flex;justify-content:space-between;align-items:center;">'
    '<div style="font-size:0.72rem;color:#94a3b8;">© 2025 UzMELD · Sirroz Bashorat Tizimi</div>'
    '<div class="chip" style="background:#eff6ff;color:#2563eb;border:1px solid #bfdbfe;font-size:0.68rem;">🤖 AI Powered v1.0</div>'
    '</div>',
    unsafe_allow_html=True,
)