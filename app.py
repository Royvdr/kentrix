import streamlit as st
import pandas as pd
import numpy as np
import PIL.Image
import easyocr
import requests
import re
import joblib
import cv2
from datetime import datetime
import os
from dotenv import load_dotenv
import openai
import json
import concurrent.futures
from ultralytics import YOLO
import plotly.graph_objects as go
import base64
from io import BytesIO
from fpdf import FPDF

st.set_page_config(page_title="Kentrix", layout="centered", initial_sidebar_state="collapsed")

def safe_int(val, default=0):
    if val is None:
        return default
    try:
        return int(val)
    except (ValueError, TypeError):
        return default

def capitalize_first(s):
    if not s:
        return s
    s = str(s).strip()
    return s[0].upper() + s[1:] if len(s) > 0 else s

def format_list_to_string(input_data):
    if isinstance(input_data, list):
        return ", ".join([capitalize_first(str(item)) for item in input_data])
    
    str_data = str(input_data).strip()
    if (str_data.startswith('[') and str_data.endswith(']')) or (str_data.startswith('{') and str_data.endswith('}')):
        try:
            parsed = json.loads(str_data.replace("'", '"'))
            if isinstance(parsed, list):
                return ", ".join([capitalize_first(str(item)) for item in parsed])
        except:
            pass
        
        cleaned = re.sub(r"[\[\]'\"']", "", str_data)
        return ", ".join([capitalize_first(item.strip()) for item in cleaned.split(",") if item.strip()])
        
    return capitalize_first(str_data)

lang_dict = {
    "EN": {
        "title": "<span>KENTRIX</span>",
        "subtitle": "Smart Valuation & Real-Time RDW Insights",
        "mode_single": "Solo Scan",
        "mode_bulk": "Bulk Fleet",
        "upload_prompt": "Upload a photo of a vehicle. For the most accurate valuation, ensure the **license plate** is visible.",
        "seller_notes": "Seller Notes (Optional)",
        "seller_placeholder": "Paste the raw auto listing description here for NLP condition adjustment...",
        "btn_run": "Run AI Appraisal",
        "init_pipeline": "Initializing AI Vision Pipeline...",
        "status_capture": "📸 Capturing image stream...",
        "status_nlp": "🧠 Spinning up NLP text analysis thread...",
        "status_alpr": "🎯 Running Deep Learning ALPR algorithms...",
        "status_complete": "Appraisal Complete!",
        "err_abort": "Appraisal Aborted",
        "err_fail": "🚨 Identification Failed",
        "warn_unreadable": "⚠️ License plate unreadable from photo. Enter it directly below:",
        "market_val": "Market Valuation",
        "list_price": "Original List Price",
        "value_lost": "Value Lost",
        "telemetry_title": "Vehicle Telemetry Databank",
        "body_type": "BODY TYPE",
        "color": "COLOR",
        "weight": "WEIGHT",
        "power": "POWER",
        "fuel_type": "FUEL TYPE",
        "apk": "APK EXPIRY",
        "nap_title": "MILEAGE VERIFICATION",
        "bpm_title": "BRUTO BPM",
        "bpm_sub": "Included in new price",
        "flags_title": "🚨 RDW RED FLAGS DETECTED",
        "nlp_title": "Condition Analysis",
        "nlp_cond": "OVERALL CONDITION:",
        "nlp_flaw": "MAJOR FLAWS:",
        "nlp_perk": "STRONG POINTS:",
        "nlp_mileage": "EXTRACTED MILEAGE:",
        "nlp_mod": "MARKET VALUE MODIFIER:",
        "not_mentioned": "Not mentioned",
        "powered_by": "Powered by:",
        "welcome_sub": "Upload a high-quality photo of a vehicle to begin.<br>For the most accurate market valuation, ensure the <b>license plate</b> is clearly visible.",
        "tab_vision": "📸 AI Vision Scan",
        "tab_manual": "⌨️ Manual Entry (RDW Direct)",
        "manual_title": "Bypass AI & Enter Plate Directly:",
        "manual_placeholder": "e.g. 67-TR-HB or 67TRHB",
        "err_no_photo": "⚠️ Upload a photo before starting the AI Vision Scan.",
        "err_no_plate": "⚠️ Enter a license plate before submitting the Manual Override.",
        "msg_override": "⌨️ Manual Override Active: Target Plate",
        "input_stream": "Input Stream",
        "alpr_target": "ALPR Target Acquired",
        "msg_bypass": "🎯 Bypassing Vision Engine. Routing directly to RDW Telemetry...",
        "err_rdw_db": "RDW Databank Error",
        "err_rdw_fail": "🚨 Identification Failed: The license plate entered does not exist in the RDW database.",
        "msg_ocr": "🔤 OCR Text Parsed:",
        "msg_generating": "✍️ Generating SEO-Optimized Auto-Listing...",
        "strategy_calc_fail": "Calculation Failed",
        "val_engine_error": "Engine Error",
        "val_data_unavail": "Data Unavailable",
        "listing_title": "AI-GENERATED SALES PITCH",
        "ferrari_price": "DREAM ON! 🏎️💨",
        "ferrari_list": "IF YOU HAVE TO ASK...",
        "ferrari_strategy": "Reality Check Protocol",
        "ferrari_red": "Rosso Corsa (Obviously)",
        "ferrari_yellow": "Giallo Modena (Respect.)",
        "ferrari_other": "(Should have bought Red...)",
        "bulk_title": "BULK FLEET PROCESSOR",
        "bulk_desc": "Upload a spreadsheet with license plates to generate a complete inventory list with market valuations and specs.",
        "bulk_upload": "Drag and drop your Inventory CSV or Excel file here",
        "bulk_auto_detect": "✅ Auto-detected Plate Column:",
        "bulk_manual_select": "Select the column containing the License Plates:",
        "bulk_btn": "Process Fleet Inventory",
        "bulk_processing": "Processing vehicle",
        "bulk_done": "Fleet processing complete!",
        "bulk_export": "📥 Download Appraised Fleet (Excel)",
        "bulk_col_err": "Error reading file data",
        "radar_title": "Vehicle Profile",
        "agent_title": "🤖 K.E.N.T. TERMINAL",
        "agent_placeholder": "Ask K.E.N.T. anything about specs, history, or market positions...",
        "pdf_title": "K E N T R I X   A U T O M O T I V E   R E P O R T",
        "pdf_sec1": "1. Vehicle information",
        "pdf_brand": "Brand & model",
        "pdf_plate": "License plate",
        "pdf_fuel": "Fuel type",
        "pdf_power": "Power output",
        "pdf_body": "Body configuration",
        "pdf_color": "Exterior color",
        "pdf_sec2": "2. Valuation",
        "pdf_list": "Original list price",
        "pdf_base": "Baseline market value",
        "pdf_adj": "Adjusted market value",
        "pdf_sec3": "3. Condition",
        "pdf_cond": "Vehicle Condition",
        "pdf_mileage": "Extracted mileage",
        "pdf_flaw": "Identified flaws / damages",
        "pdf_perk": "Premium strong points",
        "pdf_btn": "📥 DOWNLOAD VALUATION DOSSIER (PDF)",
        "pdf_filename": "Kentrix_Valuation_Dossier",
        "blueprint_title": "TELEMETRY DIAGNOSTIC BLUEPRINT"
    },
    "NL": {
        "title": "<span>KENTRIX</span>",
        "subtitle": "Slimme Taxatie & Directe RDW Inzichten",
        "mode_single": "Enkel Object",
        "mode_bulk": "Hele Partij",
        "upload_prompt": "Upload een foto van een voertuig. Zorg ervoor dat het **kenteken** zichtbaar is voor de meest nauwkeurige taxatie.",
        "seller_notes": "Opmerkingen Verkoper (Optioneel)",
        "seller_placeholder": "Plak hier de originele advertentietekst voor NLP conditie-analyse...",
        "btn_run": "Start AI Taxatie",
        "init_pipeline": "AI Vision Pipeline Initialiseren...",
        "status_capture": "📸 Beeldstroom vastleggen...",
        "status_nlp": "🧠 NLP tekst-analyse thread opstarten...",
        "status_alpr": "🎯 Deep Learning ALPR algoritmes verrichten...",
        "status_complete": "Taxatie Voltooid!",
        "err_abort": "Taxatie Afgebroken",
        "err_fail": "🚨 Identificatie Mislukt",
        "warn_unreadable": "⚠️ Kenteken onleesbaar op de foto. Voer het hieronder direct in:",
        "market_val": "Marktwaarde",
        "list_price": "Nieuwprijs",
        "value_lost": "Waardeverlies",
        "telemetry_title": "Voertuig Telemetrie Databank",
        "body_type": "CARROSSERIE",
        "color": "KLEUR",
        "weight": "GEWICHT",
        "power": "VERMOGEN",
        "fuel_type": "BRANDSTOF",
        "apk": "APK VERVALDATUM",
        "nap_title": "KILOMETERSTAND (NAP)",
        "bpm_title": "BRUTO BPM",
        "bpm_sub": "Inbegrepen in nieuwprijs",
        "flags_title": "🚨 RDW RED FLAGS GEDETECTEERD",
        "nlp_title": "Conditie Analyse",
        "nlp_cond": "ALGEHELE STAAT:",
        "nlp_flaw": "BELANGRIJKSTE GEBREKEN:",
        "nlp_perk": "STERKE PUNTEN:",
        "nlp_mileage": "GEËXTRAHEERDE KILOMETERS:",
        "nlp_mod": "MARKTWAARDE MODIFIER:",
        "not_mentioned": "Niet vermeld",
        "powered_by": "Aangedreven door:",
        "welcome_sub": "Upload een hoge kwaliteit foto van een voertuig om te beginnen.<br>Zorg ervoor dat het <b>kenteken</b> duidelijk zichtbaar is voor de beste taxatie.",
        "tab_vision": "📸 AI Vision Scan",
        "tab_manual": "⌨️ Handmatige Invoer (RDW Direct)",
        "manual_title": "Omzeil AI & Voer Kenteken Direct In:",
        "manual_placeholder": "bijv. 67-TR-HB of 67TRHB",
        "err_no_photo": "⚠️ Upload een foto voordat u de AI Vision Scan start.",
        "err_no_plate": "⚠️ Voer een kenteken in voordat u de Handmatige Invoer bevestigt.",
        "msg_override": "⌨️ Manual Override Active: Target Plate",
        "input_stream": "Input Stream",
        "alpr_target": "ALPR Doelwit Vastgesteld",
        "msg_bypass": "🎯 Vision Engine Omzeild. Directe verbinding met RDW Telemetrie...",
        "err_rdw_db": "RDW Databank Fout",
        "err_rdw_fail": "🚨 Identificatie Mislukt: Het ingevoerde kenteken bestaat niet in de RDW database.",
        "msg_ocr": "🔤 OCR Text Gelezen:",
        "msg_generating": "✍️ SEO-Geoptimaliseerde Verkooptekst Genereren...",
        "strategy_calc_fail": "Berekening Mislukt",
        "val_engine_error": "Systeemfout",
        "val_data_unavail": "Data Niet Beschikbaar",
        "listing_title": "AI-GEGENEREERDE VERKOOPTEKST",
        "ferrari_price": "BLIJF DROMEN! 🏎️💨",
        "ferrari_list": "ALS JE ERNAAR MOET VRAGEN...",
        "ferrari_strategy": "Realiteitscheck Protocol",
        "ferrari_red": "Rosso Corsa (Uiteraard)",
        "ferrari_yellow": "Giallo Modena (Respect.)",
        "ferrari_other": "(Had rood moeten kopen...)",
        "bulk_title": "WAGENPARK BULK PROCESSOR",
        "bulk_desc": "Upload een spreadsheet met kentekens om een volledige voorraadlijst te genereren met marktwaardes i.c.m. technische specificaties.",
        "bulk_upload": "Sleep uw Voorraad CSV of Excel bestand hierheen",
        "bulk_auto_detect": "✅ Automatisch gedetecteerde kenteken-kolom:",
        "bulk_manual_select": "Selecteer de kolom die de kentekens bevat:",
        "bulk_btn": "Verwerk Wagenpark Voorraad",
        "bulk_processing": "Verwerken voertuig",
        "bulk_done": "Wagenpark verwerking voltooid!",
        "bulk_export": "📥 Download Getaxeerd Wagenpark (Excel)",
        "bulk_col_err": "Fout bij het inlezen van bestand",
        "radar_title": "Voertuigprofiel",
        "agent_title": "🤖 K.E.N.T. TERMINAL",
        "agent_placeholder": "Vraag K.E.N.T. iets over de RDW data, waardes of afschrijvingen...",
        "pdf_title": "K E N T R I X   W A A R D E R A P P O R T",
        "pdf_sec1": "1. Voertuiginformatie",
        "pdf_brand": "Merk & model",
        "pdf_plate": "Kenteken",
        "pdf_fuel": "Brandstof",
        "pdf_power": "Vermogen",
        "pdf_body": "Carrosserie",
        "pdf_color": "Kleur",
        "pdf_sec2": "2. Waardebepaling",
        "pdf_list": "Nieuwprijs",
        "pdf_base": "Basis marktwaarde",
        "pdf_adj": "Gecorrigeerde waarde",
        "pdf_sec3": "3. Conditie",
        "pdf_cond": "Staat van het voertuig",
        "pdf_mileage": "Geextraheerde kilometerstand",
        "pdf_flaw": "Vastgestelde gebreken",
        "pdf_perk": "Sterke punten",
        "pdf_btn": "📥 DOWNLOAD WAARDERAPPORT (PDF)",
        "pdf_filename": "Kentrix_Waarderapport",
        "blueprint_title": "DIAGNOSTISCHE TELEMETRIE BLAUWDRUK"
    }
}

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Syncopate:wght@700&family=Inter:wght@300;400;600&display=swap');
    
    html, body, [class*="css"], .stText, p, label { font-family: 'Inter', sans-serif !important; }
    h1, h2, h4, [data-testid="stMarkdownContainer"] h2, .premium-title { font-family: 'Syncopate', sans-serif !important; text-transform: uppercase !important; letter-spacing: 1px !important; font-weight: 700 !important; }
    
    .stApp { background-color: #020604; background-image: radial-gradient(circle at 50% 0%, rgba(0, 230, 118, 0.15) 0%, transparent 60%), linear-gradient(rgba(0, 230, 118, 0.07) 1px, transparent 1px), linear-gradient(90deg, rgba(0, 230, 118, 0.07) 1px, transparent 1px); background-size: 100% 100%, 30px 30px, 30px 30px; color: #e2e8f0; }
    
    #MainMenu, footer {visibility: hidden;}
    header { background: transparent !important; }
    
    @keyframes alpr-scan {
        0% { top: 0%; opacity: 0; }
        10% { opacity: 1; }
        90% { opacity: 1; }
        100% { top: 96%; opacity: 0; }
    }
    
    /* RIGID GEOMETRIC HIT-BOX MATRIX OVERLAY FOR THE TOP-LEFT CORNER CAPSULED TERMINAL */
    div[class*="collapsedControl"],
    div[data-testid*="collapsedControl"],
    [data-testid*="collapsedControl"] {
        display: block !important;
        width: 110px !important;
        height: 34px !important;
        position: fixed !important;
        top: 12px !important;
        left: 12px !important;
        right: auto !important;
        bottom: auto !important;
        z-index: 999999 !important;
        background: transparent !important;
    }
    
    /* Force total structural click-horizon parity down into the framework node button */
    div[class*="collapsedControl"] button,
    div[data-testid*="collapsedControl"] button,
    button[class*="CollapseButton"],
    button[data-testid*="CollapseButton"] {
        opacity: 0 !important;
        width: 110px !important;
        height: 34px !important;
        min-width: 110px !important;
        max-width: 110px !important;
        background: transparent !important;
        border: none !important;
        cursor: pointer !important;
        font-size: 0px !important;
        line-height: 0 !important;
        position: absolute !important;
        top: 0 !important;
        left: 0 !important;
        display: block !important;
    }
    
    div[class*="collapsedControl"] button svg,
    div[data-testid*="collapsedControl"] button svg,
    button[class*="CollapseButton"] svg {
        display: none !important;
    }
    
    /* Premium Floating Capsule Node - Complete 110px Interface Area Layout Placement */
    .kentrix-fixed-launcher {
        position: fixed !important;
        top: 12px !important;
        left: 12px !important;
        width: 110px !important;
        height: 34px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        background: rgba(4, 12, 8, 0.6) !important;
        border: 1px solid rgba(0, 245, 255, 0.3) !important;
        border-radius: 4px !important;
        z-index: 999990 !important;
        pointer-events: none !important; 
        transition: all 0.3s ease !important;
    }
    
    .kentrix-fixed-launcher.kentrix-hover-active {
        border-color: #00ff87 !important;
        box-shadow: 0 0 15px rgba(0, 255, 135, 0.35) !important;
        background: rgba(4, 20, 12, 0.85) !important;
        transform: scale(1.02);
    }
    
    .kentrix-pulse-indicator {
        width: 8px;
        height: 8px;
        background-color: #00ff87;
        border-radius: 50%;
        margin-right: 8px;
        box-shadow: 0 0 8px #00ff87;
        animation: inline-pulse 2s infinite;
    }
    
    @keyframes inline-pulse {
        0% { transform: scale(0.9); opacity: 0.6; }
        50% { transform: scale(1.1); opacity: 1; box-shadow: 0 0 12px #00ff87; }
        100% { transform: scale(0.9); opacity: 0.6; }
    }
    
    div[data-testid="stChatInput"] { 
        border: 2px solid #00f5ff !important; 
        background-color: #040c09 !important; 
        border-radius: 8px !important;
        box-shadow: 0 0 15px rgba(0, 245, 255, 0.25) !important;
    }
    div[data-testid="stChatInput"] div, div[data-testid="stChatInput"] textarea { 
        border: none !important; 
        box-shadow: none !important; 
        outline: none !important;
        color: #e2e8f0 !important;
    }
    div[data-testid="stChatInput"]:focus-within {
        border: 2px solid #00f5ff !important;
        box-shadow: 0 0 20px rgba(0, 245, 255, 0.6) !important;
    }
    button[data-testid="stChatInputSubmitButton"] { background: transparent !important; border: none !important; }
    button[data-testid="stChatInputSubmitButton"] svg { fill: #00f5ff !important; color: #00f5ff !important; width: 24px !important; height: 24px !important; transition: all 0.2s ease !important; }
    button[data-testid="stChatInputSubmitButton"]:hover svg { filter: drop-shadow(0px 0px 8px #00f5ff) !important; transform: scale(1.1) !important; }
    
    .amber-header h3, .seller-header h3 { 
        color: #00e676 !important; 
        font-family: 'Syncopate', sans-serif !important; 
        font-size: 1.15rem !important; 
        text-transform: uppercase !important; 
        letter-spacing: 2px !important; 
        font-weight: 700 !important; 
        margin-top: 35px !important; 
        margin-bottom: 15px !important;
        text-shadow: 0 0 12px rgba(0, 230, 118, 0.4) !important;
    }
    
    .premium-title { text-align: center; font-size: 2.8rem !important; font-weight: 700; margin-top: 0.5rem; margin-bottom: 0px !important; padding-bottom: 0px !important; background: linear-gradient(135deg, #ffffff 0%, #94a3b8 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    .premium-title span { background: linear-gradient(135deg, #00ff87 0%, #00994d 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; text-shadow: 0 0 30px rgba(0, 255, 135, 0.4); }
    .premium-subtitle { text-align: center; font-family: 'Inter', sans-serif !important; color: #00e676; font-size: 0.95rem; font-weight: 600; letter-spacing: 3px; text-transform: uppercase; opacity: 0.8; margin-top: 5px; margin-bottom: 1.5rem; }
    
    div[data-testid="stRadio"] { display: flex; flex-direction: column; align-items: center; width: 100% !important; margin: 0 auto; }
    div[data-testid="stRadio"] > label { display: none !important; }
    div[role="radiogroup"] { background: rgba(6, 13, 9, 0.5); border: 1px solid rgba(0, 230, 118, 0.12); border-radius: 4px !important; padding: 6px 16px; display: inline-flex !important; flex-direction: row !important; gap: 20px; justify-content: center; width: auto !important; }
    div[role="radiogroup"] label p { color: #94a3b8 !important; font-family: 'Syncopate', sans-serif !important; font-size: 0.68rem !important; font-weight: 700 !important; margin: 0; letter-spacing: 1px; white-space: nowrap !important; }
    div[role="radiogroup"] label:hover p { color: #00e676 !important; text-shadow: 0 0 10px rgba(0, 230, 118, 0.4); }
    
    .stButton>button, div[data-testid="stFormSubmitButton"] > button { background: rgba(0, 230, 118, 0.03) !important; color: #00e676 !important; border: 1px solid #00e676 !important; border-radius: 2px !important; height: 3.5em !important; font-family: 'Syncopate', sans-serif !important; font-size: 0.9rem !important; letter-spacing: 3px !important; text-transform: uppercase !important; transition: all 0.3s ease !important; box-shadow: 0 0 12px rgba(0, 230, 118, 0.15) !important; width: 100% !important; }
    .stButton>button:hover, div[data-testid="stFormSubmitButton"] > button:hover { background: #00e676 !important; color: #020302 !important; box-shadow: 0 0 30px rgba(0, 230, 118, 0.6) !important; border-color: #00e676 !important; transform: translateY(-2px); }
    
    .glass-card { background: rgba(6, 13, 9, 0.7); backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px); border: 1px solid rgba(0, 230, 118, 0.1); border-radius: 4px; padding: 24px; position: relative; box-shadow: 0 10px 40px rgba(0, 0, 0, 0.9); }
    .glass-card::before { content: ''; position: absolute; top: 0; left: 0; width: 100%; height: 2px; background: linear-gradient(90deg, transparent, #00e676, transparent); }
    
    div[data-testid="stPlotlyChart"] {
        background: rgba(6, 13, 9, 0.5) !important;
        backdrop-filter: blur(16px) !important;
        -webkit-backdrop-filter: blur(16px) !important;
        border: 1px solid rgba(0, 230, 118, 0.1) !important;
        border-left: 3px solid #00e676 !important;
        border-radius: 4px !important;
        padding: 24px !important;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.9) !important;
        position: relative !important;
        margin-top: 25px !important;
        margin-bottom: 25px !important;
    }
    div[data-testid="stPlotlyChart"]::before {
        content: '';
        position: absolute;
        top: 0; left: 0; width: 100%; height: 2px;
        background: linear-gradient(90deg, transparent, #00e676, transparent);
    }

    /* SYSTEM MATRIX UPDATE: STRIP KINEMATIC COGNITION PHYSICS FROM DIVIDER LINES UNIFORMLY */
    div[data-testid="stDivider"], div[data-testid="stDivider"] *, hr {
        transform: none !important;
        box-shadow: none !important;
        transition: none !important;
    }
    div[data-testid="stDivider"] hr {
        border-color: rgba(0, 230, 118, 0.2) !important;
    }

    .price-text { color: #00e676; font-family: 'Syncopate', sans-serif !important; font-size: 2.2rem; font-weight: 700; margin: 5px 0; text-shadow: 0 0 25px rgba(0, 230, 118, 0.3); }
    .sub-text { color: #00e676; text-transform: uppercase; font-size: 0.75rem; font-weight: 600; letter-spacing: 2px; margin: 0; opacity: 0.7; }
    .welcome-dash { text-align: center; padding: 35px 20px; background: rgba(0, 230, 118, 0.02); border: 1px solid rgba(0, 230, 118, 0.1); border-left: 3px solid #00e676; margin-top: 15px; margin-bottom: 25px; }
    [data-testid="stDataFrame"] { background: rgba(0, 230, 118, 0.02); border-radius: 4px; border: 1px solid rgba(0, 230, 118, 0.2); }

    /* CSS KINEMATIC HOVER PHYSICS & TRANSITION MATRIX */
    .glass-card, div[data-testid="stPlotlyChart"], .stButton>button, div[data-testid="stFormSubmitButton"] > button, div[role="radiogroup"] label {
        transition: transform 0.4s cubic-bezier(0.16, 1, 0.3, 1), 
                    border-color 0.4s cubic-bezier(0.16, 1, 0.3, 1), 
                    box-shadow 0.4s cubic-bezier(0.16, 1, 0.3, 1), 
                    background-color 0.3s ease !important;
    }
    
    .glass-card:hover, div[data-testid="stPlotlyChart"]:hover {
        transform: translateY(-4px) scale(1.01);
        border-color: #00f5ff !important;
        box-shadow: 0 20px 50px rgba(0, 245, 255, 0.18), 0 0 30px rgba(0, 230, 118, 0.05) !important;
    }

    div[role="radiogroup"] label:hover { transform: translateY(-1px); }

    /* PREMIUM DARK PULSING SKELETON INFRASTRUCTURE */
    @keyframes skeleton-shimmer {
        0% { background-color: rgba(6, 13, 9, 0.6); border-color: rgba(0, 230, 118, 0.08); box-shadow: none; }
        50% { background-color: rgba(255, 255, 255, 0.04); border-color: rgba(255, 255, 255, 0.25); box-shadow: 0 0 20px rgba(255, 255, 255, 0.05); }
        100% { background-color: rgba(6, 13, 9, 0.6); border-color: rgba(0, 230, 118, 0.08); box-shadow: none; }
    }

    .skeleton-node {
        animation: skeleton-shimmer 1.8s infinite ease-in-out;
        border-radius: 4px;
        border: 1px solid rgba(0, 230, 118, 0.08);
        position: relative;
        overflow: hidden;
    }
    
    .skeleton-node::after {
        content: "";
        position: absolute;
        top: 0; right: 0; bottom: 0; left: 0;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.02), transparent);
        transform: translateX(-100%);
        animation: shimmer-sweep 2.5s infinite;
    }
    </style>

    <div class="kentrix-fixed-launcher">
        <div class="kentrix-pulse-indicator"></div>
        <span style="font-family:'Syncopate', sans-serif; font-size:0.65rem; font-weight:700; color:#00f5ff; letter-spacing:1px;">K.E.N.T.</span>
    </div>

    <script>
    const syncLauncherHoverStates = () => {
        const nativeControl = document.querySelector('button[class*="CollapseButton"], div[class*="collapsedControl"] button');
        const visualNode = document.querySelector('.kentrix-fixed-launcher');
        if (nativeControl && visualNode) {
            nativeControl.style.setProperty('width', '110px', 'important');
            nativeControl.style.setProperty('min-width', '110px', 'important');
            nativeControl.style.setProperty('max-width', '110px', 'important');
            nativeControl.style.setProperty('height', '34px', 'important');
            
            if (!nativeControl.hasAttribute('data-hover-monitored')) {
                nativeControl.setAttribute('data-hover-monitored', 'true');
                nativeControl.addEventListener('mouseenter', () => visualNode.classList.add('kentrix-hover-active'));
                nativeControl.addEventListener('mouseleave', () => visualNode.classList.remove('kentrix-hover-active'));
            }
        }
    };
    setInterval(syncLauncherHoverStates, 250);
    </script>
""", unsafe_allow_html=True)

if 'active_lang' not in st.session_state: st.session_state['active_lang'] = "NL"
if 'app_mode_idx' not in st.session_state: st.session_state['app_mode_idx'] = 0
if 'car_data' not in st.session_state: st.session_state['car_data'] = None
if 'inline_fallback' not in st.session_state: st.session_state['inline_fallback'] = ""
if 'chat_history' not in st.session_state: st.session_state['chat_history'] = []
if 'seller_notes_val' not in st.session_state: st.session_state['seller_notes_val'] = ""
if 'run_sim_trigger' not in st.session_state: st.session_state['run_sim_trigger'] = False
if 'original_scan_val' not in st.session_state: st.session_state['original_scan_val'] = 0.0
if 'agent_cleared_zones' not in st.session_state: st.session_state['agent_cleared_zones'] = []
if 'agent_mileage_override' not in st.session_state: st.session_state['agent_mileage_override'] = None

t = lang_dict[st.session_state['active_lang']]

load_dotenv()
try: client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
except: client = None

with st.sidebar:
    st.markdown(f"<h3 style='color:#00f5ff; font-family:\"Syncopate\", sans-serif; font-size:1.15rem; border-bottom:1px solid rgba(0,245,255,0.2); padding-bottom:10px; margin-bottom:15px; font-weight:700;'>{t['agent_title']}</h3>", unsafe_allow_html=True)
    
    for msg in st.session_state.get('chat_history', []):
        with st.chat_message(msg["role"]):
            st.markdown(f"<span style='font-size:0.95rem; color:#e2e8f0;'>{msg['content']}</span>", unsafe_allow_html=True)
            
    if user_query := st.chat_input(t['agent_placeholder']):
        with st.chat_message("user"): st.markdown(user_query)
        st.session_state['chat_history'].append({"role": "user", "content": user_query})
        
        current_data = st.session_state.get('car_data')
        current_notes = st.session_state.get('seller_notes_val', '')
        
        target_lang_str = "Dutch (Nederlands)" if st.session_state['active_lang'] == "NL" else "English"
        closing_affirmation = "Ik heb uw simulatie-aanvragen direct op het scherm gevisualiseerd." if st.session_state['active_lang'] == "NL" else "I visualized your questions on-screen for you to see."
        
        context_prompt = (
            "You are K.E.N.T., the elite expert automotive navigation terminal agent. "
            f"Active vehicle specifications dataset: {current_data if current_data else 'No active telemetry scanned.'}. "
            f"Active condition description notes: '{current_notes}'. "
            f"SYSTEM WIDE MANDATE: You MUST speak, explain, and write 100% exclusively in the language specified: {target_lang_str}. Never reply in any other language. "
            "You possess command-level authority over the dashboard data. When the user requests a simulation (e.g., 'What if...'), "
            "write an extensive, detailed analytical market report in chat. Thoroughly explain why fixing blemishes raises values "
            "and why higher mileage causes price drops. "
            f"At the absolute final line of your text response, you MUST append this sentence verbatim: '{closing_affirmation}' "
            "Directly below your text response, append an explicit command payload wrapped in '|||' tokens: "
            "|||{\"action\": \"update_notes\", \"text\": \"Write a completely clean description string detailing ONLY the updated state factors (e.g., 'Rear bumper is repaired.' or 'All tires damaged. Mileage is 140230 km.') matching the target language perfectly. CRITICAL OVERRIDE: If a blemish was fixed or repaired, do NOT mention the old scratch or damage in this text field. Never write conversational preambles or prefixes here.\", \"clear_zones\": [], \"mileage\": 130192}|||. "
            "In the 'clear_zones' array list, add keywords like 'front', 'rear', 'left', 'right', 'windshield', 'wheels', 'bumper' ONLY if the user simulates fixing or replacing a part. "
            "If they simulate damage or worn out parts, keep the clear_zones list completely empty []. "
            "If they change mileage, update the 'mileage' key value as an integer. If no parameters change, leave those JSON arrays empty."
        )
        
        if client:
            try:
                res_obj = client.chat.completions.create(
                    model="gpt-3.5-turbo", 
                    messages=[{"role": "system", "content": context_prompt}, *st.session_state['chat_history']], 
                    temperature=0.3
                )
                ans = res_obj.choices[0].message.content
                
                if "|||" in ans:
                    parts = ans.split("|||")
                    ans = parts[0].strip()
                    try:
                        action_data = json.loads(parts[1].strip())
                        if action_data.get("action") == "update_notes":
                            raw_text_payload = action_data.get("text", "")
                            sanitized_text_payload = re.sub(r'(?i)^.*(summary|text|description|notes|payload|summary:):\s*', '', raw_text_payload)
                            st.session_state['seller_notes_val'] = sanitized_text_payload.strip()
                            st.session_state['agent_cleared_zones'] = action_data.get("clear_zones", [])
                            if "mileage" in action_data:
                                st.session_state['agent_mileage_override'] = action_data["mileage"]
                            st.session_state['run_sim_trigger'] = True
                            if current_data and current_data.get('detected_kenteken'):
                                st.session_state['inline_fallback'] = current_data.get('detected_kenteken')
                    except:
                        pass
            except: ans = "⚠️ Telemetry timeout error."
        else: ans = "❌ System environment failure."
        
        with st.chat_message("assistant"): st.markdown(ans)
        st.session_state['chat_history'].append({"role": "assistant", "content": ans})
        if st.session_state.get('run_sim_trigger'):
            st.rerun()

# --- TOP HEADER RESCALED IMAGE IMPLEMENTATION LOGIC CORE ---
logo_base64 = ""
logo_filename = "kentrix_logo.png"

if os.path.exists(logo_filename):
    with open(logo_filename, "rb") as image_file:
        logo_base64 = base64.b64encode(image_file.read()).decode()

# ASSIMILATE SYSTEM LOGO SPECIFICATION ASSET FOR THE AI SALES PITCH PANEL
kent_base64 = ""
kent_filename = "kent.png"

if os.path.exists(kent_filename):
    with open(kent_filename, "rb") as image_file:
        kent_base64 = base64.b64encode(image_file.read()).decode()

if logo_base64:
    st.markdown(f"""
    <div style="text-align: center; margin-top: 15px; margin-bottom: 10px; width: 100%;">
    <img src="data:image/png;base64,{logo_base64}" 
         width="185" 
         style="margin: 0 auto; display: block; margin-bottom: 15px; mix-blend-mode: screen; filter: drop-shadow(0px 0px 30px rgba(0, 255, 135, 0.45));" />
    <h1 class="premium-title">{t['title']}</h1>
    <p class="premium-subtitle">{t['subtitle']}</p>
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown(f"""
    <div style="text-align: center; margin-top: 15px; margin-bottom: 10px; width: 100%;">
    <img src="data:image/png;base64,{kent_base64}" width="80" style="mix-blend-mode: screen; margin-bottom:10px; filter: drop-shadow(0 0 20px #00ff87);" />
    <h1 class="premium-title">{t['title']}</h1>
    <p class="premium-subtitle"></p>
    </div>
    """, unsafe_allow_html=True)

nav_space_col, lang_block_col, mode_block_col = st.columns([0.5, 1.8, 3.5])
with lang_block_col:
    lang_opts = ["NL", "EN"]
    default_lang_idx = lang_opts.index(st.session_state['active_lang'])
    chosen_lang = st.radio("Language", lang_opts, index=default_lang_idx, horizontal=True, key="lang_toggle_widget")
    if chosen_lang != st.session_state['active_lang']:
        st.session_state['active_lang'] = chosen_lang
        st.rerun()

with mode_block_col:
    mode_opts = [lang_dict[st.session_state['active_lang']]['mode_single'], lang_dict[st.session_state['active_lang']]['mode_bulk']]
    chosen_mode_str = st.radio("Mode", mode_opts, index=st.session_state['app_mode_idx'], horizontal=True, key="mode_toggle_widget")
    new_mode_idx = mode_opts.index(chosen_mode_str)
    if new_mode_idx != st.session_state['app_mode_idx']:
        st.session_state['app_mode_idx'] = new_mode_idx
        st.rerun()

if not st.session_state.get('car_data'):
    st.markdown(f"<div class='welcome-dash'><p style='margin: 0; color: #94a3b8; font-size: 0.95rem; line-height: 1.5;'>{t['welcome_sub']}</p></div>", unsafe_allow_html=True)

@st.cache_resource
def load_resources():
    df = pd.read_csv("rdw_market_data.csv")
    df['datum_eerste_toelating'] = df['datum_eerste_toelating'].astype(str)
    df['year'] = pd.to_datetime(df['datum_eerste_toelating'], format='%Y%m%d', errors='coerce').dt.year
    df['age'] = 2026 - df['year']
    df['merk_clean'] = df['merk'].str.strip().str.upper()
    return df, easyocr.Reader(['en'], gpu=False), joblib.load('xgboost_pricing_model.pkl'), joblib.load('brand_encoder.pkl'), YOLO('plate_model.pt')

df_market, ocr_reader, xgb_model, brand_encoder, plate_net = load_resources()

def get_live_rdw_data(kenteken):
    res = requests.get(f"https://opendata.rdw.nl/resource/m9d7-ebf2.json?kenteken={kenteken}")
    return res.json()[0] if res.status_code == 200 and len(res.json()) > 0 else None

def get_live_fuel_data(kenteken):
    res = requests.get(f"https://opendata.rdw.nl/resource/8ys7-d773.json?kenteken={kenteken}")
    return res.json() if res.status_code == 200 and len(res.json()) > 0 else None

def extract_vehicle_condition(seller_text, current_lang):
    if not client or not seller_text.strip(): return {"condition_category": "Goed" if current_lang == "NL" else "Good", "severity_score": 5, "key_flaw": lang_dict[current_lang]['not_mentioned'], "best_feature": lang_dict[current_lang]['not_mentioned'], "kilometerstand": 0}
    sys_prompt = (
        "You are an expert automotive data extraction AI. Respond ONLY in a valid JSON object. "
        f"Translate 'condition_category' to {'Dutch' if current_lang == 'NL' else 'English'}. "
        "Analyze the text for vehicle condition specifications. You must find ALL positive operational, structural, or maintenance parameters "
        "(e.g., 'motor draait erg goed', 'voorbanden zijn nieuw', 'loopt uitstekend', 'nieuwe distributieriem', 'new back bumper') and map them concatenated as a comprehensive combined summary or list under 'best_feature'. "
        "Do not leave 'best_feature' empty if any positive traits are written. "
        "Look for any mentions of vehicle mileage / kilometerstand written in various formats (e.g., '121986', '121.986 km', '121k km', 'mileage: 150000') and extract it strictly as a clean base-10 integer into the 'kilometerstand' key. "
        "Ensure 'key_flaw' captures ALL identified structural, mechanical, or cosmetic damages combined into a single clear summary or list. "
        "CRITICAL FOR REPAIRS: If a part is specifically mentioned as replaced, new, fixed, repaired, or fixed (e.g., 'new back bumper', 'replaced bumper', 'repaired bumper'), do NOT count it as a flaw or damage inside 'key_flaw'. Keys: 'condition_category', 'severity_score' (1-10), 'key_flaw', 'best_feature', 'kilometerstand' (Integer)."
    )
    try: return json.loads(client.chat.completions.create(model="gpt-3.5-turbo", response_format={"type": "json_object"}, messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": seller_text}], temperature=0.1).choices[0].message.content)
    except: return {"condition_category": "Goed" if current_lang == "NL" else "Good", "severity_score": 5, "key_flaw": lang_dict[current_lang]['not_mentioned'], "best_feature": lang_dict[current_lang]['not_mentioned'], "kilometerstand": 0}

def get_car_persona(cat_price, age, pk):
    lux = (min(cat_price / 100000, 1.0) * 0.5) + (max(1.0 - (age / 20), 0) * 0.2) + (min(pk / 300, 1.0) * 0.3)
    return "Performance and Luxury-Oriented." if pk > 250 or lux > 0.5 else "Balanced and Professional." if lux > 0.2 else "Practical and Budget-Conscious."

def generate_auto_listing(brand, model, nlp, price, apk, color, persona, km_display):
    if not client or not nlp: return "❌ Error: AI Generator requires valid NLP data."
    cond, flaw, lang_inst = nlp.get('condition_category', 'Goed'), nlp.get('key_flaw', ''), "Schrijf in professioneel Nederlands." if st.session_state['active_lang'] == "NL" else "Write in professional English."
    p2 = f'- Paragraph 2: State condition is {cond}. Mention flaws: "{flaw}".' if flaw.lower() not in ["niet vermeld", "not mentioned", "geen bijzonderheden", "none"] else f'- Paragraph 2: State condition is {cond}. Emphasize exceptionally well cared for.'
    p3 = f'- Paragraph 3: Note the exact vehicle mileage is {km_display}. APK until {apk}. Price on request.' if "N/A" in str(price) else f'- Paragraph 3: Note the exact vehicle mileage is {km_display}. APK until {apk}. Market value {price}. Call to action.'
    try: return client.chat.completions.create(model="gpt-3.5-turbo", messages=[{"role": "system", "content": f"Write a polished 3-paragraph sales pitch. Tone: {persona}. {lang_inst}\n- Paragraph 1: Introduce {brand} {model}, {color}, strong points: '{nlp.get('best_feature', '')}'.\n{p2}\n{p3}"}], temperature=0.2).choices[0].message.content
    except: return "⚠️ AI Pitch generator unavailable."

def isolate_dutch_plate(img_pil):
    res = plate_net(img_pil)
    if len(res[0].boxes) > 0:
        x1, y1, x2, y2 = map(int, res[0].boxes.xyxy[0].cpu().numpy())
        return np.array(img_pil.convert('RGB'))[y1:y2, x1:x2]
    return None

def handle_fallback(): st.session_state['inline_fallback'] = st.session_state.get('fallback_plate_input', '')

def process_bulk_row(clean_plate):
    with concurrent.futures.ThreadPoolExecutor() as executor:
        live_rdw = executor.submit(get_live_rdw_data, clean_plate).result()
        live_fuel_list = executor.submit(get_live_fuel_data, clean_plate).result()
    if not live_rdw: return {"Kenteken": clean_plate, "Status": "Not Found", "Merk": "N/A", "Model": "N/A", "Bouwjaar": "N/A", "Nieuwprijs": "N/A", "Marktwaarde": "N/A"}
    target_brand, toelating = live_rdw.get('merk', '').strip().upper(), live_rdw.get('datum_eerste_toelating', '')
    car_age, base_model = 2026 - int(str(toelating)[:4]) if toelating else 0, live_rdw.get('handelsbenaming', 'Unknown').strip()
    
    kw_power, fuel_type_display = '0', "Benzine"
    if live_fuel_list and isinstance(live_fuel_list, list):
        for row in live_fuel_list:
            if str(row.get('brandstof_omschrijving', '')).strip().upper() in ["BENZINE", "DIESEL", "ELEKTRICITEIT", "LPG", "WATERSTOF"]:
                fuel_type_display = str(row.get('brandstof_omschrijving', '')).strip().capitalize()
                max_kw = max(float(re.sub(r'[^0-9.]', '', str(row.get('netto_maximum_vermogen_voertuig', '0'))) or '0'), float(re.sub(r'[^0-9.]', '', str(row.get('maximaal_constructievermogen_kw', '0'))) or '0'))
                if max_kw > float(kw_power): kw_power = str(max_kw)
    clean_kw = re.sub(r'[^0-9.]', '', str(kw_power))
    pk_display = f"{int(float(clean_kw) * 1.35962)} PK" if clean_kw and float(clean_kw) > 0 else f"{int(int(live_rdw.get('cilinderinhoud', '0')) * 0.065)} PK" if str(live_rdw.get('cilinderinhoud', '')).isdigit() else "N/A"

    catalog_price = float(live_rdw.get('catalogusprijs', 0))
    if catalog_price == 0:
        bmd = df_market[(df_market['merk_clean'] == target_brand) & (df_market['handelsbenaming'].astype(str).str.contains(base_model.split()[0] if base_model else "", case=False, na=False))]
        if not bmd.empty and pd.notna(bmd['catalogusprijs'].median()): catalog_price = float(bmd['catalogusprijs'].median())
        else:
            bdf = df_market[df_market['merk_clean'] == target_brand]
            if not bdf.empty and pd.notna(bdf['catalogusprijs'].median()): catalog_price = float(bdf['catalogusprijs'].median())

    estimated_value, status_text = 0, "OK"
    if catalog_price > 0:
        try:
            if hasattr(brand_encoder, 'classes_') and target_brand in brand_encoder.classes_:
                estimated_value = xgb_model.predict(pd.DataFrame({'merk_encoded': [brand_encoder.transform([target_brand])[0]], 'age': [car_age], 'catalogusprijs': [catalog_price]}))[0]
                if car_age > 15 and target_brand != "FERRARI": estimated_value *= max(1.0 - ((car_age - 15) * 0.12), 0.20)
                strategy = "XGBoost Regressor"
            else: strategy = "Brand Not in Training Data"
        except: strategy = t['strategy_calc_fail']
    else: status_text = "No Base Price"
    
    return {"Kenteken": clean_plate, "Merk": target_brand.capitalize(), "Model": base_model.capitalize(), "Bouwjaar": str(toelating)[:4] if toelating else "N/A", "Brandstof": fuel_type_display, "Vermogen": pk_display, "Nieuwprijs": f"EUR {catalog_price:,.0f}" if catalog_price > 0 else "N/A", "Marktwaarde": f"EUR {estimated_value:,.0f}" if estimated_value > 0 else "N/A", "Status": status_text}

# --- RE-ENGINEERED HIGH-FIDELITY AUTOMOTIVE PDF GENERATOR MATRIX ---
def generate_pdf_bytes(data, adjusted_value, active_lang, km_display):
    pdf = FPDF()
    pdf.add_page()
    pdf_t = lang_dict[active_lang]
    
    def clean_txt(text):
        return str(text).replace("•", "|").encode('latin-1', 'replace').decode('latin-1')
    
    # Fill background header block
    pdf.set_fill_color(11, 19, 15)
    pdf.rect(0, 0, 210, 44, "F")
    
    # Render app-style cyber tech grid raster lines over header background
    pdf.set_draw_color(20, 38, 28)
    for y_pos in range(0, 45, 5):
        pdf.line(0, y_pos, 210, y_pos)
    for x_pos in range(0, 215, 5):
        pdf.line(x_pos, 0, x_pos, 44)
    
    # Safely embed corporate logo graphic assets upscaled proportionally (twice as large)
    logo_img = "kentrix_logo.png" if os.path.exists("kentrix_logo.png") else ("kent.png" if os.path.exists("kent.png") else None)
    if logo_img:
        try: pdf.image(logo_img, x=12, y=5, h=34)
        except: pass
    
    # Stylized logo header cell - KENTRIX title written exactly in the style of the logo
    pdf.set_text_color(0, 230, 118)
    pdf.set_font("Helvetica", style="B", size=15)
    pdf.set_xy(95, 15)
    pdf.cell(100, 14, txt=clean_txt(pdf_t["pdf_title"]), ln=True, align="R")
    
    pdf.set_y(56)
    
    # --- SECTION 1: VEHICLE INFORMATION ---
    pdf.set_fill_color(248, 250, 252)
    pdf.set_draw_color(0, 230, 118)
    pdf.rect(10, 56, 190, 48, "FD")
    
    pdf.set_text_color(11, 19, 15)
    pdf.set_font("Helvetica", style="B", size=12)
    pdf.set_xy(14, 60)
    pdf.cell(0, 6, txt=clean_txt(pdf_t["pdf_sec1"]), ln=True)
    
    pdf.set_font("Helvetica", size=10)
    pdf.set_text_color(71, 85, 105)
    
    pdf.set_xy(14, 70)
    pdf.cell(90, 6, txt=clean_txt(f"{pdf_t['pdf_brand']}: {data.get('target_brand', 'Unknown')} {data.get('specific_model', '')}"))
    pdf.cell(90, 6, txt=clean_txt(f"{pdf_t['pdf_plate']}: {data.get('detected_kenteken', 'N/A')}"), ln=True)
    
    pdf.set_xy(14, 78)
    pdf.cell(90, 6, txt=clean_txt(f"{pdf_t['pdf_fuel']}: {data.get('fuel_type_display', 'N/A')}"))
    pdf.cell(90, 6, txt=clean_txt(f"{pdf_t['pdf_power']}: {data.get('pk_display', 'N/A')}"), ln=True)
    
    pdf.set_xy(14, 86)
    pdf.cell(90, 6, txt=clean_txt(f"{pdf_t['pdf_body']}: {data.get('body_type', 'N/A')}"))
    pdf.cell(90, 6, txt=clean_txt(f"{pdf_t['pdf_color']}: {data.get('display_color', 'N/A')}"), ln=True)
    
    # --- SECTION 2: VALUATION ---
    pdf.set_fill_color(248, 250, 252)
    pdf.rect(10, 114, 190, 42, "FD")
    
    pdf.set_text_color(11, 19, 15)
    pdf.set_font("Helvetica", style="B", size=12)
    pdf.set_xy(14, 118)
    pdf.cell(0, 6, txt=clean_txt(pdf_t["pdf_sec2"]), ln=True)
    
    pdf.set_font("Helvetica", size=10)
    pdf.set_text_color(71, 85, 105)
    pdf.set_xy(14, 128)
    pdf.cell(90, 6, txt=clean_txt(f"{pdf_t['pdf_list']}: EUR {data.get('catalog_price', 0):,.2f}"))
    pdf.cell(90, 6, txt=clean_txt(f"{pdf_t['pdf_base']}: EUR {data.get('estimated_value', 0):,.2f}"), ln=True)
    
    pdf.set_font("Helvetica", style="B", size=11)
    pdf.set_text_color(0, 153, 77)
    pdf.set_xy(14, 140)
    pdf.cell(0, 6, txt=clean_txt(f"{pdf_t['pdf_adj']}: EUR {adjusted_value:,.2f}"), ln=True)
    
    # --- SECTION 3: CONDITION ---
    pdf.set_fill_color(248, 250, 252)
    pdf.rect(10, 166, 190, 54, "FD")
    
    pdf.set_text_color(11, 19, 15)
    pdf.set_font("Helvetica", style="B", size=12)
    pdf.set_xy(14, 170)
    pdf.cell(0, 6, txt=clean_txt(pdf_t["pdf_sec3"]), ln=True)
    
    pdf.set_font("Helvetica", size=10)
    pdf.set_text_color(71, 85, 105)
    
    raw_condition_string = str(data['nlp_data'].get('condition_category', 'N/A'))
    capitalized_condition = capitalize_first(raw_condition_string)
    
    pdf.set_xy(14, 180)
    pdf.cell(0, 6, txt=clean_txt(f"{pdf_t['pdf_cond']}: {capitalized_condition}"), ln=True)
    pdf.set_xy(14, 188)
    pdf.cell(0, 6, txt=clean_txt(f"{pdf_t['pdf_mileage']}: {format_list_to_string(km_display)}"), ln=True)
    pdf.set_xy(14, 196)
    pdf.cell(0, 6, txt=clean_txt(f"{pdf_t['pdf_flaw']}: {format_list_to_string(data['nlp_data'].get('key_flaw', 'None'))}"), ln=True)
    pdf.set_xy(14, 204)
    pdf.cell(0, 6, txt=clean_txt(f"{pdf_t['pdf_perk']}: {format_list_to_string(data['nlp_data'].get('best_feature', 'None'))}"), ln=True)
    
    pdf.set_xy(10, 248)
    pdf.set_font("Helvetica", style="I", size=8)
    pdf.set_text_color(148, 163, 184)
    pdf.cell(190, 10, txt=clean_txt(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"), align="C")
    
    return bytes(pdf.output())

# --- EXPORTS PREMIUM BULK FLEET DATASETS INTO METICULOUS CUSTOM FLEET REPORT PDFS ---
def generate_bulk_pdf_bytes(df, active_lang):
    pdf = FPDF()
    pdf.add_page()
    
    def clean_txt(text):
        return str(text).encode('latin-1', 'replace').decode('latin-1')
        
    pdf.set_fill_color(11, 19, 15)
    pdf.rect(0, 0, 210, 44, "F")
    
    pdf.set_draw_color(20, 38, 28)
    for y_pos in range(0, 45, 5): pdf.line(0, y_pos, 210, y_pos)
    for x_pos in range(0, 215, 5): pdf.line(x_pos, 0, x_pos, 44)
    
    logo_img = "kentrix_logo.png" if os.path.exists("kentrix_logo.png") else ("kent.png" if os.path.exists("kent.png") else None)
    if logo_img:
        try: pdf.image(logo_img, x=12, y=5, h=34)
        except: pass
        
    pdf.set_text_color(0, 230, 118)
    pdf.set_font("Helvetica", style="B", size=14)
    pdf.set_xy(95, 15)
    fleet_title = "K E N T R I X   F L E E T   I N V E N T O RY" if active_lang == "EN" else "K E N T R I X   W A G E N P A R K   I N V E N T A R I S"
    pdf.cell(100, 14, txt=clean_txt(fleet_title), ln=True, align="R")
    
    pdf.set_xy(10, 55)
    pdf.set_fill_color(24, 38, 30)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", style="B", size=9)
    
    headers = ["Plate/Kenteken", "Brand", "Model", "Year", "Fuel", "Market Value"] if active_lang == "EN" else ["Kenteken", "Merk", "Model", "Jaar", "Brandstof", "Marktwaarde"]
    widths = [30, 35, 45, 20, 30, 30]
    
    for i, h in enumerate(headers):
        pdf.cell(widths[i], 8, txt=clean_txt(h), border=1, align="C", fill=True)
    pdf.ln(8)
    
    pdf.set_font("Helvetica", size=9)
    pdf.set_text_color(71, 85, 105)
    
    for idx, row in df.iterrows():
        if idx % 2 == 0: pdf.set_fill_color(248, 250, 252)
        else: pdf.set_fill_color(255, 255, 255)
        
        pdf.cell(widths[0], 7, txt=clean_txt(row.get("Kenteken", "N/A")), border=1, align="C", fill=True)
        pdf.cell(widths[1], 7, txt=clean_txt(row.get("Merk", "N/A")), border=1, align="L", fill=True)
        pdf.cell(widths[2], 7, txt=clean_txt(row.get("Model", "N/A")), border=1, align="L", fill=True)
        pdf.cell(widths[3], 7, txt=clean_txt(row.get("Bouwjaar", "N/A")), border=1, align="C", fill=True)
        pdf.cell(widths[4], 7, txt=clean_txt(row.get("Brandstof", "N/A")), border=1, align="C", fill=True)
        pdf.cell(widths[5], 7, txt=clean_txt(row.get("Marktwaarde", "N/A")), border=1, align="R", fill=True)
        pdf.ln(7)
        
    pdf.set_xy(10, 248)
    pdf.set_font("Helvetica", style="I", size=8)
    pdf.set_text_color(148, 163, 184)
    pdf.cell(190, 10, txt=clean_txt(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"), align="C")
    
    return bytes(pdf.output())

if st.session_state['app_mode_idx'] == 0:
    st.markdown(f"<div class='st-transition-glow seller-header'><h3>{t['seller_notes']}</h3></div>", unsafe_allow_html=True)
    
    seller_description = st.text_area("", value=st.session_state['seller_notes_val'], height=100, placeholder=t['seller_placeholder'], label_visibility="collapsed")
    st.session_state['seller_notes_val'] = seller_description
    
    tab1, tab2 = st.tabs([t['tab_vision'], t['tab_manual']])
    run_vision, run_manual, uploaded_file, manual_plate, img = False, False, None, "", None

    with tab1:
        uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"])
        image_placeholder = st.empty()
        run_vision = st.button(t['btn_run'], key="vision_btn", use_container_width=True)
        if uploaded_file is not None:
            img = PIL.Image.open(uploaded_file)
            img.thumbnail((800, 800))
            if not run_vision: image_placeholder.image(img, caption=t['input_stream'], use_container_width=True)

    with tab2:
        with st.form("manual_form", border=False):
            st.markdown(f"<h2>{t['manual_title']}</h2>", unsafe_allow_html=True)
            manual_plate = st.text_input("", placeholder=t['manual_placeholder'], label_visibility="collapsed")
            run_manual = st.form_submit_button(t['btn_run'], use_container_width=True)

    if 'inline_fallback' in st.session_state and st.session_state['inline_fallback'] != "":
        run_manual, manual_plate = True, st.session_state['inline_fallback']
        st.session_state['inline_fallback'] = ""  

    if run_vision or run_manual or st.session_state.get('run_sim_trigger', False):
        run_agent_override = st.session_state.get('run_sim_trigger', False)
        if run_agent_override:
            st.session_state['run_sim_trigger'] = False
            
        if run_vision and uploaded_file is None and not run_agent_override: st.error(t['err_no_photo']); st.stop()
        elif run_manual and not manual_plate and not run_agent_override: st.error(t['err_no_plate']); st.stop()
            
        # --- PARENT CONTEXT FOCUS SYSTEM CORRECTION FRAMEWORK: Targeted Container Alignment Lock ---
        if run_vision and img is not None and not run_agent_override:
            image_placeholder.empty()
            buffered = BytesIO()
            img.convert("RGB").save(buffered, format="JPEG", quality=85)
            img_str = base64.b64encode(buffered.getvalue()).decode()
            
            st.markdown(f"""
            <script>
                setTimeout(() => {{
                    var parentDoc = window.parent.document;
                    var target = parentDoc.querySelector('[data-testid="stFileUploader"]') || parentDoc.querySelector('[data-testid="stStatus"]');
                    if (target) {{
                        target.scrollIntoView({{behavior: "smooth", block: "center"}});
                    }}
                }}, 500);
            </script>
            <div style="position: relative; border-radius: 6px; overflow: hidden; border: 2px solid rgba(0, 230, 118, 0.4); margin-bottom: 25px;">
                <img src="data:image/jpeg;base64,{img_str}" style="width: 100%; display: block;" />
                <div style="position: absolute; top: 0; left: 0; width: 100%; height: 5px; background: #00e676; box-shadow: 0 0 20px #00e676; animation: alpr-scan 1.5s ease-in-out 4 forwards; z-index: 10;"></div>
            </div>
            """, unsafe_allow_html=True)

        skeleton_canvas = st.empty()
        skeleton_canvas.markdown(f"""
            <div>
                <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; margin-bottom: 25px;">
                    <div class="skeleton-node" style="height: 105px;"></div>
                    <div class="skeleton-node" style="height: 105px;"></div>
                    <div class="skeleton-node" style="height: 105px;"></div>
                </div>
                <div style="display: grid; grid-template-columns: 1fr 1.2fr; gap: 20px; margin-bottom: 25px;">
                    <div class="skeleton-node" style="height: 295px;"></div>
                    <div class="skeleton-node" style="height: 295px;"></div>
                </div>
                <div class="skeleton-node" style="height: 260px;"></div>
            </div>
        """, unsafe_allow_html=True)

        with st.status(t['init_pipeline'], expanded=True) as status:
            nap_status, bpm_str, apk_date, apk_color = "N/A", "N/A", "N/A", "#00e676"
            exact_match, target_brand, specific_model, detected_kenteken, estimated_value, catalog_price = False, "Unknown", "Unknown Model", None, 0, 0
            price_display, catalog_price_display, body_type = t['val_data_unavail'], "N/A", "N/A"
            display_color, weight_str, pk_display, pk_val, cylinders_display, fuel_type_display, seats_display, raw_nap_status, red_flags = "N/A", "N/A", "N/A", 0, "N/A", "N/A", "N/A", "N/A", []
            is_estimated_price, strategy = False, t['val_engine_error']
            
            with concurrent.futures.ThreadPoolExecutor() as executor:
                st.write(t['status_nlp'])
                nlp_future = executor.submit(extract_vehicle_condition, seller_description, st.session_state['active_lang'])
                
                if run_manual or run_agent_override:
                    st.write(t['msg_bypass'])
                    clean_string = re.sub(r'[^A-Z0-9]', '', manual_plate.upper())
                    live_rdw, live_fuel_list = executor.submit(get_live_rdw_data, clean_string).result(), executor.submit(get_live_fuel_data, clean_string).result()
                    if not live_rdw: 
                        skeleton_canvas.empty()
                        status.update(label=t['err_rdw_db'], state="error", expanded=True); st.divider(); st.error(t['err_rdw_fail']); st.stop()
                    else: exact_match, detected_kenteken = True, clean_string
                        
                elif run_vision and img is not None:
                    st.write(t['status_alpr'])
                    plate_crop_img = isolate_dutch_plate(img)
                    if plate_crop_img is not None:
                        gray_target = cv2.cvtColor(np.array(plate_crop_img), cv2.COLOR_RGB2GRAY)
                        scale_factor = 200.0 / gray_target.shape[0]
                        enlarged = cv2.resize(gray_target, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC)
                        crisp_target = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(cv2.bilateralFilter(enlarged, 11, 17, 17))
                    else: crisp_target = np.array(img.convert('RGB')) 
                        
                    ocr_results = ocr_reader.readtext(crisp_target, allowlist='BDFGHJKLMNPRSTVWXYZ0123456789-', mag_ratio=1, text_threshold=0.85, contrast_ths=0.1, adjust_contrast=0.5, min_size=50)
                    clean_string = re.sub(r'[^A-Z0-9]', '', "".join([t_val for (b, t_val, p) in ocr_results]).upper().replace('NL', '').replace('O', '0').replace('Q', '0').replace('I', 'T'))
                    st.write(f"{t['msg_ocr']} {clean_string}")
                    candidates = [clean_string[i:i+6] for i in range(len(clean_string) - 5)]
                    for candidate in candidates:
                        if not any(char in 'AEIOUCQ' for char in candidate) and any(char.isdigit() for char in candidate) and any(char.isalpha() for char in candidate):
                            live_rdw, live_fuel_list = executor.submit(get_live_rdw_data, candidate).result(), executor.submit(get_live_fuel_data, candidate).result()
                            if not live_rdw:
                                look_alikes = {"6": "G", "G": "6", "0": "O", "O": "0", "8": "B", "B": "8", "5": "S", "2": "Z", "Z": "2"}
                                for i, char in enumerate(candidate):
                                    if char in look_alikes:
                                        alt_candidate = candidate[:i] + look_alikes[char] + candidate[i+1:]
                                        alt_rdw = executor.submit(get_live_rdw_data, alt_candidate).result()
                                        if alt_rdw: live_rdw, live_fuel_list, candidate = alt_rdw, executor.submit(get_live_fuel_data, alt_candidate).result(), alt_candidate; break 
                            if live_rdw: exact_match, detected_kenteken = True, candidate; break

                if not exact_match:
                    skeleton_canvas.empty()
                    status.update(label=t['err_abort'], state="error", expanded=True); st.divider(); st.warning(t['warn_unreadable'])
                    with st.form("inline_override_form", border=False):
                        st.text_input("", placeholder=t['manual_placeholder'], key="fallback_plate_input")
                        st.form_submit_button(t['btn_run'], use_container_width=True)
                    st.stop()
                    
                target_brand = live_rdw.get('merk', '').strip().upper()
                toelating = live_rdw.get('datum_eerste_toelating', '')
                car_age = 2026 - int(str(toelating)[:4]) if toelating else 0
                reg_year_str = f" [{str(toelating)[:4]}]" if toelating else ""
                base_model = live_rdw.get('handelsbenaming', 'Unknown').strip()
                engine_cc = live_rdw.get('cilinderinhoud', '')
                specific_model = f"{base_model}{reg_year_str}{f' • {round(int(engine_cc)/1000, 1)}L' if engine_cc and engine_cc.isdigit() else ''}"
                
                raw_body = live_rdw.get('inrichting', 'Unknown').strip().upper()
                body_type = {"MPV": "Hatchback", "M.P.V.": "Hatchback", "STATIONWAGEN": "Stationwagen", "SEDAN": "Sedan", "COUPE": "Coupe", "CABRIOLET": "Cabriolet", "HATCHBACK": "Hatchback"}.get(raw_body, raw_body.capitalize())
                
                color = live_rdw.get('eerste_kleur', 'Unknown')
                display_color = color.title() if st.session_state['active_lang'] == "NL" else {"ZWART": "Black", "WIT": "White", "GRIJS": "Grey", "ROOD": "Red", "BLAUW": "Blue", "GROEN": "Green", "GEEL": "Yellow", "ORANJE": "Orange", "BRUIN": "Brown", "PAARS": "Purple", "ROZE": "Pink", "BEIGE": "Beige", "CREME": "Cream", "DIVERSEN": "Custom"}.get(color, color).title()
                weight_str = f"{live_rdw.get('massa_ledig_voertuig', 'Unknown')} kg" if live_rdw.get('massa_ledig_voertuig', 'Unknown') != 'Unknown' else "N/A"

                kw_power, fuel_type_display = '0', "Benzine"
                if live_fuel_list and isinstance(live_fuel_list, list):
                    for row in live_fuel_list:
                        fuel_candidate = str(row.get('brandstof_omschrijving', '')).strip().upper()
                        if fuel_candidate in ["BENZINE", "DIESEL", "ELEKTRICITEIT", "LPG", "WATERSTOF"]:
                            fuel_type_display = fuel_candidate.capitalize()
                            max_row_kw = max(float(re.sub(r'[^0-9.]', '', str(row.get('netto_maximum_vermogen_voertuig', '0'))) or '0'), float(re.sub(r'[^0-9.]', '', str(row.get('maximaal_constructievermogen_kw', '0'))) or '0'))
                            if max_row_kw > float(kw_power): kw_power = str(max_row_kw)
                
                clean_kw = re.sub(r'[^0-9.]', '', str(kw_power))
                if clean_kw and float(clean_kw) > 0: pk_val, pk_display = int(float(clean_kw) * 1.35962), f"{int(float(clean_kw) * 1.35962)} PK"
                else: pk_val = int(int(engine_cc) * 0.065) if engine_cc and engine_cc.isdigit() else 0; pk_display = f"{pk_val} PK" if pk_val > 0 else "N/A"

                cylinders_display = str(live_rdw.get('aantal_cilinders', '4')).strip(); cylinders_display = cylinders_display if cylinders_display not in ["", "None", "0"] else "4"
                seats_display = str(live_rdw.get('aantal_zitplaatsen', '5')).strip(); seats_display = seats_display if seats_display not in ["", "None", "0"] else "5"

                catalog_price = float(live_rdw.get('catalogusprijs', 0))
                if catalog_price == 0:
                    bmd = df_market[(df_market['merk_clean'] == target_brand) & (df_market['handelsbenaming'].astype(str).str.contains(base_model.split()[0] if base_model else "", case=False, na=False))]
                    if not bmd.empty and pd.notna(bmd['catalogusprijs'].median()): catalog_price = float(bmd['catalogusprijs'].median())
                    else:
                        bdf = df_market[df_market['merk_clean'] == target_brand]
                        if not bdf.empty and pd.notna(bdf['catalogusprijs'].median()): catalog_price = float(bdf['catalogusprijs'].median())

                estimated_value, status_text = 0, "OK"
                if catalog_price > 0:
                    try:
                        if hasattr(brand_encoder, 'classes_') and target_brand in brand_encoder.classes_:
                            estimated_value = xgb_model.predict(pd.DataFrame({'merk_encoded': [brand_encoder.transform([target_brand])[0]], 'age': [car_age], 'catalogusprijs': [catalog_price]}))[0]
                            if car_age > 15 and target_brand != "FERRARI": estimated_value *= max(1.0 - ((car_age - 15) * 0.12), 0.20)
                            strategy = "XGBoost Regressor"
                        else: strategy = "Brand Not in Training Data"
                    except: strategy = t['strategy_calc_fail']
                else: status_text = "No Base Price"
                
                raw_nap_status = live_rdw.get('tellerstandoordeel', 'Onbekend')
                nap_status = {"Logisch": "Verified", "Onlogisch": "Inconsistent", "Geen oordeel": "No Judgment", "Onbekend": "Unknown"}.get(raw_nap_status, raw_nap_status) if st.session_state['active_lang'] == "EN" else raw_nap_status
                blueprint_title = "DIAGNOSTISCHE TELEMETRIE BLAUWDRUK" if st.session_state['active_lang'] == "NL" else "TELEMETRY DIAGNOSTIC BLUEPRINT"
                bpm = live_rdw.get('bruto_bpm', '0'); bpm_str = f"€{int(bpm):,}" if bpm.isdigit() and int(bpm) > 0 else "N/A"
                
                if live_rdw.get('export_indicator', 'Nee') == 'Ja': red_flags.append(t.get("flags_title", "EXPORTED").split()[-1] if st.session_state['active_lang'] == "EN" else "GEREGISTREERD VOOR EXPORT")
                if live_rdw.get('wacht_op_keuren', 'Nee') == 'Ja': red_flags.append("PENDING INSPECTION (WOK)" if st.session_state['active_lang'] == "EN" else "WACHT OP KEUREN (WOK)")
                if live_rdw.get('taxi_indicator', 'Nee') == 'Ja': red_flags.append("EX-TAXI")
                
                apk_raw = live_rdw.get('vervaldatum_apk', '')
                if len(apk_raw) == 8:
                    apk_date = f"{apk_raw[-2:]}-{apk_raw[4:6]}-{apk_raw[:4]}"
                    try:
                        if (datetime.strptime(apk_raw, "%Y%m%d") - datetime.now()).days < 0: apk_color = "#ef233c"; apk_date += " ⚠️"  
                        elif (datetime.strptime(apk_raw, "%Y%m%d") - datetime.now()).days <= 90: apk_color = "#ffb703" 
                    except: pass

                nlp_data = nlp_future.result() or {"condition_category": "Goed" if st.session_state['active_lang'] == "NL" else "Good", "best_feature": t['not_mentioned'], "key_flaw": t['not_mentioned'], "kilometerstand": 0}
                
                if 'key_flaw' in nlp_data:
                    nlp_data['key_flaw'] = capitalize_first(nlp_data['key_flaw'])
                if 'best_feature' in nlp_data:
                    nlp_data['best_feature'] = capitalize_first(nlp_data['best_feature'])

                st.session_state['car_data'] = {
                    "target_brand": target_brand, "specific_model": specific_model, "detected_kenteken": detected_kenteken, "catalog_price": catalog_price,
                    "estimated_value": estimated_value, "car_age": car_age, "nlp_data": nlp_data, "is_estimated_price": is_estimated_price,
                    "color": color, "display_color": display_color, "apk_date": apk_date, "apk_color": apk_color, "body_type": body_type,
                    "weight_str": weight_str, "pk_display": pk_display, "pk_val": pk_val, "cylinders_display": cylinders_display,
                    "fuel_type_display": fuel_type_display, "seats_display": seats_display, "raw_nap_status": raw_nap_status,
                    "nap_status": nap_status, "bpm_str": bpm_str, "red_flags": red_flags, "strategy": strategy
                }
                
                skeleton_canvas.empty()
                status.update(label=t['status_complete'], state="complete", expanded=True)

    if st.session_state['car_data']:
        data = st.session_state['car_data']
        target_brand, catalog_price, base_estimated_value = data.get('target_brand', 'Unknown'), data.get('catalog_price', 0), data.get('estimated_value', 0)
        
        st.divider()

        # --- DYNAMIC INTENSITY MATRIX GRADATION ROUTINE ---
        flaw_text = str(data['nlp_data'].get('key_flaw', '')).lower()
        combined_text = f"{flaw_text}. {seller_description.lower()}".strip()
        
        s_front = s_rear = s_left = s_right = 0
        s_windshield = s_roof = s_rear_window = 0
        s_wlf = s_wlr = s_wrf = s_wrr = 0

        def update_zone_status(current, prospective):
            if prospective == 4: return 4   
            if current == 4 or prospective == 4: return 4
            if current == 2 or prospective == 2: return 2   
            if current == 1 or prospective == 1: return 1   
            if current == 3 or prospective == 3: return 3   
            return 0                                        

        clauses = re.split(r'[,.\n]|\ben\b|\band\b', combined_text)
        last_assigned_tier = 2  
        premium_boost = 0.0

        for clause in clauses:
            clause = clause.strip()
            if not clause: continue
            
            has_negation = any(n in clause for n in ['geen', 'verwijderd', 'niet meer', 'verdwenen', 'vrij van', 'no longer', 'removed', 'fixed', 'repaired', 'clear of', 'weg', 'vervangen', 'vernieuwd', 'replaced', 'renewed', 'new', 'nieuw', 'fixed up', 'erased', 'repaired bumper', 'new bumper'])
            
            c_good = any(g in clause for g in ['is goed', 'heel goed', 'erg goed', 'uitstekend', 'perfect', 'excellent', 'topklasse', 'vervallen', 'nieuw', 'vernieuwd', 'pluspunt', 'goed onderhouden', 'super', 'top', 'fantastisch', 'heerlijk', 'good', 'very good', 'great', 'nice', 'mint', 'pristine', 'new', 'renewed', 'replaced', 'repaired', 'fine', 'fixed', 'restored', 'perfect condition', 'working well']) or bool(re.search(r'(draait|loopt|schakelt|rijdt|start|motor|engine|runs|drives|shifts|fixed|repaired|bumper|tires|tyres|wheels)\s*(is\s*)?(erg\s+|very\s+)?(goed|netjes|prima|perfect|soepel|honderd|super|top|fantastisch|heerlijk|great|excellent|amazing|smoothly|smooth|flawless|good|fine|new|fixed)', clause))
            c_minor = any(k in clause for k in ['klein', 'kras', 'licht', 'oppervlakkig', 'scratch', 'minor', 'small', 'subtiel', 'plek', 'miniem', 'schaaf', 'steenslag', 'deukje', 'krasje', 'beperkt', 'lichte', 'vervangen', 'moet worden vervangen', 'versleten', 'slijtage', 'bandenwissel', 'onderhoud', 'ster', 'sterretje', 'chip', 'barstje', 'pitje', 'crack', 'pitjes', 'dent', 'dents', 'scratches', 'chips', 'slight', 'light wear', 'blemish', 'blemishes'])
            c_major = any(k in clause for k in ['veel', 'groot', 'kapot', 'broken', 'destroy', 'heavy', 'major', 'total', 'crash', 'barst', 'gescheurd', 'ernstig', 'flinke', 'flink', 'totaal', 'misfire', 'revisie', 'gebroken', 'defect', 'storing', 'kapotte', 'lekkage', 'lekkages', 'olielek', 'leak', 'leakage', 'damaged', 'failed', 'bad', 'defective', 'cracked', 'worn out', 'all damaged', 'ruined'])
            
            is_windshield = any(k in clause for k in ['voorruit', 'windshield', 'front glass', 'raam voor'])
            is_rear_window = any(k in clause for k in ['achterruit', 'rear window', 'back window', 'raam achter'])
            is_roof_glass = any(k in clause for k in ['dak', 'roof', 'panoramadak', 'glass canopy'])
            is_generic_glass = any(k in clause for k in ['glass', 'glas', 'raam', 'window', 'ruit']) and not (is_windshield or is_rear_window or is_roof_glass)

            has_explicit_condition = c_good or c_minor or c_major
            if not has_explicit_condition:
                tier = last_assigned_tier
            else:
                if has_negation:
                    tier = 4   
                elif c_good and not any(b in clause for b in ['niet', 'slecht', 'schade', 'defect', 'storing', 'lekkage', 'lekkages']):
                    tier = 3
                elif (is_windshield or is_rear_window or is_roof_glass or is_generic_glass) and any(k in clause for k in ['ster', 'sterretje', 'chip', 'barstje', 'pitje', 'kleine barst', 'small crack', 'kras', 'scratch', 'krasjes', 'scratches', 'pitjes']):
                    tier = 1
                elif c_major:
                    tier = 2
                elif c_minor:
                    tier = 1
                else:
                    tier = 2
                last_assigned_tier = tier

            c_has_side_component = any(k in clause for k in ['portier', 'deur', 'scherm', 'spiegel', 'zijkant', 'flank', 'panel', 'door', 'fender', 'wing', 'mirror', 'side', 'voorportier', 'achterportier', 'voorporties'])
            
            chassis_clause = clause.replace('voorruit', '').replace('front windshield', '').replace('achterruit', '').replace('rear window', '').replace('raam voor', '').replace('raam achter', '').replace('front glass', '').replace('back window', '')
            c_has_rear = any(k in chassis_clause for k in ['rear', 'achter', 'back', 'koffer', 'trunk', 'tail', 'behind', 'achterzijde', 'achterklep', 'achgter', 'achert', 'uitlaat', 'exhaust', 'bumper achter', 'rear bumper', 'back bumper', 'rear segment', 'tail section']) or is_rear_window
            c_has_front = any(k in chassis_clause for k in ['front', 'voor', 'hood', 'grill', 'grille', 'nose', 'voorzijde', 'bonnet', 'motorkap', 'moterkap', 'motor', 'engine', 'olie', 'oil', 'lekkage', 'leak', 'koeling', 'radiator', 'turbo', 'accu', 'battery', 'alternator', 'dynamo', 'stuurbekrachtiging', 'vloeistof', 'fluid', 'koppeling', 'clutch', 'versnellingsbak', 'gearbox', 'transmissie', 'voorbumper', 'bumper voor', 'front bumper'])
            
            c_has_left = any(k in clause for k in ['left', 'links', 'linker', 'driver', 'lh', 'lnks', 'linkerkant', 'linkerside', 'linx', 'bestuurder'])
            c_has_right = any(k in clause for k in ['right', 'rechts', 'rechter', 'passenger', 'rh', 'rght', 'rchts', 'rechterkant', 'rechterside', 'bijrijder', 'passagier'])
            c_has_wheel = any(k in clause for k in ['velg', 'wiel', 'band', 'rim', 'wheel', 'tyre', 'tire', 'velgen', 'wielen', 'voorband', 'achterband', 'banden', 'tires', 'tyres', 'rims', 'wheels'])

            if ('rechts' in clause or 'right' in clause or 'rechter' in clause) and not ('links' in clause or 'left' in clause or 'linker' in clause):
                c_has_left, c_has_right = False, True
            if ('links' in clause or 'left' in clause or 'linker' in clause) and not ('rechts' in clause or 'right' in clause or 'rechter' in clause):
                c_has_right, c_has_left = False, True
                
            if ('voor' in chassis_clause or 'front' in chassis_clause) and not ('achter' in chassis_clause or 'rear' in chassis_clause or 'behind' in chassis_clause):
                c_has_rear, c_has_front = False, True
            if ('achter' in chassis_clause or 'rear' in chassis_clause or 'behind' in chassis_clause) and not ('voor' in chassis_clause or 'front' in chassis_clause):
                c_has_front, c_has_rear = False, True

            if c_has_wheel:
                if not c_has_front and not c_has_rear:
                    s_wlf = update_zone_status(s_wlf, tier)
                    s_wrf = update_zone_status(s_wrf, tier)
                    s_wlr = update_zone_status(s_wlr, tier)
                    s_wrr = update_zone_status(s_wrr, tier)
                    if tier in [3, 4]: premium_boost += 0.06
                else:
                    if c_has_front:
                        if c_has_left or not c_has_right: s_wlf = update_zone_status(s_wlf, tier)
                        if c_has_right or not c_has_left: s_wrf = update_zone_status(s_wrf, tier)
                    if c_has_rear:
                        if c_has_left or not c_has_right: s_wlr = update_zone_status(s_wlr, tier)
                        if c_has_right or not c_has_left: s_wrr = update_zone_status(s_wrr, tier)
            else:
                if c_has_side_component or ((c_has_left or c_has_right) and not any(k in clause for k in ['bumper', 'motorkap', 'grill', 'grille', 'engine', 'motor', 'koffer', 'trunk', 'klep', 'oil', 'olie'])):
                    if c_has_left or not c_has_right: s_left = update_zone_status(s_left, tier)
                    if c_has_right or not c_has_left: s_right = update_zone_status(s_right, tier)
                    if tier in [3, 4]: premium_boost += 0.04
                else:
                    if c_has_front: s_front = update_zone_status(s_front, tier)
                    if c_has_rear:  s_rear = update_zone_status(s_rear, tier)
                    if c_has_left:  s_left = update_zone_status(s_left, tier)
                    if c_has_right: s_right = update_zone_status(s_right, tier)
                
            if (c_has_front or c_has_rear) and any(b in clause for b in ['bumper', 'bumper']) and tier in [3, 4]:
                premium_boost += 0.04

            if is_windshield:     s_windshield = update_zone_status(s_windshield, tier)
            if is_rear_window:    s_rear_window = update_zone_status(s_rear_window, tier)
            if is_roof_glass:     s_roof = update_zone_status(s_roof, tier)
            if is_generic_glass:
                s_windshield = update_zone_status(s_windshield, tier)
                s_roof = update_zone_status(s_roof, tier)
                s_rear_window = update_zone_status(s_rear_window, tier)

        if st.session_state.get('agent_cleared_zones'):
            for zone in st.session_state['agent_cleared_zones']:
                if zone == 'front': s_front = 4
                elif zone == 'rear': s_rear = 4
                elif zone == 'left': s_left = 4
                elif zone == 'right': s_right = 4
                elif zone == 'windshield': s_windshield = 4
                elif zone == 'roof': s_roof = 4
                elif zone == 'rear_window': s_rear_window = 4
                elif zone in ['wheels', 'banden']:
                    s_wlf = s_wrf = s_wlr = s_wrr = 4
                    premium_boost += 0.06

        if any(k in combined_text for k in ['distributieriem', 'distribution belt', 'timing belt', 'v-snaar', 'getande riem']):
            s_front = update_zone_status(s_front, 3)
            premium_boost += 0.05
        if any(k in combined_text for k in ['nieuwe koppeling', 'new clutch', 'versnellingsbak vernieuwd']):
            premium_boost += 0.04

        raw_severity = data['nlp_data'].get('severity_score', 5)
        severity_factor = (raw_severity if raw_severity is not None else 5) / 10.0
        
        def segment_penalty(status, max_weight):
            if status == 2: return max_weight * severity_factor
            if status == 1: return (max_weight * 0.35) * severity_factor
            return 0.0

        # --- SYSTEM ENGINE UPGRADE: ISOLATE STRUCTURAL FAULTS FROM WEAR-AND-TEAR ITEMS ---
        structural_chassis_penalty = (
            segment_penalty(s_front, 0.35) + 
            segment_penalty(s_rear, 0.15) + 
            segment_penalty(s_left, 0.10) + 
            segment_penalty(s_right, 0.10)
        )

        total_penalty = structural_chassis_penalty + (
            segment_penalty(s_windshield, 0.02) + 
            segment_penalty(s_roof, 0.01) + 
            segment_penalty(s_rear_window, 0.02) + 
            segment_penalty(s_wlf, 0.05) + 
            segment_penalty(s_wlr, 0.05) + 
            segment_penalty(s_wrf, 0.05) + 
            segment_penalty(s_wrr, 0.05)
        )

        base_poor_mod = 0.55  
        calculated_baseline_mod = max(0.20, base_poor_mod - total_penalty)
        
        if s_front == 2 or s_rear == 2 or structural_chassis_penalty > 0.15: 
            initial_sim_mod = calculated_baseline_mod
        elif total_penalty > 0: 
            initial_sim_mod = max(0.82, 1.0 - total_penalty)
        else: 
            initial_sim_mod = 1.0
        
        raw_extracted_km = data['nlp_data'].get('kilometerstand', 0)
        if st.session_state.get('agent_mileage_override'):
            extracted_km_val = min(400000, max(0, int(st.session_state['agent_mileage_override'])))
        else:
            extracted_km_val = safe_int(raw_extracted_km)
            
        expected_mileage = data['car_age'] * 15000
        slider_starting_anchor = max(0, min(400000, int(extracted_km_val) if extracted_km_val > 0 else int(expected_mileage)))
        
        initial_km_diff = slider_starting_anchor - expected_mileage
        if initial_km_diff >= 0: 
            initial_mileage_modifier = max(0.35, 0.96 ** (initial_km_diff / 15000))
        else: 
            initial_mileage_modifier = min(1.15, 1.03 ** (abs(initial_km_diff) / 15000))
            
        if st.session_state['active_lang'] == "NL":
            km_display_str = f"{slider_starting_anchor:,} km".replace(',', '.') if slider_starting_anchor > 0 else t['not_mentioned']
        else:
            km_display_str = f"{slider_starting_anchor:,} km" if slider_starting_anchor > 0 else t['not_mentioned']
        
        adjusted_base_estimated_value = base_estimated_value * initial_sim_mod * initial_mileage_modifier * (1.0 + premium_boost)

        if st.session_state['original_scan_val'] == 0.0:
            st.session_state['original_scan_val'] = adjusted_base_estimated_value

        catalog_price_display = f"EUR {catalog_price:,.2f}"
        price_display = f"EUR {adjusted_base_estimated_value:,.2f}" if adjusted_base_estimated_value > 0 else t['val_data_unavail']
        depreciation_html = f"<span style='color:#ef233c'>-{((catalog_price - adjusted_base_estimated_value) / catalog_price) * 100:.1f}%</span>" if catalog_price > 0 else "N/A"

        raw_cat = data['nlp_data'].get('condition_category', 'Good').title()
        if st.session_state['active_lang'] == "NL":
            raw_cat = {"Good": "Goed", "Poor": "Slecht", "Fair": "Matig", "Excellent": "Uitstekend", "Used": "Gebruikt", "New": "Nieuw", "As Good As New": "Als Nieuw"}.get(raw_cat, "Gebruikt")
        else:
            raw_cat = {"Goed": "Good", "Slecht": "Poor", "Matig": "Fair", "Uitstekend": "Excellent", "Gebruikt": "Used", "Nieuw": "New", "As Good As New": "As Good As New"}.get(raw_cat, "Used")

        st.markdown(f"## {target_brand} <span style='color:#00e676'>{data.get('specific_model', '')}</span>", unsafe_allow_html=True)
        st.success(f"🟢 RDW: {data.get('detected_kenteken', '')}")

        col1, col2, col3 = st.columns(3)
        with col1: st.markdown(f"<div class='st-transition-glow glass-card'><p class='sub-text'>{t['market_val']}</p><p class='price-text'>{price_display}</p></div>", unsafe_allow_html=True)
        with col2: st.markdown(f"<div class='st-transition-glow glass-card' style='border-left-color: #4a5568;'><p class='sub-text'>{t['list_price']}</p><p class='price-text' style='color: #cbd5e1; text-shadow: none;'>{catalog_price_display}</p></div>", unsafe_allow_html=True)
        with col3: st.markdown(f"<div class='st-transition-glow glass-card' style='border-left-color: #00e676;'><p class='sub-text'>{t['value_lost']}</p><p class='price-text' style='text-shadow: none;'>{depreciation_html}</p></div>", unsafe_allow_html=True)

        if base_estimated_value > 0:
            
            @st.fragment
            def render_live_simulator(data, base_estimated_value, catalog_price, active_lang, s_front, s_rear, s_left, s_right, s_windshield, s_wlf, s_wlr, s_wrf, s_wrr, total_penalty, calculated_baseline_mod, slider_starting_anchor, expected_mileage, adjusted_base_estimated_value, premium_boost, km_display_str):
                st.markdown(f"<div class='amber-header'><h3>WHAT-IF SIMULATOR</h3></div>", unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
                sim_col1, sim_col2 = st.columns(2)
                
                with sim_col1:
                    mil_label = "Mileage (km)" if active_lang == "EN" else "Kilometerstand (km)"
                    sim_mileage = st.slider(mil_label, min_value=0, max_value=400000, value=slider_starting_anchor, step=5000)

                if s_front == 2 or s_rear == 2 or total_penalty > 0.15: default_slider_idx = 0 
                elif total_penalty > 0: default_slider_idx = 1
                else: default_slider_idx = 2                       

                with sim_col2:
                    options_display = [
                        f"Slecht ({calculated_baseline_mod:.2f}x)" if i==0 else 
                        "Matig (0.85x)" if i==1 else 
                        "Goed (1.00x)" if i==2 else 
                        "Uitstekend (1.08x)" for i in range(4)
                    ] if active_lang == "NL" else [
                        f"Poor ({calculated_baseline_mod:.2f}x)" if i==0 else 
                        "Fair (0.85x)" if i==1 else 
                        "Good (1.00x)" if i==2 else 
                        "Excellent (1.08x)" for i in range(4)
                    ]
                    cond_label = "Condition" if active_lang == "EN" else "Conditie"
                    sim_cond = st.select_slider(cond_label, options=options_display, value=options_display[default_slider_idx], key=f"cond_slider_{data.get('detected_kenteken')}_{total_penalty:.2f}_{calculated_baseline_mod:.2f}")
                
                mileage_diff = sim_mileage - expected_mileage
                if mileage_diff >= 0: mileage_modifier = max(0.35, 0.96 ** (mileage_diff / 15000))
                else: mileage_modifier = min(1.15, 1.03 ** (abs(mileage_diff) / 15000))
                
                if "Slecht" in sim_cond or "Poor" in sim_cond: sim_mod = calculated_baseline_mod
                elif "Matig" in sim_cond or "Fair" in sim_cond: sim_mod = 0.85
                elif "Excellent" in sim_cond or "Uitstekend" in sim_cond: sim_mod = 1.08
                else: sim_mod = 1.00

                sim_final_val = base_estimated_value * mileage_modifier * sim_mod * (1.0 + premium_boost)
                st.session_state['sim_final_val'] = sim_final_val
                
                baseline_reference = st.session_state.get('original_scan_val', adjusted_base_estimated_value)
                diff = sim_final_val - baseline_reference
                diff_color, diff_sign = ("#00e676", "+") if diff >= 0 else ("#ef233c", "-")
                abs_diff_string = f"EUR {abs(diff):,.0f}"
                
                if sim_mileage < 100000: mil_color = "#00e676"
                elif sim_mileage <= 200000: mil_color = "#ffb703"
                else: mil_color = "#ef233c"

                if sim_mod >= 1.00: cond_color = "#00e676"
                elif sim_mod >= 0.85: cond_color = "#ffb703"
                else: cond_color = "#ef233c"

                st.markdown(f"""
                <style>
                div[data-testid="stSlider"]:has(div[role="slider"][aria-valuemax*="400000"]) div[role="slider"] {{ background-color: {mil_color} !important; border-color: {mil_color} !important; box-shadow: 0 0 10px {mil_color} !important; }}
                div[data-testid="stSlider"]:has(div[role="slider"][aria-valuemax*="400000"]) div[data-baseweb="slider"] > div > div:first-child {{ background: {mil_color} !important; }}
                div[data-testid="stSlider"]:has(div[role="slider"][aria-valuemax*="400000"]) div[data-testid="stThumbValue"] {{ color: {mil_color} !important; font-weight: 800 !important; font-family: 'Syncopate', sans-serif !important; font-size: 1.1rem !important; }}
                div[data-testid="stSlider"]:has(div[role="slider"][aria-valuemax*="400000"]) div[data-testid="stTickBarValue"] {{ color: {mil_color} !important; }}
                
                div[data-testid="stSlider"]:has(div[role="slider"][aria-valuemax*="3"]) div[role="slider"] {{ background-color: {cond_color} !important; border-color: {cond_color} !important; box-shadow: 0 0 10px {cond_color} !important; }}
                div[data-testid="stSlider"]:has(div[role="slider"][aria-valuemax*="3"]) div[data-baseweb="slider"] > div > div:first-child {{ background: {cond_color} !important; }}
                div[data-testid="stSlider"]:has(div[role="slider"][aria-valuemax*="3"]) div[data-testid="stThumbValue"] {{ color: {cond_color} !important; font-weight: 800 !important; font-family: 'Syncopate', sans-serif !important; font-size: 1.1rem !important; text-transform: uppercase !important; }}
                div[data-testid="stSlider"]:has(div[role="slider"][aria-valuemax*="3"]) div[data-testid="stTickBarValue"] {{ color: {cond_color} !important; }}
                </style>
                """, unsafe_allow_html=True)

                res_col, radar_col = st.columns([1, 1.2])
                with res_col:
                    st.markdown(f"""
                    <div style='background: rgba(0, 0, 0, 0) !important; background-color: rgba(0, 0, 0, 0) !important; backdrop-filter: blur(0px) !important; -webkit-backdrop-filter: blur(0px) !important; padding: 20px; border-radius: 4px; border: 1px solid rgba(0, 245, 255, 0.25); text-align: center; margin-top: 15px; height: 320px; display: flex; flex-direction: column; justify-content: center; box-shadow: none !important;'>
                        <p class='sub-text' style='color: #94a3b8;'>{"ADJUSTED VALUE" if active_lang == "EN" else "AANGEPASTE WAARDE"}</p>
                        <p style='font-family: "Syncopate", sans-serif; font-size: 2.2rem; font-weight: 700; color: #00f5ff; margin: 0; text-shadow: 0 0 25px rgba(0, 245, 255, 0.25);'>EUR {sim_final_val:,.0f}</p>
                        <p style='color: {diff_color}; font-weight: 600; margin: 5px 0 0 0;'>{diff_sign}{abs_diff_string} {"from scan initialization" if active_lang == "EN" else "ten opzichte van scan-waarde"}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                with radar_col:
                    max_expected = max(1, expected_mileage)
                    cond_score = int(sim_mod * 100) if sim_mod <= 1.00 else 100
                    age_score = max(5, 100 - (data['car_age'] * 5))
                    mil_score = max(5, min(100, 100 - (sim_mileage / max_expected) * 30))
                    ret_score = max(5, min(100, (sim_final_val / catalog_price) * 100)) if catalog_price > 0 else 50
                    pwr_score = max(5, min(100, (data.get('pk_val', 0) / 350) * 100)) if data.get('pk_val', 0) > 0 else 50
                    categories = ['Condition', 'Newness', 'Mileage', 'Value Retention', 'Power'] if active_lang == "EN" else ['Conditie', 'Nieuwheid', 'Kilometers', 'Waardebehoud', 'Vermogen']
                    r_scores = [cond_score, age_score, mil_score, ret_score, pwr_score]; r_scores.append(r_scores[0]); categories.append(categories[0])
                    
                    fig = go.Figure()
                    fig.add_trace(go.Scatterpolar(
                        r=r_scores, 
                        theta=categories, 
                        fill='toself', 
                        fillcolor='rgba(0, 245, 255, 0.12)', 
                        line=dict(color='#00f5ff', width=2.5), 
                        marker=dict(color='#00f5ff', size=6), 
                        hoverinfo='none'
                    ))
                    fig.update_layout(
                        polar=dict(
                            bgcolor='rgba(0,0,0,0)', 
                            radialaxis=dict(visible=True, range=[0, 100], color='rgba(255,255,255,0.05)', gridcolor='rgba(0, 245, 255, 0.08)', showticklabels=False), 
                            angularaxis=dict(tickfont=dict(color='#94a3b8', size=10, family='Inter', weight='bold'), gridcolor='rgba(255,255,255,0.05)', rotation=90, direction="clockwise")
                        ),
                        showlegend=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=35, r=35, t=25, b=25), height=240
                    )
                    st.markdown(f"<p class='sub-text' style='text-align:center; color:#94a3b8; margin-top:5px; margin-bottom:5px;'>{t['radar_title']}</p>", unsafe_allow_html=True)
                    st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

                # SYSTEM UX CARD ENCLOSURE: Encapsulate forecast timelines smoothly inside premium glass card
                fig_dep = go.Figure()
                fig_dep.add_trace(go.Scatter(
                    x=[2026, 2027, 2028, 2029, 2030, 2031],
                    y=[sim_final_val * (0.86 ** idx) for idx in range(6)],
                    mode='lines+markers',
                    name='Value',
                    line=dict(color='#00ff87', width=3),
                    marker=dict(color='#00f5ff', size=7, line=dict(color='#020604', width=2)), 
                    fill='tozeroy',
                    fillcolor='rgba(0, 245, 255, 0.04)',
                    hovertemplate='<b>%{x}</b><br>EUR %{y:,.0f}<extra></extra>'
                ))
                fig_dep.update_layout(
                    title=dict(
                        text='DEPRECIATION FORECAST' if st.session_state['active_lang'] == 'EN' else 'WAARDEVERLOOP',
                        font=dict(family='Syncopate', size=14, color='#00e676', weight='bold'),
                        x=0.01, y=0.94, xanchor='left', yanchor='top'
                    ),
                    xaxis=dict(title=None, gridcolor='rgba(255,255,255,0.04)', tickfont=dict(color='#94a3b8', size=11, family='Inter'), dtick=1),
                    yaxis=dict(title=None, gridcolor='rgba(255,255,255,0.04)', tickfont=dict(color='#94a3b8', size=11, family='Inter'), tickprefix='€'),
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    margin=dict(l=40, r=20, t=65, b=20), height=300, showlegend=False
                )
                
                st.markdown("<div class='st-transition-glow glass-card' style='margin-top:25px;'>", unsafe_allow_html=True)
                st.plotly_chart(fig_dep, use_container_width=True, config={'displayModeBar': False})
                st.markdown("</div>", unsafe_allow_html=True)

                report_pdf_bytes = generate_pdf_bytes(data, sim_final_val, st.session_state['active_lang'], km_display_str)
                st.markdown("<div style='margin-top:12px;'>", unsafe_allow_html=True)
                st.download_button(
                    label=t["pdf_btn"], data=report_pdf_bytes,
                    file_name=f"{t['pdf_filename']}_{data.get('detected_kenteken', 'Vehicle')}.pdf",
                    mime="application/pdf", use_container_width=True, key=f"dossier_pdf_stream_{sim_final_val:.2f}"
                )
                st.markdown("</div>", unsafe_allow_html=True)
            
            render_live_simulator(data, base_estimated_value, catalog_price, st.session_state['active_lang'], s_front, s_rear, s_left, s_right, s_windshield, s_wlf, s_wlr, s_wrf, s_wrr, total_penalty, calculated_baseline_mod, slider_starting_anchor, expected_mileage, adjusted_base_estimated_value, premium_boost, km_display_str)
        
        raw_nap = data.get('raw_nap_status', 'Onbekend')
        nap_color = "#00e676" if raw_nap == "Logisch" else "#ef233c" if raw_nap == "Onlogisch" else "#ffb703"
        red_flags_list = data.get('red_flags', [])
        flags_html = f"<div style='width: 100%; margin-top: 15px; padding: 10px; background: rgba(239, 35, 60, 0.1); border-left: 3px solid #ef233c; border-radius: 4px;'><span class='sub-text' style='color: #ef233c; display: block; margin-bottom: 5px;'>{t['flags_title']}</span><span style='color: #e2e8f0; font-weight: 600; font-size: 0.9rem;'>{', '.join(red_flags_list)}</span></div>" if red_flags_list else ""
        
        databank_html = f"<div class='st-transition-glow glass-card' style='margin-top: 20px; border-left: 3px solid #00e676;'><h3 style='margin-top:0; margin-bottom: 20px; color: #00e676; font-size: 1.2rem; font-family: \"Syncopate\", sans-serif; text-transform: uppercase;'> {t['telemetry_title']}</h3><div style='display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px 15px;'>"
        def format_val(val, custom_color="#e2e8f0"): return "<span style='color: #64748b; font-weight: 400;'>N/A</span>" if str(val).strip().upper() in ["N/A", "UNKNOWN", "ONBEKEND", "NONE", ""] else f"<span style='font-weight: 600; color: {custom_color};'>{val}</span>"

        databank_html += f"<div style='text-align: left;'><p class='sub-text' style='margin-bottom: 2px; color: #94a3b8 !important;'>{t['body_type']}</p><p style='margin: 0; font-size: 1.1rem;'>{format_val(data.get('body_type'))}</p></div>"
        databank_html += f"<div style='text-align: left;'><p class='sub-text' style='margin-bottom: 2px; color: #94a3b8 !important;'>{t['color']}</p><p style='margin: 0; font-size: 1.1rem;'>{format_val(data.get('display_color'))}</p></div>"
        databank_html += f"<div style='text-align: left;'><p class='sub-text' style='margin-bottom: 2px; color: #94a3b8 !important;'>{t['weight']}</p><p style='margin: 0; font-size: 1.1rem;'>{format_val(data.get('weight_str'))}</p></div>"
        databank_html += f"<div style='text-align: left;'><p class='sub-text' style='margin-bottom: 2px; color: #94a3b8 !important;'>{t['power']}</p><p style='margin: 0; font-size: 1.1rem;'>{format_val(data.get('pk_display'), '#00e676' if data.get('pk_display') != 'N/A' else '#e2e8f0')}</p></div>"
        databank_html += f"<div style='text-align: left;'><p class='sub-text' style='margin-bottom: 2px; color: #94a3b8 !important;'>CILINDERS</p><p style='margin: 0; font-size: 1.1rem;'>{format_val(data.get('cylinders_display'))}</p></div>"
        databank_html += f"<div style='text-align: left;'><p class='sub-text' style='margin-bottom: 2px; color: #94a3b8 !important;'>{t['fuel_type']}</p><p style='margin: 0; font-size: 1.1rem;'>{format_val(data.get('fuel_type_display'))}</p></div>"
        databank_html += f"<div style='text-align: left;'><p class='sub-text' style='margin-bottom: 2px; color: #94a3b8 !important;'>{t['apk']}</p><p style='margin: 0; font-size: 1.1rem;'>{format_val(data.get('apk_date'), data.get('apk_color'))}</p></div>"
        databank_html += f"<div style='text-align: left;'><p class='sub-text' style='margin-bottom: 2px; color: #94a3b8 !important;'>{t['nap_title']}</p><p style='margin: 0; font-size: 1.1rem;'>{format_val(data.get('nap_status'), nap_color)}</p></div>"
        databank_html += f"<div style='text-align: left;'><p class='sub-text' style='margin-bottom: 2px; color: #94a3b8 !important;'>SEATS</p><p style='margin: 0; font-size: 1.1rem;'>{format_val(data.get('seats_display'))}</p></div>"
        databank_html += f"<div style='text-align: left; grid-column: span 3; border-top: 1px solid rgba(255,255,255,0.05); padding-top: 12px; margin-top: 5px;'><p class='sub-text' style='margin-bottom: 2px; color: #94a3b8 !important;'>{t['bpm_title']}</p><p style='margin: 0; font-size: 1.1rem; font-weight: 600; color: #94a3b8;'>{data.get('bpm_str')} <span style='font-size: 0.8rem; font-weight: 400; opacity: 0.5; margin-left: 5px;'>({t['bpm_sub']})</span></p></div></div>" + flags_html + "</div>"
        st.markdown(databank_html, unsafe_allow_html=True)
        
        if data.get('nlp_data'):
            low_cat = raw_cat.lower()
            
            def get_matrix_colors(status):
                if status == 2: return "#ef233c", "rgba(239, 35, 60, 0.22)"  
                if status == 1: return "#ffb703", "rgba(255, 183, 3, 0.15)"   
                if status == 3: return "#00e676", "rgba(0, 230, 118, 0.04)"   
                if status == 4: return "#00e676", "rgba(0, 230, 118, 0.04)"   
                return "#ffffff", "rgba(255, 255, 255, 0.04)"                  

            c_front, f_front = get_matrix_colors(s_front)
            c_rear, f_rear = get_matrix_colors(s_rear)
            c_left, f_left = get_matrix_colors(s_left)
            c_right, f_right = get_matrix_colors(s_right)
            
            c_windshield, f_windshield = get_matrix_colors(s_windshield)
            c_roof, f_roof = get_matrix_colors(s_roof)
            c_rear_window, f_rear_window = get_matrix_colors(s_rear_window)
            
            c_wl_front, _ = get_matrix_colors(s_wlf)
            c_wl_rear, _ = get_matrix_colors(s_wlr)
            c_wr_front, _ = get_matrix_colors(s_wrf)
            c_wr_rear, _ = get_matrix_colors(s_wrr)
            
            status_text_color = "#00e676" if "uitstekend" in low_cat or "excellent" in low_cat or "nieuw" in low_cat or "new" in low_cat else "#ffb703" if "goed" in low_cat or "good" in low_cat or "gebruikt" in low_cat or "used" in low_cat or "matig" in low_cat or "fair" in low_cat else "#ef233c"
            
            if (s_wlf == 3 and s_wrf == 3 and s_wlr == 3 and s_wrr == 3) or "nieuw" in low_cat or "new" in low_cat:
                status_text_color = "#00e676"
                raw_cat = "Als Nieuw" if st.session_state['active_lang'] == "NL" else "As Good As New"

            cat_color = status_text_color
            km_str = km_display_str
            
            flaw_display = format_list_to_string(data['nlp_data'].get('key_flaw', t['not_mentioned']))
            perk_display = format_list_to_string(data['nlp_data'].get('best_feature', t['not_mentioned']))

            # --- SYSTEM INTELLIGENCE RE-ROUTE: AUTOMATIC REPAIRED COMPONENT PARSING LAYER ---
            raw_flaws = [f.strip() for f in flaw_display.split(',') if f.strip()]
            raw_perks = [p.strip() for p in perk_display.split(',') if p.strip()]
            cleaned_flaws = []
            for flaw in raw_flaws:
                if any(w in flaw.lower() for w in ['repair', 'fix', 'new', 'replace', 'nieuw', 'vervangen', 'vernieuwd', 'gerepareerd', 'goed', 'good', 'excellent']):
                    if flaw not in raw_perks:
                        raw_perks.append(flaw)
                else:
                    cleaned_flaws.append(flaw)
            flaw_display = ", ".join(cleaned_flaws) if cleaned_flaws else t['not_mentioned']
            perk_display = ", ".join(raw_perks) if raw_perks else t['not_mentioned']

            unified_nlp_html = f"""
            <div class='st-transition-glow glass-card' style='margin-top: 20px; border-left: 3px solid #00e676; padding: 24px; position: relative;'>
                <h3 style='margin-top:0; margin-bottom: 20px; color: #00e676; font-size: 1.2rem; font-family: "Syncopate", sans-serif; text-transform: uppercase; letter-spacing: 2px; text-shadow: 0 0 12px rgba(0,230,118,0.4);'>{t['nlp_title']}</h3>
                <div style='display: flex; flex-direction: row; gap: 25px; flex-wrap: wrap; width: 100%;'>
                    <div style='flex: 1.2; min-width: 280px; display: flex; flex-direction: column; gap: 10px;'>
                        <div style='display: flex; justify-content: space-between;'>
                            <div><span class='sub-text' style='color: #94a3b8;'>{t['nlp_cond']}</span><span style='font-weight: 600; color: {status_text_color}; margin-left: 10px;'>{capitalize_first(raw_cat).upper()}</span></div>
                        </div>
                        <div><span class='sub-text' style='color: #94a3b8;'>{t['nlp_mileage']}</span><span style='font-weight: 600; color: #e2e8f0; margin-left: 10px;'>{km_str}</span></div>
                        <div style='background: rgba(239, 35, 60, 0.1); padding: 10px; border-radius: 4px; border-left: 2px solid #ef233c;'><span class='sub-text' style='color: #ef233c;'>{t['nlp_flaw']}</span><p style='margin: 5px 0 0 0; font-size: 0.95rem; color: #e2e8f0; white-space: pre-wrap;'>{flaw_display}</p></div>
                        <div style='background: rgba(0, 230, 118, 0.1); padding: 10px; border-radius: 4px; border-left: 2px solid #00e676;'><span class='sub-text' style='color: #00e676;'>{t['nlp_perk']}</span><p style='margin: 5px 0 0 0; font-size: 0.95rem; color: #e2e8f0;'>{perk_display}</p></div>
                    </div>
                    <div style='flex: 0.9; min-width: 200px; text-align: center;'>
                        <p class='sub-text' style='text-align: center; color: #94a3b8; font-size: 0.7rem; margin-bottom: 5px;'>{t['blueprint_title']}</p>
                        <svg viewBox="0 0 100 160" width="100%" height="320" style="display: block; margin: 0 auto;">
                            <rect x="25" y="15" width="50" height="130" rx="16" fill="rgba(0,0,0,0.4)" filter="blur(4px)"/>
                            <path d="M 28 50 C 28 32, 33 18, 50 18 C 67 18, 72 32, 72 50 Z" fill="{f_front}" stroke="{c_front}" stroke-width="1.3" stroke-linejoin="round"/>
                            <path d="M 33 50 L 33 44 C 33 40, 36 38, 50 38 C 64 38, 67 40, 67 44 L 67 50 Z" fill="{f_windshield}" stroke="{c_windshield}" stroke-width="1.3" stroke-linejoin="round"/>
                            <path d="M 34 52 C 34 46, 38 43, 50 43 C 62 43, 66 46, 66 52 C 60 56, 40 56, 34 52 Z" fill="{f_roof}" stroke="{c_roof}" stroke-width="1.3" stroke-linejoin="round"/>
                            <path d="M 34 52 C 40 56, 60 56, 66 52 L 64 96 C 60 96, 40 93, 36 96 L 34 52 Z" fill="{f_roof}" stroke="{c_roof}" stroke-width="1.3" stroke-linejoin="round"/>
                            <path d="M 36 96 C 40 93, 60 96, 64 96 C 64 102, 60 104, 50 104 C 40 104, 36 102, 36 96 Z" fill="{f_rear_window}" stroke="{c_rear_window}" stroke-width="1.3" stroke-linejoin="round"/>
                            <path d="M 28 50 L 34 52 L 36 96 L 28 100 L 28 78 Z" fill="{f_left}" stroke="{c_left}" stroke-width="1.3" stroke-linejoin="round"/>
                            <path d="M 28 56 L 23 54 L 23 58 L 28 56 Z" fill="none" stroke="{c_left}" stroke-width="1"/>
                            <path d="M 72 50 L 66 52 L 64 96 L 72 100 L 72 78 Z" fill="{f_right}" stroke="{c_right}" stroke-width="1.3" stroke-linejoin="round"/>
                            <path d="M 72 56 L 77 54 L 77 58 L 72 56 Z" fill="none" stroke="{c_right}" stroke-width="1"/>
                            <path d="M 28 100 L 36 96 C 36 102, 40 104, 50 104 C 60 104, 64 102, 64 96 L 72 100 L 72 124 C 72 136, 64 142, 50 142 C 36 142, 28 136, 28 124 Z" fill="{f_rear}" stroke="{c_rear}" stroke-width="1.3" stroke-linejoin="round"/>
                            <rect x="21" y="30" width="6" height="14" rx="2" fill="#040c09" stroke="{c_wl_front}" stroke-width="1.3"/>
                            <rect x="21" y="110" width="6" height="14" rx="2" fill="#040c09" stroke="{c_wl_rear}" stroke-width="1.3"/>
                            <rect x="73" y="30" width="6" height="14" rx="2" fill="#040c09" stroke="{c_wr_front}" stroke-width="1.3"/>
                            <rect x="73" y="110" width="6" height="14" rx="2" fill="#040c09" stroke="{c_wr_rear}" stroke-width="1.3"/>
                        </svg>
                    </div>
                </div>
            </div>
            """
            st.markdown(unified_nlp_html.replace('\n', ' ').strip(), unsafe_allow_html=True)
            
            # STABLE FIRST TIME CHAT FLOW TUNNELING GATEWAY
            current_display_price = st.session_state.get('sim_final_val', 0)
            if current_display_price == 0:
                current_display_price = adjusted_base_estimated_value

            price_string_payload = f"EUR {current_display_price:,.2f}"

            persona = get_car_persona(catalog_price, data.get('car_age', 0), data.get('pk_val', 0))
            generated_pitch = generate_auto_listing(
                target_brand, 
                data.get('specific_model', ''), 
                data['nlp_data'], 
                price_string_payload, 
                data.get('apk_date', ''), 
                data.get('display_color', ''), 
                persona, 
                km_display_str
            )
            
            if generated_pitch:
                title_text = t['listing_title'].strip()
                if kent_base64:
                    header_html = f'<div style="display:flex;align-items:center;gap:16px;margin-top:0;margin-bottom:15px;"><img src="data:image/png;base64,{kent_base64}" style="height:56px;width:auto;mix-blend-mode:screen;filter:drop-shadow(0px 0px 12px rgba(0,245,255,0.6));display:inline-block;vertical-align:middle;" /><h3 style="margin:0;color:#00f5ff;font-size:1.2rem;font-family:\'Syncopate\',sans-serif;text-transform:uppercase;letter-spacing:1px;display:inline-block;vertical-align:middle;text-shadow:0 0 12px rgba(0,245,255,0.3);">{title_text}</h3></div>'
                else:
                    header_html = f'<h3 style="margin-top:0;margin-bottom:15px;color:#00f5ff;font-size:1.2rem;font-family:\'Syncopate\',sans-serif;text-transform:uppercase;letter-spacing:1px;text-shadow:0 0 12px rgba(0,245,255,0.3);">{title_text}</h3>'
                
                st.markdown(f"<div class='st-transition-glow glass-card' style='margin-top:20px;border-left:3px solid #00e676;'>{header_html}<p style='color:#e2e8f0;line-height:1.6;font-size:1rem;white-space:pre-wrap;'>{generated_pitch}</p></div>", unsafe_allow_html=True)

        st.sidebar.divider()
        st.markdown(f"<p style='opacity:0.5; font-size:0.8rem; text-align:center;'>{t['powered_by']} {data.get('strategy', 'Unknown')}</p>", unsafe_allow_html=True)

    elif not uploaded_file and not manual_plate: pass

else:
    st.markdown(f"## <span style='color: #00e676;'>{t['bulk_title']}</span>", unsafe_allow_html=True)
    st.markdown(f"<p style='color: #94a3b8;'>{t['bulk_desc']}</p>", unsafe_allow_html=True)
    st.markdown("<div class='glass-card' style='padding: 10px;'>", unsafe_allow_html=True)
    uploaded_bulk = st.file_uploader(t['bulk_upload'], type=["csv", "xlsx"])
    st.markdown("</div>", unsafe_allow_html=True)
    
    if uploaded_bulk is not None:
        try:
            df_bulk = pd.read_csv(uploaded_bulk) if uploaded_bulk.name.endswith('.csv') else pd.read_excel(uploaded_bulk)
            cols = df_bulk.columns.tolist()
            target_col = next((c for c in cols if any(k in c.lower() for k in ['kenteken', 'plate', 'license', 'reg', 'id'])), None)
            if target_col: st.success(f"{t['bulk_auto_detect']} **{target_col}**"); selected_col = target_col
            else: selected_col = st.selectbox(t['bulk_manual_select'], cols)
                
            if st.button(t['bulk_btn'], use_container_width=True):
                progress_bar, status_text, results, total = st.progress(0), st.empty(), [], len(df_bulk)
                for i, row in df_bulk.iterrows():
                    clean_plate = re.sub(r'[^A-Z0-9]', '', str(row[selected_col]).upper())
                    if clean_plate: results.append(process_bulk_row(clean_plate))
                    progress_bar.progress((i + 1) / total)
                    status_text.text(f"{t['bulk_processing']} {i+1} / {total}...")
                status_text.success(f"✅ {t['bulk_done']}")
                res_df = pd.DataFrame(results)
                st.dataframe(res_df, use_container_width=True, height=400)
                
                # --- SYSTEM FIX: EXPORTS PREMIUM BULK FLEET DATA DIRECTLY INTO EXCEL SHEET FORMAT ---
                styled_df = res_df.copy()
                styled_df.columns = [col.capitalize() for col in styled_df.columns]
                
                excel_buffer = BytesIO()
                with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
                    styled_df.to_excel(writer, index=False, sheet_name='Kentrix Fleet')
                
                dl_col1, dl_col2 = st.columns(2)
                with dl_col1:
                    st.download_button(
                        label=t['bulk_export'],
                        data=excel_buffer.getvalue(),
                        file_name="kentrix_fleet_export.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True
                    )
                with dl_col2:
                    bulk_pdf_label = "📥 Download Appraised Fleet (PDF)" if st.session_state['active_lang'] == "EN" else "📥 Download Getaxeerd Wagenpark (PDF)"
                    bulk_pdf_bytes = generate_bulk_pdf_bytes(res_df, st.session_state['active_lang'])
                    st.download_button(
                        label=bulk_pdf_label,
                        data=bulk_pdf_bytes,
                        file_name="kentrix_fleet_export.pdf",
                        mime="application/pdf",
                        use_container_width=True
                    )
        except Exception as e: st.error(f"{t['bulk_col_err']}: {e}")