import base64
import os
import time
import traceback
import cv2
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from gradio_client import Client, handle_file

app = Flask(__name__, static_folder='.')
CORS(app)

CATALOGO_VTON = {
    "jerseyblancadama.png": {
        "desc": "crisp bright white long sleeve women Columbia PFG performance fishing shirt, authentic navy blue Columbia logo on chest and vertical COLUMBIA PFG sleeve print, clean hem tucked or neat at waist, natural fabric folds"
    },
    "jerseyrosadadama.png": {
        "desc": "smooth rose pink long sleeve women Columbia PFG performance fishing shirt, authentic white Columbia logo on chest and vertical white COLUMBIA PFG sleeve print, clean hem at waist, natural fabric folds"
    },
    "tamiamilargadamablanca.png": {
        "desc": "crisp bright white button-down long sleeve women Columbia PFG Tamiami fishing shirt with two front chest pockets and authentic Columbia PFG patch logo above left pocket, clean hem, natural fabric folds"
    },
    "jerseycelestehombre.png": {
        "desc": "smooth light aqua blue long sleeve men Columbia PFG performance fishing shirt, authentic white Columbia logo on chest and vertical white COLUMBIA PFG sleeve print, clean hem, natural fabric folds"
    },
    "jerseynegracaballero.png": {
        "desc": "smooth jet black long sleeve men Columbia PFG performance fishing shirt, authentic white Columbia logo on chest and vertical white COLUMBIA PFG sleeve print, clean hem, natural fabric folds"
    },
    "tamiamilargacaballero.png": {
        "desc": "crisp olive green button-down long sleeve men Columbia PFG Tamiami fishing shirt with two front chest pockets and authentic Columbia PFG patch logo above left pocket, clean hem, natural fabric folds"
    }
}

FACE_CASCADE = None
try:
    if hasattr(cv2, 'CascadeClassifier') and os.path.exists('haarcascade_frontalface_default.xml'):
        fc = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
        if not fc.empty():
            FACE_CASCADE = fc
except Exception:
    FACE_CASCADE = None


def iluminar_y_embellecer_rapido(img_bgr):
    gamma = 1.15
    inv_gamma = 1.0 / gamma
    tabla = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(256)]).astype("uint8")
    aclarada = cv2.LUT(img_bgr, tabla)

    suave = cv2.bilateralFilter(aclarada, d=5, sigmaColor=18, sigmaSpace=18)
    mezcla = cv2.addWeighted(aclarada, 0.72, suave, 0.28, 0)

    lab = cv2.cvtColor(mezcla, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
    l = cv2.addWeighted(l, 0.76, clahe.apply(l), 0.24, 4)
    a = np.clip(a.astype(np.int16) + 2, 0, 255).astype(np.uint8)
    b = np.clip(b.astype(np.int16) + 3, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def detectar_rostro(img_bgr):
    h, w = img_bgr.shape[:2]
    if FACE_CASCADE is not None:
        try:
            gris = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            caras = FACE_CASCADE.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=5, minSize=(70, 70))
            if len(caras) > 0:
                x, y, fw, fh = max(caras, key=lambda c: c[2] * c[3])
                return x + fw // 2, y + fh // 2, fw, fh
        except Exception:
            pass
    return w // 2, int(h * 0.23), int(w * 0.20), int(h * 0.18)


def restaurar_rostro_y_cabello(img_generada, img_original_hd):
    try:
        h, w = img_generada.shape[:2]
        cx, cy, fw, fh = detectar_rostro(img_original_hd)

        rx = max(85, min(165, int(fw * 0.80)))
        ry = max(110, min(210, int(fh * 0.92)))

        mascara = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(mascara, (cx, cy), (rx, ry), 0, 0, 360, 1.0, -1)
        mascara = cv2.GaussianBlur(mascara, (55, 55), 20)
        m3 = np.repeat(mascara[:, :, np.newaxis], 3, axis=2)

        combinada = (
            img_original_hd.astype(np.float32) * m3
            + img_generada.astype(np.float32) * (1.0 - m3)
        )
        return np.clip(combinada, 0, 255).astype(np.uint8)
    except Exception:
        return img_generada


def mejorar_resolucion_sin_pixelado(img_bgr):
    limpia = cv2.bilateralFilter(img_bgr, d=5, sigmaColor=22, sigmaSpace=22)
    mezcla = cv2.addWeighted(img_bgr, 0.50, limpia, 0.50, 0)
    hd = cv2.resize(mezcla, (1152, 1536), interpolation=cv2.INTER_LANCZOS4)
    blur = cv2.GaussianBlur(hd, (0, 0), sigmaX=1.0)
    return cv2.addWeighted(hd, 1.18, blur, -0.18, 0)


def ajuste_anatomico_respaldo_instantaneo(retrato_full_bgr, ruta_png):
    resultado = retrato_full_bgr.copy()
    h, w = resultado.shape[:2]
    cx, cy, fw, fh = detectar_rostro(resultado)

    prenda = cv2.imread(ruta_png, cv2.IMREAD_UNCHANGED)
    if prenda is None:
        return resultado

    h_orig, w_orig = prenda.shape[:2]
    prenda = prenda[int(h_orig * 0.19):int(h_orig * 0.80), int(w_orig * 0.08):int(w_orig * 0.92)]

    if len(prenda.shape) == 3 and prenda.shape[2] == 4:
        coords = cv2.findNonZero(
