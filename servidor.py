import base64
import os
import time
import traceback
import urllib.request
import cv2
import numpy as np
import replicate
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from gradio_client import Client, handle_file

app = Flask(__name__, static_folder='.')
CORS(app)

CATALOGO_VTON = {
    "jerseyblancadama.png": {
        "category": "upper_body",
        "desc": "crisp bright white long sleeve women Columbia PFG performance fishing shirt, navy blue Columbia logo on chest and vertical COLUMBIA PFG sleeve print"
    },
    "jerseyrosadadama.png": {
        "category": "upper_body",
        "desc": "smooth rose pink long sleeve women Columbia PFG performance fishing shirt, white Columbia logo on chest and vertical white COLUMBIA PFG sleeve print"
    },
    "tamiamilargadamablanca.png": {
        "category": "upper_body",
        "desc": "crisp bright white button-down long sleeve women Columbia PFG Tamiami fishing shirt with two front chest pockets and Columbia PFG patch logo"
    },
    "jerseycelestehombre.png": {
        "category": "upper_body",
        "desc": "smooth light aqua blue long sleeve men Columbia PFG performance fishing shirt, white Columbia logo on chest and vertical white COLUMBIA PFG sleeve print"
    },
    "jerseynegracaballero.png": {
        "category": "upper_body",
        "desc": "smooth jet black long sleeve men Columbia PFG performance fishing shirt, white Columbia logo on chest and vertical white COLUMBIA PFG sleeve print"
    },
    "tamiamilargacaballero.png": {
        "category": "upper_body",
        "desc": "crisp olive green button-down long sleeve men Columbia PFG Tamiami fishing shirt with two front chest pockets and Columbia PFG patch logo"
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
    prenda = prenda[int(h_orig * 0.28):int(h_orig * 0.78), int(w_orig * 0.14):int(w_orig * 0.86)]

    if len(prenda.shape) == 3 and prenda.shape[2] == 4:
        coords = cv2.findNonZero(prenda[:, :, 3])
        if coords is not None:
            xc, yc, wc, hc = cv2.boundingRect(coords)
            prenda = prenda[yc:yc + hc, xc:xc + wc]
    else:
        return resultado

    ancho_torso = max(int(fw * 2.55), int(w * 0.50))
    ancho_torso = min(int(w * 0.84), ancho_torso)
    escala = ancho_torso / prenda.shape[1]
    alto_torso = int(prenda.shape[0] * escala)

    prenda_res = cv2.resize(prenda, (ancho_torso, alto_torso), interpolation=cv2.INTER_LANCZOS4)
    x1 = max(0, min(w - ancho_torso, cx - ancho_torso // 2))
    y1 = max(0, min(h - 100, cy + int(fh * 0.68)))

    h_disp = min(alto_torso, h - y1)
    w_disp = min(ancho_torso, w - x1)
    if h_disp <= 20 or w_disp <= 20:
        return resultado

    recorte_prenda = prenda_res[:h_disp, :w_disp]
    alpha = (recorte_prenda[:, :, 3:4].astype(np.float32) / 255.0)
    alpha = cv2.GaussianBlur(alpha, (15, 15), 4)
    if len(alpha.shape) == 2:
        alpha = alpha[:, :, np.newaxis]

    bgr_prenda = recorte_prenda[:, :, :3].astype(np.float32)
    roi = resultado[y1:y1 + h_disp, x1:x1 + w_disp].astype(np.float32)

    brillo_roi = np.mean(roi)
    brillo_prenda = max(1.0, np.mean(bgr_prenda))
    factor_luz = np.clip(brillo_roi / brillo_prenda, 0.85, 1.12)
    bgr_prenda = np.clip(bgr_prenda * factor_luz, 0, 255)

    mezcla = alpha * bgr_prenda + (1.0 - alpha) * roi
    resultado[y1:y1 + h_disp, x1:x1 + w_disp] = np.clip(mezcla, 0, 255).astype(np.uint8)
    return restaurar_rostro_y_cabello(resultado, retrato_full_bgr)


def preparar_retrato_hd(frame_bgr, usar_filtro=True):
    h, w = frame_bgr.shape[:2]
    ancho_objetivo = int(h * 0.75)
    x_inicio = max(0, (w - ancho_objetivo) // 2)
    recorte = frame_bgr[:, x_inicio:x_inicio + ancho_objetivo]
    retrato_full = cv2.resize(recorte, (1152, 1536), interpolation=cv2.INTER_LANCZOS4)
    retrato_full = iluminar_y_embellecer_rapido(retrato_full) if usar_filtro else retrato_full

    retrato_768 = cv2.resize(retrato_full, (768, 1024), interpolation=cv2.INTER_AREA)
    ruta = "cliente_captura_768.jpg"
    cv2.imwrite(ruta, retrato_768, [cv2.IMWRITE_JPEG_QUALITY, 96])
    return ruta, retrato_full


def preparar_prenda_estudio(ruta_png):
    ruta_cache = f"cache_clean_{ruta_png}.jpg"
    if os.path.exists(ruta_cache):
        return ruta_cache

    img = cv2.imread(ruta_png, cv2.IMREAD_UNCHANGED)
    if img is None:
        return ruta_png

    h_orig, w_orig = img.shape[:2]
    img = img[int(h_orig * 0.28):int(h_orig * 0.78), int(w_orig * 0.14):int(w_orig * 0.86)]

    if len(img.shape) == 3 and img.shape[2] == 4:
        coords = cv2.findNonZero(img[:, :, 3])
        if coords is not None:
            xc, yc, wc, hc = cv2.boundingRect(coords)
            img = img[yc:yc + hc, xc:xc + wc]
        alpha = img[:, :, 3:4] / 255.0
        bgr = img[:, :, :3].astype(np.float32)
        combinada = (alpha * bgr + (1.0 - alpha) * 255.0).astype(np.uint8)
    else:
        combinada = img

    lienzo = np.ones((1024, 768, 3), dtype=np.uint8) * 255
    hp, wp = combinada.shape[:2]
    escala = min(700 / wp, 900 / hp)
    nw, nh = int(wp * escala), int(hp * escala)
    prenda_res = cv2.resize(combinada, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    ox, oy = (768 - nw) // 2, (1024 - nh) // 2
    lienzo[oy:oy + nh, ox:ox + nw] = prenda_res

    cv2.imwrite(ruta_cache, lienzo, [cv2.IMWRITE_JPEG_QUALITY, 96])
    return ruta_cache


def ejecutar_vton_replicate(ruta_persona, ruta_prenda, descripcion):
    token = os.environ.get("REPLICATE_API_TOKEN", "").strip()
    if not token:
        return None
    try:
        with open(ruta_persona, "rb") as f_pers, open(ruta_prenda, "rb") as f_garm:
            output = replicate.run(
                "cuuupid/idm-vton:0513734a452173b8173e907e3a59d19a36266e55b48528559432bd21c7d7e985",
                input={
                    "human_img": f_pers,
                    "garm_img": f_garm,
                    "garment_des": descripcion,
                    "category": "upper_body",
                    "steps": 25,
                    "seed": 42
                }
            )
        url_res = str(output[0]) if isinstance(output, list) else str(output)
        if url_res.startswith("http"):
            ruta_temp = f"rep_out_{int(time.time())}.jpg"
            urllib.request.urlretrieve(url_res, ruta_temp)
            if os.path.exists(ruta_temp):
                return ruta_temp
    except Exception:
        traceback.print_exc()
    return None


def extraer_ruta_resultado(res):
    if isinstance(res, str):
        return res
    if isinstance(res, dict):
        return res.get("path") or res.get("url") or res.get("image")
    if isinstance(res, (list, tuple)) and len(res) > 0:
        return extraer_ruta_resultado(res[0])
    return None


def ejecutar_vton_gratuito(ruta_persona, ruta_prenda, descripcion):
    try:
        c1 = Client("yisol/IDM-VTON")
        r1 = c1.predict(
            dict={"background": handle_file(ruta_persona), "layers": [], "composite": None},
            garm_img=handle_file(ruta_prenda),
            garment_des=descripcion,
            is_checked=True,
            is_checked_crop=False,
            denoise_steps=20,
            seed=42,
            api_name="/tryon"
        )
        ruta = extraer_ruta_resultado(r1)
        if ruta and os.path.exists(ruta):
            return ruta
    except Exception:
        pass
    return None


@app.route('/')
def index():
    return send_from_directory('.', 'index.html')


@app.route('/<path:filename>')
def static_files(filename):
    return send_from_directory('.', filename)


@app.route('/api/tryon', methods=['POST'])
def api_tryon():
    try:
        data = request.get_json()
        img_b64 = data.get('image', '')
        garment_file = data.get('garment', 'jerseyblancadama.png')
        beauty = data.get('beauty', True)

        if not os.path.exists(garment_file):
            return jsonify({"ok": False, "error": f"No se encontró {garment_file}"}), 400

        header, encoded = img_b64.split(',', 1) if ',' in img_b64 else ('', img_b64)
        img_bytes = base64.b64decode(encoded)
        frame_bgr = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)

        ruta_persona, retrato_original_full = preparar_retrato_hd(frame_bgr, usar_filtro=beauty)
        ruta_prenda = preparar_prenda_estudio(garment_file)
        config_prenda = CATALOGO_VTON.get(garment_file, {
            "desc": "authentic Columbia PFG outdoor shirt with clean hem and natural fabric folds"
        })

        ruta_generada = ejecutar_vton_replicate(
            ruta_persona, ruta_prenda, config_prenda["desc"]
        )
        if not ruta_generada:
            ruta_generada = ejecutar_vton_gratuito(
                ruta_persona, ruta_prenda, config_prenda["desc"]
            )

        if ruta_generada and os.path.exists(ruta_generada):
            img_ia = cv2.imread(ruta_generada)
            if img_ia is not None:
                img_final = mejorar_resolucion_sin_pixelado(img_ia)
                img_final = restaurar_rostro_y_cabello(img_final, retrato_original_full)
            else:
                img_final = ajuste_anatomico_respaldo_instantaneo(retrato_original_full, garment_file)
        else:
            img_final = ajuste_anatomico_respaldo_instantaneo(retrato_original_full, garment_file)

        nombre_salida = f"resultado_vton_{int(time.time())}.png"
        cv2.imwrite(nombre_salida, img_final)

        _, buffer = cv2.imencode('.jpg', img_final, [cv2.IMWRITE_JPEG_QUALITY, 95])
        res_b64 = "data:image/jpeg;base64," + base64.b64encode(buffer).decode('utf-8')

        return jsonify({"ok": True, "result_image": res_b64})
    except Exception as ex:
        traceback.print_exc()
        return jsonify({"ok": False, "error": f"Error interno: {str(ex)[:90]}"}), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5050))
    print(f"Servidor GoVane Imports VTON HD activo en http://127.0.0.1:{port}")
    app.run(host='0.0.0.0', port=port, debug=False)
