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
    img = img[int(h_orig * 0.21):int(h_orig * 0.76), int(w_orig * 0.12):int(w_orig * 0.88)]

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


def extraer_ruta_resultado(res):
    if isinstance(res, str):
        return res
    if isinstance(res, dict):
        return res.get("path") or res.get("url") or res.get("image")
    if isinstance(res, (list, tuple)) and len(res) > 0:
        return extraer_ruta_resultado(res[0])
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

        ruta_generada = None
        try:
            client = Client("yisol/IDM-VTON")
            result = client.predict(
                dict={"background": handle_file(ruta_persona), "layers": [], "composite": None},
                garm_img=handle_file(ruta_prenda),
                garment_des=config_prenda["desc"],
                is_checked=True,
                is_checked_crop=False,
                denoise_steps=20,
                seed=42,
                api_name="/tryon"
            )
            ruta_generada = extraer_ruta_resultado(result)
        except Exception:
            try:
                client_ootd = Client("levihsu/OOTDiffusion")
                result_ootd = client_ootd.predict(
                    vton_img=handle_file(ruta_persona),
                    garm_img=handle_file(ruta_prenda),
                    n_samples=1,
                    n_steps=20,
                    image_scale=2.0,
                    seed=42,
                    api_name="/process_hd"
                )
                ruta_generada = extraer_ruta_resultado(result_ootd)
            except Exception as e2:
                return jsonify({"ok": False, "error": f"Servidores IA ocupados: {str(e2)[:90]}"}), 500

        if not ruta_generada or not os.path.exists(ruta_generada):
            return jsonify({"ok": False, "error": "La IA no devolvió imagen válida. Intenta de nuevo."}), 500

        img_final = cv2.imread(ruta_generada)
        if img_final is None:
            return jsonify({"ok": False, "error": "No se pudo leer la imagen generada."}), 500

        img_final = mejorar_resolucion_sin_pixelado(img_final)
        img_final = restaurar_rostro_y_cabello(img_final, retrato_original_full)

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