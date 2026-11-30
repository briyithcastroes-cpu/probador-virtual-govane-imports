import base64
import os
import time
import cv2
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from gradio_client import Client, handle_file

app = Flask(__name__, static_folder='.')
CORS(app)

CATALOGO_VTON = {
    "jerseyblancadama.png": {
        "desc": "crisp bright white long sleeve women Columbia PFG performance fishing shirt, sharp navy blue Columbia logo on chest and bold vertical navy blue COLUMBIA PFG lettering along the sleeve, tailored fit",
        "logo_color": (85, 45, 20),
        "manga_texto": True
    },
    "jerseyrosadadama.png": {
        "desc": "smooth rose pink long sleeve women Columbia PFG performance fishing shirt, sharp white Columbia logo on chest and bold vertical white COLUMBIA PFG lettering along the sleeve, tailored fit",
        "logo_color": (255, 255, 255),
        "manga_texto": True
    },
    "tamiamilargadamablanca.png": {
        "desc": "crisp bright white button-down long sleeve women Columbia PFG Tamiami fishing shirt with two front chest pockets and sharp blue Columbia PFG patch logo above chest pocket",
        "logo_color": (95, 50, 25),
        "manga_texto": False
    },
    "jerseycelestehombre.png": {
        "desc": "smooth light aqua blue long sleeve men Columbia PFG performance fishing shirt, sharp white Columbia logo on chest and bold vertical white COLUMBIA PFG lettering along the sleeve",
        "logo_color": (255, 255, 255),
        "manga_texto": True
    },
    "jerseynegracaballero.png": {
        "desc": "smooth jet black long sleeve men Columbia PFG performance fishing shirt, sharp white Columbia diamond logo on chest and bold vertical white COLUMBIA PFG lettering along the sleeve",
        "logo_color": (255, 255, 255),
        "manga_texto": True
    },
    "tamiamilargacaballero.png": {
        "desc": "crisp olive green button-down long sleeve men Columbia PFG Tamiami fishing shirt with two front chest pockets and sharp Columbia PFG patch logo above chest pocket",
        "logo_color": (245, 250, 245),
        "manga_texto": False
    }
}

FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def iluminar_y_embellecer_rapido(img_bgr):
    # Corrección gamma suave para aclarar sombras sin quemar blancos
    gamma = 1.18
    inv_gamma = 1.0 / gamma
    tabla = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(256)]).astype("uint8")
    aclarada = cv2.LUT(img_bgr, tabla)

    # Suavizado ligero de piel + mejora de luminosidad y tono cálido natural
    suave = cv2.bilateralFilter(aclarada, d=5, sigmaColor=22, sigmaSpace=22)
    mezcla = cv2.addWeighted(aclarada, 0.65, suave, 0.35, 0)

    lab = cv2.cvtColor(mezcla, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.3, tileGridSize=(8, 8))
    l = cv2.addWeighted(l, 0.72, clahe.apply(l), 0.28, 6)
    a = np.clip(a.astype(np.int16) + 2, 0, 255).astype(np.uint8)
    b = np.clip(b.astype(np.int16) + 3, 0, 255).astype(np.uint8)
    iluminada = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    # Enfoque sutil
    blur = cv2.GaussianBlur(iluminada, (0, 0), sigmaX=1.0)
    return cv2.addWeighted(iluminada, 1.18, blur, -0.18, 0)

def detectar_rostro(img_bgr):
    h, w = img_bgr.shape[:2]
    gris = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    caras = FACE_CASCADE.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=5, minSize=(70, 70))
    if len(caras) > 0:
        x, y, fw, fh = max(caras, key=lambda c: c[2] * c[3])
        return x + fw // 2, y + fh // 2, fw, fh
    return w // 2, int(h * 0.22), int(w * 0.20), int(h * 0.20)

def restaurar_rostro_y_cabello(img_generada, img_original_hd):
    try:
        h, w = img_generada.shape[:2]
        cx, cy, fw, fh = detectar_rostro(img_original_hd)

        # Elipse amplia que conserva rostro, cuello superior y cabello sin alterar la prenda
        rx = max(85, min(160, int(fw * 0.78)))
        ry = max(110, min(210, int(fh * 0.92)))

        mascara = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(mascara, (cx, cy), (rx, ry), 0, 0, 360, 1.0, -1)
        mascara = cv2.GaussianBlur(mascara, (55, 55), 20)
        m3 = np.repeat(mascara[:, :, np.newaxis], 3, axis=2)

        combinada = (img_original_hd.astype(np.float32) * m3 +
                     img_generada.astype(np.float32) * (1.0 - m3))
        return np.clip(combinada, 0, 255).astype(np.uint8)
    except Exception:
        return img_generada

def estampar_columbia_pfg(img_bgr, config_prenda, rostro_info):
    try:
        h, w = img_bgr.shape[:2]
        cx, cy, fw, fh = rostro_info
        color = config_prenda["logo_color"]
        capa = np.zeros_like(img_bgr)

        # 1. Logo "Columbia" en el pecho izquierdo del usuario (lado derecho de la imagen)
        pecho_x = min(w - 135, max(int(w * 0.52), cx + int(fw * 0.18)))
        pecho_y = min(int(h * 0.55), cy + int(fh * 1.38))

        pts = np.array([
            [pecho_x, pecho_y - 6],
            [pecho_x + 6, pecho_y],
            [pecho_x, pecho_y + 6],
            [pecho_x - 6, pecho_y]
        ], np.int32)
        cv2.polylines(capa, [pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
        cv2.putText(capa, "Columbia", (pecho_x + 11, pecho_y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.56, color, 2, cv2.LINE_AA)

        # 2. Estampado vertical "COLUMBIA PFG" en la manga larga izquierda (lado derecho de la foto)
        if config_prenda.get("manga_texto", False):
            lienzo = np.zeros((340, 110, 3), dtype=np.uint8)
            cv2.putText(lienzo, "COLUMBIA", (6, 38),
                        cv2.FONT_HERSHEY_DUPLEX, 0.72, color, 2, cv2.LINE_AA)
            cv2.putText(lienzo, "PFG", (28, 72),
                        cv2.FONT_HERSHEY_DUPLEX, 0.80, color, 2, cv2.LINE_AA)

            M = cv2.getRotationMatrix2D((55, 170), -82, 1.0)
            manga_rot = cv2.warpAffine(lienzo, M, (110, 340), flags=cv2.INTER_LINEAR)

            manga_x = min(w - 115, max(int(w * 0.62), cx + int(fw * 0.85)))
            manga_y = min(h - 345, cy + int(fh * 1.45))

            if manga_x >= 0 and manga_y >= 0:
                roi = capa[manga_y:manga_y + 340, manga_x:manga_x + 110]
                capa[manga_y:manga_y + 340, manga_x:manga_x + 110] = cv2.maximum(roi, manga_rot)

        mascara = (cv2.cvtColor(capa, cv2.COLOR_BGR2GRAY) > 8).astype(np.float32)
        mascara = cv2.GaussianBlur(mascara, (3, 3), 0.5) * 0.88
        m3 = np.repeat(mascara[:, :, np.newaxis], 3, axis=2)

        resultado = img_bgr.astype(np.float32) * (1.0 - m3) + capa.astype(np.float32) * m3
        return np.clip(resultado, 0, 255).astype(np.uint8)
    except Exception:
        return img_bgr

def preparar_retrato_hd(frame_bgr, usar_filtro=True):
    h, w = frame_bgr.shape[:2]
    ancho_objetivo = int(h * 0.75)
    x_inicio = max(0, (w - ancho_objetivo) // 2)
    recorte = frame_bgr[:, x_inicio:x_inicio + ancho_objetivo]
    retrato = cv2.resize(recorte, (768, 1024), interpolation=cv2.INTER_CUBIC)
    retrato = iluminar_y_embellecer_rapido(retrato) if usar_filtro else retrato
    ruta = "cliente_captura_768.jpg"
    cv2.imwrite(ruta, retrato, [cv2.IMWRITE_JPEG_QUALITY, 96])
    return ruta, retrato

def preparar_prenda_estudio(ruta_png):
    ruta_cache = f"cache_{ruta_png}.jpg"
    if os.path.exists(ruta_cache):
        return ruta_cache

    img = cv2.imread(ruta_png, cv2.IMREAD_UNCHANGED)
    if img is None:
        return ruta_png

    h_orig, w_orig = img.shape[:2]
    img = img[int(h_orig * 0.19):int(h_orig * 0.82), int(w_orig * 0.08):int(w_orig * 0.92)]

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
    escala = min(720 / wp, 940 / hp)
    nw, nh = int(wp * escala), int(hp * escala)
    prenda_res = cv2.resize(combinada, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    ox, oy = (768 - nw) // 2, (1024 - nh) // 2
    lienzo[oy:oy + nh, ox:ox + nw] = prenda_res

    cv2.imwrite(ruta_cache, lienzo, [cv2.IMWRITE_JPEG_QUALITY, 96])
    return ruta_cache

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/<path:filename>')
def static_files(filename):
    return send_from_directory('.', filename)

@app.route('/api/tryon', methods=['POST'])
def api_tryon():
    data = request.get_json()
    img_b64 = data.get('image', '')
    garment_file = data.get('garment', 'jerseyblancadama.png')
    beauty = data.get('beauty', True)

    if not os.path.exists(garment_file):
        return jsonify({"ok": False, "error": f"No se encontró {garment_file} en la carpeta."}), 400

    header, encoded = img_b64.split(',', 1) if ',' in img_b64 else ('', img_b64)
    img_bytes = base64.b64decode(encoded)
    frame_bgr = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)

    ruta_persona, retrato_original_hd = preparar_retrato_hd(frame_bgr, usar_filtro=beauty)
    rostro_info = detectar_rostro(retrato_original_hd)
    ruta_prenda = preparar_prenda_estudio(garment_file)
    config_prenda = CATALOGO_VTON.get(garment_file, {
        "desc": "Columbia PFG outdoor shirt with crisp logos",
        "logo_color": (255, 255, 255),
        "manga_texto": True
    })

    try:
        client = Client("yisol/IDM-VTON")
        result = client.predict(
            dict={"background": handle_file(ruta_persona), "layers": [], "composite": None},
            garm_img=handle_file(ruta_prenda),
            garment_des=config_prenda["desc"],
            is_checked=True,
            is_checked_crop=False,
            denoise_steps=24,
            seed=42,
            api_name="/tryon"
        )
        ruta_generada = result[0] if isinstance(result, (list, tuple)) else result
    except Exception as e1:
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
            ruta_generada = result_ootd[0]["image"] if isinstance(result_ootd[0], dict) else result_ootd[0]
        except Exception as e2:
            return jsonify({"ok": False, "error": f"Servidores IA ocupados: {str(e2)[:80]}"}), 500

    img_final = cv2.imread(ruta_generada)
    if img_final is not None:
        img_final = cv2.resize(img_final, (768, 1024), interpolation=cv2.INTER_CUBIC)
        img_final = restaurar_rostro_y_cabello(img_final, retrato_original_hd)
        img_final = estampar_columbia_pfg(img_final, config_prenda, rostro_info)

    nombre_salida = f"resultado_vton_{int(time.time())}.png"
    cv2.imwrite(nombre_salida, img_final)

    _, buffer = cv2.imencode('.jpg', img_final, [cv2.IMWRITE_JPEG_QUALITY, 94])
    res_b64 = "data:image/jpeg;base64," + base64.b64encode(buffer).decode('utf-8')

    return jsonify({"ok": True, "result_image": res_b64})

if __name__ == '__main__':
    print("Servidor GoVane Imports VTON HD activo en http://127.0.0.1:5050")
    app.run(host='127.0.0.1', port=5050, debug=False)