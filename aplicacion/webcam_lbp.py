"""Clasificación en vivo de especies de corteza con LBP multiescala y la cámara web.

Teclas: [ESPACIO] inferir una vez | [T] inferencia en tiempo real | [Q] o [ESC] salir.
"""

import os
import pickle

import cv2
import numpy as np
from skimage.feature import local_binary_pattern

# Rutas resueltas desde la ubicación de este archivo
carpeta_script = os.path.dirname(os.path.abspath(__file__))
ruta_modelo = os.path.join(carpeta_script, "..", "modelo", "modelo_lbp_madera.pkl")

# Parámetros de la interfaz y del preprocesamiento (iguales al entrenamiento)
tamano_roi = 260
tamano_lbp = (256, 256)
ventana_camara = "Clasificador de Corteza LBP - Webcam"
ventana_lbp = "Mapa de Textura LBP"
fuente = cv2.FONT_HERSHEY_SIMPLEX


def cargar_modelo_entrenado(ruta_modelo):
    """Carga el diccionario guardado por el cuaderno de entrenamiento."""
    if not os.path.isfile(ruta_modelo):
        raise FileNotFoundError(
            f"No se encontró el modelo en {ruta_modelo}. "
            "Ejecute primero cuaderno/entrenamiento_LBP.ipynb."
        )
    with open(ruta_modelo, "rb") as archivo:
        paquete_modelo = pickle.load(archivo)
    modelo = paquete_modelo["modelo"]
    escalador = paquete_modelo["escalador"]
    configuraciones_lbp = paquete_modelo["configuraciones_lbp"]
    return modelo, escalador, configuraciones_lbp


def calcular_coordenadas_roi(alto, ancho):
    """Devuelve (x1, y1, x2, y2) del recuadro cuadrado centrado en el fotograma."""
    x1 = (ancho - tamano_roi) // 2
    y1 = (alto - tamano_roi) // 2
    x2 = x1 + tamano_roi
    y2 = y1 + tamano_roi
    return x1, y1, x2, y2


def preparar_imagen_gris(recorte_roi):
    """Convierte el recorte BGR a escala de grises de 256x256."""
    imagen_gris = cv2.cvtColor(recorte_roi, cv2.COLOR_BGR2GRAY)
    imagen_gris = cv2.resize(imagen_gris, tamano_lbp)
    return imagen_gris


def calcular_mapa_lbp(imagen_gris, puntos, radio):
    """Calcula el mapa LBP uniforme (valores entre 0 y puntos + 1)."""
    return local_binary_pattern(imagen_gris, puntos, radio, method="uniform")


def calcular_histograma_lbp(mapa_lbp, puntos):
    """Histograma normalizado del mapa LBP con n_bins = puntos + 2."""
    n_bins = puntos + 2
    histograma, _ = np.histogram(mapa_lbp.ravel(), bins=n_bins, range=(0, n_bins))
    histograma = histograma.astype("float64")
    histograma = histograma / (histograma.sum() + 1e-7)
    return histograma


def extraer_caracteristicas_lbp(recorte_roi, configuraciones_lbp):
    """Devuelve el vector LBP multiescala y el mapa LBP de la primera escala."""
    imagen_gris = preparar_imagen_gris(recorte_roi)
    histogramas = []
    mapa_primera_escala = None
    for puntos, radio in configuraciones_lbp:
        mapa_lbp = calcular_mapa_lbp(imagen_gris, puntos, radio)
        if mapa_primera_escala is None:
            mapa_primera_escala = mapa_lbp
        histogramas.append(calcular_histograma_lbp(mapa_lbp, puntos))
    vector = np.concatenate(histogramas)
    return vector, mapa_primera_escala


def predecir_corteza(recorte_roi, modelo, escalador, configuraciones_lbp, cantidad=3):
    """Devuelve las 'cantidad' especies más probables como (especie, porcentaje) y el mapa LBP."""
    vector, mapa_lbp = extraer_caracteristicas_lbp(recorte_roi, configuraciones_lbp)
    vector_escalado = escalador.transform(vector.reshape(1, -1))
    probabilidades = modelo.predict_proba(vector_escalado)[0]
    # Las columnas de predict_proba siguen el orden de modelo.classes_
    indices_ordenados = np.argsort(probabilidades)[::-1]
    top_predicciones = []
    for indice in indices_ordenados[:cantidad]:
        especie = str(modelo.classes_[indice])
        porcentaje = probabilidades[indice] * 100
        top_predicciones.append((especie, porcentaje))
    return top_predicciones, mapa_lbp


def convertir_mapa_a_imagen(mapa_lbp):
    """Normaliza el mapa LBP al rango 0-255 para mostrarlo en escala de grises."""
    imagen = cv2.normalize(mapa_lbp, None, 0, 255, cv2.NORM_MINMAX)
    return imagen.astype("uint8")


def dibujar_panel_oscuro(fotograma, y1, y2):
    """Oscurece una franja horizontal del fotograma (panel semitransparente)."""
    ancho = fotograma.shape[1]
    copia = fotograma.copy()
    cv2.rectangle(copia, (0, y1), (ancho, y2), (0, 0, 0), -1)
    cv2.addWeighted(copia, 0.65, fotograma, 0.35, 0, fotograma)


def dibujar_interfaz(fotograma, coordenadas_roi, top_predicciones, tiempo_real_activo):
    """Dibuja recuadro guía, panel superior con Top-3 y barra inferior de teclas."""
    alto, ancho = fotograma.shape[:2]
    x1, y1, x2, y2 = coordenadas_roi

    # Panel superior con el Top-3
    alto_panel = 115
    dibujar_panel_oscuro(fotograma, 0, alto_panel)
    if tiempo_real_activo:
        texto_modo = "Modo: TIEMPO REAL"
        color_modo = (0, 255, 0)
    else:
        texto_modo = "Modo: BAJO DEMANDA"
        color_modo = (0, 200, 255)
    cv2.putText(fotograma, texto_modo, (10, 22), fuente, 0.55, color_modo, 1, cv2.LINE_AA)

    if len(top_predicciones) == 0:
        cv2.putText(fotograma, "Presione ESPACIO para inferir", (10, 60),
                    fuente, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    else:
        posicion_y = 50
        for numero, (especie, porcentaje) in enumerate(top_predicciones, start=1):
            if numero == 1:
                color = (0, 255, 0)
            else:
                color = (230, 230, 230)
            texto = f"{numero}. {especie}: {porcentaje:.1f}%"
            cv2.putText(fotograma, texto, (10, posicion_y), fuente, 0.6, color, 1, cv2.LINE_AA)
            posicion_y = posicion_y + 25

    # Recuadro guía central
    cv2.rectangle(fotograma, (x1, y1), (x2, y2), (0, 255, 0), 2)
    # Texto debajo del recuadro para no chocar con el panel superior en 640x480
    cv2.putText(fotograma, "Encuadre la corteza aqui", (x1, y2 + 22),
                fuente, 0.55, (0, 255, 0), 1, cv2.LINE_AA)

    # Barra inferior con instrucciones
    dibujar_panel_oscuro(fotograma, alto - 35, alto)
    cv2.putText(fotograma, "[ESPACIO] Inferir | [T] Tiempo real | [Q] Salir", (10, alto - 12),
                fuente, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return fotograma


def iniciar_webcam(indice_camara=0):
    """Abre la cámara web y valida que funcione."""
    camara = cv2.VideoCapture(indice_camara)
    if not camara.isOpened():
        raise RuntimeError(f"No se pudo abrir la cámara web con índice {indice_camara}.")
    return camara


def principal():
    modelo, escalador, configuraciones_lbp = cargar_modelo_entrenado(ruta_modelo)
    print("Modelo cargado. Configuraciones LBP:", configuraciones_lbp)
    primera_configuracion = configuraciones_lbp[0]

    camara = iniciar_webcam(0)
    tiempo_real_activo = False
    top_predicciones = []
    try:
        while True:
            exito, fotograma = camara.read()
            if not exito:
                print("No se pudo leer un fotograma de la cámara.")
                break

            alto, ancho = fotograma.shape[:2]
            if alto < tamano_roi or ancho < tamano_roi:
                raise RuntimeError("La resolución de la cámara es menor que el recuadro de 260x260.")
            coordenadas_roi = calcular_coordenadas_roi(alto, ancho)
            x1, y1, x2, y2 = coordenadas_roi
            # Copia limpia del recorte antes de dibujar encima del fotograma
            recorte_roi = fotograma[y1:y2, x1:x2].copy()

            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord("q") or tecla == ord("Q") or tecla == 27:
                break
            if tecla == ord("t") or tecla == ord("T"):
                tiempo_real_activo = not tiempo_real_activo
                print("Tiempo real:", "activado" if tiempo_real_activo else "desactivado")

            if tiempo_real_activo or tecla == 32:
                top_predicciones, mapa_lbp = predecir_corteza(
                    recorte_roi, modelo, escalador, configuraciones_lbp)
                if tecla == 32:
                    print("Top-3:", top_predicciones)
            else:
                # Mapa LBP en vivo de la primera escala, aunque no se clasifique
                mapa_lbp = calcular_mapa_lbp(preparar_imagen_gris(recorte_roi),
                                             primera_configuracion[0], primera_configuracion[1])

            dibujar_interfaz(fotograma, coordenadas_roi, top_predicciones, tiempo_real_activo)
            cv2.imshow(ventana_camara, fotograma)
            cv2.imshow(ventana_lbp, convertir_mapa_a_imagen(mapa_lbp))
    finally:
        camara.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    principal()
