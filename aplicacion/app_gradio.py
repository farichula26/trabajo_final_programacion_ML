"""Interfaz web (Gradio) para clasificar especies de corteza a partir de una foto subida.

Ejecución: .venv/bin/python aplicacion/app_gradio.py
"""

import os

import cv2
import gradio as gr

# Se reutiliza exactamente el mismo preprocesamiento LBP del script de webcam
from webcam_lbp import cargar_modelo_entrenado, predecir_corteza, convertir_mapa_a_imagen, ruta_modelo

carpeta_script = os.path.dirname(os.path.abspath(__file__))
ruta_dataset = os.path.join(carpeta_script, "..", "BarkVN-50")
cantidad_top = 5

modelo, escalador, configuraciones_lbp = cargar_modelo_entrenado(ruta_modelo)


def clasificar_imagen(imagen_rgb):
    """Devuelve las especies más probables y el mapa LBP (8, 1) de la imagen subida."""
    if imagen_rgb is None:
        gr.Warning("Primero suba una imagen de corteza.")
        return None, None
    # Gradio entrega la imagen en RGB; el preprocesamiento espera BGR (formato de OpenCV)
    imagen_bgr = cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2BGR)
    top_predicciones, mapa_lbp = predecir_corteza(
        imagen_bgr, modelo, escalador, configuraciones_lbp, cantidad=cantidad_top)
    confianzas = {}
    for especie, porcentaje in top_predicciones:
        confianzas[especie] = float(porcentaje) / 100
    return confianzas, convertir_mapa_a_imagen(mapa_lbp)


def buscar_ejemplos(ruta_dataset, cantidad=3):
    """Toma la primera foto de las primeras 'cantidad' especies del dataset, si existe."""
    ejemplos = []
    if not os.path.isdir(ruta_dataset):
        return ejemplos
    for especie in sorted(os.listdir(ruta_dataset)):
        ruta_especie = os.path.join(ruta_dataset, especie)
        if not os.path.isdir(ruta_especie):
            continue
        imagenes = sorted(os.listdir(ruta_especie))
        if len(imagenes) > 0:
            ejemplos.append([os.path.join(ruta_especie, imagenes[0])])
        if len(ejemplos) == cantidad:
            break
    return ejemplos


def crear_interfaz():
    """Construye la interfaz de Gradio."""
    ejemplos = buscar_ejemplos(ruta_dataset)
    if len(ejemplos) == 0:
        ejemplos = None
    interfaz = gr.Interface(
        fn=clasificar_imagen,
        inputs=gr.Image(type="numpy", label="Foto de corteza"),
        outputs=[
            gr.Label(num_top_classes=cantidad_top, label="Especies más probables"),
            gr.Image(label="Mapa de textura LBP (P=8, R=1)"),
        ],
        title="Clasificador de especies maderables por textura de corteza",
        description=(
            "Suba una foto cercana de la corteza del árbol y presione **Clasificar**. "
            "El modelo usa Local Binary Patterns (LBP) uniforme multiescala "
            "y una SVM entrenada con el dataset BarkVN-50 (50 especies)."
        ),
        examples=ejemplos,
        flagging_mode="never",
        submit_btn="Clasificar",
        clear_btn="Limpiar",
    )
    return interfaz


def principal():
    interfaz = crear_interfaz()
    interfaz.launch()


if __name__ == "__main__":
    principal()
