import os
import requests

GEMINI_URL = os.getenv("GEMINI_API_URL", "https://api.gemini.example/v1/vision")
GEMINI_KEY = os.getenv("GEMINI_API_KEY", "")
FLASH_URL = os.getenv("FLASH_API_URL", "https://api.flash.example/v1/vision")
FLASH_KEY = os.getenv("FLASH_API_KEY", "")


DEFECT_THRESHOLD = float(os.getenv("DEFECT_THRESHOLD", "0.75"))

def _call_api(url, api_key, image_path):
    with open(image_path, "rb") as f:
        files = {"image": f}
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        resp = requests.post(url, files=files, headers=headers, timeout=30)
        resp.raise_for_status()
        return resp.json()

def identificar_producto_automatico(image_path):
    """
    Intenta identificar el estado del producto usando Gemini, con fallback a Flash.
    Devuelve dict { label, confidence, is_defective, details }.
    """
  
    try:
        data = _call_api(GEMINI_URL, GEMINI_KEY, image_path)

        label = data.get("label") or data.get("predictions", [{}])[0].get("label", "desconocido")
        confidence = float(data.get("confidence", data.get("predictions", [{}])[0].get("score", 0.0)))
    except Exception:
     
        try:
            data = _call_api(FLASH_URL, FLASH_KEY, image_path)

            label = data.get("class") or data.get("predictions", [{}])[0].get("tag", "desconocido")
            confidence = float(data.get("score", data.get("predictions", [{}])[0].get("confidence", 0.0)))
        except Exception as e:
            return {"label": "error", "confidence": 0.0, "is_defective": False, "details": {"error": str(e)}}

    is_defective = False

    label_l = str(label).lower()
    if "damag" in label_l or "rot" in label_l or "defect" in label_l or confidence >= DEFECT_THRESHOLD:
        is_defective = True

    return {"label": label, "confidence": confidence, "is_defective": is_defective, "details": data}
