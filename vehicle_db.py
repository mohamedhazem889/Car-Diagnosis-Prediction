import json
import time
from pathlib import Path
from typing import Optional

import requests

NHTSA_BASE = "https://vpic.nhtsa.dot.gov/api/vehicles"
CACHE_DIR = Path(__file__).parent / "data" / "nhtsa_cache"
CACHE_TTL = 86400  # 24 hours


def _ensure_cache_dir():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _get_cached(key: str) -> Optional[dict]:
    cache_file = CACHE_DIR / f"{key}.json"
    if cache_file.exists():
        try:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            if time.time() - data.get("timestamp", 0) < CACHE_TTL:
                return data.get("payload")
        except Exception:
            pass
    return None


def _set_cached(key: str, payload):
    _ensure_cache_dir()
    cache_file = CACHE_DIR / f"{key}.json"
    cache_file.write_text(
        json.dumps({"timestamp": time.time(), "payload": payload}, ensure_ascii=False),
        encoding="utf-8",
    )


def get_all_makes() -> list[dict]:
    """Get all vehicle makes from NHTSA API with caching."""
    cached = _get_cached("all_makes")
    if cached is not None:
        return cached

    try:
        url = f"{NHTSA_BASE}/GetAllMakes?format=json"
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        makes = []
        for item in data.get("Results", []):
            make_name = item.get("Make_Name", "")
            if make_name:
                makes.append({
                    "make_id": item.get("Make_ID", ""),
                    "make_name": make_name,
                })

        makes.sort(key=lambda x: x["make_name"])
        _set_cached("all_makes", makes)
        return makes
    except Exception as e:
        print(f"[nhtsa] Failed to get makes: {e}")
        return _get_fallback_makes()


def get_models_for_make(make_name: str) -> list[dict]:
    """Get all models for a specific make from NHTSA API."""
    cache_key = f"models_{make_name.lower().replace(' ', '_')}"
    cached = _get_cached(cache_key)
    if cached is not None:
        return cached

    try:
        url = f"{NHTSA_BASE}/GetModelsForMake/{make_name}?format=json"
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        models = []
        seen = set()
        for item in data.get("Results", []):
            model_name = item.get("Model_Name", "")
            if model_name and model_name not in seen:
                seen.add(model_name)
                models.append({
                    "model_id": item.get("Model_ID", ""),
                    "model_name": model_name,
                    "make_name": item.get("Make_Name", make_name),
                })

        models.sort(key=lambda x: x["model_name"])
        _set_cached(cache_key, models)
        return models
    except Exception as e:
        print(f"[nhtsa] Failed to get models for {make_name}: {e}")
        return []


def get_models_for_make_year(make_name: str, year: int) -> list[dict]:
    """Get models for a specific make and year from NHTSA API."""
    cache_key = f"models_{make_name.lower().replace(' ', '_')}_{year}"
    cached = _get_cached(cache_key)
    if cached is not None:
        return cached

    try:
        url = f"{NHTSA_BASE}/GetModelsForMakeYear/make/{make_name}/modelyear/{year}?format=json"
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        models = []
        seen = set()
        for item in data.get("Results", []):
            model_name = item.get("Model_Name", "")
            if model_name and model_name not in seen:
                seen.add(model_name)
                models.append({
                    "model_id": item.get("Model_ID", ""),
                    "model_name": model_name,
                    "make_name": item.get("Make_Name", make_name),
                    "year": year,
                })

        models.sort(key=lambda x: x["model_name"])
        _set_cached(cache_key, models)
        return models
    except Exception as e:
        print(f"[nhtsa] Failed to get models for {make_name} {year}: {e}")
        return []


def validate_vehicle(make: str, model: str, year: int) -> dict:
    """Validate a vehicle combination against NHTSA database."""
    result = {
        "make": make,
        "model": model,
        "year": year,
        "make_valid": False,
        "model_valid": False,
        "suggestion": None,
    }

    all_makes = get_all_makes()
    make_lower = make.lower()

    matched_make = None
    for m in all_makes:
        if m["make_name"].lower() == make_lower:
            matched_make = m["make_name"]
            result["make_valid"] = True
            break

    if not matched_make:
        for m in all_makes:
            if make_lower in m["make_name"].lower() or m["make_name"].lower() in make_lower:
                matched_make = m["make_name"]
                result["make_valid"] = True
                result["suggestion"] = m["make_name"]
                break

    if matched_make:
        models = get_models_for_make_year(matched_make, year)
        if not models:
            models = get_models_for_make(matched_make)

        model_lower = model.lower()
        for m in models:
            if m["model_name"].lower() == model_lower:
                result["model_valid"] = True
                break

        if not result["model_valid"]:
            for m in models:
                if model_lower in m["model_name"].lower() or m["model_name"].lower() in model_lower:
                    result["model_valid"] = True
                    result["suggestion"] = f"{matched_make} {m['model_name']}"
                    break

    return result


def get_popular_makes() -> list[str]:
    """Get a list of popular makes for quick selection."""
    return [
        "Toyota", "Honda", "Ford", "Chevrolet", "Nissan",
        "BMW", "Mercedes-Benz", "Hyundai", "Kia", "Volkswagen",
        "Audi", "Lexus", "Acura", "Jeep", "Dodge",
        "Ram", "GMC", "Cadillac", "Subaru", "Mazda",
        "Volvo", "Infiniti", "Lincoln", "Buick", "Chrysler",
        "Mitsubishi", "Land Rover", "Mini", "Porsche", "Tesla",
        "Jaguar", "Genesis", "Alfa Romeo", "Fiat", "Peugeot",
        "Renault", "Skoda", "Seat", "Suzuki", "Isuzu",
        "Daihatsu", "Saab", "Pontiac", "Saturn", "Hummer",
    ]


def get_popular_makes_ar() -> dict:
    """Get Arabic names for popular makes."""
    return {
        "Toyota": "تويوتا",
        "Honda": "هوندا",
        "Ford": "فورد",
        "Chevrolet": "شيفروليه",
        "Nissan": "نيسان",
        "BMW": "بي إم دبليو",
        "Mercedes-Benz": "مرسيدس",
        "Hyundai": "هيونداي",
        "Kia": "كيا",
        "Volkswagen": "فولكس فاجن",
        "Audi": "أودي",
        "Lexus": "لكزس",
        "Acura": "أكورا",
        "Jeep": "جيب",
        "Dodge": "دودج",
        "Ram": "رام",
        "GMC": "جي إم سي",
        "Cadillac": "كاديلاك",
        "Subaru": "سوبارو",
        "Mazda": "مازدا",
        "Volvo": "فولفو",
        "Infiniti": "إنفينيتي",
        "Lincoln": "لينكولن",
        "Buick": "بيويك",
        "Chrysler": "كرايسلر",
        "Mitsubishi": "ميتسوبيشي",
        "Land Rover": "لاند روفر",
        "Mini": "ميني",
        "Porsche": "بورش",
        "Tesla": "تسلا",
        "Jaguar": "جاغوار",
        "Genesis": "جينيسيس",
    }


def _get_fallback_makes() -> list[dict]:
    """Fallback list of makes when API is unavailable."""
    popular = get_popular_makes()
    return [{"make_id": "", "make_name": m} for m in popular]


def clear_cache():
    """Clear all cached NHTSA data."""
    if CACHE_DIR.exists():
        for f in CACHE_DIR.glob("*.json"):
            f.unlink()
        print("[nhtsa] Cache cleared")
