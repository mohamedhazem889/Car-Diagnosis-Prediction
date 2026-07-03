import json
from pathlib import Path
from langchain.tools import tool

_lifecycle_cache = None


def _load_lifecycle() -> dict:
    global _lifecycle_cache
    if _lifecycle_cache is not None:
        return _lifecycle_cache

    lifecycle_path = Path(__file__).parent.parent / "rag" / "data" / "component_lifecycle.json"
    if lifecycle_path.exists():
        with open(lifecycle_path, "r", encoding="utf-8") as f:
            _lifecycle_cache = json.load(f)
            return _lifecycle_cache

    _lifecycle_cache = {}
    return _lifecycle_cache


def estimate_health_score(component: str, age_years: float, mileage_km: float) -> dict:
    """Estimate component health percentage based on age and mileage."""
    lifecycle = _load_lifecycle()

    comp = lifecycle.get(component.lower().replace(" ", "_"))
    if not comp:
        return {"error": f"Component '{component}' not found in database"}

    expected_years = comp.get("expected_years", {})
    expected_km = comp.get("expected_km", {})

    max_years = expected_years.get("max", 10)
    max_km = expected_km.get("max", 150000)

    age_ratio = min(age_years / max_years, 1.0) if max_years > 0 else 0
    km_ratio = min(mileage_km / max_km, 1.0) if max_km > 0 else 0

    health = 100 - (age_ratio * 50 + km_ratio * 50)
    health = max(0, min(100, health))

    if health >= 70:
        status = "good"
        status_ar = "جيدة"
    elif health >= 40:
        status = "fair"
        status_ar = "مقبولة"
    elif health >= 20:
        status = "poor"
        status_ar = "ضعيفة"
    else:
        status = "critical"
        status_ar = "حرجة"

    remaining_years = max(0, max_years - age_years)
    remaining_km = max(0, max_km - mileage_km)

    return {
        "component": component,
        "health_percentage": round(health, 1),
        "status": status,
        "status_ar": status_ar,
        "age_years": age_years,
        "mileage_km": mileage_km,
        "expected_years": expected_years,
        "expected_km": expected_km,
        "remaining_years": round(remaining_years, 1),
        "remaining_km": round(remaining_km),
    }


@tool
def estimate_component_health(component: str, age_years: float, mileage_km: float) -> str:
    """Estimate component health percentage (0-100%) based on age and mileage.
    Use this to tell the driver how healthy a component is.

    Args:
        component: Component name (e.g., 'brake_pads', 'battery', 'spark_plugs')
        age_years: Component age in years
        mileage_km: Vehicle mileage in kilometers

    Returns:
        JSON string with health score, status, remaining life
    """
    result = estimate_health_score(component, age_years, mileage_km)
    return json.dumps(result, ensure_ascii=False, indent=2)
