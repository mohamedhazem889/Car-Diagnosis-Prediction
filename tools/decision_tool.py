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


def recommend_repair_or_replace(component: str, age_years: float, mileage_km: float) -> dict:
    """Recommend repair or replace based on component age and mileage."""
    lifecycle = _load_lifecycle()

    comp = lifecycle.get(component.lower().replace(" ", "_"))
    if not comp:
        return {"error": f"Component '{component}' not found in database"}

    expected_years = comp.get("expected_years", {})
    expected_km = comp.get("expected_km", {})
    repairable = comp.get("repairable", False)

    min_years = expected_years.get("min", 0)
    max_years = expected_years.get("max", 10)
    min_km = expected_km.get("min", 0)
    max_km = expected_km.get("max", 150000)

    age_ratio = age_years / max_years if max_years > 0 else 0
    km_ratio = mileage_km / max_km if max_km > 0 else 0

    is_old = age_ratio > 1.0 or km_ratio > 1.0
    is_near_end = age_ratio > 0.8 or km_ratio > 0.8

    if is_old:
        recommendation = "replace"
        reason_en = f"Component is past its expected lifespan ({max_years} years / {max_km:,} km). Replacement recommended."
        reason_ar = f"القطعة تجاوزت عمرها المتوقع ({max_years} سنوات / {max_km:,} كم). يُنصح بالتبديل."
    elif is_near_end:
        recommendation = "replace"
        reason_en = f"Component is nearing end of life ({max_years} years / {max_km:,} km). Consider replacement."
        reason_ar = f"القطعة قربت من نهاية عمرها ({max_years} سنوات / {max_km:,} كم). فكر في التبديل."
    elif repairable:
        recommendation = "repair"
        reason_en = "Component is within expected lifespan and can be repaired."
        reason_ar = "القطعة ضمن عمرها المتوقع ويمكن إصلاحها."
    else:
        recommendation = "replace"
        reason_en = "Component is not repairable. Replacement is the only option."
        reason_ar = "القطعة غير قابلة للإصلاح. التبديل هو الخيار الوحيد."

    return {
        "component": component,
        "recommendation": recommendation,
        "reason_en": reason_en,
        "reason_ar": reason_ar,
        "repairable": repairable,
        "age_years": age_years,
        "mileage_km": mileage_km,
        "expected_years": expected_years,
        "expected_km": expected_km,
        "is_old": is_old,
        "is_near_end": is_near_end,
    }


@tool
def recommend_action(component: str, age_years: float, mileage_km: float) -> str:
    """Recommend repair or replace based on component age and mileage.
    Use this to advise the driver whether to repair or replace a component.

    Args:
        component: Component name (e.g., 'brake_pads', 'battery', 'spark_plugs')
        age_years: Component age in years
        mileage_km: Vehicle mileage in kilometers

    Returns:
        JSON string with recommendation (repair/replace) and reasoning
    """
    result = recommend_repair_or_replace(component, age_years, mileage_km)
    return json.dumps(result, ensure_ascii=False, indent=2)
