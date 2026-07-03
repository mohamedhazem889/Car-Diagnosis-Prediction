import json
import requests
from langchain.tools import tool

NHTSA_BASE = "https://api.nhtsa.gov"


def get_recalls(make: str, model: str, year: int) -> list:
    """Get recalls for a specific vehicle from NHTSA API."""
    try:
        url = f"{NHTSA_BASE}/recalls/recallsByVehicle"
        params = {
            "make": make,
            "model": model,
            "modelYear": year,
        }
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()
        return data.get("results", [])
    except Exception as e:
        print(f"[recall] Error fetching recalls: {e}")
        return []


def format_recall(recall: dict) -> dict:
    """Format a recall entry for display."""
    return {
        "id": recall.get("NHTSACampaignNumber", ""),
        "date": recall.get("ReportReceivedDate", ""),
        "component": recall.get("Component", ""),
        "summary": recall.get("Summary", ""),
        "consequence": recall.get("Consequence", ""),
        "remedy": recall.get("Remedy", ""),
        "vehicle": f"{recall.get('ModelYear', '')} {recall.get('Make', '')} {recall.get('Model', '')}",
    }


def get_complaints(make: str, model: str, year: int) -> list:
    """Get complaints for a specific vehicle from NHTSA API."""
    try:
        url = f"{NHTSA_BASE}/complaints/complaintsByVehicle"
        params = {
            "make": make,
            "model": model,
            "modelYear": year,
            "issueType": "complaint",
        }
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()
        return data.get("results", [])
    except Exception as e:
        print(f"[recall] Error fetching complaints: {e}")
        return []


@tool
def check_vehicle_recalls(make: str, model: str, year: int) -> str:
    """Check for recalls, complaints, and service bulletins for a specific vehicle.
    Use this to inform the driver about known issues with their vehicle.

    Args:
        make: Vehicle make (e.g., 'Toyota')
        model: Vehicle model (e.g., 'Corolla')
        year: Vehicle year (e.g., 2018)

    Returns:
        JSON string with recalls, complaints count, and formatted data
    """
    recalls = get_recalls(make, model, year)
    complaints = get_complaints(make, model, year)

    formatted_recalls = [format_recall(r) for r in recalls[:10]]

    relevant_recalls = []
    for recall in formatted_recalls:
        summary = recall.get("summary", "").lower()
        component = recall.get("component", "").lower()
        relevant_recalls.append({
            "id": recall["id"],
            "date": recall["date"],
            "component": recall["component"],
            "summary": recall["summary"][:200],
            "consequence": recall["consequence"][:200],
            "remedy": recall["remedy"][:200],
        })

    result = {
        "vehicle": f"{year} {make} {model}",
        "total_recalls": len(recalls),
        "total_complaints": len(complaints),
        "recalls": relevant_recalls,
        "has_recalls": len(recalls) > 0,
        "has_complaints": len(complaints) > 0,
    }

    if recalls:
        result["message"] = f"Found {len(recalls)} recalls for {year} {make} {model}. Review these with your mechanic."
        result["message_ar"] = f"تم العثور على {len(recalls)} استدعاءات لـ {year} {make} {model}. راجعها مع الميكانيكي."
    else:
        result["message"] = f"No recalls found for {year} {make} {model}."
        result["message_ar"] = f"لم يتم العثور على استدعاءات لـ {year} {make} {model}."

    return json.dumps(result, ensure_ascii=False, indent=2)
