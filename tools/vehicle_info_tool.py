import json
from difflib import get_close_matches
from langchain.tools import tool

KNOWN_MAKES = {
    "en": [
        "Toyota", "Honda", "Ford", "Chevrolet", "Nissan", "BMW", "Mercedes-Benz",
        "Hyundai", "Kia", "Volkswagen", "Audi", "Lexus", "Acura", "Jeep", "Dodge",
        "Ram", "GMC", "Cadillac", "Subaru", "Mazda", "Volvo", "Infiniti", "Lincoln",
        "Buick", "Chrysler", "Mitsubishi", "Land Rover", "Mini", "Porsche", "Tesla",
        "Jaguar", "Genesis", "Alfa Romeo", "Fiat", "Peugeot", "Renault", "Skoda",
        "Seat", "Suzuki", "Isuzu", "Daihatsu", "Saab", "Pontiac", "Saturn", "Hummer",
    ],
    "ar": [
        "تويوتا", "هوندا", "فورد", "شيفروليه", "نيسان", "بي إم دبليو", "مرسيدس",
        "هيونداي", "كيا", "فولكس فاجن", "أودي", "لكزس", "أكورا", "جيب", "دودج",
        "رام", "جي إم سي", "كاديلاك", "سوبارو", "مازدا", "فولفو", "إنفينيتي",
        "لينكولن", "بيويك", "كرايسلر", "ميتسوبيشي", "لاند روفر", "ميني", "بورش",
        "تسلا", "جاغوار", "جينيسيس",
    ],
}

MAKE_MAPPING = {
    "تويوتا": "Toyota", "هوندا": "Honda", "فورد": "Ford",
    "شيفروليه": "Chevrolet", "نيسان": "Nissan", "بي إم دبليو": "BMW",
    "مرسيدس": "Mercedes-Benz", "هيونداي": "Hyundai", "كيا": "Kia",
    "فولكس فاجن": "Volkswagen", "أودي": "Audi", "لكزس": "Lexus",
    "أكورا": "Acura", "جيب": "Jeep", "دودج": "Dodge",
    "رام": "Ram", "جي إم سي": "GMC", "كاديلاك": "Cadillac",
    "سوبارو": "Subaru", "مازدا": "Mazda", "فولفو": "Volvo",
    "إنفينيتي": "Infiniti", "لينكولن": "Lincoln", "بيويك": "Buick",
    "كرايسلر": "Chrysler", "ميتسوبيشي": "Mitsubishi",
    "لاند روفر": "Land Rover", "ميني": "Mini", "بورش": "Porsche",
    "تسلا": "Tesla", "جاغوار": "Jaguar", "جينيسيس": "Genesis",
}


def _parse_vehicle_text(text: str) -> dict:
    import re
    text = text.strip()

    year_match = re.search(r"\b(19|20)\d{2}\b", text)
    year = year_match.group(0) if year_match else None

    found_make = None
    all_makes = KNOWN_MAKES["en"] + KNOWN_MAKES["ar"]

    for make in all_makes:
        if make.lower() in text.lower():
            found_make = make
            break

    if not found_make:
        words = text.split()
        for word in words:
            matches = get_close_matches(word.lower(), [m.lower() for m in KNOWN_MAKES["en"]], n=1, cutoff=0.7)
            if matches:
                for m in KNOWN_MAKES["en"]:
                    if m.lower() == matches[0]:
                        found_make = m
                        break

    if found_make and found_make in MAKE_MAPPING:
        found_make = MAKE_MAPPING[found_make]

    model_text = text
    if found_make:
        model_text = model_text.replace(found_make, "")
    if year:
        model_text = model_text.replace(year, "")
    model_text = re.sub(r"[^\w\s]", "", model_text).strip()
    model_text = " ".join(model_text.split())

    return {
        "make": found_make or "",
        "model": model_text if model_text else "",
        "year": year or "",
        "raw_text": text,
        "valid": bool(found_make),
        "suggestion": "" if found_make else _suggest_make(text),
    }


def _suggest_make(text: str) -> str:
    words = text.split()
    for word in words:
        matches = get_close_matches(word.lower(), [m.lower() for m in KNOWN_MAKES["en"]], n=1, cutoff=0.6)
        if matches:
            for m in KNOWN_MAKES["en"]:
                if m.lower() == matches[0]:
                    return m
    return ""


@tool
def validate_vehicle_info(vehicle_text: str) -> str:
    """Validate and parse vehicle make, model, and year from user text.
    Supports both English and Arabic vehicle names.

    Args:
        vehicle_text: User's text describing their vehicle (e.g., 'Toyota Corolla 2018' or 'تويوتا كورولا 2018')

    Returns:
        JSON string with parsed vehicle info {make, model, year, valid, suggestion}
    """
    result = _parse_vehicle_text(vehicle_text)
    return json.dumps(result, ensure_ascii=False, indent=2)
