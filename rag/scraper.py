import json
import re
import time
from pathlib import Path
from typing import Optional

import requests
from bs4 import BeautifulSoup


class DTCScraper:
    """Scrapes DTC code information from automotive websites."""

    SOURCES = {
        "obd-codes": "https://www.obd-codes.com/{code}",
        "troublecodes": "https://www.troublecodes.net/{code}",
    }

    def __init__(self, output_dir: Optional[Path] = None, delay: float = 2.0):
        self.output_dir = output_dir or Path(__file__).parent / "data"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.delay = delay
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        })

    def scrape_dtc(self, code: str) -> dict:
        """Scrape information for a single DTC code."""
        result = {
            "dtc_code": code.upper(),
            "title": "",
            "description": "",
            "symptoms": [],
            "causes": [],
            "repairs": [],
            "severity": "unknown",
            "source": "",
        }

        for source_name, url_template in self.SOURCES.items():
            url = url_template.format(code=code.lower())
            try:
                response = self.session.get(url, timeout=30)
                if response.status_code == 200:
                    parsed = self._parse_page(response.text, url)
                    if parsed.get("title"):
                        result["title"] = parsed["title"]
                    if parsed.get("description"):
                        result["description"] = parsed["description"]
                    if parsed.get("symptoms"):
                        result["symptoms"].extend(parsed["symptoms"])
                    if parsed.get("causes"):
                        result["causes"].extend(parsed["causes"])
                    if parsed.get("repairs"):
                        result["repairs"].extend(parsed["repairs"])
                    result["source"] = source_name
                    break
            except Exception as e:
                print(f"[scraper] Failed {code} from {source_name}: {e}")
                continue

            time.sleep(self.delay)

        result["symptoms"] = list(set(result["symptoms"]))
        result["causes"] = list(set(result["causes"]))
        result["repairs"] = list(set(result["repairs"]))

        return result

    def _parse_page(self, html: str, url: str) -> dict:
        """Parse a DTC code page to extract information."""
        soup = BeautifulSoup(html, "html.parser")
        result = {}

        for selector in ["h1", ".code-title", ".dtc-title", "title"]:
            el = soup.select_one(selector)
            if el and len(el.get_text(strip=True)) > 5:
                result["title"] = el.get_text(strip=True)
                break

        for selector in [".description", ".code-description", "meta[name='description']"]:
            el = soup.select_one(selector)
            if el:
                if el.name == "meta":
                    result["description"] = el.get("content", "")
                else:
                    result["description"] = el.get_text(strip=True)
                break

        if not result.get("description"):
            for p in soup.find_all("p"):
                text = p.get_text(strip=True)
                if len(text) > 50:
                    result["description"] = text
                    break

        result["symptoms"] = self._extract_list(soup, ["symptom", "sign", "indication"])
        result["causes"] = self._extract_list(soup, ["cause", "reason", "possible cause"])
        result["repairs"] = self._extract_list(soup, ["repair", "fix", "solution", "remedy"])

        return result

    def _extract_list(self, soup: BeautifulSoup, keywords: list) -> list:
        """Extract list items under headings matching keywords."""
        items = []

        for heading in soup.find_all(["h2", "h3", "h4", "strong"]):
            heading_text = heading.get_text(strip=True).lower()
            if any(kw in heading_text for kw in keywords):
                sibling = heading.find_next_sibling()
                if sibling:
                    if sibling.name in ["ul", "ol"]:
                        for li in sibling.find_all("li"):
                            text = li.get_text(strip=True)
                            if text and len(text) > 3:
                                items.append(text)

        return items

    def generate_comprehensive_kb(self) -> dict:
        """Generate a comprehensive DTC knowledge base with vehicle-specific data."""
        kb = {}

        # === POWERTRAIN CODES (P0xxx) ===

        kb["P0010"] = {
            "title": "Camshaft Position Actuator Circuit (Bank 1)",
            "description": "The camshaft position actuator circuit has a malfunction on bank 1.",
            "symptoms": ["rough idle", "poor acceleration", "engine stalling", "check engine light"],
            "causes": ["faulty camshaft actuator", "wiring issue", "low oil pressure", "dirty oil"],
            "repairs": ["replace camshaft actuator", "check wiring", "change oil and filter"],
            "severity": "medium", "system": "engine",
        }

        kb["P0011"] = {
            "title": "Camshaft Position Timing Over-Advanced (Bank 1)",
            "description": "The camshaft timing is over-advanced on bank 1.",
            "symptoms": ["rough idle", "poor fuel economy", "engine knocking", "check engine light"],
            "causes": ["faulty VVT solenoid", "stretched timing chain", "low oil level", "clogged oil passages"],
            "repairs": ["replace VVT solenoid", "check timing chain", "change oil", "clean oil passages"],
            "severity": "medium", "system": "engine",
        }

        kb["P0030"] = {
            "title": "HO2S Heater Control Circuit (Bank 1 Sensor 1)",
            "description": "The oxygen sensor heater circuit has a malfunction.",
            "symptoms": ["check engine light", "poor fuel economy", "failed emissions test"],
            "causes": ["faulty O2 sensor heater", "blown fuse", "wiring issue", "bad relay"],
            "repairs": ["replace O2 sensor", "check fuse", "repair wiring", "replace relay"],
            "severity": "low", "system": "emission",
        }

        kb["P0100"] = {
            "title": "Mass Air Flow Circuit Malfunction",
            "description": "The MAF sensor circuit has a malfunction.",
            "symptoms": ["rough idle", "stalling", "poor acceleration", "check engine light"],
            "causes": ["faulty MAF sensor", "dirty sensor element", "air leak", "wiring issue"],
            "repairs": ["clean MAF sensor", "replace MAF sensor", "check for air leaks", "repair wiring"],
            "severity": "medium", "system": "fuel",
        }

        kb["P0101"] = {
            "title": "Mass Air Flow Circuit Range/Performance",
            "description": "The MAF sensor readings are outside the expected range.",
            "symptoms": ["hesitation", "surging", "rough idle", "poor acceleration", "check engine light"],
            "causes": ["dirty MAF sensor", "air leak after MAF", "clogged air filter", "faulty MAF sensor"],
            "repairs": ["clean MAF sensor", "replace air filter", "check for vacuum leaks", "replace MAF sensor"],
            "severity": "medium", "system": "fuel",
        }

        kb["P0102"] = {
            "title": "Mass Air Flow Circuit Low Input",
            "description": "The MAF sensor is reporting abnormally low values.",
            "symptoms": ["hard starting", "rough idle", "stalling", "poor acceleration"],
            "causes": ["dirty MAF sensor", "air leak", "faulty MAF sensor", "restricted air intake"],
            "repairs": ["clean MAF sensor", "check air intake", "replace MAF sensor"],
            "severity": "medium", "system": "fuel",
        }

        kb["P0105"] = {
            "title": "Manifold Absolute Pressure Circuit Malfunction",
            "description": "The MAP sensor circuit has a malfunction.",
            "symptoms": ["rough idle", "poor acceleration", "check engine light"],
            "causes": ["faulty MAP sensor", "vacuum leak", "wiring issue"],
            "repairs": ["replace MAP sensor", "check for vacuum leaks", "repair wiring"],
            "severity": "medium", "system": "fuel",
        }

        kb["P0110"] = {
            "title": "Intake Air Temperature Circuit Malfunction",
            "description": "The IAT sensor circuit has a malfunction.",
            "symptoms": ["check engine light", "slight decrease in performance"],
            "causes": ["faulty IAT sensor", "wiring issue", "connector problem"],
            "repairs": ["replace IAT sensor", "repair wiring", "check connector"],
            "severity": "low", "system": "fuel",
        }

        kb["P0113"] = {
            "title": "Intake Air Temperature Circuit High Input",
            "description": "The IAT sensor is reporting abnormally high temperature.",
            "symptoms": ["check engine light", "rough idle in cold weather"],
            "causes": ["faulty IAT sensor", "wiring short to power", "sensor connector issue"],
            "repairs": ["replace IAT sensor", "check wiring", "clean connector"],
            "severity": "low", "system": "fuel",
        }

        kb["P0115"] = {
            "title": "Engine Coolant Temperature Circuit Malfunction",
            "description": "The ECT sensor circuit has a malfunction.",
            "symptoms": ["check engine light", "poor fuel economy", "rough idle", "overheating"],
            "causes": ["faulty ECT sensor", "low coolant", "wiring issue", "thermostat issue"],
            "repairs": ["replace ECT sensor", "check coolant level", "repair wiring", "replace thermostat"],
            "severity": "medium", "system": "cooling",
        }

        kb["P0117"] = {
            "title": "Engine Coolant Temperature Circuit Low Input",
            "description": "The ECT sensor is reporting abnormally low temperature.",
            "symptoms": ["check engine light", "rich running", "poor fuel economy"],
            "causes": ["faulty ECT sensor", "wiring short to ground", "stuck open thermostat"],
            "repairs": ["replace ECT sensor", "check wiring", "replace thermostat"],
            "severity": "medium", "system": "cooling",
        }

        kb["P0118"] = {
            "title": "Engine Coolant Temperature Circuit High Input",
            "description": "The ECT sensor is reporting abnormally high temperature.",
            "symptoms": ["check engine light", "overheating warning", "poor performance"],
            "causes": ["faulty ECT sensor", "wiring short to power", "actual overheating", "low coolant"],
            "repairs": ["replace ECT sensor", "check coolant level", "check thermostat", "check radiator"],
            "severity": "high", "system": "cooling",
        }

        kb["P0120"] = {
            "title": "Throttle/Pedal Position Sensor A Circuit Malfunction",
            "description": "The throttle position sensor circuit has a malfunction.",
            "symptoms": ["rough idle", "stalling", "poor acceleration", "limp mode"],
            "causes": ["faulty TPS sensor", "wiring issue", "throttle body problem"],
            "repairs": ["replace TPS sensor", "clean throttle body", "repair wiring"],
            "severity": "medium", "system": "fuel",
        }

        kb["P0121"] = {
            "title": "Throttle/Pedal Position Sensor A Range/Performance",
            "description": "The TPS sensor readings are outside expected range.",
            "symptoms": ["hesitation", "surging", "rough idle", "limp mode"],
            "causes": ["faulty TPS sensor", "dirty throttle body", "wiring issue"],
            "repairs": ["replace TPS sensor", "clean throttle body", "repair wiring"],
            "severity": "medium", "system": "fuel",
        }

        kb["P0125"] = {
            "title": "Insufficient Coolant Temperature for Closed Loop",
            "description": "The engine is not reaching operating temperature fast enough.",
            "symptoms": ["check engine light", "poor fuel economy", "rough idle when cold"],
            "causes": ["stuck open thermostat", "faulty ECT sensor", "low coolant"],
            "repairs": ["replace thermostat", "replace ECT sensor", "check coolant level"],
            "severity": "medium", "system": "cooling",
        }

        kb["P0128"] = {
            "title": "Coolant Thermostat Below Thermostat Regulating Temperature",
            "description": "The engine coolant temperature is below the thermostat regulating temperature.",
            "symptoms": ["check engine light", "poor fuel economy", "heater not working well", "long warmup"],
            "causes": ["stuck open thermostat", "faulty thermostat", "low coolant", "faulty ECT sensor"],
            "repairs": ["replace thermostat", "check coolant level", "replace ECT sensor if needed"],
            "severity": "medium", "system": "cooling",
        }

        # O2 Sensor codes
        for i, suffix in enumerate(["", "Low", "High", "Slow Response", "No Activity"], 1):
            code = f"P013{i}"
            if code not in kb:
                kb[code] = {
                    "title": f"O2 Sensor Circuit Bank 1 Sensor 1 - {suffix}" if suffix else "O2 Sensor Circuit Bank 1 Sensor 1",
                    "description": f"The oxygen sensor heater circuit has a malfunction. {suffix}",
                    "symptoms": ["check engine light", "poor fuel economy", "rough idle"],
                    "causes": ["faulty O2 sensor", "wiring issue", "exhaust leak", "contaminated sensor"],
                    "repairs": ["replace O2 sensor", "check wiring", "fix exhaust leak"],
                    "severity": "medium", "system": "emission",
                }

        # P0171-P0175 Fuel Trim codes
        kb["P0171"] = {
            "title": "System Too Lean (Bank 1)",
            "description": "The air-fuel mixture is too lean on bank 1. The engine is getting too much air or not enough fuel.",
            "symptoms": ["rough idle", "stalling", "poor acceleration", "hesitation", "check engine light"],
            "causes": ["vacuum leak", "faulty mass airflow sensor", "weak fuel pump", "clogged fuel injectors", "faulty oxygen sensor"],
            "repairs": ["check for vacuum leaks", "clean or replace MAF sensor", "test fuel pressure", "clean fuel injectors", "replace O2 sensor"],
            "severity": "medium", "system": "fuel",
        }

        kb["P0172"] = {
            "title": "System Too Rich (Bank 1)",
            "description": "The air-fuel mixture is too rich on bank 1.",
            "symptoms": ["black smoke from exhaust", "poor fuel economy", "rough idle", "strong fuel smell", "check engine light"],
            "causes": ["faulty fuel injector leaking", "high fuel pressure", "faulty MAF sensor", "clogged air filter", "faulty oxygen sensor"],
            "repairs": ["test fuel injectors", "check fuel pressure regulator", "replace air filter", "clean MAF sensor", "replace O2 sensor"],
            "severity": "medium", "system": "fuel",
        }

        kb["P0174"] = {
            "title": "System Too Lean (Bank 2)",
            "description": "The air-fuel mixture is too lean on bank 2.",
            "symptoms": ["rough idle", "stalling", "poor acceleration", "check engine light"],
            "causes": ["vacuum leak", "faulty MAF sensor", "weak fuel pump", "clogged injectors"],
            "repairs": ["check for vacuum leaks", "clean MAF sensor", "test fuel pressure", "clean injectors"],
            "severity": "medium", "system": "fuel",
        }

        # Misfire codes
        kb["P0300"] = {
            "title": "Random/Multiple Cylinder Misfire Detected",
            "description": "The engine control module has detected that the engine is misfiring in multiple cylinders randomly.",
            "symptoms": ["rough idle", "engine shaking", "loss of power", "poor acceleration", "check engine light flashing"],
            "causes": ["worn spark plugs", "faulty ignition coils", "vacuum leak", "fuel delivery problem", "low compression"],
            "repairs": ["replace spark plugs", "test and replace ignition coils", "check for vacuum leaks", "test fuel pressure", "compression test"],
            "severity": "high", "system": "ignition",
        }

        for cyl in range(1, 9):
            code = f"P030{cyl}"
            kb[code] = {
                "title": f"Cylinder {cyl} Misfire Detected",
                "description": f"Cylinder number {cyl} is misfiring. This can cause damage to the catalytic converter if not addressed.",
                "symptoms": ["rough idle", "engine shaking", "loss of power", "check engine light"],
                "causes": [f"worn spark plug in cylinder {cyl}", f"faulty ignition coil {cyl}", f"fuel injector {cyl} issue", f"low compression in cylinder {cyl}"],
                "repairs": [f"replace spark plug cylinder {cyl}", f"replace ignition coil {cyl}", f"inspect fuel injector {cyl}", f"compression test cylinder {cyl}"],
                "severity": "high", "system": "ignition",
            }

        # Knock sensor codes
        kb["P0325"] = {
            "title": "Knock Sensor 1 Circuit Malfunction",
            "description": "The knock sensor circuit has a malfunction.",
            "symptoms": ["check engine light", "engine knocking", "poor performance"],
            "causes": ["faulty knock sensor", "wiring issue", "engine mechanical problem"],
            "repairs": ["replace knock sensor", "repair wiring", "check engine mechanical condition"],
            "severity": "medium", "system": "ignition",
        }

        # Crankshaft/Camshaft position codes
        kb["P0335"] = {
            "title": "Crankshaft Position Sensor A Circuit Malfunction",
            "description": "The crankshaft position sensor circuit has a malfunction.",
            "symptoms": ["no start", "hard starting", "stalling", "check engine light"],
            "causes": ["faulty CKP sensor", "wiring issue", "damaged tone ring", "connector problem"],
            "repairs": ["replace CKP sensor", "repair wiring", "check tone ring", "clean connector"],
            "severity": "high", "system": "ignition",
        }

        kb["P0340"] = {
            "title": "Camshaft Position Sensor A Circuit Malfunction",
            "description": "The camshaft position sensor circuit has a malfunction.",
            "symptoms": ["hard starting", "stalling", "rough idle", "check engine light"],
            "causes": ["faulty CMP sensor", "wiring issue", "timing chain problem", "connector issue"],
            "repairs": ["replace CMP sensor", "repair wiring", "check timing chain", "clean connector"],
            "severity": "high", "system": "ignition",
        }

        # EGR codes
        kb["P0401"] = {
            "title": "Exhaust Gas Recirculation Flow Insufficient",
            "description": "The EGR system is not flowing enough exhaust gas.",
            "symptoms": ["check engine light", "pinging/knocking", "failed emissions test"],
            "causes": ["clogged EGR valve", "carbon buildup", "faulty EGR sensor", "wiring issue"],
            "repairs": ["clean EGR valve", "replace EGR valve", "clean EGR passages", "check wiring"],
            "severity": "medium", "system": "emission",
        }

        # Catalyst codes
        kb["P0420"] = {
            "title": "Catalyst System Efficiency Below Threshold (Bank 1)",
            "description": "The catalytic converter on bank 1 is not operating efficiently.",
            "symptoms": ["check engine light", "failed emissions test", "rotten egg smell", "slight loss of power"],
            "causes": ["worn catalytic converter", "faulty oxygen sensors", "engine misfire damaging catalyst", "oil or coolant contamination"],
            "repairs": ["replace catalytic converter", "replace O2 sensors", "fix underlying misfire issue"],
            "severity": "medium", "system": "exhaust",
        }

        kb["P0430"] = {
            "title": "Catalyst System Efficiency Below Threshold (Bank 2)",
            "description": "The catalytic converter on bank 2 is not operating efficiently.",
            "symptoms": ["check engine light", "failed emissions test"],
            "causes": ["worn catalytic converter", "faulty O2 sensors", "engine misfire"],
            "repairs": ["replace catalytic converter", "replace O2 sensors"],
            "severity": "medium", "system": "exhaust",
        }

        # EVAP codes
        kb["P0440"] = {
            "title": "Evaporative Emission Control System Malfunction",
            "description": "The EVAP system has detected a leak or malfunction.",
            "symptoms": ["check engine light", "fuel smell"],
            "causes": ["loose or damaged gas cap", "cracked EVAP hose", "faulty purge valve", "cracked charcoal canister"],
            "repairs": ["tighten or replace gas cap", "inspect EVAP hoses", "test purge valve", "replace canister if needed"],
            "severity": "low", "system": "emission",
        }

        kb["P0441"] = {
            "title": "Evaporative Emission Control System Incorrect Purge Flow",
            "description": "The EVAP purge flow is not correct.",
            "symptoms": ["check engine light", "fuel smell", "rough idle after refueling"],
            "causes": ["faulty purge valve", "blocked EVAP lines", "faulty vent valve"],
            "repairs": ["replace purge valve", "check EVAP lines", "replace vent valve"],
            "severity": "low", "system": "emission",
        }

        kb["P0442"] = {
            "title": "Evaporative Emission Control System Leak Detected (Small Leak)",
            "description": "A small leak has been detected in the EVAP system.",
            "symptoms": ["check engine light", "fuel smell"],
            "causes": ["loose gas cap", "small crack in EVAP hose", "faulty O-ring"],
            "repairs": ["tighten or replace gas cap", "inspect EVAP hoses", "replace O-rings"],
            "severity": "low", "system": "emission",
        }

        kb["P0455"] = {
            "title": "Evaporative Emission Control System Leak Detected (Large Leak)",
            "description": "A large leak has been detected in the EVAP system.",
            "symptoms": ["check engine light", "strong fuel smell"],
            "causes": ["missing or damaged gas cap", "cracked EVAP hose", "faulty purge valve", "cracked fuel tank"],
            "repairs": ["replace gas cap", "inspect EVAP hoses", "test purge valve", "inspect fuel tank"],
            "severity": "medium", "system": "emission",
        }

        # Speed sensor codes
        kb["P0500"] = {
            "title": "Vehicle Speed Sensor Malfunction",
            "description": "The vehicle speed sensor is not sending a proper signal.",
            "symptoms": ["speedometer not working", "ABS light on", "transmission shifting issues", "cruise control not working"],
            "causes": ["faulty speed sensor", "damaged wiring", "faulty ABS module", "damaged tone ring"],
            "repairs": ["replace speed sensor", "repair wiring", "check ABS module", "inspect tone ring"],
            "severity": "medium", "system": "transmission",
        }

        # Idle control codes
        kb["P0505"] = {
            "title": "Idle Air Control System Malfunction",
            "description": "The idle air control system is not functioning correctly.",
            "symptoms": ["rough idle", "stalling", "high idle", "fluctuating idle"],
            "causes": ["dirty IAC valve", "faulty IAC valve", "vacuum leak", "carbon buildup in throttle body"],
            "repairs": ["clean IAC valve", "replace IAC valve", "clean throttle body", "check for vacuum leaks"],
            "severity": "medium", "system": "fuel",
        }

        # Oil pressure codes
        kb["P0520"] = {
            "title": "Engine Oil Pressure Sensor/Switch Circuit Malfunction",
            "description": "The oil pressure sensor circuit has a malfunction.",
            "symptoms": ["oil pressure warning light", "check engine light"],
            "causes": ["faulty oil pressure sensor", "wiring issue", "low oil level"],
            "repairs": ["replace oil pressure sensor", "check wiring", "check oil level"],
            "severity": "medium", "system": "oil",
        }

        kb["P0521"] = {
            "title": "Engine Oil Pressure Sensor/Switch Range/Performance",
            "description": "The oil pressure sensor is reading outside the expected range.",
            "symptoms": ["oil pressure warning light", "gauge reads abnormally high or low"],
            "causes": ["faulty oil pressure sensor", "wiring issue", "actual low oil pressure", "oil pump issue"],
            "repairs": ["check oil level", "test oil pressure sensor", "replace sensor if faulty", "inspect oil pump"],
            "severity": "high", "system": "oil",
        }

        kb["P0522"] = {
            "title": "Engine Oil Pressure Sensor/Switch Low Voltage",
            "description": "The oil pressure sensor is reporting abnormally low voltage.",
            "symptoms": ["oil pressure gauge reads low", "warning light on", "engine noise"],
            "causes": ["failing oil pressure sensor", "damaged wiring", "actual low oil pressure"],
            "repairs": ["inspect wiring to sensor", "replace oil pressure sensor", "check oil level and pump"],
            "severity": "high", "system": "oil",
        }

        # Voltage codes
        kb["P0560"] = {
            "title": "System Voltage Malfunction",
            "description": "The system voltage is not within the expected range.",
            "symptoms": ["dim headlights", "dashboard warning lights", "difficulty starting", "battery light on"],
            "causes": ["weak or failing battery", "loose battery terminal", "faulty alternator", "corroded ground connection"],
            "repairs": ["test and replace battery", "clean/tighten terminals", "test alternator output", "inspect ground straps"],
            "severity": "high", "system": "electrical",
        }

        kb["P0562"] = {
            "title": "System Voltage Low",
            "description": "The charging system voltage is below the normal range.",
            "symptoms": ["dimming lights", "accessories behaving erratically", "warning chimes", "battery light on"],
            "causes": ["worn serpentine belt", "weak battery", "failing alternator", "loose connections"],
            "repairs": ["inspect serpentine belt", "test alternator output", "test battery", "check connections"],
            "severity": "high", "system": "electrical",
        }

        kb["P0563"] = {
            "title": "System Voltage High",
            "description": "The charging system voltage is above the normal range.",
            "symptoms": ["bright headlights", "bulbs burning out", "battery overheating"],
            "causes": ["faulty voltage regulator", "failing alternator", "poor ground connection"],
            "repairs": ["test alternator", "replace voltage regulator", "check grounds"],
            "severity": "high", "system": "electrical",
        }

        # ECM codes
        kb["P0600"] = {
            "title": "Serial Communication Link Malfunction",
            "description": "The ECM has detected a communication problem.",
            "symptoms": ["check engine light", "multiple systems not working", "no start"],
            "causes": ["wiring issue", "faulty ECM", "CAN bus problem", "connector corrosion"],
            "repairs": ["check wiring harness", "inspect connectors", "test ECM", "check CAN bus"],
            "severity": "high", "system": "electrical",
        }

        kb["P0601"] = {
            "title": "Internal Control Module Memory Check Sum Error",
            "description": "The ECM has detected a memory error.",
            "symptoms": ["check engine light", "erratic behavior", "no start"],
            "causes": ["failing ECM", "voltage spike", "corrupted software"],
            "repairs": ["reflash ECM", "replace ECM if needed", "check battery voltage"],
            "severity": "high", "system": "electrical",
        }

        # Transmission codes
        kb["P0700"] = {
            "title": "Transmission Control System Malfunction",
            "description": "The transmission control module has detected a fault.",
            "symptoms": ["check engine light", "transmission shifting issues", "limp mode"],
            "causes": ["faulty TCM", "wiring issue", "low transmission fluid", "internal transmission problem"],
            "repairs": ["check transmission fluid", "scan TCM for codes", "repair wiring", "internal repair if needed"],
            "severity": "high", "system": "transmission",
        }

        kb["P0715"] = {
            "title": "Input/Turbine Speed Sensor Circuit Malfunction",
            "description": "The transmission input speed sensor has a malfunction.",
            "symptoms": ["harsh shifting", "transmission slipping", "check engine light"],
            "causes": ["faulty speed sensor", "wiring issue", "low transmission fluid"],
            "repairs": ["replace speed sensor", "check wiring", "check fluid level"],
            "severity": "medium", "system": "transmission",
        }

        kb["P0720"] = {
            "title": "Output Speed Sensor Circuit Malfunction",
            "description": "The transmission output speed sensor has a malfunction.",
            "symptoms": ["speedometer not working", "harsh shifting", "check engine light"],
            "causes": ["faulty speed sensor", "wiring issue", "damaged tone ring"],
            "repairs": ["replace speed sensor", "check wiring", "inspect tone ring"],
            "severity": "medium", "system": "transmission",
        }

        kb["P0750"] = {
            "title": "Shift Solenoid A Malfunction",
            "description": "Shift solenoid A is not functioning correctly.",
            "symptoms": ["harsh shifting", "transmission slipping", "check engine light", "limp mode"],
            "causes": ["faulty solenoid", "wiring issue", "low transmission fluid", "clogged filter"],
            "repairs": ["replace solenoid", "check wiring", "change fluid and filter"],
            "severity": "high", "system": "transmission",
        }

        # === CHASSIS CODES (C0xxx) ===

        kb["C0035"] = {
            "title": "Left Front Wheel Speed Sensor Circuit",
            "description": "The ABS module has detected a problem with the left front wheel speed sensor.",
            "symptoms": ["ABS warning light", "traction control light", "brakes feel inconsistent"],
            "causes": ["damaged wheel speed sensor", "broken sensor wiring", "dirty/damaged sensor ring"],
            "repairs": ["inspect and clean sensor ring", "replace wheel speed sensor", "repair wiring harness"],
            "severity": "medium", "system": "brakes",
        }

        kb["C0040"] = {
            "title": "Right Front Wheel Speed Sensor Circuit",
            "description": "The ABS module has detected a problem with the right front wheel speed sensor.",
            "symptoms": ["ABS light on", "uneven braking feel", "traction control issues"],
            "causes": ["faulty wheel speed sensor", "wiring damage", "contaminated sensor"],
            "repairs": ["replace wheel speed sensor", "inspect wiring", "clean sensor area"],
            "severity": "medium", "system": "brakes",
        }

        kb["C0050"] = {
            "title": "Rear Left Wheel Speed Sensor Circuit",
            "description": "The ABS module has detected a problem with the rear left wheel speed sensor.",
            "symptoms": ["ABS light on", "traction control issues"],
            "causes": ["faulty wheel speed sensor", "wiring damage"],
            "repairs": ["replace wheel speed sensor", "inspect wiring"],
            "severity": "medium", "system": "brakes",
        }

        kb["C0060"] = {
            "title": "Rear Right Wheel Speed Sensor Circuit",
            "description": "The ABS module has detected a problem with the rear right wheel speed sensor.",
            "symptoms": ["ABS light on", "traction control issues"],
            "causes": ["faulty wheel speed sensor", "wiring damage"],
            "repairs": ["replace wheel speed sensor", "inspect wiring"],
            "severity": "medium", "system": "brakes",
        }

        kb["C0110"] = {
            "title": "ABS Pump Motor Circuit Malfunction",
            "description": "The ABS pump motor circuit has a malfunction.",
            "symptoms": ["ABS light on", "no ABS function", "brake pedal feels different"],
            "causes": ["faulty ABS pump motor", "wiring issue", "blown fuse", "bad relay"],
            "repairs": ["check fuse and relay", "test ABS pump motor", "repair wiring", "replace ABS module if needed"],
            "severity": "high", "system": "brakes",
        }

        kb["C0130"] = {
            "title": "ABS/TCS Brake Switch Circuit Malfunction",
            "description": "The brake switch circuit has a malfunction affecting ABS/TCS.",
            "symptoms": ["ABS light on", "traction control issues", "cruise control not working"],
            "causes": ["faulty brake switch", "wiring issue", "adjustment problem"],
            "repairs": ["replace brake switch", "adjust brake switch", "check wiring"],
            "severity": "medium", "system": "brakes",
        }

        kb["C0710"] = {
            "title": "Steering Position Malfunction",
            "description": "The steering angle sensor is not functioning correctly.",
            "symptoms": ["heavy or stiff steering", "power steering warning light", "whining noise when turning"],
            "causes": ["low power steering fluid", "failing power steering pump", "steering position sensor fault"],
            "repairs": ["check and top up fluid", "inspect for leaks", "test power steering pump", "replace steering position sensor"],
            "severity": "medium", "system": "steering",
        }

        # === BODY CODES (B0xxx) ===

        kb["B0001"] = {
            "title": "Driver Airbag Stage 1 Resistance Low",
            "description": "The driver airbag stage 1 resistance is below the minimum threshold.",
            "symptoms": ["airbag warning light"],
            "causes": ["faulty airbag module", "clock spring issue", "wiring problem", "connector corrosion"],
            "repairs": ["check clock spring", "inspect wiring", "replace airbag module if needed"],
            "severity": "high", "system": "safety",
        }

        kb["B0020"] = {
            "title": "Passenger Airbag Stage 1 Resistance Low",
            "description": "The passenger airbag stage 1 resistance is below threshold.",
            "symptoms": ["airbag warning light"],
            "causes": ["faulty airbag module", "wiring issue", "connector problem"],
            "repairs": ["inspect wiring", "check connectors", "replace airbag if needed"],
            "severity": "high", "system": "safety",
        }

        # === NETWORK CODES (U0xxx) ===

        kb["U0001"] = {
            "title": "High Speed CAN Communication Bus",
            "description": "There is a problem with the high speed CAN communication bus.",
            "symptoms": ["multiple warning lights", "erratic gauge behavior", "no start"],
            "causes": ["CAN bus wiring issue", "faulty module", "connector corrosion", "water intrusion"],
            "repairs": ["check CAN bus wiring", "inspect connectors for corrosion", "test individual modules"],
            "severity": "high", "system": "electrical",
        }

        kb["U0100"] = {
            "title": "Lost Communication With ECM/PCM",
            "description": "Communication with the engine control module has been lost.",
            "symptoms": ["no start", "multiple warning lights", "limp mode"],
            "causes": ["faulty ECM", "wiring issue", "CAN bus problem", "connector corrosion"],
            "repairs": ["check ECM power and ground", "inspect CAN bus wiring", "test ECM", "clean connectors"],
            "severity": "high", "system": "electrical",
        }

        kb["U0121"] = {
            "title": "Lost Communication With ABS Module",
            "description": "Communication with the ABS module has been lost.",
            "symptoms": ["ABS light on", "traction control issues", "no ABS function"],
            "causes": ["faulty ABS module", "wiring issue", "connector problem"],
            "repairs": ["check ABS module power", "inspect wiring", "test ABS module"],
            "severity": "high", "system": "brakes",
        }

        # === VEHICLE-SPECIFIC COMMON ISSUES ===

        kb["VEHICLE:toyota:corolla"] = {
            "title": "Toyota Corolla Common Issues",
            "description": "Known common issues for Toyota Corolla vehicles.",
            "common_faults": [
                {"issue": "Oil consumption", "years": "2009-2014", "cause": "Piston ring design", "fix": "Engine rebuild or replacement"},
                {"issue": "Transmission shudder", "years": "2014-2018", "cause": "CVT fluid degradation", "fix": "CVT fluid change"},
                {"issue": "Water pump failure", "years": "2007-2018", "cause": "Bearing wear", "fix": "Replace water pump"},
            ],
            "common_dtcs": ["P0300", "P0301", "P0302", "P0171", "P0420"],
        }

        kb["VEHICLE:honda:civic"] = {
            "title": "Honda Civic Common Issues",
            "description": "Known common issues for Honda Civic vehicles.",
            "common_faults": [
                {"issue": "AC compressor failure", "years": "2006-2015", "cause": "Compressor clutch wear", "fix": "Replace AC compressor"},
                {"issue": "Transmission failure", "years": "2001-2005", "cause": "Automatic transmission defect", "fix": "Transmission rebuild"},
                {"issue": "Engine block cracking", "years": "2006-2009", "cause": "Coolant passage crack", "fix": "Engine block replacement"},
            ],
            "common_dtcs": ["P0300", "P0301", "P0302", "P0303", "P0304", "P0171", "P0172"],
        }

        kb["VEHICLE:honda:accord"] = {
            "title": "Honda Accord Common Issues",
            "description": "Known common issues for Honda Accord vehicles.",
            "common_faults": [
                {"issue": "Excessive oil consumption", "years": "2008-2013", "cause": "Piston ring issue", "fix": "Engine rebuild"},
                {"issue": "Power steering leak", "years": "2003-2012", "cause": "O-ring deterioration", "fix": "Replace O-rings and fluid"},
                {"issue": "Brake warping", "years": "2008-2017", "cause": "Thin rotors", "fix": "Replace rotors with upgraded ones"},
            ],
            "common_dtcs": ["P0300", "P0301", "P0302", "P0303", "P0304", "P0171"],
        }

        kb["VEHICLE:nissan:altima"] = {
            "title": "Nissan Altima Common Issues",
            "description": "Known common issues for Nissan Altima vehicles.",
            "common_faults": [
                {"issue": "CVT transmission failure", "years": "2007-2018", "cause": "CVT belt/pulley wear", "fix": "CVT replacement or rebuild"},
                {"issue": "Catalytic converter failure", "years": "2002-2018", "cause": "Internal deterioration", "fix": "Replace catalytic converter"},
                {"issue": "Ste wheel shake", "years": "2013-2018", "cause": "Warped brake rotors", "fix": "Replace front rotors"},
            ],
            "common_dtcs": ["P0300", "P0301", "P0302", "P0420", "P0430", "P1778"],
        }

        kb["VEHICLE:ford:f150"] = {
            "title": "Ford F-150 Common Issues",
            "description": "Known common issues for Ford F-150 vehicles.",
            "common_faults": [
                {"issue": "Spark plug blowout", "years": "2004-2008", "cause": "Aluminum head thread failure", "fix": "Heli-coil or head replacement"},
                {"issue": "Cam phaser rattle", "years": "2004-2014", "cause": "VCT solenoid wear", "fix": "Replace cam phasers and solenoids"},
                {"issue": "Transmission shudder", "years": "2015-2017", "cause": "Torque converter issue", "fix": "Torque converter replacement"},
            ],
            "common_dtcs": ["P0300", "P0301", "P0302", "P0303", "P0304", "P0011", "P0012", "P0021", "P0022"],
        }

        kb["VEHICLE:chevrolet:silverado"] = {
            "title": "Chevrolet Silverado Common Issues",
            "description": "Known common issues for Chevrolet Silverado vehicles.",
            "common_faults": [
                {"issue": "AFM/DOD lifter failure", "years": "2007-2018", "cause": "Active fuel management lifter collapse", "fix": "AFM delete or lifter replacement"},
                {"issue": "Transmission shudder", "years": "2014-2019", "cause": "Torque converter clutch shudder", "fix": "Fluid flush or torque converter replacement"},
                {"issue": "Transfer case encoder motor", "years": "2007-2013", "cause": "Encoder motor failure", "fix": "Replace encoder motor"},
            ],
            "common_dtcs": ["P0300", "P0301", "P0302", "P0303", "P0304", "P0305", "P0306", "P0307", "P0308", "P0521"],
        }

        kb["VEHICLE:bmw:3series"] = {
            "title": "BMW 3 Series Common Issues",
            "description": "Known common issues for BMW 3 Series vehicles.",
            "common_faults": [
                {"issue": "Water pump failure", "years": "2006-2018", "cause": "Electric water pump failure", "fix": "Replace water pump and thermostat"},
                {"issue": "Oil filter housing gasket leak", "years": "2006-2018", "cause": "Gasket deterioration", "fix": "Replace OFHG"},
                {"issue": "VANOS solenoid failure", "years": "2006-2018", "cause": "Solenoid clogging", "fix": "Clean or replace VANOS solenoids"},
            ],
            "common_dtcs": ["P0300", "P0301", "P0302", "P0303", "P0304", "P0012", "P0015"],
        }

        kb["VEHICLE:mercedes:cclass"] = {
            "title": "Mercedes C-Class Common Issues",
            "description": "Known common issues for Mercedes C-Class vehicles.",
            "common_faults": [
                {"issue": "Balance shaft sprocket wear", "years": "2004-2011", "cause": "Sprocket material defect", "fix": "Replace balance shaft or engine"},
                {"issue": "722.9 transmission conductor plate", "years": "2005-2018", "cause": "Conductor plate failure", "fix": "Replace conductor plate"},
                {"issue": "M274 timing chain stretch", "years": "2012-2018", "cause": "Chain tensioner wear", "fix": "Replace timing chain and tensioners"},
            ],
            "common_dtcs": ["P0300", "P0301", "P0302", "P0303", "P0304", "P0171", "P0172"],
        }

        kb["VEHICLE:hyundai:elantra"] = {
            "title": "Hyundai Elantra Common Issues",
            "description": "Known common issues for Hyundai Elantra vehicles.",
            "common_faults": [
                {"issue": "Engine seizure", "years": "2011-2016", "cause": "Bearing failure due to manufacturing defect", "fix": "Engine replacement (recall)"},
                {"issue": "Transmission shudder", "years": "2017-2020", "cause": "DCT software/calibration", "fix": "Software update or clutch replacement"},
                {"issue": "AC compressor failure", "years": "2011-2016", "cause": "Compressor bearing seizure", "fix": "Replace AC compressor"},
            ],
            "common_dtcs": ["P0300", "P0301", "P0302", "P0303", "P0304", "P0011", "P0014"],
        }

        kb["VEHICLE:kia:optima"] = {
            "title": "Kia Optima Common Issues",
            "description": "Known common issues for Kia Optima vehicles.",
            "common_faults": [
                {"issue": "Engine failure", "years": "2011-2018", "cause": "Bearing failure (Theta II engine)", "fix": "Engine replacement (recall)"},
                {"issue": "Oil consumption", "years": "2012-2016", "cause": "Piston ring issue", "fix": "Engine replacement under warranty"},
                {"issue": "AC not cooling", "years": "2014-2018", "cause": "Compressor clutch failure", "fix": "Replace AC compressor"},
            ],
            "common_dtcs": ["P0300", "P0301", "P0302", "P0011", "P0014", "P0521"],
        }

        kb["VEHICLE:volkswagen:jetta"] = {
            "title": "Volkswagen Jetta Common Issues",
            "description": "Known common issues for Volkswagen Jetta vehicles.",
            "common_faults": [
                {"issue": "Timing chain tensioner failure", "years": "2008-2014", "cause": "Tensioner design defect", "fix": "Replace timing chain tensioner"},
                {"issue": "Ignition coil failure", "years": "2005-2018", "cause": "Coil pack cracking", "fix": "Replace ignition coils"},
                {"issue": "Water pump failure", "years": "2006-2018", "cause": "Plastic impeller failure", "fix": "Replace water pump"},
            ],
            "common_dtcs": ["P0300", "P0301", "P0302", "P0303", "P0304", "P0171"],
        }

        kb["VEHICLE:toyota:camry"] = {
            "title": "Toyota Camry Common Issues",
            "description": "Known common issues for Toyota Camry vehicles.",
            "common_faults": [
                {"issue": "Oil consumption", "years": "2007-2011", "cause": "Piston ring issue", "fix": "Engine rebuild"},
                {"issue": "Transmission hesitation", "years": "2012-2017", "cause": "Torque converter shudder", "fix": "Transmission fluid flush"},
                {"issue": "Power steering rack leak", "years": "2007-2017", "cause": "Rack seal failure", "fix": "Replace power steering rack"},
            ],
            "common_dtcs": ["P0300", "P0301", "P0302", "P0171", "P0420", "P0500"],
        }

        kb["VEHICLE:hyundai:sonata"] = {
            "title": "Hyundai Sonata Common Issues",
            "description": "Known common issues for Hyundai Sonata vehicles.",
            "common_faults": [
                {"issue": "Engine seizure/knock", "years": "2011-2019", "cause": "Theta II engine bearing failure", "fix": "Engine replacement (recall)"},
                {"issue": "Transmission shudder", "years": "2015-2019", "cause": "DCT issue", "fix": "Software update or repair"},
                {"issue": "ABS module failure", "years": "2011-2014", "cause": "Module internal failure", "fix": "Replace ABS module"},
            ],
            "common_dtcs": ["P0300", "P0301", "P0302", "P0011", "P0014", "P0521"],
        }

        output_file = self.output_dir / "comprehensive_dtc_kb.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(kb, f, indent=2, ensure_ascii=False)

        print(f"[scraper] Generated comprehensive KB with {len(kb)} entries")
        return kb

    def generate_component_lifecycle(self) -> dict:
        """Generate component lifecycle database with expected lifespan, costs, and safety info."""
        components = {
            "brake_pads": {
                "component": "brake_pads",
                "category": "brakes",
                "expected_years": {"min": 2, "max": 4},
                "expected_km": {"min": 40000, "max": 80000},
                "repairable": False,
                "pricing": {
                    "parts_oem": {"min": 80, "max": 150, "currency": "USD"},
                    "parts_aftermarket": {"min": 30, "max": 80, "currency": "USD"},
                    "labor_hours": {"min": 1.0, "max": 2.0},
                    "labor_rate": {"min": 70, "max": 130, "currency": "USD"},
                    "total_estimate": {"min": 100, "max": 280, "currency": "USD"},
                },
                "ignore_consequence": "Brake failure, damage to rotors, safety hazard",
                "can_drive": True,
                "drive_caution": "Drive slowly, avoid hard braking, get repaired soon",
                "maintenance": "Inspect every 15,000 km or during tire rotation",
            },
            "battery": {
                "component": "battery",
                "category": "electrical",
                "expected_years": {"min": 3, "max": 5},
                "expected_km": {"min": 50000, "max": 80000},
                "repairable": False,
                "pricing": {
                    "parts_oem": {"min": 120, "max": 200, "currency": "USD"},
                    "parts_aftermarket": {"min": 60, "max": 120, "currency": "USD"},
                    "labor_hours": {"min": 0.3, "max": 0.5},
                    "labor_rate": {"min": 70, "max": 130, "currency": "USD"},
                    "total_estimate": {"min": 80, "max": 250, "currency": "USD"},
                },
                "ignore_consequence": "Vehicle won't start, stranded, electrical damage",
                "can_drive": False,
                "drive_caution": "May stall at any time, do not drive long distances",
                "maintenance": "Test voltage every 6 months, clean terminals",
            },
            "spark_plugs": {
                "component": "spark_plugs",
                "category": "ignition",
                "expected_years": {"min": 3, "max": 5},
                "expected_km": {"min": 50000, "max": 100000},
                "repairable": False,
                "pricing": {
                    "parts_oem": {"min": 40, "max": 100, "currency": "USD"},
                    "parts_aftermarket": {"min": 15, "max": 50, "currency": "USD"},
                    "labor_hours": {"min": 1.0, "max": 2.0},
                    "labor_rate": {"min": 70, "max": 130, "currency": "USD"},
                    "total_estimate": {"min": 80, "max": 200, "currency": "USD"},
                },
                "ignore_consequence": "Misfires, poor fuel economy, catalytic converter damage",
                "can_drive": True,
                "drive_caution": "May cause rough idle, get repaired to prevent further damage",
                "maintenance": "Replace at manufacturer recommended intervals",
            },
            "serpentine_belt": {
                "component": "serpentine_belt",
                "category": "engine",
                "expected_years": {"min": 4, "max": 7},
                "expected_km": {"min": 60000, "max": 100000},
                "repairable": False,
                "pricing": {
                    "parts_oem": {"min": 30, "max": 60, "currency": "USD"},
                    "parts_aftermarket": {"min": 15, "max": 40, "currency": "USD"},
                    "labor_hours": {"min": 1.0, "max": 2.0},
                    "labor_rate": {"min": 70, "max": 130, "currency": "USD"},
                    "total_estimate": {"min": 100, "max": 250, "currency": "USD"},
                },
                "ignore_consequence": "Loss of power steering, alternator, AC — engine overheating",
                "can_drive": False,
                "drive_caution": "Do NOT drive — belt failure causes immediate loss of multiple systems",
                "maintenance": "Inspect for cracks every 30,000 km",
            },
            "ignition_coils": {
                "component": "ignition_coils",
                "category": "ignition",
                "expected_years": {"min": 5, "max": 8},
                "expected_km": {"min": 80000, "max": 120000},
                "repairable": False,
                "pricing": {
                    "parts_oem": {"min": 80, "max": 200, "currency": "USD"},
                    "parts_aftermarket": {"min": 30, "max": 100, "currency": "USD"},
                    "labor_hours": {"min": 1.0, "max": 3.0},
                    "labor_rate": {"min": 70, "max": 130, "currency": "USD"},
                    "total_estimate": {"min": 150, "max": 400, "currency": "USD"},
                },
                "ignore_consequence": "Severe misfires, catalytic converter damage, poor performance",
                "can_drive": True,
                "drive_caution": "Limited driving possible, avoid high speeds, repair ASAP",
                "maintenance": "Replace when misfires occur or at 100,000 km",
            },
            "fuel_injectors": {
                "component": "fuel_injectors",
                "category": "fuel",
                "expected_years": {"min": 5, "max": 10},
                "expected_km": {"min": 80000, "max": 150000},
                "repairable": True,
                "pricing": {
                    "parts_oem": {"min": 100, "max": 300, "currency": "USD"},
                    "parts_aftermarket": {"min": 50, "max": 150, "currency": "USD"},
                    "labor_hours": {"min": 2.0, "max": 4.0},
                    "labor_rate": {"min": 70, "max": 130, "currency": "USD"},
                    "total_estimate": {"min": 200, "max": 600, "currency": "USD"},
                },
                "ignore_consequence": "Poor fuel economy, misfires, engine damage",
                "can_drive": True,
                "drive_caution": "May cause rough running, get diagnosed soon",
                "maintenance": "Use quality fuel, consider fuel system cleaning every 50,000 km",
            },
            "oxygen_sensors": {
                "component": "oxygen_sensors",
                "category": "emission",
                "expected_years": {"min": 5, "max": 10},
                "expected_km": {"min": 80000, "max": 150000},
                "repairable": False,
                "pricing": {
                    "parts_oem": {"min": 50, "max": 200, "currency": "USD"},
                    "parts_aftermarket": {"min": 20, "max": 100, "currency": "USD"},
                    "labor_hours": {"min": 0.5, "max": 1.0},
                    "labor_rate": {"min": 70, "max": 130, "currency": "USD"},
                    "total_estimate": {"min": 100, "max": 300, "currency": "USD"},
                },
                "ignore_consequence": "Poor fuel economy, failed emissions test, catalytic converter damage",
                "can_drive": True,
                "drive_caution": "Safe to drive but fuel economy will suffer",
                "maintenance": "Replace when check engine light indicates O2 sensor issue",
            },
            "catalytic_converter": {
                "component": "catalytic_converter",
                "category": "exhaust",
                "expected_years": {"min": 8, "max": 15},
                "expected_km": {"min": 100000, "max": 200000},
                "repairable": False,
                "pricing": {
                    "parts_oem": {"min": 500, "max": 1500, "currency": "USD"},
                    "parts_aftermarket": {"min": 200, "max": 800, "currency": "USD"},
                    "labor_hours": {"min": 2.0, "max": 4.0},
                    "labor_rate": {"min": 70, "max": 130, "currency": "USD"},
                    "total_estimate": {"min": 500, "max": 2000, "currency": "USD"},
                },
                "ignore_consequence": "Failed emissions, engine damage, overheating",
                "can_drive": True,
                "drive_caution": "Safe to drive but will fail emissions test",
                "maintenance": "Fix underlying issues (misfires, O2 sensors) to prevent damage",
            },
            "water_pump": {
                "component": "water_pump",
                "category": "cooling",
                "expected_years": {"min": 6, "max": 10},
                "expected_km": {"min": 80000, "max": 150000},
                "repairable": False,
                "pricing": {
                    "parts_oem": {"min": 100, "max": 300, "currency": "USD"},
                    "parts_aftermarket": {"min": 50, "max": 150, "currency": "USD"},
                    "labor_hours": {"min": 2.0, "max": 4.0},
                    "labor_rate": {"min": 70, "max": 130, "currency": "USD"},
                    "total_estimate": {"min": 200, "max": 600, "currency": "USD"},
                },
                "ignore_consequence": "Engine overheating, head gasket failure, catastrophic engine damage",
                "can_drive": False,
                "drive_caution": "Do NOT drive if overheating — will cause severe engine damage",
                "maintenance": "Replace when leaking or at timing belt service interval",
            },
            "alternator": {
                "component": "alternator",
                "category": "electrical",
                "expected_years": {"min": 7, "max": 12},
                "expected_km": {"min": 100000, "max": 180000},
                "repairable": True,
                "pricing": {
                    "parts_oem": {"min": 200, "max": 400, "currency": "USD"},
                    "parts_aftermarket": {"min": 100, "max": 250, "currency": "USD"},
                    "labor_hours": {"min": 1.0, "max": 2.0},
                    "labor_rate": {"min": 70, "max": 130, "currency": "USD"},
                    "total_estimate": {"min": 200, "max": 500, "currency": "USD"},
                },
                "ignore_consequence": "Battery drain, vehicle stall, stranded",
                "can_drive": False,
                "drive_caution": "Limited range — battery will drain, may stall",
                "maintenance": "Test charging output annually",
            },
            "starter_motor": {
                "component": "starter_motor",
                "category": "electrical",
                "expected_years": {"min": 8, "max": 15},
                "expected_km": {"min": 100000, "max": 200000},
                "repairable": True,
                "pricing": {
                    "parts_oem": {"min": 200, "max": 400, "currency": "USD"},
                    "parts_aftermarket": {"min": 100, "max": 250, "currency": "USD"},
                    "labor_hours": {"min": 1.0, "max": 3.0},
                    "labor_rate": {"min": 70, "max": 130, "currency": "USD"},
                    "total_estimate": {"min": 200, "max": 600, "currency": "USD"},
                },
                "ignore_consequence": "Vehicle won't start, stranded",
                "can_drive": True,
                "drive_caution": "Vehicle starts now but may fail at any time",
                "maintenance": "Replace when starting becomes difficult",
            },
            "engine_oil": {
                "component": "engine_oil",
                "category": "lubrication",
                "expected_years": {"min": 1, "max": 1},
                "expected_km": {"min": 5000, "max": 10000},
                "repairable": False,
                "pricing": {
                    "parts_oem": {"min": 30, "max": 60, "currency": "USD"},
                    "parts_aftermarket": {"min": 20, "max": 40, "currency": "USD"},
                    "labor_hours": {"min": 0.3, "max": 0.5},
                    "labor_rate": {"min": 70, "max": 130, "currency": "USD"},
                    "total_estimate": {"min": 40, "max": 100, "currency": "USD"},
                },
                "ignore_consequence": "Engine wear, overheating, seizure",
                "can_drive": False,
                "drive_caution": "Do NOT drive with low or old oil — engine damage will occur",
                "maintenance": "Change every 5,000-10,000 km or 6-12 months",
            },
            "transmission_fluid": {
                "component": "transmission_fluid",
                "category": "transmission",
                "expected_years": {"min": 3, "max": 5},
                "expected_km": {"min": 40000, "max": 80000},
                "repairable": False,
                "pricing": {
                    "parts_oem": {"min": 50, "max": 100, "currency": "USD"},
                    "parts_aftermarket": {"min": 30, "max": 60, "currency": "USD"},
                    "labor_hours": {"min": 0.5, "max": 1.0},
                    "labor_rate": {"min": 70, "max": 130, "currency": "USD"},
                    "total_estimate": {"min": 80, "max": 200, "currency": "USD"},
                },
                "ignore_consequence": "Transmission wear, harsh shifting, transmission failure",
                "can_drive": True,
                "drive_caution": "May cause transmission damage over time",
                "maintenance": "Change every 40,000-80,000 km",
            },
            "coolant": {
                "component": "coolant",
                "category": "cooling",
                "expected_years": {"min": 2, "max": 3},
                "expected_km": {"min": 30000, "max": 50000},
                "repairable": False,
                "pricing": {
                    "parts_oem": {"min": 20, "max": 40, "currency": "USD"},
                    "parts_aftermarket": {"min": 10, "max": 25, "currency": "USD"},
                    "labor_hours": {"min": 0.3, "max": 0.5},
                    "labor_rate": {"min": 70, "max": 130, "currency": "USD"},
                    "total_estimate": {"min": 30, "max": 80, "currency": "USD"},
                },
                "ignore_consequence": "Overheating, corrosion, head gasket failure",
                "can_drive": False,
                "drive_caution": "Do NOT drive if coolant is low — overheating risk",
                "maintenance": "Check level monthly, flush every 2-3 years",
            },
        }

        output_file = self.output_dir / "component_lifecycle.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(components, f, indent=2, ensure_ascii=False)

        print(f"[scraper] Generated component lifecycle data for {len(components)} components")
        return components

    def add_drive_safety_to_dtc(self, kb: dict) -> dict:
        """Add drive safety flags to DTC entries."""
        safety_map = {
            "P0300": {"can_drive": False, "drive_caution": "Severe misfires — may damage catalytic converter. Do not drive."},
            "P0301": {"can_drive": True, "drive_caution": "Single cylinder misfire — limited driving OK, repair soon."},
            "P0302": {"can_drive": True, "drive_caution": "Single cylinder misfire — limited driving OK, repair soon."},
            "P0303": {"can_drive": True, "drive_caution": "Single cylinder misfire — limited driving OK, repair soon."},
            "P0304": {"can_drive": True, "drive_caution": "Single cylinder misfire — limited driving OK, repair soon."},
            "P0171": {"can_drive": True, "drive_caution": "Lean condition — safe to drive but may cause poor performance."},
            "P0172": {"can_drive": True, "drive_caution": "Rich condition — safe to drive but fuel economy will suffer."},
            "P0174": {"can_drive": True, "drive_caution": "Lean condition — safe to drive but may cause poor performance."},
            "P0420": {"can_drive": True, "drive_caution": "Catalyst efficiency low — safe to drive but will fail emissions."},
            "P0430": {"can_drive": True, "drive_caution": "Catalyst efficiency low — safe to drive but will fail emissions."},
            "P0440": {"can_drive": True, "drive_caution": "EVAP leak — safe to drive, minor issue."},
            "P0441": {"can_drive": True, "drive_caution": "EVAP purge — safe to drive, minor issue."},
            "P0442": {"can_drive": True, "drive_caution": "Small EVAP leak — safe to drive, check gas cap."},
            "P0455": {"can_drive": True, "drive_caution": "Large EVAP leak — safe to drive, check gas cap."},
            "P0500": {"can_drive": True, "drive_caution": "Speed sensor — safe to drive but speedometer won't work."},
            "P0505": {"can_drive": True, "drive_caution": "Idle control — may cause rough idle, safe to drive."},
            "P0521": {"can_drive": False, "drive_caution": "Oil pressure issue — check oil level immediately. Do not drive if low."},
            "P0522": {"can_drive": False, "drive_caution": "Oil pressure low — check oil immediately. Risk of engine damage."},
            "P0560": {"can_drive": True, "drive_caution": "Voltage issue — may cause electrical problems, get checked soon."},
            "P0562": {"can_drive": True, "drive_caution": "Low voltage — battery may die, get charging system checked."},
            "P0563": {"can_drive": True, "drive_caution": "High voltage — get checked to prevent electrical damage."},
            "P0600": {"can_drive": False, "drive_caution": "Communication error — may cause various issues. Get diagnosed."},
            "P0601": {"can_drive": False, "drive_caution": "ECM error — vehicle may behave unpredictably. Get diagnosed."},
            "P0700": {"can_drive": True, "drive_caution": "Transmission code — may cause shifting issues. Get diagnosed."},
            "P0715": {"can_drive": True, "drive_caution": "Input speed sensor — may cause harsh shifting."},
            "P0720": {"can_drive": True, "drive_caution": "Output speed sensor — speedometer may not work."},
            "P0750": {"can_drive": True, "drive_caution": "Shift solenoid — may cause harsh shifting or limp mode."},
            "C0035": {"can_drive": True, "drive_caution": "ABS sensor — brakes work but ABS may not. Drive carefully."},
            "C0040": {"can_drive": True, "drive_caution": "ABS sensor — brakes work but ABS may not. Drive carefully."},
            "C0110": {"can_drive": True, "drive_caution": "ABS pump — brakes work but ABS disabled. Drive carefully."},
            "C0710": {"can_drive": True, "drive_caution": "Steering sensor — power steering may be affected."},
            "B0001": {"can_drive": True, "drive_caution": "Airbag issue — airbag may not deploy in crash. Get fixed."},
            "U0001": {"can_drive": False, "drive_caution": "CAN bus error — multiple systems affected. Get diagnosed."},
            "U0100": {"can_drive": False, "drive_caution": "ECM communication lost — vehicle may not run properly."},
            "U0121": {"can_drive": True, "drive_caution": "ABS communication lost — ABS disabled. Drive carefully."},
        }

        for code, safety in safety_map.items():
            if code in kb:
                kb[code]["can_drive"] = safety["can_drive"]
                kb[code]["drive_caution"] = safety["drive_caution"]

        return kb


if __name__ == "__main__":
    scraper = DTCScraper()
    scraper.generate_comprehensive_kb()
