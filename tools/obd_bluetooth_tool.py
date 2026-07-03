import json
from langchain.tools import tool


def get_obd_connection(port: str = None) -> dict:
    """Attempt to connect to an OBD-II adapter."""
    try:
        import obd

        if port:
            connection = obd.OBD(port)
        else:
            connection = obd.OBD()

        if connection.is_connected():
            return {
                "connected": True,
                "port": connection.port_name(),
                "protocol": str(connection.protocol_name()),
                "status": str(connection.status()),
            }
        else:
            return {
                "connected": False,
                "error": "Could not connect to OBD-II adapter",
            }
    except ImportError:
        return {
            "connected": False,
            "error": "python-obd not installed. Run: pip install obd",
        }
    except Exception as e:
        return {
            "connected": False,
            "error": str(e),
        }


def read_obd_sensors(port: str = None) -> dict:
    """Read live sensor data from OBD-II adapter."""
    try:
        import obd

        if port:
            connection = obd.OBD(port)
        else:
            connection = obd.OBD()

        if not connection.is_connected():
            return {"error": "Not connected to OBD-II adapter"}

        sensor_map = {
            "rpm": obd.commands.RPM,
            "engine_temp": obd.commands.COOLANT_TEMP,
            "speed": obd.commands.SPEED,
            "throttle": obd.commands.THROTTLE_POS,
            "engine_load": obd.commands.ENGINE_LOAD,
            "battery_volt": obd.commands.CONTROL_MODULE_VOLTAGE,
            "intake_temp": obd.commands.INTAKE_TEMP,
            "maf": obd.commands.MAF,
            "fuel_pressure": obd.commands.FUEL_PRESSURE,
            "timing_advance": obd.commands.TIMING_ADVANCE,
        }

        values = {}
        for name, cmd in sensor_map.items():
            try:
                response = connection.query(cmd)
                if not response.is_null():
                    values[name] = response.value.magnitude if hasattr(response.value, 'magnitude') else response.value
            except Exception:
                pass

        return {
            "connected": True,
            "sensors": values,
            "sensor_count": len(values),
        }

    except ImportError:
        return {"error": "python-obd not installed. Run: pip install obd"}
    except Exception as e:
        return {"error": str(e)}


def read_dtc_codes(port: str = None) -> dict:
    """Read DTC codes from OBD-II adapter."""
    try:
        import obd

        if port:
            connection = obd.OBD(port)
        else:
            connection = obd.OBD()

        if not connection.is_connected():
            return {"error": "Not connected to OBD-II adapter"}

        response = connection.query(obd.commands.GET_DTC)
        if response.is_null():
            return {"dtc_codes": [], "count": 0}

        codes = []
        for code, desc in response.value:
            codes.append({
                "code": code,
                "description": desc,
            })

        return {
            "dtc_codes": codes,
            "count": len(codes),
        }

    except ImportError:
        return {"error": "python-obd not installed. Run: pip install obd"}
    except Exception as e:
        return {"error": str(e)}


@tool
def connect_obd_adapter(port: str = "") -> str:
    """Connect to an OBD-II Bluetooth/WiFi adapter (ELM327).
    Use this to read live sensor data and DTC codes directly from the vehicle.

    Args:
        port: Serial port name (e.g., 'COM3' on Windows, '/dev/rfcomm0' on Linux). Leave empty for auto-detect.

    Returns:
        JSON string with connection status {connected, port, protocol, status}
    """
    result = get_obd_connection(port if port else None)
    return json.dumps(result, ensure_ascii=False, indent=2)


@tool
def read_live_sensors(port: str = "") -> str:
    """Read live OBD-II sensor data from the vehicle.
    Requires an OBD-II adapter connection.

    Args:
        port: Serial port name. Leave empty for auto-detect.

    Returns:
        JSON string with sensor values {rpm, engine_temp, speed, etc.}
    """
    result = read_obd_sensors(port if port else None)
    return json.dumps(result, ensure_ascii=False, indent=2)


@tool
def read_vehicle_dtc_codes(port: str = "") -> str:
    """Read DTC (Diagnostic Trouble Codes) from the vehicle.
    Requires an OBD-II adapter connection.

    Args:
        port: Serial port name. Leave empty for auto-detect.

    Returns:
        JSON string with DTC codes [{code, description}]
    """
    result = read_dtc_codes(port if port else None)
    return json.dumps(result, ensure_ascii=False, indent=2)
