"""Optional Google Safe Browsing URL checks."""

import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


SAFE_BROWSING_ENDPOINT = "https://safebrowsing.googleapis.com/v4/threatMatches:find"


def check_google_safe_browsing(url):
    """Check a URL without visiting the URL itself.

    The integration is optional. If no API key is configured, or if the
    external service is unavailable, the local ML result remains usable.
    """

    api_key = os.environ.get("GOOGLE_SAFE_BROWSING_API_KEY", "").strip()
    if not api_key:
        return {
            "status": "disabled",
            "provider": "Google Safe Browsing",
            "matched": False,
            "threat_type": None,
            "message": "External threat intelligence is not configured.",
        }

    payload = {
        "client": {"clientId": "safelink-mca-project", "clientVersion": "1.0"},
        "threatInfo": {
            "threatTypes": ["MALWARE", "SOCIAL_ENGINEERING"],
            "platformTypes": ["ANY_PLATFORM"],
            "threatEntryTypes": ["URL"],
            "threatEntries": [{"url": url}],
        },
    }
    request = Request(
        f"{SAFE_BROWSING_ENDPOINT}?{urlencode({'key': api_key})}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=5) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, ValueError):
        return {
            "status": "unavailable",
            "provider": "Google Safe Browsing",
            "matched": False,
            "threat_type": None,
            "message": "Google Safe Browsing could not be reached.",
        }

    matches = body.get("matches", [])
    if not matches:
        return {
            "status": "checked",
            "provider": "Google Safe Browsing",
            "matched": False,
            "threat_type": None,
            "message": "No matching threat was returned. This is not proof that the URL is safe.",
        }

    threat_types = sorted({match.get("threatType", "Unknown") for match in matches})
    return {
        "status": "matched",
        "provider": "Google Safe Browsing",
        "matched": True,
        "threat_type": ", ".join(threat_types),
        "message": "Google Safe Browsing reported this URL as a possible threat.",
    }
