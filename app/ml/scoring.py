import json
import re
from functools import lru_cache
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlparse

import joblib
import pandas as pd
from flask import current_app

from app.ml.features import (
    FEATURE_COLUMNS,
    extract_url_features,
)
from app.threat_intelligence import check_google_safe_browsing


DISPLAY_NAMES = {
    "URLLength": "Unusually long URL",
    "DomainLength": "Long domain name",
    "IsDomainIP": "IP address used instead of a domain",
    "NoOfSubDomain": "Multiple subdomains",
    "HasObfuscation": "Encoded or obfuscated characters",
    "NoOfDegitsInURL": "Many digits in the URL",
    "NoOfEqualsInURL": "Multiple URL parameters",
    "NoOfQMarkInURL": "Query string present",
    "NoOfAmpersandInURL": "Several query parameters",
    "IsHTTPS": "No HTTPS encryption",
}


# Known brands and their official domains.
# These are used only as an additional security rule.

KNOWN_BRANDS = {
    "amazon": [
        "amazon.com",
        "amazon.in",
    ],
    "google": [
        "google.com",
        "google.in",
        "google.co.in",
    ],
    "microsoft": [
        "microsoft.com",
        "microsoft.in",
        "microsoft.co.in",
    ],
    "netflix": [
        "netflix.com",
        "netflix.in",
    ],
    "paypal": [
        "paypal.com",
    ],
    "apple": [
        "apple.com",
    ],
    "facebook": [
        "facebook.com",
    ],
    "instagram": [
        "instagram.com",
    ],
    "linkedin": [
        "linkedin.com",
    ],
    "whatsapp": [
        "whatsapp.com",
    ],
}


# Parameters commonly added by advertising, campaign, and referral systems.
# These are ignored only when they appear on an already-recognised official
# brand domain; they are not a general allowlist for arbitrary URLs.
TRACKING_PARAMETER_NAMES = {
    "tag",
    "ref",
    "adgrpid",
    "hvpone",
    "hvptwo",
    "hvadid",
    "hvpos",
    "hvnetw",
    "hvrand",
    "hvqmt",
    "hvdev",
    "hvdvcmdl",
    "hvlocint",
    "hvlocphy",
    "hvtargid",
    "hvcampaign",
    "hydadcr",
    "mcid",
    "hvocijid",
    "hvexpln",
    "gad_source",
    "gclid",
    "fbclid",
    "msclkid",
}

TRACKING_PARAMETER_PREFIXES = (
    "utm_",
    "campaign",
)

SEMANTIC_RISK_WORDS = {
    "account",
    "bank",
    "billing",
    "confirm",
    "credential",
    "login",
    "password",
    "payment",
    "recover",
    "secure",
    "signin",
    "unlock",
    "update",
    "verify",
    "verification",
    "wallet",
}


@lru_cache(maxsize=2)
def _load_model(model_path):
    """
    Load the trained phishing-detection model.
    """

    path = Path(model_path)

    if not path.exists():
        return None

    return joblib.load(path)


def _heuristic_probability(features):
    """
    Safe temporary scoring used when a trained model is unavailable.

    This returns a PHISHING probability.
    """

    risk = 0.08

    risk += min(
        features["URLLength"] / 400,
        0.18,
    )

    risk += (
        0.30
        if features["IsDomainIP"]
        else 0
    )

    risk += min(
        features["NoOfSubDomain"] * 0.07,
        0.21,
    )

    risk += (
        0.20
        if features["HasObfuscation"]
        else 0
    )

    risk += min(
        features["NoOfDegitsInURL"] * 0.012,
        0.12,
    )

    risk += min(
        features["NoOfEqualsInURL"] * 0.04,
        0.12,
    )

    risk += (
        0.10
        if not features["IsHTTPS"]
        else 0
    )

    return min(
        risk,
        0.95,
    )


def _get_domain(url):
    """
    Return the hostname from a URL.
    """

    parsed = urlparse(url)

    domain = parsed.netloc.lower()

    if "@" in domain:
        domain = domain.split("@")[-1]

    if ":" in domain:
        domain = domain.split(":")[0]

    return domain


def _brand_impersonation(url):
    """
    Check whether a domain appears to imitate a known brand
    without using the brand's official domain.
    """

    domain = _get_domain(url)

    if not domain:
        return None

    for brand, official_domains in KNOWN_BRANDS.items():

        # Allow the official domain and its subdomains.
        for official_domain in official_domains:

            if (
                domain == official_domain
                or domain.endswith(
                    "." + official_domain
                )
            ):
                return None

        # Remove common separators for lookalike detection.
        cleaned_domain = (
            domain
            .replace("-", "")
            .replace("_", "")
        )

        # Flag domains where the brand appears in the
        # domain name but the domain is not official.
        if brand in cleaned_domain:

            return (
                f"Possible {brand.title()} brand impersonation: "
                f"the domain resembles {brand.title()} but is not "
                f"the official domain."
            )

    return None


def _is_known_official_domain(url):
    """Return True only for an official domain in the brand allowlist."""

    domain = _get_domain(url)

    return any(
        domain == official_domain
        or domain.endswith("." + official_domain)
        for official_domains in KNOWN_BRANDS.values()
        for official_domain in official_domains
    )


def _is_tracking_only_url(url):
    """Identify a normal root URL whose query is only campaign metadata."""

    parsed = urlparse(url)

    # Keep this exception narrow: a login, payment, or other path should
    # still be evaluated normally even when it has tracking parameters.
    if parsed.path not in {"", "/"} or not parsed.query:
        return False

    parameters = parse_qsl(
        parsed.query,
        keep_blank_values=True,
    )

    if not parameters:
        return False

    for name, _value in parameters:
        name = name.strip().lower()

        if not name:
            continue

        if name in TRACKING_PARAMETER_NAMES:
            continue

        if any(name.startswith(prefix) for prefix in TRACKING_PARAMETER_PREFIXES):
            continue

        return False

    return True


def _is_trusted_tracking_url(url):
    return (
        _is_known_official_domain(url)
        and _is_tracking_only_url(url)
    )


def _semantic_words(url):
    """Return security-sensitive words found in the host or path."""

    parsed = urlparse(url)
    text = unquote(f"{parsed.hostname or ''} {parsed.path}").lower()
    tokens = {
        token
        for token in re.split(r"[^a-z0-9]+", text)
        if token
    }
    return sorted(tokens & SEMANTIC_RISK_WORDS)


def _semantic_probability_adjustment(url, semantic_words):
    """Apply a small semantic adjustment only to unknown domains."""

    if not semantic_words or _is_known_official_domain(url):
        return 0.0

    # A single word such as "login" is weak evidence. Multiple sensitive
    # terms are stronger, but semantic wording alone never decides the result.
    return min(0.18, 0.06 * len(semantic_words))


def _reasons(
    features,
    url,
    trusted_tracking_url=False,
    semantic_words=None,
):
    """
    Generate human-readable reasons for the prediction.
    """

    rules = [
        (
            features["IsDomainIP"],
            "The address uses an IP number instead of a named domain.",
        ),

        (
            features["HasObfuscation"],
            "The URL contains encoded characters often used to hide its destination.",
        ),

        (
            features["URLLength"] > 100 and not trusted_tracking_url,
            "The URL is unusually long.",
        ),

        (
            features["NoOfSubDomain"] >= 3,
            "The domain contains several nested subdomains.",
        ),

        (
            features["NoOfDegitsInURL"] >= 7 and not trusted_tracking_url,
            "The URL contains an unusually high number of digits.",
        ),

        (
            features["NoOfEqualsInURL"] >= 3 and not trusted_tracking_url,
            "The URL has multiple parameter assignments.",
        ),

        (
            not features["IsHTTPS"],
            "The URL does not use HTTPS encryption.",
        ),
    ]

    reasons = [
        message
        for condition, message in rules
        if condition
    ]

    brand_warning = _brand_impersonation(url)

    if brand_warning:
        reasons.append(brand_warning)

    if semantic_words and not _is_known_official_domain(url):
        reasons.append(
            "The URL contains security-sensitive words ("
            + ", ".join(semantic_words)
            + ") on a domain outside the trusted-domain list."
        )

    return reasons


def _has_strong_url_warning(features):
    """
    Return whether the URL contains an independent structural warning.

    The training data is heavily biased toward particular TLDs and URL
    schemes.  Those values must not be used as phishing evidence on their
    own: ``.in`` is a valid public suffix and HTTPS is a positive security
    signal.  This helper lists only signals that are meaningful without
    relying on that dataset bias.
    """

    return any(
        [
            features["IsDomainIP"],
            features["HasObfuscation"],
            features["URLLength"] > 100,
            features["NoOfSubDomain"] >= 3,
            features["NoOfDegitsInURL"] >= 7,
            features["NoOfEqualsInURL"] >= 3,
        ]
    )


def _explanation_details(
    features,
    trusted_tracking_url=False,
    semantic_words=None,
    official_domain=False,
):
    """Build structured, user-facing evidence for the result page."""

    warnings = []
    positives = []

    if features["IsDomainIP"]:
        warnings.append("The URL uses an IP address instead of a named domain.")
    else:
        positives.append("The URL uses a named domain.")

    if features["HasObfuscation"]:
        warnings.append("Encoded characters may hide the real destination.")
    else:
        positives.append("No encoded or obfuscated characters were found.")

    if features["URLLength"] > 100 and not trusted_tracking_url:
        warnings.append("The URL is unusually long.")
    else:
        positives.append("The URL length is within a typical range.")

    if features["NoOfSubDomain"] >= 3:
        warnings.append("The domain contains several nested subdomains.")
    elif features["NoOfSubDomain"] <= 1:
        positives.append("The domain has a simple subdomain structure.")

    if features["NoOfDegitsInURL"] >= 7 and not trusted_tracking_url:
        warnings.append("The URL contains an unusually high number of digits.")

    if features["NoOfEqualsInURL"] >= 3 and not trusted_tracking_url:
        warnings.append("The URL contains multiple parameter assignments.")
    elif features["NoOfEqualsInURL"] == 0:
        positives.append("No excessive query parameters were found.")

    if trusted_tracking_url:
        positives.append(
            "The extra parameters match common advertising or referral tracking on an official domain."
        )

    if semantic_words and not official_domain:
        warnings.append(
            "Security-sensitive words appear in the host or path: "
            + ", ".join(semantic_words)
            + "."
        )
    elif semantic_words and official_domain:
        positives.append(
            "Security-related page wording appears on a recognized official domain."
        )

    if features["IsHTTPS"]:
        positives.append("The connection uses HTTPS encryption (helpful, but not proof of safety).")
    else:
        warnings.append("The URL does not use HTTPS encryption.")

    return {
        "warning_signals": warnings,
        "positive_signals": positives,
    }


def score_url(value):
    """
    Analyse a URL and return its phishing-risk result.

    IMPORTANT:
    The training dataset uses:

        0 = phishing
        1 = legitimate

    Therefore predict_proba()[0][0] is the phishing
    probability.

    The displayed URL remains exactly as returned by
    extract_url_features(), while the ML features treat:

        example.com
        example.com/

    as the same URL structure.
    """

    # Extract the URL and ML features.
    url, features = extract_url_features(value)

    # Create the DataFrame using the same feature order
    # used during model training.
    frame = pd.DataFrame(
        [features],
        columns=FEATURE_COLUMNS,
    )

    # Load the trained model.
    model = _load_model(
        current_app.config["MODEL_PATH"]
    )

    model_available = model is not None

    if model is None:

        # No trained model available.
        probability = _heuristic_probability(
            features
        )

        source = (
            "Safety heuristic "
            "(train the model to enable ML predictions)"
        )

    else:

        # -------------------------------------------------
        # IMPORTANT CLASS MAPPING
        # -------------------------------------------------
        #
        # Dataset:
        #
        # 0 = phishing
        # 1 = legitimate
        #
        # Therefore:
        #
        # predict_proba()[0][0]
        #       = phishing probability
        #
        # predict_proba()[0][1]
        #       = legitimate probability
        #
        # -------------------------------------------------

        probabilities = model.predict_proba(frame)[0]

        probability = float(
            probabilities[0]
        )

        source = "Trained machine-learning model"

    trusted_tracking_url = _is_trusted_tracking_url(url)
    semantic_words = _semantic_words(url)
    official_domain = _is_known_official_domain(url)

    # Generate explanation reasons.
    reasons = _reasons(
        features,
        url,
        trusted_tracking_url=trusted_tracking_url,
        semantic_words=semantic_words,
    )

    threat_intelligence = check_google_safe_browsing(url)

    if threat_intelligence["matched"]:
        reasons.append(
            f"{threat_intelligence['provider']} reported a possible "
            f"{threat_intelligence['threat_type']} threat."
        )

    # Brand impersonation is an additional security signal.
    brand_warning = _brand_impersonation(url)

    # Semantic keywords are now part of the trained feature vector. Apply
    # the small fallback adjustment only when a model is unavailable, so a
    # trained model does not count the same evidence twice.
    if not model_available:
        probability += _semantic_probability_adjustment(
            url,
            semantic_words,
        )

    if threat_intelligence["matched"]:
        probability = max(probability, 0.95)

    elif brand_warning:

        # A suspected brand impersonation should
        # significantly increase the phishing risk.
        probability = max(
            probability,
            0.80,
        )

    elif trusted_tracking_url:
        # Campaign parameters can make a legitimate URL very long and digit-
        # heavy. The official-domain check is deliberately required first.
        probability = min(probability, 0.15)

    # Do not let the model's learned TLD/scheme bias classify a clean URL.
    # In particular, ``.in`` is not suspicious and ``https`` is not a
    # phishing indicator.  Keep a genuinely suspicious URL eligible for a
    # phishing result when it has independent structural evidence.
    elif (
        features["IsHTTPS"]
        and not _has_strong_url_warning(features)
        and (not semantic_words or official_domain)
    ):
        probability = min(probability, 0.20)

    # Keep the displayed probability within a
    # sensible range.
    probability = min(
        max(probability, 0.0),
        0.95,
    )

    # Determine the final verdict.
    verdict = (
        "phishing"
        if probability >= 0.50
        else "legitimate"
    )

    # Determine risk level.
    risk_level = (
        "high"
        if probability >= 0.75
        else "medium"
        if probability >= 0.50
        else "low"
    )

    # If no specific warning was found,
    # provide a neutral explanation.
    if not reasons:

        reasons = [
            "No prominent URL-structure warning signs were found."
        ]

    return {
        # The URL shown to the user.
        #
        # The original trailing slash is preserved.
        "url": url,

        # Features supplied to the ML model.
        "features": features,

        # Phishing confidence percentage.
        "confidence": round(
            probability * 100,
            1,
        ),

        # phishing / legitimate
        "verdict": verdict,

        # low / medium / high
        "risk_level": risk_level,

        # Human-readable explanations.
        "reasons": reasons,

        # Structured evidence used by the explainable result page.
        "explanation": _explanation_details(
            features,
            trusted_tracking_url=trusted_tracking_url,
            semantic_words=semantic_words,
            official_domain=official_domain,
        ),

        # Model used for the prediction.
        "source": source,

        "threat_intelligence": threat_intelligence,
    }


def serialise_reasons(reasons):
    """
    Convert reasons into JSON for storage.
    """

    return json.dumps(reasons)


def deserialise_reasons(value):
    """
    Convert stored JSON reasons back into a Python list.
    """

    return json.loads(value)
