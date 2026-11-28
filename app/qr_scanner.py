"""Decode a URL from an uploaded QR-code image."""

from io import BytesIO
from urllib.parse import parse_qs, urlparse


MAX_QR_IMAGE_BYTES = 8 * 1024 * 1024


def decode_qr_payload(file_storage):
    """Return the text encoded in a QR image, or raise ValueError."""

    if file_storage is None or not file_storage.filename:
        raise ValueError("Choose a QR-code image to scan.")

    payload = file_storage.read(MAX_QR_IMAGE_BYTES + 1)

    if len(payload) > MAX_QR_IMAGE_BYTES:
        raise ValueError("The QR-code image must be smaller than 8 MB.")

    if not payload:
        raise ValueError("The uploaded QR-code image is empty.")

    try:
        import cv2
        import numpy as np
    except ImportError as error:
        raise RuntimeError(
            "QR scanning is not installed. Run: pip install -r requirements.txt"
        ) from error

    image = cv2.imdecode(np.frombuffer(BytesIO(payload).read(), np.uint8), cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("The uploaded file is not a readable image.")

    detector = cv2.QRCodeDetector()
    value, points, _ = detector.detectAndDecode(image)

    if points is None or not value.strip():
        raise ValueError("No readable QR code was found in that image.")

    value = value.strip()

    if len(value) > 2_048:
        raise ValueError("The URL encoded in the QR code is too long to scan.")

    return value


def decode_qr_url(file_storage):
    """Backward-compatible alias for URL QR scanning."""

    return decode_qr_payload(file_storage)


def parse_payment_qr(payload):
    """Parse a UPI payment QR without initiating or contacting a payment app."""

    parsed = urlparse(payload)

    if parsed.scheme.lower() != "upi" or parsed.netloc.lower() != "pay":
        return None

    values = {
        key.lower(): items[0].strip()
        for key, items in parse_qs(
            parsed.query,
            keep_blank_values=True,
        ).items()
        if items and items[0].strip()
    }

    payee = values.get("pa")

    if not payee:
        raise ValueError("This payment QR does not contain a payee address.")

    amount = values.get("am")

    if amount:
        try:
            amount_value = float(amount)
        except ValueError as error:
            raise ValueError("The payment QR contains an invalid amount.") from error

        if amount_value < 0 or amount_value > 10_000_000:
            raise ValueError("The payment amount is outside the supported range.")

        amount = f"{amount_value:.2f}"

    return {
        "payee_address": payee,
        "merchant_name": values.get("pn") or "Not provided",
        "amount": amount or "Not specified",
        "currency": values.get("cu") or "INR",
        "transaction_reference": values.get("tr") or "Not provided",
        "note": values.get("tn") or "Not provided",
        "raw_payload": payload,
    }
