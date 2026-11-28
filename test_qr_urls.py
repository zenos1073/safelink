import io

import qrcode
from werkzeug.datastructures import FileStorage

from app import create_app
from app.ml.scoring import score_url
import app.ml.scoring as scoring
from app.qr_scanner import decode_qr_url


URLS = [
    "https://www.amazon.in/",
    "https://www.google.com/",
    "https://www.youtube.com/",
    "https://www.netflix.com/",
    "https://github.com/",
    "https://www.microsoft.com/",
    "https://www.paypal.com/",
    "https://www.amazon.in/?tag=demo-campaign&hvcampaign=12345",
    "http://paypal-login-verification.example.net/account/verify",
    "http://secure-account-verify.example.org/login/payment",
]


app = create_app()
# Keep this repeatable and offline; the external threat check is tested
# separately by the application and should not slow down local model tests.
scoring.check_google_safe_browsing = lambda _url: {
    "provider": "Google Safe Browsing",
    "status": "disabled",
    "matched": False,
    "threat_type": None,
}

with app.app_context():
    for original_url in URLS:
        image = io.BytesIO()
        qrcode.make(original_url).save(image, format="PNG")
        image.seek(0)
        decoded_url = decode_qr_url(
            FileStorage(stream=image, filename="test.png")
        )
        result = score_url(decoded_url)
        print(
            f"{decoded_url} => {result['verdict']} "
            f"({result['confidence']}%)"
        )
