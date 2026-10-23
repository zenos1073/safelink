SafeLink — AI-Based Phishing Detection

This project is a Flask web application that assesses phishing risk in a submitted URL, explains the structural warning signs, stores account scan histories, and provides an administrator analytics view.

The scanner does **not** visit the submitted address. It works entirely from URL-lexical features—such as length, nested subdomains, IP-address domains, obfuscation, digits, parameters, and HTTPS—so the analysis itself does not expose the user to the untrusted page.

## Included functionality

- URL scanning with explainable phishing-risk results
- A safe fallback risk heuristic while the trained model is unavailable
- Training script that compares linear SVM, Random Forest, and gradient boosting
- Account registration and secure password hashing
- Firebase Authentication for user accounts
- Firestore for saved scan history and user profiles
- Restricted admin analytics page
- Cloud-ready Flask application
- Optional Google Safe Browsing threat-intelligence check

## Set up and run

Use Python 3.12 or later in a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
flask --app run.py run --debug

## Downloading a PDF report

After scanning a URL, select **Download PDF report** on the result page. The
report contains the prediction, risk level, confidence, URL, model method,
warning signs, reassuring signals, and an explanation of the detector's
limitations. Reports are generated in memory and downloaded directly; they
are not stored on the server unless you add a separate storage workflow.

## Optional threat intelligence

Set `GOOGLE_SAFE_BROWSING_API_KEY` in the environment to enable the optional
Google Safe Browsing check. Without this key, local ML scanning continues to
work normally. A match is reported as a possible threat; a no-match response
is never treated as proof that a URL is safe.
