from collections import Counter

from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    g,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)

from app.firebase_service import (
    get_user_profile,
    get_user_scans,
    get_user_qr_scans,
    save_scan,
    save_qr_scan,
    get_all_users,
)
from app.ml.scoring import score_url
from app.qr_scanner import decode_qr_payload, parse_payment_qr
from app.reporting import build_scan_report


main_bp = Blueprint("main", __name__)


@main_bp.before_app_request
def load_logged_in_user():
    user_id = session.get("user_id")

    if user_id is None:
        g.user = None
    else:
        try:
            g.user = get_user_profile(user_id)
        except Exception:
            # Authentication should not crash the entire site when Firestore
            # is temporarily unavailable or its permissions are misconfigured.
            current_app.logger.exception("Unable to load the signed-in user profile")
            g.user = None


@main_bp.route("/")
def index():
    return render_template("index.html")

@main_bp.route("/about")
def about():
    return render_template("about.html")

@main_bp.route("/scan", methods=("POST",))
def scan():
    try:
        result = score_url(request.form.get("url"))
    except ValueError as error:
        flash(str(error), "error")
        return redirect(url_for("main.index"))

    if g.user:
        save_scan(g.user["id"], result)

    return render_template("result.html", result=result)


@main_bp.route("/scan/qr", methods=("POST",))
def scan_qr():
    """Decode a URL from a QR image and run the normal URL scan."""

    try:
        value = decode_qr_payload(request.files.get("qr_image"))

        payment = parse_payment_qr(value)

        if payment:
            if g.user:
                save_qr_scan(g.user["id"], payment=payment)

            return render_template(
                "payment_result.html",
                payment=payment,
            )

        result = score_url(value)
    except (RuntimeError, ValueError) as error:
        flash(str(error), "error")
        return redirect(url_for("main.index"))

    if g.user:
        save_qr_scan(g.user["id"], result=result)

    return render_template("result.html", result=result, scan_source="QR code")


@main_bp.route("/qr-history")
def qr_history():
    if not g.user:
        return redirect(url_for("auth.login"))

    scans = get_user_qr_scans(g.user["id"])
    totals = {
        "total": len(scans),
        "suspicious": sum(
            scan.get("scan_type") == "website"
            and scan.get("verdict") == "phishing"
            for scan in scans
        ),
        "legitimate": sum(
            scan.get("scan_type") == "website"
            and scan.get("verdict") == "legitimate"
            for scan in scans
        ),
        "payment": sum(
            scan.get("scan_type") == "payment"
            for scan in scans
        ),
    }

    return render_template(
        "qr_history.html",
        scans=scans,
        totals=totals,
    )


@main_bp.route("/scan/report")
def scan_report():
    """Generate a downloadable PDF for a scanned URL."""

    value = request.args.get("url", "")

    try:
        result = score_url(value)
    except ValueError as error:
        flash(str(error), "error")
        return redirect(url_for("main.index"))

    report = build_scan_report(result)

    return send_file(
        report,
        mimetype="application/pdf",
        as_attachment=True,
        download_name="safelink-scan-report.pdf",
    )


@main_bp.route("/dashboard")
def dashboard():
    if not g.user:
        return redirect(url_for("auth.login"))

    scans = get_user_scans(g.user["id"])

    for scan in scans:
        reasons = scan.get("reasons", [])

        if isinstance(reasons, list):
            scan["reasons_list"] = reasons
        else:
            scan["reasons_list"] = []

    totals = Counter(scan["verdict"] for scan in scans)

    return render_template(
        "dashboard.html",
        scans=scans,
        totals=totals,
    )


@main_bp.route("/admin")
def admin():
    if not g.user or not g.user.get("is_admin"):
        abort(403)

    from app.firebase_service import get_all_qr_scans, get_all_scans

    all_scans = get_all_scans()
    all_qr_scans = get_all_qr_scans()
    all_users = get_all_users()

    phishing_count = sum(
        1 for scan in all_scans
        if scan.get("verdict") == "phishing"
    )

    legitimate_count = sum(
        1 for scan in all_scans
        if scan.get("verdict") == "legitimate"
    )

    totals = {
        "total": len(all_scans),
        "phishing": phishing_count,
        "legitimate": legitimate_count,
    }

    qr_totals = {
        "total": len(all_qr_scans),
        "suspicious": sum(
            scan.get("scan_type") == "website"
            and scan.get("verdict") == "phishing"
            for scan in all_qr_scans
        ),
        "legitimate": sum(
            scan.get("scan_type") == "website"
            and scan.get("verdict") == "legitimate"
            for scan in all_qr_scans
        ),
        "payment": sum(
            scan.get("scan_type") == "payment"
            for scan in all_qr_scans
        ),
    }

    daily_data = {}

    for scan in all_scans:
        scanned_at = scan.get("scanned_at", "")
        day = scanned_at[:10]

        if day not in daily_data:
            daily_data[day] = {
                "day": day,
                "total": 0,
                "phishing": 0,
            }

        daily_data[day]["total"] += 1

        if scan.get("verdict") == "phishing":
            daily_data[day]["phishing"] += 1

    daily = sorted(
        daily_data.values(),
        key=lambda item: item["day"],
        reverse=True,
    )[:14]

    recent = all_scans[:50]
    user_lookup = {
    user["id"]: user
    for user in all_users
}

    for scan in recent:
        user_id = scan.get("user_id")
        user = user_lookup.get(user_id)

        if user:
            scan["user_name"] = user.get("name", "Unknown")
            scan["user_email"] = user.get("email", "")
        else:
            scan["user_name"] = "Unknown"
            scan["user_email"] = ""

    recent_qr = all_qr_scans[:50]

    for scan in recent_qr:
        user_id = scan.get("user_id")
        user = user_lookup.get(user_id)
        scan["user_name"] = user.get("name", "Unknown") if user else "Unknown"
        scan["user_email"] = user.get("email", "") if user else ""

    return render_template(
    "admin.html",
        totals=totals,
        qr_totals=qr_totals,
        daily=daily,
        recent=recent,
        recent_qr=recent_qr,
        users=all_users,
    )
