from flask import Flask, request, jsonify, render_template
import util
import math

app = Flask(__name__)

# Load model and location artifacts once when the module loads
util.load_saved_artifacts()


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/get_location_names", methods=["GET"])
def get_location_names():
    locations = util.get_location_names()
    return jsonify({"locations": locations})


@app.route("/predict_home_price", methods=["POST"])
def predict_home_price():
    data = request.form if request.form else (request.get_json(silent=True) or {})

    try:
        location = str(data["location"]).strip()
        total_sqft = float(data["total_sqft"])
        bhk = int(data["bhk"])
        bath = int(data["bath"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Invalid or missing input fields: location, total_sqft, bhk, bath"}), 400

    if not location or total_sqft <= 0 or bhk <= 0 or bath <= 0:
        return jsonify({"error": "Inputs must be non-empty and greater than zero"}), 400
    if not all(math.isfinite(value) for value in (total_sqft, bhk, bath)):
        return jsonify({"error": "Inputs must contain finite numbers"}), 400

    try:
        estimated_price = util.get_estimated_price(location, total_sqft, bhk, bath)
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 503
    if not math.isfinite(float(estimated_price)):
        return jsonify({"error": "The prediction model returned an invalid result"}), 502

    return jsonify({
        "estimated_price": round(float(estimated_price), 2),
        "unit": "Lakhs"
    })


if __name__ == "__main__":
    print("Starting Python Flask Server For Home Price Prediction...")
    app.run(debug=True)