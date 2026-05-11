from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import joblib
import shap
from huggingface_hub import InferenceClient
import os
import json
import re

# ======== Load files ========
model = joblib.load("diabetes_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_order = joblib.load("feature_order.pkl")

explainer = shap.TreeExplainer(model)

app = Flask(__name__)
CORS(app)

def predict_diabetes_risk(input_data):

    # ======== Calculate BMI ========
    if "Weight" in input_data and "Height" in input_data:
        input_data["BMI"] = input_data["Weight"] / ((input_data["Height"] / 100) ** 2)
        input_data.pop("Weight")
        input_data.pop("Height")

    age = input_data["Age"]
    bmi = input_data["BMI"]
    waist = input_data["Waist"]
    bp = input_data["HighBP"]
    chol = input_data["HighCholesterol"]

    df = pd.DataFrame([input_data])

    # ======== Scaling ========
    num_cols = ["Age","BMI","Waist","SedentaryMinutes","SleepHours"]
    df[num_cols] = scaler.transform(df[num_cols])

    df = df[feature_order]

    # ======== Model Prediction ========
    prob = model.predict_proba(df)[0][1]
    probability_percent = round(float(prob * 100), 2)

    if probability_percent < 30:
        prediction = "Healthy"
        risk_level = "Low"

    elif probability_percent < 50:
        prediction = "Prediabetes Risk"
        risk_level = "Medium"

    else:
        prediction = "High Diabetes Risk"
        risk_level = "High"


    # ==================================
    # Clinical Enhancement Rules
    # ==================================

    # 1️⃣ Very High Risk override
    if (
        age >= 55 and
        bmi >= 30 and
        waist >= 102 and
        bp == 1 and
        chol == 1
    ):
        prediction = "High Diabetes Risk"
        risk_level = "High"
        probability_percent = max(probability_percent, 90)

    # 2️⃣ Age + BMI risk
    elif (
        age >= 50 and
        bmi >= 27 and
        (bp == 1 or chol == 1)
        and risk_level != "High"
    ):
        prediction = "High Diabetes Risk"
        risk_level = "High"
        probability_percent = max(probability_percent, 70)

    # 3️⃣ ADA guideline BMI ≥25 + risk factor
    elif (
        bmi >= 25 and
        (bp == 1 or chol == 1 or waist >= 94)
        and risk_level == "Low"
    ):
        prediction = "Prediabetes Risk"
        risk_level = "Medium"
        probability_percent = max(probability_percent, 50)

    # 4️⃣ Older adults risk
    elif (
        age >= 60 and
        bmi >= 23
        and risk_level == "Low"
    ):
        prediction = "Prediabetes Risk"
        risk_level = "Medium"
        probability_percent = max(probability_percent, 45)

    # ======== SHAP Explanation ========
    shap_values = explainer.shap_values(df)

    impact = pd.DataFrame({
        "feature": df.columns,
        "impact": abs(shap_values[0])
    })

    top_features = impact.sort_values(
        "impact",
        ascending=False
    ).head(3)["feature"].tolist()

    return {
        "prediction": prediction,
        "risk_level": risk_level,
        "probability": probability_percent,
        "factors": top_features
    }


# ======== API Endpoint ========
@app.route('/predict', methods=['POST'])
def predict_api():

    input_data = request.json
    result = predict_diabetes_risk(input_data)

    return jsonify(result)


client = InferenceClient(
    provider="scaleway",
    token=os.environ.get("HF_TOKEN")
)

@app.route('/test-llm', methods=['GET'])
def test_llm():
    try:
        response = client.chat_completion(
            model="meta-llama/Llama-3.1-8B-Instruct",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Say hello in one sentence."}
            ],
            max_tokens=50,
            temperature=0.4
        )
        return jsonify({
            "status": "success",
            "response": response.choices[0].message.content
        }), 200
    except Exception as e:
        import traceback
        return jsonify({
            "status": "error",
            "message": str(e),
            "trace": traceback.format_exc()
        }), 500

@app.route('/list-models', methods=['GET'])
def list_models():
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        
        models = api.list_models(
            inference_provider="fireworks-ai",
            pipeline_tag="text-generation",
            limit=20
        )
        
        model_list = [m.id for m in models]
        return jsonify({
            "models": model_list,
            "count": len(model_list)
        }), 200
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/generate-plan', methods=['POST'])
def generate_plan():
    try:
        data = request.get_json()

        # ============================
        # 1️⃣ استقبال البيانات من Laravel
        # ============================
        bmi              = data.get('bmi', 0)
        risk_level       = data.get('risk_level', 'Low')
        probability      = data.get('probability', 0)
        factors          = data.get('factors', [])  # list من الـ Laravel
        age              = data.get('age', 'Unknown')
        waist            = data.get('waist', 0)
        sedentary        = data.get('sedentary', 0)
        sleep_hours      = data.get('sleep', 0)
        high_bp          = data.get('high_bp', 0)
        high_cholesterol = data.get('high_cholesterol', 0)
        smoking          = data.get('smoking', 0)

        # تحويل الـ factors list لنص
        factors_text = ', '.join(factors) if isinstance(factors, list) and factors else 'None identified'

        bmi_label = (
            'Underweight' if bmi < 18.5 else
            'Normal'      if bmi < 25   else
            'Overweight'  if bmi < 30   else
            'Obese'
        )

        # ============================
        # 2️⃣ بناء الـ Prompt
        # ============================
        prompt = f"""
You are a medical assistant specialized in diabetes prevention.
Generate a personalized health improvement plan for this patient.

Patient Profile:
- Age: {age} years old
- BMI: {bmi} ({bmi_label})
- Waist Circumference: {waist} cm
- Diabetes Risk Level: {risk_level}
- Diabetes Probability: {probability}%
- Key Risk Factors: {factors_text}
- Sedentary Time: {sedentary} hours/day
- Sleep Hours: {sleep_hours} hours/night
- High Blood Pressure: {'Yes' if int(high_bp) == 1 else 'No'}
- High Cholesterol: {'Yes' if int(high_cholesterol) == 1 else 'No'}
- Smoking: {'Yes' if int(smoking) == 1 else 'No'}

Return ONLY a valid JSON object with this exact structure, no extra text:
{{
  "summary": "2-3 sentence overview of the patient health status",
  "diet": [
    "recommendation 1",
    "recommendation 2",
    "recommendation 3",
    "recommendation 4"
  ],
  "activity": [
    "recommendation 1",
    "recommendation 2",
    "recommendation 3"
  ],
  "lifestyle": [
    "recommendation 1",
    "recommendation 2",
    "recommendation 3"
  ],
  "medical": [
    "recommendation 1",
    "recommendation 2",
    "recommendation 3"
  ],
  "goals": [
    "goal 1",
    "goal 2",
    "goal 3"
  ]
}}
"""

        # ============================
        # 3️⃣ إرسال للـ LLM
        # ============================
        messages = [
            {
                "role": "system",
                "content": "You are a helpful medical assistant specialized in diabetes prevention. Always respond in a clear, structured, and encouraging tone."
            },
            {
                "role": "user",
                "content": prompt
            }
        ]

        response = client.chat_completion(
            model="meta-llama/Llama-3.1-8B-Instruct",
            messages=messages,
            max_tokens=700,
            temperature=0.4
        )

        plan_raw = response.choices[0].message.content

# تنظيف الرد لو فيه نص زيادة
        json_match = re.search(r'\{.*\}', plan_raw, re.DOTALL)
        if json_match:
            plan_json = json.loads(json_match.group())
        else:
            plan_json = {"summary": plan_raw}

        return jsonify({
            "plan": plan_json,
            "status": "success"
        }), 200

    except Exception as e:
        return jsonify({
            "plan": None,
            "status": "error",
            "message": str(e)
        }), 500

@app.route('/chat', methods=['POST'])
def chat():
    try:
        data = request.get_json()
        message = data.get("message", "")
        risk_level = data.get("risk_level", "Unknown")
        factors = data.get("factors", [])
        plan = data.get("plan", {})
        if isinstance(plan, list):
            plan = {}
        plan_summary = plan.get("summary", "") if isinstance(plan, dict) else ""
        factors_text = ", ".join(factors) if factors else "None"

        system_prompt = f"""
You are a friendly medical assistant specialized in diabetes.

Rules:
- Answer simply and clearly
- Keep answers short (3-5 lines)
- Always use bullet points (- ) for lists
- Give safe advice only
- If question is about food, suggest healthy alternatives
- Do NOT give dangerous medical instructions

User context:
- Risk Level: {risk_level}
- Risk Factors: {factors_text}
- User Plan Summary: {plan_summary}
"""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": message}
        ]

        response = client.chat_completion(
            model="meta-llama/Llama-3.1-8B-Instruct",
            messages=messages,
            max_tokens=200,
            temperature=0.5
        )

        reply = response.choices[0].message.content
        print("REPLY:", reply)  # ← أضيفي السطر ده

        return jsonify({
            "reply": reply,
            "status": "success"
        })

    except Exception as e:
        import traceback
        print("ERROR:", traceback.format_exc())  # ← وده
        return jsonify({
            "reply": None,
            "status": "error",
            "message": str(e)
        })
# ======== Run Server ========
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)