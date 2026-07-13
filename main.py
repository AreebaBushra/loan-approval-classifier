from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Loan Approval Predictor")

# Allow the frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the trained model and helpers (saved earlier from the notebook)
model = joblib.load("loan_model.pkl")
label_encoders = joblib.load("loan_label_encoders.pkl")
feature_order = joblib.load("loan_feature_order.pkl")


# This defines exactly what data the frontend must send us
class LoanApplication(BaseModel):
    person_age: float
    person_gender: str
    person_education: str
    person_income: float
    person_emp_exp: int
    person_home_ownership: str
    loan_amnt: float
    loan_intent: str
    loan_int_rate: float
    loan_percent_income: float
    cb_person_cred_hist_length: float
    credit_score: int
    previous_loan_defaults_on_file: str


@app.get("/")
def serve_home():
    return FileResponse("static/index.html")


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.post("/predict")
def predict(application: LoanApplication):
    # Convert the incoming request into a dataframe with one row
    data = application.dict()
    df = pd.DataFrame([data])

    # Encode the text columns using the SAME encoders used during training
    for col, le in label_encoders.items():
        df[col] = le.transform(df[col])

    # Make sure columns are in the exact order the model was trained on
    df = df[feature_order]

    # Get prediction and probability
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0]

    result = "Approved" if prediction == 1 else "Not Approved"
    confidence = round(float(max(probability)) * 100, 1)

    return {
        "prediction": result,
        "confidence": confidence,
        "approval_probability": round(float(probability[1]) * 100, 1)
    }
