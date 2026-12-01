from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load the trained machine learning model
model = joblib.load("models/customer_churn_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")

@app.route("/dashboard")
def dashboard():

    # Load the original dataset
    df = pd.read_csv("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")

    # Calculate customer statistics
    total_customers = len(df)

    churned_customers = (df["Churn"] == "Yes").sum()

    retained_customers = (df["Churn"] == "No").sum()

    churn_rate = round(
        (churned_customers / total_customers) * 100, 2
    )

    # Prepare data for the churn distribution chart
    churn_labels = ["Stayed", "Churned"]

    churn_values = [
        int(retained_customers),
        int(churned_customers)
    ]

    # Calculate churn rate for each contract type
    contract_churn = (
        df.groupby("Contract")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .round(2)
    )

    contract_labels = contract_churn.index.tolist()

    contract_values = [
        float(value) for value in contract_churn.values
    ]

    # Calculate churn rate for each payment method
    payment_churn = (
        df.groupby("PaymentMethod")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .round(2)
    )

    payment_labels = payment_churn.index.tolist()
    payment_values = [
        float(value) for value in payment_churn.values
    ]

    return render_template(
        "dashboard.html",
        total_customers=total_customers,
        churned_customers=churned_customers,
        retained_customers=retained_customers,
        churn_rate=churn_rate,
        churn_labels=churn_labels,
        churn_values=churn_values,
        contract_labels=contract_labels,
        contract_values=contract_values,
        payment_labels=payment_labels,
        payment_values=payment_values
    )


@app.route("/predict", methods=["GET", "POST"])
def predict_customer():

    if request.method == "POST":

        # Collect customer information
        input_data = request.form.to_dict()

        # Convert numerical values into appropriate data types
        input_data["SeniorCitizen"] = int(input_data["SeniorCitizen"])
        input_data["tenure"] = int(input_data["tenure"])
        input_data["MonthlyCharges"] = float(input_data["MonthlyCharges"])
        input_data["TotalCharges"] = float(input_data["TotalCharges"])

        # Convert input into a DataFrame
        customer_df = pd.DataFrame([input_data])

        # Generate prediction
        prediction = model.predict(customer_df)[0]

        # Calculate churn probability
        probability = model.predict_proba(customer_df)[0][1]

        return render_template(
            "predict.html",
            prediction=prediction,
            probability=round(probability * 100, 2)
        )

    return render_template("predict.html")


if __name__ == "__main__":
    app.run(debug=True)