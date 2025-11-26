import streamlit as st
import pandas as pd
import joblib
import io

# -------------------------------------------------
# MUST BE THE FIRST STREAMLIT COMMAND
# -------------------------------------------------
st.set_page_config(page_title="Negotiation Outcome Predictor", layout="wide")

# -------------------------------------------------
# Load saved model & label encoder
# -------------------------------------------------
MODEL_PATH = "Negotiation_MLproject_tuned.joblib"
ENCODER_PATH = "Negotiation_label_encoder.joblib"

@st.cache_resource
def load_models():
    model = joblib.load(MODEL_PATH)
    le = joblib.load(ENCODER_PATH)
    return model, le

model, label_encoder = load_models()

# -------------------------------------------------
# Custom UI CSS
# -------------------------------------------------
st.markdown("""
<style>
.result-card {
    padding: 15px;
    border-radius: 10px;
    text-align: center;
    font-size: 22px;
    font-weight: 600;
}
.accepted { background-color: #d2f8d2; color: #0d6b0d; }
.rejected { background-color: #ffd6d6; color: #a10000; }
.pending { background-color: #fff4cc; color: #b88600; }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# Header
# -------------------------------------------------
st.title("🤝 Negotiation Outcome Predictor")
st.write("Upload a CSV file and click **Predict** to get outcomes (Accepted / Rejected / Pending).")
st.markdown("---")

# -------------------------------------------------
# File Upload
# -------------------------------------------------
uploaded = st.file_uploader("📤 Upload your CSV file", type=["csv"])

if uploaded:
    df = pd.read_csv(uploaded)

    with st.expander("📄 View Uploaded Data"):
        st.dataframe(df, use_container_width=True)

    # Predict Button
    if st.button("🔍 Predict", use_container_width=True):
        predictions = model.predict(df)
        decoded = label_encoder.inverse_transform(predictions)

        output_df = df.copy()
        output_df["Predicted_Outcome"] = decoded

        # -----------------------------------------------------
        # Show overall stats
        # -----------------------------------------------------
        st.subheader("📊 Prediction Summary")
        counts = output_df["Predicted_Outcome"].value_counts()

        colA, colB, colC = st.columns(3)
        colA.metric("🟢 Accepted", counts.get("Accepted", 0))
        colB.metric("🔴 Rejected", counts.get("Rejected", 0))
        colC.metric("🟡 Pending", counts.get("Pending", 0))

        st.markdown("---")

        # -----------------------------------------------------
        # Display predictions with colored labels
        # -----------------------------------------------------
        st.subheader("📘 Detailed Prediction Results")

        styled_rows = []
        for outcome in output_df["Predicted_Outcome"]:
            if outcome == "Accepted":
                styled_rows.append(f"<div class='result-card accepted'>🟢 {outcome}</div>")
            elif outcome == "Rejected":
                styled_rows.append(f"<div class='result-card rejected'>🔴 {outcome}</div>")
            else:
                styled_rows.append(f"<div class='result-card pending'>🟡 {outcome}</div>")

        st.markdown("### Outcome Labels")
        st.markdown("<br>".join(styled_rows), unsafe_allow_html=True)

        st.markdown("---")

        # -----------------------------------------------------
        # Display Dataframe with Predictions
        # -----------------------------------------------------
        st.subheader("📄 Full Result Table")
        st.dataframe(output_df, use_container_width=True)

        # -----------------------------------------------------
        # Download button
        # -----------------------------------------------------
        towrite = io.BytesIO()
        output_df.to_excel(towrite, index=False, engine="openpyxl")
        towrite.seek(0)

        st.download_button(
            label="📥 Download Predictions (Excel)",
            data=towrite,
            file_name="Negotiation_Predictions.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )
