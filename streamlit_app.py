import streamlit as st
import joblib
import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Modellarkitektur (samma som i notebooken)
# ---------------------------------------------------------------------------
class AdultMLP(nn.Module):
    def __init__(self, embedding_sizes, n_num, hidden_dims, dropout):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(n_cats, emb_dim)
            for n_cats, emb_dim in embedding_sizes
        ])
        input_dim = sum(emb_dim for _, emb_dim in embedding_sizes) + n_num
        layers = []
        in_dim = input_dim
        for out_dim in hidden_dims:
            layers += [nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, cats, nums):
        embs = [emb(cats[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat(embs + [nums], dim=1)
        return self.net(x).squeeze(1)

# ---------------------------------------------------------------------------
# Ladda modeller (cachas av Streamlit så det bara sker en gång)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_models():
    data           = joblib.load("models/api_data.pkl")
    scaler         = data["scaler"]
    label_encoders = data["label_encoders"]
    embedding_sizes= data["embedding_sizes"]
    CAT_COLS       = data["CAT_COLS"]
    NUM_COLS       = data["NUM_COLS"]

    mlp = AdultMLP(embedding_sizes=embedding_sizes, n_num=len(NUM_COLS),
                   hidden_dims=[256, 128, 64], dropout=0.4)
    mlp.load_state_dict(torch.load("models/mlp_config2.pt", map_location="cpu"))
    mlp.eval()

    lgbm = joblib.load("models/lgbm.pkl")

    return scaler, label_encoders, CAT_COLS, NUM_COLS, mlp, lgbm

scaler, label_encoders, CAT_COLS, NUM_COLS, mlp, lgbm = load_models()

# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def preprocess(inputs):
    cat_vals = []
    for col in CAT_COLS:
        val = inputs[col]
        le  = label_encoders[col]
        encoded = int(le.transform([val])[0]) if val in le.classes_ else 0
        cat_vals.append(encoded)

    num_vals = [
        inputs["age"], inputs["education_num"], inputs["capital_gain"],
        inputs["capital_loss"], inputs["hours_per_week"]
    ]
    num_scaled = scaler.transform([num_vals])[0]
    return cat_vals, num_scaled.tolist()

def predict(inputs):
    cat_vals, num_vals = preprocess(inputs)

    # MLP
    cats  = torch.tensor([cat_vals], dtype=torch.long)
    nums  = torch.tensor([num_vals], dtype=torch.float32)
    with torch.no_grad():
        logit = mlp(cats, nums).item()
    mlp_prob = torch.sigmoid(torch.tensor(logit)).item()
    mlp_pred = ">50K" if mlp_prob >= 0.5 else "<=50K"

    # LightGBM
    row       = np.array([cat_vals + num_vals])
    lgbm_prob = float(lgbm.predict_proba(row)[0][1])
    lgbm_pred = ">50K" if lgbm_prob >= 0.5 else "<=50K"

    return mlp_pred, mlp_prob, lgbm_pred, lgbm_prob

# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("Adult Income Predictor")
st.markdown("""
Fyll i information om en person nedan och se vad våra två modeller förutspår –
kommer personen tjäna **mer eller mindre än $50K** per år?

Modellerna är tränade på [Adult Income Dataset](https://archive.ics.uci.edu/dataset/2/adult) från UCI ML Repository.
""")

st.divider()

col1, col2 = st.columns(2)

with col1:
    age            = st.slider("Ålder", 17, 90, 35)
    education      = st.selectbox("Utbildning", [
        "Bachelors", "Some-college", "HS-grad", "Masters", "Doctorate",
        "Assoc-voc", "Assoc-acdm", "Prof-school",
        "11th", "10th", "9th", "12th", "7th-8th", "5th-6th", "1st-4th", "Preschool"
    ])
    education_num  = st.slider("Utbildningsår (1–16)", 1, 16, 13)
    workclass      = st.selectbox("Arbetsgivare", [
        "Private", "Self-emp-not-inc", "Self-emp-inc",
        "Federal-gov", "Local-gov", "State-gov", "Without-pay"
    ])
    occupation     = st.selectbox("Yrke", [
        "Exec-managerial", "Prof-specialty", "Tech-support", "Sales",
        "Adm-clerical", "Craft-repair", "Transport-moving", "Handlers-cleaners",
        "Machine-op-inspct", "Other-service", "Farming-fishing",
        "Protective-serv", "Priv-house-serv", "Armed-Forces"
    ])
    hours_per_week = st.slider("Arbetstimmar per vecka", 1, 99, 40)

with col2:
    sex            = st.radio("Kön", ["Male", "Female"])
    marital_status = st.selectbox("Civilstånd", [
        "Married-civ-spouse", "Never-married", "Divorced",
        "Separated", "Widowed", "Married-spouse-absent", "Married-AF-spouse"
    ])
    relationship   = st.selectbox("Relation i hushållet", [
        "Husband", "Wife", "Own-child", "Not-in-family", "Other-relative", "Unmarried"
    ])
    race           = st.selectbox("Etnicitet", [
        "White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other"
    ])
    native_country = st.selectbox("Ursprungsland", [
        "United-States", "Mexico", "Philippines", "Germany", "Canada",
        "India", "Cuba", "England", "Japan", "China", "South", "Other"
    ])
    capital_gain   = st.number_input("Kapitalvinst ($)", 0, 99999, 0)
    capital_loss   = st.number_input("Kapitalförlust ($)", 0, 4356, 0)

st.divider()

if st.button("Förutsäg inkomst", type="primary", use_container_width=True):
    inputs = {
        "age": age, "workclass": workclass, "education": education,
        "education_num": education_num, "marital_status": marital_status,
        "occupation": occupation, "relationship": relationship, "race": race,
        "sex": sex, "capital_gain": capital_gain, "capital_loss": capital_loss,
        "hours_per_week": hours_per_week, "native_country": native_country,
    }

    mlp_pred, mlp_prob, lgbm_pred, lgbm_prob = predict(inputs)

    st.subheader("Resultat")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### MLP (Neural Network)")
        color = "green" if mlp_pred == ">50K" else "orange"
        st.markdown(f"**Prediktion:** :{color}[{mlp_pred}]")
        st.progress(mlp_prob)
        st.caption(f"Sannolikhet >50K: {mlp_prob:.1%}")

    with c2:
        st.markdown("### LightGBM (Gradient Boosting)")
        color = "green" if lgbm_pred == ">50K" else "orange"
        st.markdown(f"**Prediktion:** :{color}[{lgbm_pred}]")
        st.progress(lgbm_prob)
        st.caption(f"Sannolikhet >50K: {lgbm_prob:.1%}")

st.divider()
st.caption("Tränad på Adult Income Dataset (UCI ML Repository) · PyTorch MLP + LightGBM")
