import joblib
import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Ladda preprocessing-objekt
# ---------------------------------------------------------------------------
data           = joblib.load("models/api_data.pkl")
scaler         = data["scaler"]
label_encoders = data["label_encoders"]
embedding_sizes= data["embedding_sizes"]
CAT_COLS       = data["CAT_COLS"]
NUM_COLS       = data["NUM_COLS"]

# ---------------------------------------------------------------------------
# MLP-arkitektur (samma som i notebooken)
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

# Ladda MLP-vikterna
mlp = AdultMLP(embedding_sizes=embedding_sizes, n_num=len(NUM_COLS),
               hidden_dims=[256, 128, 64], dropout=0.4)
mlp.load_state_dict(torch.load("models/mlp_config2.pt", map_location="cpu"))
mlp.eval()

# Ladda LightGBM
lgbm = joblib.load("models/lgbm.pkl")

# ---------------------------------------------------------------------------
# Input-schema
# ---------------------------------------------------------------------------
class SampleInput(BaseModel):
    age: int
    workclass: str
    education: str
    education_num: int
    marital_status: str
    occupation: str
    relationship: str
    race: str
    sex: str
    capital_gain: int
    capital_loss: int
    hours_per_week: int
    native_country: str

# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def preprocess(sample: SampleInput):
    cat_vals = []
    for col in CAT_COLS:
        val = getattr(sample, col)
        le  = label_encoders[col]
        if val not in le.classes_:
            # Okänd kategori - använd vanligaste klassen (index 0 efter fit)
            encoded = 0
        else:
            encoded = int(le.transform([val])[0])
        cat_vals.append(encoded)

    num_vals = [
        sample.age, sample.education_num, sample.capital_gain,
        sample.capital_loss, sample.hours_per_week
    ]
    num_scaled = scaler.transform([num_vals])[0]

    return cat_vals, num_scaled.tolist()

# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
app = FastAPI(title="Adult Income Predictor")

@app.get("/")
def root():
    return {"message": "Adult Income Predictor API - POST /predict/mlp eller /predict/tree"}

@app.post("/predict/mlp")
def predict_mlp(sample: SampleInput):
    try:
        cat_vals, num_vals = preprocess(sample)
        cats   = torch.tensor([cat_vals], dtype=torch.long)
        nums   = torch.tensor([num_vals], dtype=torch.float32)
        with torch.no_grad():
            logit = mlp(cats, nums).item()
        prob = torch.sigmoid(torch.tensor(logit)).item()
        pred = ">50K" if prob >= 0.5 else "<=50K"
        return {"prediction": pred, "probability": round(prob, 4)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/tree")
def predict_tree(sample: SampleInput):
    try:
        cat_vals, num_vals = preprocess(sample)
        row  = np.array([cat_vals + num_vals])
        prob = float(lgbm.predict_proba(row)[0][1])
        pred = ">50K" if prob >= 0.5 else "<=50K"
        return {"prediction": pred, "probability": round(prob, 4)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
