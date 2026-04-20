# Adult Income Predictor - API

Predikterar om en persons inkomst är >50K eller <=50K baserat på census-data.  
Två endpoints: ett MLP-nätverk (PyTorch) och ett gradient boosting-träd (LightGBM).

## Kör lokalt

```bash
docker-compose up --build
```

API:et startar på `http://localhost:8000`.

## Endpoints

### `POST /predict/mlp`
Prediktion med PyTorch MLP med embedding-lager.

### `POST /predict/tree`
Prediktion med LightGBM gradient boosting.

Båda endpoints returnerar:
```json
{"prediction": ">50K", "probability": 0.81}
```

## Input-format

```json
{
  "age": 35,
  "workclass": "Private",
  "education": "Bachelors",
  "education_num": 13,
  "marital_status": "Married-civ-spouse",
  "occupation": "Exec-managerial",
  "relationship": "Husband",
  "race": "White",
  "sex": "Male",
  "capital_gain": 0,
  "capital_loss": 0,
  "hours_per_week": 40,
  "native_country": "United-States"
}
```

## Testa med curl

```bash
curl -X POST http://localhost:8000/predict/mlp \
  -H "Content-Type: application/json" \
  -d '{
    "age": 35,
    "workclass": "Private",
    "education": "Bachelors",
    "education_num": 13,
    "marital_status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital_gain": 0,
    "capital_loss": 0,
    "hours_per_week": 40,
    "native_country": "United-States"
  }'
```

## Giltiga kategorivärden

| Feature | Exempel på giltiga värden |
|---------|--------------------------|
| workclass | Private, Self-emp-not-inc, Self-emp-inc, Federal-gov, Local-gov, State-gov, Without-pay |
| education | Bachelors, Some-college, 11th, HS-grad, Prof-school, Assoc-acdm, Assoc-voc, 9th, 7th-8th, 12th, Masters, 1st-4th, 10th, Doctorate, 5th-6th, Preschool |
| marital_status | Married-civ-spouse, Divorced, Never-married, Separated, Widowed, Married-spouse-absent, Married-AF-spouse |
| occupation | Tech-support, Craft-repair, Other-service, Sales, Exec-managerial, Prof-specialty, Handlers-cleaners, Machine-op-inspct, Adm-clerical, Farming-fishing, Transport-moving, Priv-house-serv, Protective-serv, Armed-Forces |
| relationship | Wife, Own-child, Husband, Not-in-family, Other-relative, Unmarried |
| race | White, Asian-Pac-Islander, Amer-Indian-Eskimo, Other, Black |
| sex | Male, Female |
