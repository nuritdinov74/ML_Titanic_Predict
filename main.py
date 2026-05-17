from fastapi import FastAPI
import uvicorn
import joblib
from pydantic import BaseModel

titanic_app = FastAPI(title='Titanic predict Survived')

model = joblib.load('titanic_model_2.pki')
scaler = joblib.load('titanic_scaler_2.pki')

class TitanicData(BaseModel):
    pclass: int
    sex: str
    age: int
    fare: float
    embarked: str
    familySize: int

@titanic_app.post('/predict')
async def predict(data: TitanicData):
    new_data = data.dict()
    print(new_data)

    new_pol = new_data.pop('sex')
    pol_1_0 = [
        1 if new_pol == 'female' else 0
    ]

    new_embarked = new_data.pop('embarked')
    embarked_0_1 = [
        1 if new_embarked == 'Q' else 0,
        1 if new_embarked == 'S' else 0
    ]

    features = list(new_data.values()) + pol_1_0 + embarked_0_1
    print(features)
    data = scaler.transform([features])
    predict = model.predict(data)[0]
    return {'predict': int(predict)}






