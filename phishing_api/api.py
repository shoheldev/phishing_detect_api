from ninja import Router
import numpy as np
from .schemas import PhishingInput
from .model_loader import model
import pandas as pd
router = Router()


@router.post("/predict")
def predict_phishing(request, data: PhishingInput):
    # Convert input to list in correct order
    # return {
    #     "prediction": 0,
    #     "probability": 0
    # }
    # features = np.array([[
    #     data.URLLength,
    #     data.DomainLength,
    #     data.TLDLength,
    #     data.NoOfSubDomain,
    #     data.NoOfLettersInURL,
    #     data.LetterRatioInURL,
    #     data.NoOfDegitsInURL,
    #     data.DegitRatioInURL,
    # ]])
    #
    # prediction = model.predict(features)
    # probability = model.predict_proba(features)
    #
    # return {
    #     "prediction": int(prediction[0]),
    #     "probability": float(max(probability[0]))
    # }
    # Convert to dict
    input_data = data.dict()

    # Remove text fields (model was not trained on them)
    input_data.pop("URL", None)
    input_data.pop("Domain", None)
    input_data.pop("TLD", None)
    input_data.pop("Title", None)

    # Convert to DataFrame
    input_df = pd.DataFrame([input_data])

    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)

    return {
        "prediction": int(prediction[0]),
        "confidence": float(max(probability[0]))
    }