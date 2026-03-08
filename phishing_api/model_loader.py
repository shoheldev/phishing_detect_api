import pickle
import os
from django.conf import settings

MODEL_PATH = os.path.join(settings.BASE_DIR, "model/phishing_pipeline.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)