from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import logging
import uvicorn
import os
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, Float, DateTime, String
from sqlalchemy.orm import declarative_base, sessionmaker

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    model = joblib.load("boston_model.pkl")
    logger.info("Model loaded successfully")
except Exception as e:
    logger.error(f"Error loading model: {e}")
    model = None

try:
    power_trans = joblib.load("power.joblib")
    logger.info("PowerTransformer loaded successfully")
except Exception as e:
    logger.error(f"Error loading power_trans: {e}")
    power_trans = None

try:
    scaler = joblib.load("scaler.joblib")
    logger.info("Scaler loaded successfully")
except Exception as e:
    logger.error(f"Error loading scaler: {e}")
    scaler = None

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "predictions_db")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASS = os.getenv("DB_PASS", "postgres")

DATABASE_URL = f"postgresql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

Base = declarative_base()


class PredictionLog(Base):
    __tablename__ = "prediction_logs"
    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    input_data = Column(String)
    predicted_price = Column(Float)
    status = Column(String)


engine = None
SessionLocal = None


def init_db():
    "Подключение к БД с повторными попытками (контейнер может стартовать позже)"
    global engine, SessionLocal
    import time
    for attempt in range(10):
        try:
            engine = create_engine(DATABASE_URL)
            Base.metadata.create_all(bind=engine)
            SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
            logger.info("Database connected and tables created")
            return
        except Exception as e:
            logger.warning(f"DB connection attempt {attempt+1} failed: {e}")
            time.sleep(3)
    logger.error("Could not connect to DB after 10 attempts")


app = FastAPI(title="Boston Housing Price Predictor")


@app.on_event("startup")
def on_startup():
    init_db()


class HouseFeatures(BaseModel):
    crim: float       # Уровень преступности
    zn: float         # Доля жилой зоны под крупные участки
    indus: float      # Доля промышленных площадей
    chas: int         # Рядом с рекой Чарльз (0/1)
    nox: float        # Концентрация оксида азота
    rm: float         # Среднее число комнат
    age: float        # Доля старых домов
    dis: float        # Расстояние до центров занятости
    rad: int          # Индекс доступности дорог
    tax: float        # Налог на имущество
    ptratio: float    # Соотношение учеников и учителей
    b: float          # Демографический показатель
    lstat: float      # Доля населения с низким статусом


def featurize(df: pd.DataFrame) -> pd.DataFrame:
    "Генерация новых признаков как в download.py"
    df = df.copy()
    df['high_crime'] = (df['crim'] > df['crim'].median() if len(df) > 1 else df['crim'] > 0.25).astype(int)
    df['near_center'] = (df['dis'] < df['dis'].median() if len(df) > 1 else df['dis'] < 3.5).astype(int)
    df['tax_per_room'] = df['tax'] / (df['rm'] + 1e-5)
    return df


@app.get("/")
async def root():
    return {
        "message": "Boston Housing Price Predictor",
        "endpoints": {
            "POST /predict": "Предсказать цену дома",
            "GET /logs": "Последние предсказания из БД",
            "GET /health": "Проверка работы сервиса",
        }
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None,
        "power_trans_loaded": power_trans is not None,
        "db_connected": SessionLocal is not None,
    }


@app.post("/predict", summary="Predict house price")
async def predict(house: HouseFeatures):
    "Предсказывает медианную стоимость дома в Бостоне (в тысячах USD)"
    try:
        if model is None:
            return {"error": "Model not loaded"}

        input_data = pd.DataFrame([house.dict()])
        featurized = featurize(input_data)

        # Масштабирование
        if scaler is not None:
            X_scaled = scaler.transform(featurized.values)
        else:
            X_scaled = featurized.values

        # Предсказание
        pred_scaled = model.predict(X_scaled)

        # Обратное преобразование
        if power_trans is not None:
            price = power_trans.inverse_transform(pred_scaled.reshape(-1, 1))[0][0]
        else:
            price = pred_scaled[0]

        price_value = round(float(price), 2)

        # Логирование в БД
        if SessionLocal is not None:
            try:
                db = SessionLocal()
                log = PredictionLog(
                    input_data=str(house.dict()),
                    predicted_price=price_value,
                    status="success",
                )
                db.add(log)
                db.commit()
                db.close()
            except Exception as db_err:
                logger.error(f"DB logging error: {db_err}")

        return {"predicted_price": price_value, "unit": "thousand USD"}

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return {"error": str(e)}


@app.get("/logs")
async def get_logs(limit: int = 10):
    "Последние записи из базы предсказаний"
    if SessionLocal is None:
        return {"error": "Database not connected"}
    try:
        db = SessionLocal()
        logs = db.query(PredictionLog).order_by(PredictionLog.id.desc()).limit(limit).all()
        result = [
            {
                "id": l.id,
                "created_at": l.created_at.isoformat() if l.created_at else None,
                "predicted_price": l.predicted_price,
                "status": l.status,
            }
            for l in logs
        ]
        db.close()
        return {"count": len(result), "logs": result}
    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8005)