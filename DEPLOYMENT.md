# Deployment Guide

## 1) Prerequisites
- Python 3.10+
- Your trained model in `models/diabetes_model.pkl` (or set `MODEL_FILENAME`)

## 2) Local production-style run
```powershell
cd "C:\Users\hp\New folder\project"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# set FLASK_SECRET_KEY in .env
gunicorn -c gunicorn.conf.py wsgi:application
```

Health check:
- `GET /healthz`

## 3) Docker run
```powershell
cd "C:\Users\hp\New folder\project"
docker build -t diabetes-app:latest .
docker run --rm -p 5000:5000 --env FLASK_SECRET_KEY=your_secure_key diabetes-app:latest
```

## 4) Production checklist
- Set `APP_ENV=production`
- Set strong `FLASK_SECRET_KEY`
- Put app behind reverse proxy/load balancer with HTTPS
- Restrict network access to internal APIs where possible
- Persist and rotate application logs
- Monitor `/healthz`
