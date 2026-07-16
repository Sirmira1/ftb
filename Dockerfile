FROM python:3.12-slim

WORKDIR /app

RUN useradd --create-home quantbot
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY quantbot/ quantbot/
COPY tests/ tests/

USER quantbot
EXPOSE 8000

# Default: API + dashboard. Override the command for CLI use, e.g.:
#   docker compose run app python -m quantbot backtest --symbol XAUUSD
ENV QB_HOST=0.0.0.0
CMD ["python", "-m", "quantbot", "serve"]
