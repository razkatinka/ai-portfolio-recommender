#!/bin/bash
set -e

if [ ! -f backend/models/model.pkl ]; then
    echo "==> model.pkl not found — running data prep and training..."
    python backend/tools/prepare_data.py
    python backend/tools/train_model.py
    echo "==> Training complete."
fi

echo "==> Starting Streamlit..."
exec streamlit run frontend/app.py \
    --server.port="$PORT" \
    --server.address=0.0.0.0 \
    --server.headless=true
