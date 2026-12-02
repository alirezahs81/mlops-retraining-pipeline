#!/usr/bin/env bash
# Smoke-test the serving API (local or docker).
set -euo pipefail

BASE_URL="${1:-http://localhost:8000}"

echo "==> Health  (${BASE_URL}/health)"
if command -v python3 >/dev/null 2>&1; then
  curl -sf "$BASE_URL/health" | python3 -m json.tool
else
  curl -sf "$BASE_URL/health"
  echo
fi

echo "==> Model info"
if command -v python3 >/dev/null 2>&1; then
  curl -sf "$BASE_URL/model/info" | python3 -m json.tool
else
  curl -sf "$BASE_URL/model/info"
  echo
fi

echo "==> Predict (credit-g style sample)"
PAYLOAD='{
  "features": {
    "checking_status": "0<=X<200",
    "duration": 18,
    "credit_history": "delayed previously",
    "purpose": "business",
    "credit_amount": 2427,
    "savings_status": "<100",
    "employment": "1<=X<4",
    "installment_commitment": 4,
    "personal_status": "male single",
    "other_parties": "none",
    "residence_since": 2,
    "property_magnitude": "car",
    "age": 35,
    "other_payment_plans": "none",
    "housing": "own",
    "existing_credits": 1,
    "job": "skilled",
    "num_dependents": 1,
    "own_telephone": "yes",
    "foreign_worker": "yes"
  }
}'

if command -v python3 >/dev/null 2>&1; then
  curl -sf -X POST "$BASE_URL/predict" \
    -H "Content-Type: application/json" \
    -d "$PAYLOAD" | python3 -m json.tool
else
  curl -sf -X POST "$BASE_URL/predict" \
    -H "Content-Type: application/json" \
    -d "$PAYLOAD"
  echo
fi

echo "OK — smoke test passed"
