import io
import json
import os
import re
from datetime import datetime, timezone
import pandas as pd
from openai import AzureOpenAI, BadRequestError

#CONFIGURATION FROM ENVIRONMENT (no keys in code)
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "").strip()
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "").strip()
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5-mini").strip()
API_VERSION = "2025-04-01-preview"

#Where the native records come from: a local CSV if DATA_CSV is set, otherwise the Bronze container
DATA_CSV = os.getenv("DATA_CSV", "").strip()
STAGING_STORAGE = os.getenv("STAGING_STORAGE", "dlsglobalmart")
BRONZE_CONTAINER = "bronze"
SOURCE_BLOB = "consumer_electronics_sales_data.csv"

#Selected product group and how many records are summarised
GROUP_CATEGORY = os.getenv("GROUP_CATEGORY", "Smartphones")
GROUP_BRAND = os.getenv("GROUP_BRAND", "Samsung")
RECORD_COUNT = 10
MAX_ATTEMPTS = 2
OUTPUT_FILE = "llm_output.json"

PROMPT_VERSION = "v1"
SYSTEM_PROMPT = """You are a retail analytics assistant for GlobalMart.
Use ONLY the records and aggregates provided by the user. They come from the Kaggle Consumer Electronics Sales dataset.
Rules:
- Do not invent customer review quotations. The data contains no review text, so never quote a customer.
- Do not invent sensor measurements or any value that is not in the evidence (no temperatures, stock levels or dates).
- Every number you mention must appear in the evidence (you may round it).
- PurchaseIntent is a stated intention, not a completed sale. Price is in the dataset's unstated currency units.
- evidence_fields must list only the field names you actually used.
Return JSON with: key_findings (2 to 5 short sentences), evidence_fields (field names), recommended_action (one sentence)."""

ALLOWED_FIELDS = ["product_id", "category", "brand", "price", "satisfaction", "purchase_intent",
                  "record_count", "mean_price", "min_price", "max_price", "mean_satisfaction",
                  "low_satisfaction_share", "purchase_intent_rate"]

RESPONSE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "product_group_summary",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "key_findings": {"type": "array", "items": {"type": "string"}},
                "evidence_fields": {"type": "array", "items": {"type": "string", "enum": ALLOWED_FIELDS}},
                "recommended_action": {"type": "string"},
            },
            "required": ["key_findings", "evidence_fields", "recommended_action"],
            "additionalProperties": False,
        },
    },
}

#Phrases that would mean an invented quotation or an invented measurement
BANNED_PATTERNS = [r"[\"“”][^\"“”]{12,}[\"“”]", r"\bsaid\b", r"\bquote", r"\bsensor", r"\btemperature",
                   r"\bhumidity", r"°", r"\bstock level"]


def load_native_records():
    #1. Reads the original Kaggle records (native fields only, no generated events or engineered fields)
    if DATA_CSV:
        df = pd.read_csv(DATA_CSV)
        source = DATA_CSV
    else:
        from azure.identity import AzureCliCredential
        from azure.storage.blob import BlobServiceClient
        blob_service = BlobServiceClient(f"https://{STAGING_STORAGE}.blob.core.windows.net", credential=AzureCliCredential())
        df = pd.read_csv(io.BytesIO(blob_service.get_blob_client(BRONZE_CONTAINER, SOURCE_BLOB).download_blob().readall()))
        source = f"{BRONZE_CONTAINER}/{SOURCE_BLOB}"

    group = df[(df["ProductCategory"] == GROUP_CATEGORY) & (df["ProductBrand"] == GROUP_BRAND)]
    group = group.sort_values("ProductID").head(RECORD_COUNT)
    if len(group) < RECORD_COUNT:
        raise SystemExit(f"Only {len(group)} records found for {GROUP_BRAND} {GROUP_CATEGORY}; {RECORD_COUNT} needed.")

    records = [{
        "product_id": str(row.ProductID),
        "category": row.ProductCategory,
        "brand": row.ProductBrand,
        "price": round(float(row.ProductPrice), 2),
        "satisfaction": int(row.CustomerSatisfaction),
        "purchase_intent": int(row.PurchaseIntent),
    } for row in group.itertuples(index=False)]
    print(f"Loaded {len(records)} native records for {GROUP_BRAND} {GROUP_CATEGORY} from {source}")
    return records, source


def build_summary_context(records):
    #2. Computes the aggregates in Python and writes summary_context from them (the LLM does not calculate)
    prices = [r["price"] for r in records]
    ratings = [r["satisfaction"] for r in records]
    intents = [r["purchase_intent"] for r in records]
    aggregates = {
        "record_count": len(records),
        "mean_price": round(sum(prices) / len(prices), 2),
        "min_price": min(prices),
        "max_price": max(prices),
        "mean_satisfaction": round(sum(ratings) / len(ratings), 2),
        "low_satisfaction_share": round(sum(1 for s in ratings if s <= 2) / len(ratings), 2),
        "purchase_intent_rate": round(sum(intents) / len(intents), 2),
    }
    summary_context = (
        f"{aggregates['record_count']} {GROUP_BRAND} {GROUP_CATEGORY} records: price {aggregates['min_price']:.2f}"
        f"-{aggregates['max_price']:.2f} (mean {aggregates['mean_price']:.2f} currency units), "
        f"mean satisfaction {aggregates['mean_satisfaction']:.2f}/5, "
        f"{aggregates['low_satisfaction_share']:.0%} rated 1-2, "
        f"purchase intent rate {aggregates['purchase_intent_rate']:.0%}."
    )
    print(f"summary_context: {summary_context}")
    return aggregates, summary_context


def allowed_numbers(records, aggregates):
    #Every number found in the evidence, plus percentages of the rates and small counts
    numbers = set(range(0, RECORD_COUNT + 1))
    for record in records:
        numbers.update([float(record["product_id"]), record["price"], record["satisfaction"]])
    numbers.update(aggregates.values())
    #Rates may also be written as percentages (0.6 -> 60%)
    numbers.update([aggregates["low_satisfaction_share"] * 100, aggregates["purchase_intent_rate"] * 100])
    return numbers


def validate_output(result, records, aggregates):
    #3. Checks the JSON structure, the evidence fields, the numbers and the banned phrases
    errors = []
    if not isinstance(result.get("key_findings"), list) or not 2 <= len(result["key_findings"]) <= 5:
        errors.append("key_findings must be a list of 2 to 5 sentences")
    if not isinstance(result.get("recommended_action"), str) or not result["recommended_action"].strip():
        errors.append("recommended_action must be a non-empty sentence")
    fields = result.get("evidence_fields") or []
    if not fields or any(f not in ALLOWED_FIELDS for f in fields):
        errors.append(f"evidence_fields must be a non-empty subset of {ALLOWED_FIELDS}")
    if errors:
        return errors

    text = " ".join(result["key_findings"] + [result["recommended_action"]])
    for pattern in BANNED_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            errors.append(f"output contains a banned phrase or quotation (pattern {pattern})")

    known = allowed_numbers(records, aggregates)
    for match in re.findall(r"\d[\d,]*\.?\d*", text):
        number = float(match.replace(",", "").rstrip("."))
        #Allows rounding: to the nearest whole number for large values, to one decimal for small ones
        if not any(abs(number - k) <= (0.5 if abs(k) >= 10 else 0.05) for k in known):
            errors.append(f"number {match} does not appear in the evidence")
    return errors


def call_model(messages):
    #Calls the Microsoft Foundry deployment; tries a strict JSON schema, then JSON mode, then a plain reply
    #(models differ in what they accept; the validator checks the answer in every case)
    if not AZURE_OPENAI_ENDPOINT or not AZURE_OPENAI_API_KEY:
        raise SystemExit("Set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY environment variables first.")
    client = AzureOpenAI(azure_endpoint=AZURE_OPENAI_ENDPOINT, api_key=AZURE_OPENAI_API_KEY, api_version=API_VERSION)
    for response_format in [RESPONSE_SCHEMA, {"type": "json_object"}, None]:
        options = {"response_format": response_format} if response_format else {}
        try:
            response = client.chat.completions.create(model=AZURE_OPENAI_DEPLOYMENT, messages=messages,
                                                      max_completion_tokens=2000, **options)
            break
        except BadRequestError as error:
            if response_format is None:
                raise SystemExit(f"Foundry rejected the request: {error}")
    content = (response.choices[0].message.content or "").strip()
    #Removes a ```json ... ``` wrapper if the model added one
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content)
    usage = {"prompt_tokens": response.usage.prompt_tokens, "completion_tokens": response.usage.completion_tokens} if response.usage else {}
    return content, usage


def summarise(records, aggregates, summary_context):
    #4. Calls the model with only the source-derived evidence and validates the JSON it returns
    provider, model = "Microsoft Foundry", AZURE_OPENAI_DEPLOYMENT
    print(f"Using {provider} deployment: {model}")

    evidence = {"summary_context": summary_context, "aggregates": aggregates, "records": records}
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Summarise this product group.\n\nEvidence:\n" + json.dumps(evidence, indent=2)},
    ]

    for attempt in range(1, MAX_ATTEMPTS + 1):
        content, usage = call_model(messages)
        try:
            result = json.loads(content)
            errors = validate_output(result, records, aggregates)
        except json.JSONDecodeError as error:
            result, errors = None, [f"response is not valid JSON: {error}"]

        print(f"Attempt {attempt}: {'valid' if not errors else 'rejected'}")
        for error in errors:
            print(f"  - {error}")
        if not errors:
            return result, attempt, usage, f"{provider}: {model}"

        #Sends the validation errors back so the model can correct its answer
        messages += [{"role": "assistant", "content": content},
                     {"role": "user", "content": "Your answer failed validation: " + "; ".join(errors) + ". Return corrected JSON."}]

    raise SystemExit("No valid JSON after all attempts; nothing saved.")


def main():
    records, source = load_native_records()
    aggregates, summary_context = build_summary_context(records)
    result, attempts, usage, model_used = summarise(records, aggregates, summary_context)

    output = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": model_used,
        "prompt_version": PROMPT_VERSION,
        "source": source,
        "group": {"category": GROUP_CATEGORY, "brand": GROUP_BRAND},
        "record_ids": [r["product_id"] for r in records],
        "summary_context": summary_context,
        "aggregates": aggregates,
        "validation": {"passed": True, "attempts": attempts},
        "token_usage": {"prompt": usage.get("prompt_tokens"), "completion": usage.get("completion_tokens")},
        **result,
    }
    with open(OUTPUT_FILE, "w") as output_file:
        json.dump(output, output_file, indent=2)
    print("\n" + json.dumps(result, indent=2))
    print(f"\nValidated output saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
