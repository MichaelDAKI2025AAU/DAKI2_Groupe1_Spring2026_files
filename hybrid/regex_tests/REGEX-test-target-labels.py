import pandas as pd
import re
import ast
import html
import argparse
from pathlib import Path
from statistics import mean


#  Regex patterns
PATTERNS = {
    "EMAIL": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
    "PHONE_NUMBER": r"(?:\+\d[\d\s\-().]{7,}\d|\b\d{8,15}\b)",
    "STREET_ADDRESS": r"\b\d{1,5}\s+[A-Za-zÆØÅæøå0-9 .'-]{3,}\b",
    "COORDINATES": r"\b-?(?:90(?:\.0+)?|[1-8]?\d(?:\.\d+)?)\s*,\s*-?(?:180(?:\.0+)?|1[0-7]\d(?:\.\d+)?|\d?\d(?:\.\d+)?)\b",
    "ACCOUNT_NUMBER": r"\b\d{8,20}\b",
    "BANK_ACCOUNT_NUMBER": r"\b\d{8,20}\b",
    "CREDIT_CARD_NUMBER": r"\b(?:\d[ -]*?){13,16}\b",
    "CREDIT_CARD_CVV": r"\b\d{3,4}\b",
    "PIN_NUMBER": r"\b\d{4,6}\b",
    "PASSPORT_NUMBER": r"\b[A-Z0-9]{5,9}\b",
    "DRIVER_LICENSE_NUMBER": r"\b[A-Z0-9]{5,15}\b",
    "CUSTOMER_ID": r"\b[A-Z0-9]{4,15}\b",
    "EMPLOYEE_ID": r"\b[A-Z0-9]{4,15}\b",
    "ID_CARD_NUMBER": r"\b[A-Z0-9]{5,15}\b",
    "IBAN": r"\b[A-Z]{2}\d{2}[A-Z0-9]{1,30}\b",
    "SWIFT_CODE": r"\b[A-Z]{6}[A-Z0-9]{2}(?:[A-Z0-9]{3})?\b",
    "ROUTING_NUMBER": r"\b\d{9}\b",
    "API_KEY": r"[A-Za-z0-9]{32,40}",
    "TAX_NUMBER": r"\b\d{8,15}\b",
    "PASSWORD": r".{8,}",
    "SSN": r"\b\d{3}-\d{2}-\d{4}\b|\b\d{9}\b",
    "IPV4": r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b",
    "IPV6": r"\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b",
}

COMPILED_PATTERNS = {label: re.compile(pattern) for label, pattern in PATTERNS.items()}
DEFAULT_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "0000.parquet"


def preprocess_text(text: str) -> str:
    #Preprocess text for consistent PII detection
    text = str(text) #fjern None, numbers, etc. - gør alt til string
    text = html.unescape(text) #fjern HTML entities
    text = re.sub(r"<[^>]+>", " ", text) #fjern HTML tags
    text = text.replace("–", "-").replace("—", "-").replace("−", "-") #erstat forskellige bindestreger med standard bindestreg
    text = re.sub(r"\s+", " ", text).strip() #erstat flere whitespace med enkelt mellemrum og fjern leading/trailing whitespace
    return text


def extract_true_pii(dataframe: pd.DataFrame) -> dict:
    """Extract ground truth PII from dataset."""
    true_pii = {}
    
    for row in dataframe["privacy"]:
        if isinstance(row, str):
            try:
                row = ast.literal_eval(row)
            except (ValueError, SyntaxError):
                continue
        
        if hasattr(row, "tolist"):
            row = row.tolist()
        
        if not isinstance(row, list):
            continue
        
        for item in row:
            if not isinstance(item, dict):
                continue
            
            label = item.get("label")
            value = str(item.get("value", "")).strip()
            
            if label and value:
                if label not in true_pii:
                    true_pii[label] = []
                true_pii[label].append(value)
    
    return true_pii


def find_pii_in_dataset(dataframe: pd.DataFrame) -> dict:
    #Find all PII matches in dataset using regex patterns.
    found = {label: [] for label in PATTERNS.keys()}
    
    for text in dataframe["source_text"].astype(str):
        clean_text = preprocess_text(text)
        
        for label, pattern in COMPILED_PATTERNS.items():
            matches = pattern.findall(clean_text)
            if matches:
                found[label].extend(matches)
    
    return found


def calculate_metrics(found: dict, true: dict, labels: list) -> dict:
    #Calculate precision, recall, and F1 for each label.
    metrics = {}
    
    for label in labels:
        predicted_set = set(found.get(label, []))
        true_set = set(true.get(label, []))
        
        tp = len(predicted_set & true_set)
        fp = len(predicted_set - true_set)
        fn = len(true_set - predicted_set)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0
        
        metrics[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
    
    return metrics


def print_metrics(metrics: dict):
    #Print metrics in formatted table.
    print("\n" + "=" * 80)
    print(f"{'Label':<25} {'Precision':<12} {'Recall':<12} {'F1':<12}")
    print("=" * 80)
    
    for label, m in sorted(metrics.items()):
        print(f"{label:<25} {m['precision']:.4f}       {m['recall']:.4f}       {m['f1']:.4f}")
    
    print("=" * 80)
    
    # Macro average
    macro_precision = mean(m["precision"] for m in metrics.values())
    macro_recall = mean(m["recall"] for m in metrics.values())
    macro_f1 = mean(m["f1"] for m in metrics.values())
    
    print(f"{'MACRO AVERAGE':<25} {macro_precision:.4f}       {macro_recall:.4f}       {macro_f1:.4f}")
    print("=" * 80)


#  Main execution 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate standalone regex patterns against a parquet dataset."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"Path to the parquet dataset. Default: {DEFAULT_DATA_PATH}",
    )
    args = parser.parse_args()

    data_path = args.data_path.resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    # Load dataset
    df = pd.read_parquet(data_path)
    
    # Extract ground truth and predictions
    true_pii = extract_true_pii(df)
    
    found_pii = find_pii_in_dataset(df)
    
    # Calculate metrics only for labels present in ground truth
    labels_to_evaluate = sorted(true_pii.keys())
    
    metrics = calculate_metrics(found_pii, true_pii, labels_to_evaluate)
    
    # Display results
    print_metrics(metrics)
