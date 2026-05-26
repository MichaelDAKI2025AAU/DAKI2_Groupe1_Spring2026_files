import re
import html
import argparse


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

PRIORITY = list(PATTERNS.keys())

FRIENDLY_LABELS = {
    "EMAIL": "Email",
    "PHONE_NUMBER": "Phone number",
    "STREET_ADDRESS": "Street address",
    "COORDINATES": "Coordinates",
    "ACCOUNT_NUMBER": "Account number",
    "BANK_ACCOUNT_NUMBER": "Bank account number",
    "CREDIT_CARD_NUMBER": "Credit card number",
    "CREDIT_CARD_CVV": "CVV",
    "PIN_NUMBER": "PIN number",
    "PASSPORT_NUMBER": "Passport number",
    "DRIVER_LICENSE_NUMBER": "Driver license number",
    "CUSTOMER_ID": "Customer ID",
    "EMPLOYEE_ID": "Employee ID",
    "ID_CARD_NUMBER": "ID card number",
    "IBAN": "IBAN",
    "SWIFT_CODE": "SWIFT code",
    "ROUTING_NUMBER": "Routing number",
    "API_KEY": "API key",
    "TAX_NUMBER": "Tax number",
    "PASSWORD": "Password",
    "SSN": "SSN",
    "IPV4": "IPv4",
    "IPV6": "IPv6",
}


def preprocess_text(text: str) -> str:
    text = str(text)
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("–", "-").replace("—", "-").replace("−", "-")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def find_labels(text: str):
    clean = preprocess_text(text)
    all_matches = {}
    occupied = [False] * len(clean)
    occupied_label = [None] * len(clean)

    for label in PRIORITY:
        pattern = COMPILED_PATTERNS[label]
        label_matches = []

        for match in pattern.finditer(clean):
            s, e = match.start(), match.end()
            value = match.group()
            label_matches.append(value)

            if any(occupied[s:e]):
                continue

            for i in range(s, e):
                occupied[i] = True
                occupied_label[i] = label

        if label_matches:
            all_matches[label] = label_matches

    return all_matches


def main():
    parser = argparse.ArgumentParser(description="Test regex labels on one input text.")
    parser.add_argument("--text", type=str, help="Text input to scan")
    args = parser.parse_args()

    text = args.text
    if not text:
        print("Indsæt tekst:")
        lines = []
        while True:
            try:
                line = input()
            except EOFError:
                break

            if line == "":
                break
            lines.append(line)

        text = "\n".join(lines).strip()

    if not text:
        print("Ingen tekst angivet.")
        return

    results = find_labels(text)

    if not results:
        print("Ingen labels fundet.")
        return

    print("\n===== Fundet PII labels =====")
    for label, values in results.items():
        friendly = FRIENDLY_LABELS.get(label, label)
        for value in values:
            print(f"{friendly}: {value}")


if __name__ == "__main__":
    main()
