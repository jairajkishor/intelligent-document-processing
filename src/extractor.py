import re

def extract_fields(text):
    data = {}

    invoice_no = re.search(r'Invoice\s*No[:\-]?\s*(\w+)', text)
    date = re.search(r'Date[:\-]?\s*([\d/]+)', text)
    total = re.search(r'Total[:\-]?\s*(\d+)', text)

    data['invoice_no'] = invoice_no.group(1) if invoice_no else None
    data['date'] = date.group(1) if date else None
    data['total'] = total.group(1) if total else None

    return data