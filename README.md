# Intelligent Document Processing (OCR + NLP)

## Overview
This project extracts structured information from scanned documents using OCR and transformer-based NLP.

## Features
- OCR text extraction using Tesseract
- Document classification using fine-tuned DistilBERT
- Field extraction (invoice number, date, total)
- Interactive Streamlit web app

## Tech Stack
Python, Transformers, PyTorch, OpenCV, Pytesseract, Streamlit

## How to Run
pip install -r requirements.txt  
python src/train_classifier.py  
python -m streamlit run app.py
