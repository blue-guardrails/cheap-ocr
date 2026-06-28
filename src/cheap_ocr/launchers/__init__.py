"""Thin launchers that provision a GPU and run the cheap-ocr engine.

Each launcher only handles provisioning and request plumbing; all OCR work lives
in :class:`cheap_ocr.engine.OcrEngine`. Importing this package does not import
any provider SDK — import the specific launcher module you need.
"""
