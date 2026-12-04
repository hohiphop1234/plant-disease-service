"""Entrypoint: uvicorn src.serving.main:app"""
from src.serving.app import create_app

app = create_app()
