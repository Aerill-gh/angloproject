from dataclasses import dataclass
import os

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    content_understanding_endpoint: str
    content_understanding_key: str
    pdf_url: str


def get_settings() -> Settings:
    return Settings(
        content_understanding_endpoint=os.environ["CONTENTUNDERSTANDING_ENDPOINT"],
        content_understanding_key=os.environ["CONTENTUNDERSTANDING_KEY"],
        pdf_url=os.environ["PDF_URL"],
    )