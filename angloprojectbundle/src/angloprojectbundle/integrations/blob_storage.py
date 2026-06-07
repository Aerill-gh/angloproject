from dataclasses import dataclass
from urllib.parse import quote

from azure.storage.blob import ContainerClient


@dataclass(frozen=True)
class BlobDocument:
    name: str
    url: str
    etag: str | None = None


class BlobStorageClient:
    def __init__(self, container_url: str) -> None:
        self._container = ContainerClient.from_container_url(container_url)

    def list_pdf_documents(self) -> list[BlobDocument]:
        documents: list[BlobDocument] = []
        for blob in self._container.list_blobs():
            if not blob.name.lower().endswith(".pdf"):
                continue

            encoded_name = quote(blob.name, safe="/")
            documents.append(
                BlobDocument(
                    name=blob.name,
                    url=f"{self._container.url}/{encoded_name}",
                    etag=getattr(blob, "etag", None),
                )
            )

        return documents
