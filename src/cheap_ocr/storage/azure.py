"""Azure Blob storage adapter."""

import os
from typing import Any
from urllib.parse import urlparse

from cheap_ocr.storage.fsspec import FsspecStorage


class AzureStorage(FsspecStorage):
    """ADLFS/fsspec-backed Azure Blob storage for SDK source/target URIs.

    Credentials are supplied through the standard ADLFS options/environment. In
    Modal, put the relevant values in a Modal secret attached via
    ``CHEAP_OCR_MODAL_SECRET_NAMES``. For SAS-based access, the adapter accepts a
    full SAS URL in ``CHEAP_OCR_AZURE_SAS_URL`` / ``AZURE_STORAGE_SAS_URL`` or a
    token in ``CHEAP_OCR_AZURE_SAS_TOKEN`` / ``AZURE_STORAGE_SAS_TOKEN``.
    """

    def __init__(self) -> None:
        """Create an Azure backend using environment-derived credentials."""
        super().__init__(storage_options=_azure_storage_options())


def _azure_storage_options() -> dict[str, Any]:
    """Build ADLFS options from common Azure environment variables."""
    connection_string = os.environ.get("CHEAP_OCR_AZURE_CONNECTION_STRING") or os.environ.get(
        "AZURE_STORAGE_CONNECTION_STRING"
    )
    if connection_string:
        return {"connection_string": connection_string}

    options: dict[str, Any] = {}
    account_name = os.environ.get("CHEAP_OCR_AZURE_ACCOUNT_NAME") or os.environ.get("AZURE_STORAGE_ACCOUNT")
    sas_url = (
        os.environ.get("CHEAP_OCR_AZURE_SAS_URL")
        or os.environ.get("AZURE_STORAGE_SAS_URL")
        or os.environ.get("AZURE_BLOB_SAS_URL")
    )
    sas_token = os.environ.get("CHEAP_OCR_AZURE_SAS_TOKEN") or os.environ.get("AZURE_STORAGE_SAS_TOKEN")

    if sas_url:
        parsed = urlparse(sas_url)
        if not account_name:
            host = parsed.netloc.split(":", 1)[0]
            if ".blob." in host:
                account_name = host.split(".blob.", 1)[0]
            elif ".dfs." in host:
                account_name = host.split(".dfs.", 1)[0]
        if not sas_token and parsed.query:
            sas_token = parsed.query

    if account_name:
        options["account_name"] = account_name
    if sas_token:
        options["sas_token"] = sas_token.lstrip("?")

    client_id = os.environ.get("AZURE_CLIENT_ID")
    client_secret = os.environ.get("AZURE_CLIENT_SECRET")
    tenant_id = os.environ.get("AZURE_TENANT_ID")
    if client_id and client_secret and tenant_id:
        options.update({"client_id": client_id, "client_secret": client_secret, "tenant_id": tenant_id})

    return options
