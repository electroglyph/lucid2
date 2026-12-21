# SPDX-License-Identifier: Apache-2.0
import os
import re


def check_credentials(data, token=None):
    """Reject apparent Hub secrets without putting the offending text in logs."""
    secrets = (token, os.getenv("HF_TOKEN"))
    if re.search(rb"hf_[A-Za-z0-9]{25,}", data) or any(
        s.encode() in data for s in secrets if s and len(s) >= 8
    ):
        raise ValueError("Possible credential detected in upload")
