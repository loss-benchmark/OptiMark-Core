"""SMS Spam Collection

License: CC BY 4.0
Source: UCI, doi:10.24432/C5CC84 (Almeida and Hidalgo 2011)
Size: 5 171 messages, 2 classes (13% spam)

Repeated messages are dropped.
Every message becomes 40 token ids from a vocabulary of the 1 000 most frequent words.
"""

import zipfile

import numpy as np

from benchmark_core.downloads import download
from benchmark_core.text_tokens import token_ids

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
SHA256 = "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3"
# VOCAB must match the value in networks/custom/sms_spam.py.
VOCAB, LENGTH = 1000, 40


def prepare(cache):
    path = download(URL, cache / "sms_spam", SHA256, name="sms_spam.zip")
    with zipfile.ZipFile(path) as archive:
        lines = archive.read("SMSSpamCollection").decode("utf-8").splitlines()
    rows = dict.fromkeys(tuple(line.split("\t", 1)) for line in lines if line)
    labels, texts = zip(*rows, strict=True)
    return token_ids(texts, VOCAB, LENGTH), np.asarray(labels)
