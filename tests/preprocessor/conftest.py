import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from preprocessor.preprocessor import TextPreprocessor


@pytest.fixture(scope="session")
def p():
    return TextPreprocessor()
