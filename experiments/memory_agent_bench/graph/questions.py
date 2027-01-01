"""Read question texts as a JSON list and return question-only names."""

import json
import sys

from .nominal import extract, parser

if __name__ == "__main__":
    nlp = parser()
    print(json.dumps([extract(d) for d in nlp.pipe(json.load(sys.stdin))]))
