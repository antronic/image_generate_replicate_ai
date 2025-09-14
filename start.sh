#!/bin/bash
source .venv/bin/activate
# python3 app.py > output.log 2>&1
python3 app.py > output.log 2> error.log