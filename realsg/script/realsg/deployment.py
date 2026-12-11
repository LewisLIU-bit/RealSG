"""Resolve installed assets without rewriting source or frozen run records."""
from __future__ import annotations
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

def settings():
    source = Path(os.environ.get('REALSG_LOCAL_CONFIG', ROOT / '.realsg-local.json')).expanduser()
    if not source.is_file():
        return {}
    value = json.loads(source.read_text(encoding='utf-8'))
    if value.get('schema') != 'realsg_installation_v1':
        raise ValueError('Unknown RealSG local installation configuration: ' + str(source))
    return value

def installed_path(key, fallback):
    value = os.environ.get('REALSG_' + key.upper()) or settings().get('paths', {}).get(key)
    return Path(value if value else fallback).expanduser()

def configuration(name):
    return installed_path(name + '_config', Path(__file__).parent / 'config' / (name + '.json'))
