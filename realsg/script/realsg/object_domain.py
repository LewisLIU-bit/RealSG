"""Shared name convention and envelope filter for coarse product domains."""
import re

_STRUCTURE = r'(?:wall|floor|ceiling|beam)'


def normalize_structure_name(name):
    """Normalize case and whitespace without broadening accepted structure-name forms."""
    if not isinstance(name, str):
        return name
    return ' '.join(name.lower().split())


def structure_parent(semantic):
    """Filter only GPT names using the explicit structure naming form."""
    name=normalize_structure_name((semantic or {}).get('name'))
    return isinstance(name,str) and re.fullmatch(
        r'(?:wall|floor|ceiling)(?: made of .+)?|beam(?: with .+| made of .+)?',name) is not None


def user_granularity_kind(name, fallback='object'):
    """Explicit user categories override old roles; masks still require review."""
    text=' '.join(str(name or '').lower().replace('_',' ').replace('-',' ').split())
    if structure_parent({'name': name}):return 'structure'
    if re.search(r'\b(?:cabinet|cupboard|closet|wardrobe) doors?\b|\bdrawers?\b',text):return 'object'
    if re.search(r'\b(?:throw|loose|decorative) (?:pillows?|cushions?)\b',text):return 'object'
    if re.search(r'\b(?:seat|back|backrest|seating|fitted|sofa|couch) cushions?\b',text):return 'part'
    if re.search(r'\b(?:door|window) (?:frames?|handles?|knobs?|hinges?|glass|glazing|panes?)\b',text):return 'part'
    if text in {'doorframe','door frame','windowframe','window frame','glass panel','glass pane','inset glass'}:return 'part'
    return fallback

