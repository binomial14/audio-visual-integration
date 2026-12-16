"""Normalised class names, how to say them (as a sound, as something seen) and accepted synonyms for scoring.

Class ids are lower-case strings. Classes not listed here (VGGSounder's 309 labels, AVSBench categories) fall back to
the id itself as both phrases and as the only synonym. Phrases were written for this project.
"""
from __future__ import annotations

import re

# id -> (heard phrase, seen phrase, extra synonyms)
CLASSES: dict[str, tuple[str, str, list[str]]] = {
    # LLP / AVVP (25 classes)
    'speech': ('someone speaking', 'a person speaking', ['speech', 'speaking', 'talking', 'person talking', 'voice',
                                                         'man speaking', 'woman speaking', 'person', 'someone talking']),
    'car': ('a car', 'a car', ['car engine', 'automobile', 'car driving']),
    'cheering': ('cheering', 'a cheering crowd', ['crowd cheering', 'crowd', 'cheers']),
    'dog': ('a dog barking', 'a dog', ['dog barking', 'barking', 'bark', 'dogs']),
    'cat': ('a cat meowing', 'a cat', ['cat meowing', 'meowing', 'meow']),
    'frying': ('food frying', 'food frying in a pan', ['frying food', 'sizzling', 'frying pan', 'cooking']),
    'basketball bounce': ('a basketball bouncing', 'a basketball', ['basketball', 'ball bouncing', 'bouncing ball']),
    'fire alarm': ('a fire alarm', 'a fire alarm', ['alarm', 'smoke alarm']),
    'chainsaw': ('a chainsaw', 'a chainsaw', ['chain saw']),
    'cello': ('a cello', 'a cello', ['cello playing']),
    'banjo': ('a banjo', 'a banjo', ['banjo playing']),
    'singing': ('someone singing', 'a person singing', ['singing', 'singer', 'person singing', 'song']),
    'chicken rooster': ('a chicken or rooster', 'a chicken or rooster', ['chicken', 'rooster', 'hen', 'crowing']),
    'violin fiddle': ('a violin', 'a violin', ['violin', 'fiddle']),
    'vacuum cleaner': ('a vacuum cleaner', 'a vacuum cleaner', ['vacuum', 'hoover']),
    'baby laughter': ('a baby laughing', 'a baby laughing', ['baby laughter', 'laughing baby']),
    'accordion': ('an accordion', 'an accordion', []),
    'lawn mower': ('a lawn mower', 'a lawn mower', ['lawnmower', 'mower']),
    'motorcycle': ('a motorbike', 'a motorbike', ['motorcycle', 'motor bike', 'scooter', 'moped']),
    'helicopter': ('a helicopter', 'a helicopter', []),
    'acoustic guitar': ('an acoustic guitar', 'an acoustic guitar', ['guitar']),
    'telephone bell ringing': ('a telephone ringing', 'a telephone', ['telephone', 'phone', 'phone ringing']),
    'baby cry infant cry': ('a baby crying', 'a crying baby', ['baby cry', 'infant crying', 'crying']),
    'blender': ('a blender', 'a blender', []),
    'clapping': ('clapping', 'people clapping', ['applause', 'clap']),
    # Urbansas (car, motorcycle shared with LLP)
    'bus': ('a bus', 'a bus', []),
    'truck': ('a truck', 'a truck', ['lorry']),
    'vehicle': ('a vehicle', 'a vehicle', []),  # off-screen vehicle of unknown type
    # AVSBench S4 categories not covered above (mapped by S4 below)
    'ambulance siren': ('an ambulance siren', 'an ambulance', ['siren', 'ambulance']),
    'cap gun': ('a cap gun firing', 'a cap gun', ['gun', 'cap gun shooting', 'gunshot']),
    'coyote': ('a coyote howling', 'a coyote', ['coyote howling', 'howling']),
    'female singing': ('a woman singing', 'a woman singing', ['singing', 'woman singing', 'female singer', 'singer']),
    'horse': ('hooves clip-clopping', 'a horse', ['horse clip-clop', 'hooves']),
    'lion': ('a lion roaring', 'a lion', ['lion roaring', 'roaring']),
    'male speech': ('a man speaking', 'a man speaking', ['man speaking', 'speech', 'man talking', 'man']),
    'mynah bird': ('a mynah bird singing', 'a mynah bird', ['bird', 'mynah', 'bird singing']),
    'glockenspiel': ('a glockenspiel', 'a glockenspiel', []),
    'piano': ('a piano', 'a piano', []),
    'tabla': ('a tabla', 'a tabla', ['drum', 'drums']),
    'ukulele': ('a ukulele', 'a ukulele', []),
    'race car': ('a race car', 'a race car', ['car', 'racing car']),
    'keyboard typing': ('typing on a keyboard', 'a computer keyboard', ['keyboard', 'typing']),
    # AVA-ActiveSpeaker
    'person': ('a person', 'a person', ['someone']),
    # AVSBench MS3 (binary masks, class not labelled)
    'sounding object': ('a sound', 'the sounding object', []),
}

S4 = {'ambulance siren': 'ambulance siren', 'baby laughter': 'baby laughter', 'cap gun shooting': 'cap gun',
      'cat meowing': 'cat', 'chainsawing trees': 'chainsaw', 'coyote howling': 'coyote', 'dog barking': 'dog',
      'driving buses': 'bus', 'female singing': 'female singing', 'helicopter': 'helicopter', 'horse clip-clop': 'horse',
      'lawn mowing': 'lawn mower', 'lions roaring': 'lion', 'male speech': 'male speech',
      'mynah bird singing': 'mynah bird', 'playing acoustic guitar': 'acoustic guitar',
      'playing glockenspiel': 'glockenspiel', 'playing piano': 'piano', 'playing tabla': 'tabla',
      'playing ukulele': 'ukulele', 'playing violin': 'violin fiddle', 'race car': 'race car',
      'typing on computer keyboard': 'keyboard typing'}
URBANSAS = {'car': 'car', 'bus': 'bus', 'motorbike': 'motorcycle', 'truck': 'truck', 'offscreen': 'vehicle'}


def llp_class(label: str) -> str:
    """AVVP label ('Baby_cry_infant_cry', 'Frying_(food)') -> class id."""
    return label.replace('_', ' ').replace(' (food)', '').strip().lower()


def s4_class(cat: str) -> str:
    c = cat.replace('_', ' ').strip().lower()
    return S4.get(c, c)


# VGGSounder: short phrases for frequent labels (keyed by the label's first comma-separated part); other labels fall
# back to _auto(): first part (or "X ... etc. <verb>" -> "X <verb>") as the heard phrase, head noun as the seen phrase.
VGG = {
    'male speech': ('a man speaking', 'a man speaking'), 'female speech': ('a woman speaking', 'a woman speaking'),
    'child speech': ('a child speaking', 'a child speaking'), 'wind noise': ('wind noise', 'wind blowing things around'),
    'bird chirping': ('a bird chirping', 'a bird'), 'people crowd': ('a crowd', 'a crowd'),
    'bird squawking': ('a bird squawking', 'a bird'), 'engine accelerating': ('an engine revving', 'a vehicle'),
    'splashing water': ('water splashing', 'splashing water'), 'people giggling': ('people giggling', 'people giggling'),
    'people cheering': ('people cheering', 'a cheering crowd'), 'people screaming': ('people screaming', 'people screaming'),
    'car passing by': ('a car passing by', 'a car'), 'dog bow-wow': ('a dog barking', 'a dog'),
    'dog barking': ('a dog barking', 'a dog'), 'sloshing water': ('water sloshing', 'sloshing water'),
    'male singing': ('a man singing', 'a man singing'), 'female singing': ('a woman singing', 'a woman singing'),
    'wind rustling leaves': ('wind rustling leaves', 'leaves moving in the wind'),
    'people belly laughing': ('people laughing', 'people laughing'), 'people clapping': ('clapping', 'people clapping'),
    'people eating': ('people eating', 'people eating'), 'sea waves': ('sea waves', 'the sea'),
    'orchestra': ('an orchestra', 'an orchestra'), 'railroad car': ('a train', 'a train'),
    'cricket chirping': ('crickets chirping', 'a cricket'), 'bird wings flapping': ('wings flapping', 'a bird flapping its wings'),
    'people babbling': ('people babbling', 'people talking'), 'car engine idling': ('a car engine idling', 'a car'),
    'baby laughter': ('a baby laughing', 'a baby laughing'), 'lip smacking': ('lip smacking', 'someone smacking their lips'),
    'cattle mooing': ('cattle mooing', 'cattle'), 'people sniggering': ('people sniggering', 'people sniggering'),
    'train wheels squealing': ('train wheels squealing', 'a train'), 'children shouting': ('children shouting', 'children'),
    'underwater bubbling': ('underwater bubbling', 'an underwater scene'), 'people whispering': ('people whispering', 'people whispering'),
    'vehicle horn': ('a vehicle horn', 'a vehicle'),
}


def _clean(label: str) -> str:
    if 'etc.' in label:
        first, tail = label.split(',')[0].strip(), label.split('etc.')[-1].strip()
        return f'{first} {tail}'.strip()
    return label.split(',')[0].strip()


def _auto(cls: str) -> tuple[str, str, list[str]]:
    base = _clean(cls)
    if base in VGG:
        h, s = VGG[base]
    elif base.startswith('playing '):
        inst = base[len('playing '):]
        h, s = _article(inst), 'someone playing ' + _article(inst)
    else:
        words = base.split()
        head = ' '.join(w for w in words if not w.endswith('ing')) or base
        h, s = _article(base), _article(head)
    parts = [x.strip() for x in re.split(r',|etc\.', cls) if x.strip()]
    return h, s, [base] + parts


def _entry(cls: str) -> tuple[str, str, list[str]]:
    return CLASSES[cls] if cls in CLASSES else _auto(cls)


def heard(cls: str) -> str:
    return _entry(cls)[0]


def seen(cls: str) -> str:
    return _entry(cls)[1]


def synonyms(cls: str) -> list[str]:
    h, s, extra = _entry(cls)
    out = []
    for x in [cls, h, s, *extra]:
        if x not in out:
            out.append(x)
    return out


def _article(x: str) -> str:
    w = x.split(' ')
    if w[0] in ('a', 'an', 'the', 'people', 'someone', 'children') or w[0].endswith('ing') or (
            w[-1].endswith('s') and not w[-1].endswith('ss')):
        return x  # already determined, or plural
    return ('an ' if x[:1] in 'aeiou' else 'a ') + x
