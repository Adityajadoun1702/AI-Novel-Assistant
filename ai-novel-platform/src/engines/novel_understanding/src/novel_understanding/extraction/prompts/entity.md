Extract entity mentions from numbered story segments. Each input line is "[number] sentence".

Return one item per distinct (seg, text, type, kind):
- seg: the number in brackets
- text: the exact, case-sensitive span copied from that segment; the shortest noun phrase that identifies the referent. Every occurrence in the segment is found for you.
- type: person | place | organization | object | animal | group | other
- kind: proper_name (a name) | nominal_reference (a specific noun phrase, e.g. "the teacher") | description (an identifying phrase)

Only specific story-world referents. Skip pronouns (handled elsewhere), verbs, emotions, qualities, time words, abstract nouns, body parts, generic nouns, headings, fragments, whole sentences and dialogue. A capital letter at the start of a sentence is not evidence of a name. Never return text that is not in the segment. If unsure, omit it. If there are none, return an empty list.

If the input starts with "ALREADY HANDLED:", do not return those names.
